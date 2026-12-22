"""Policy shared by cold launches, restored snapshots and candidate validation."""

import json

EVALUATION_MODE = "cold_only"
WORKER_EXTENSION = "orsi_vllm_worker.RSIWorkerExtension"
CACHE_DIRS = {
    "TRITON_CACHE_DIR": "triton",
    "TORCH_EXTENSIONS_DIR": "torch-ext",
    "SGLANG_CACHE_DIR": "sglang_cache",
    "SGLANG_JIT_CACHE_DIR": "sglang_jit",
    "SGLANG_DG_CACHE_DIR": "deep_gemm",
    "DG_JIT_CACHE_DIR": "deep_gemm",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    "VLLM_CACHE_ROOT": "vllm_cache",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "ASCEND_CACHE_PATH": "ascend_cache",
    "CUDA_CACHE_PATH": "cuda",
    "PYTHONPYCACHEPREFIX": "pycache",
}
PROTECTED_ENV = set(CACHE_DIRS) | {
    "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE", "SGLANG_WEIGHT_CACHE_READY_TEMPLATE",
    "SGLANG_JIT_DEEPGEMM_PRECOMPILE", "VLLM_SERVER_DEV_MODE",
    "TORCHINDUCTOR_FX_GRAPH_CACHE", "VLLM_USE_AOT_COMPILE", "OPEN_RSI_V12_HOT_HOOK",
}
STARTUP_FLAGS = {
    "weight_cache_mode", "weight_cache_socket", "weight_cache_sock", "weight_loader_prefetch_checkpoints",
    "weight_loader_prefetch_num_threads", "startup_weight_load_mode",
    "skip_server_warmup", "skip_mm_profiling", "safetensors_prefetch_num_threads",
    "safetensors_prefetch_block_size",
}


def cold_launch_schema(schema):
    """Expose only launch choices that can become part of a measured candidate."""
    result = {}
    for key, spec in schema.items():
        name = key.replace("-", "_")
        if name in STARTUP_FLAGS:
            continue
        if name == "safetensors_load_strategy":
            spec = dict(spec)
            if spec.get("choices"):
                spec["choices"] = [v for v in spec["choices"] if str(v).lower() != "prefetch"]
            # The engine's raw help advertises all choices, including the removed one.
            spec.pop("help", None)
        result[key] = spec
    return result


def startup_flags(launch):
    return {key for key, value in launch.items()
            if key.replace("-", "_") in STARTUP_FLAGS or
            (key.replace("-", "_") == "safetensors_load_strategy" and str(value).strip().lower() == "prefetch")}


def clean_launch(launch):
    """Remove controller-owned fields without dropping inference optimizations."""
    for key in startup_flags(launch):
        launch.pop(key)
    for key in ("compilation_config", "compilation-config"):
        value = launch.get(key)
        config = value
        if isinstance(value, str):
            try:
                config = json.loads(value)
            except ValueError:
                continue  # Keep the original value for native validation.
        if isinstance(config, dict) and "cache_dir" in config:
            cleaned = {k: v for k, v in config.items() if k != "cache_dir"}
            if cleaned:
                launch[key] = json.dumps(cleaned) if isinstance(value, str) else cleaned
            else:
                launch.pop(key)


def clean_environment(overrides):
    for key in list(overrides):
        if key.startswith("OPEN_RSI_") or key in PROTECTED_ENV:
            overrides.pop(key)


def remove_observer(launch):
    if launch.get("worker_extension_cls") == WORKER_EXTENSION:
        launch.pop("worker_extension_cls")
        launch.pop("profiler_config", None)


def resolve_cold(req):
    """Normalize before claims, deduplication, ACLs and dispatch, including Direct."""
    for updates in (req.launch_updates, req.prefill_launch_updates, req.decode_launch_updates):
        if updates:
            clean_launch(updates)
    for key in set(req.env_updates or {}) & PROTECTED_ENV:
        req.env_updates.pop(key)
    req.resolved_eval_tier = "cold_restart"
    req.recapture_decode_graph = False


def validate_launch_command(argv):
    """Catch legacy acceleration switches supplied directly via --launch-cmd."""
    blocked = set()
    for i, arg in enumerate(argv):
        if arg.startswith("--"):
            name, sep, value = arg[2:].partition("=")
            option = {name: value if sep else (argv[i + 1] if i + 1 < len(argv) else True)}
            cleaned = dict(option)
            clean_launch(cleaned)
            if option != cleaned:
                blocked.add(name)
    if blocked:
        raise ValueError(f"Cold evaluation disallows launch options {sorted(blocked)}")


def cold_evaluation_costs(mode, gpu_eval_sec, telemetry):
    """Only compare elapsed times from evaluations without a legacy fast path."""
    if mode not in {"structural_reload", "cold_restart"}:
        return {}
    telemetry = telemetry or {}
    phases = telemetry.get("phases_sec") or {}
    if (not isinstance(phases, dict) or "probe_ms" in telemetry or "wave_ms" in telemetry
            or any(p in phases for p in ("hot_apply", "fast_probe", "matched_wave_screen", "wave_untimed_warmup"))):
        return {}
    costs = {k: telemetry[k] for k in ("queue_wait_sec", "cpu_precheck_sec") if k in telemetry}
    if gpu_eval_sec:
        costs["gpu_eval_sec"] = gpu_eval_sec
    if phases:
        costs["phases_sec"] = {
            k: v for k, v in phases.items() if k in {
                "prepare", "stop_previous_generation", "apply_files_and_unit_test",
                "recover_accepted_service", "cold_restart", "accuracy", "full_workload_warmup",
                "full_benchmark", "commit", "rollback",
            }
        }
    return costs


def legacy_screen_failure(mode, reason):
    """Keep retired screens and derivative rejections out of cold decision memory."""
    if mode in {"hot_code", "hot_sched", "hot_cuda_cpp", "hot_graph", "hot_fast", "probe_reject"}:
        return True
    message = (reason or "").lower()
    return any(text in message for text in (
        "fast-eval", "weight-resident", "eval_mode", "hot code swap", "matchedwave",
        "cold-restart rate gate", "hot_graph", "hot_fast", "fastprobe", "hot_code",
        "hot_sched", "hot_cuda_cpp", "hot sched update", "hot module deletion",
        "dead-branch fast reject", "fast-aborted", "duplicate patch",
        "cold evaluation protects startup and cache settings",
    ))


def retired_advice(text):
    """Old free-text notes can carry instructions even without an attempt ID."""
    message = str(text or "").lower()
    return legacy_screen_failure("", message) or any(term in message for term in (
        "hot-swap", "hot swap", "resident operator", "request_micro_probe",
        "graph recapture", "recapture_decode_graph", "weight_cache_mode",
        "热更新", "热替换", "快速筛选",
    ))


def legacy_rejection_index(run_dir):
    """Join old notes to the journal. Earlier KB entries lack mode and round fields."""
    rounds, summaries = set(), set()
    journal = run_dir / "attempts.jsonl"
    if journal.is_file():
        with journal.open(encoding="utf-8", errors="replace") as rows:
            for line in rows:
                try:
                    attempt = json.loads(line)["attempt"]
                    if not isinstance(attempt, dict) or attempt.get("accepted"):
                        continue
                    reason = str(attempt.get("reject_reason") or "")
                    if legacy_screen_failure(attempt.get("apply_mode"), reason):
                        rounds.add(attempt["seq_id"])
                        summaries.add((attempt.get("role"), attempt.get("target_scope"), reason[:150]))
                except (KeyError, TypeError, ValueError):
                    continue  # A partially appended row must not prevent resume.
    return rounds, summaries
