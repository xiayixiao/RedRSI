"""Policy shared by cold launches, restored snapshots and candidate validation."""

import json
import re
from collections import Counter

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


_RETIRED_MODES = {"hot_code", "hot_sched", "hot_cuda_cpp", "hot_graph", "hot_fast", "probe_reject",
                  "fast_probe", "matched_wave_screen"}
_SCREEN_PHASES = {"untimed_warmup", "fast_probe", "matched_wave_screen", "wave_untimed_warmup"}
_RETIRED_PHASES = _SCREEN_PHASES | {"hot_apply"}
_RETIRED_MEASUREMENTS = {
    "jit_warmup_ms", "best_probe_ms", "best_wave_ms", "rebound_symbols", "graph_stages_recaptured",
    "rebound_call_counts", "eager_probe_call_counts", "dead_code_warning", "recapture_decode_graph",
    "hot_update", "graph_recapture",
}

_CANCELLED_STARTUPS = {
    f"Runtime exception (rolled back): {stage} startup cancelled"
    for stage in ("Engine", "PD", "Router")
}


def cancelled_startup(reason):
    """The controller stopped a GPU trial and the engine completed rollback."""
    return reason in _CANCELLED_STARTUPS


def control_interruption(reason):
    """No candidate verdict. A genuine boot timeout or failed rollback is distinct."""
    return (reason or "").startswith(("Scheduler error:", "System stopped:")) or cancelled_startup(reason)


def legacy_screen_failure(mode, reason, telemetry=None, retired_rounds=()):
    """Identify the cause of an obsolete verdict, independently of retry/counting rules."""
    tel = telemetry or {}
    if mode in _RETIRED_MODES or tel.get("apply_mode") in _RETIRED_MODES:
        return True
    message = (reason or "").lower()
    duplicate = re.match(r"duplicate patch \(already rejected in #(\d+)", message)
    if duplicate and int(duplicate[1]) in retired_rounds:
        return True

    # A historic cold trial could pass the screens and fail the full workload.
    phases = tel.get("phases_sec") if isinstance(tel.get("phases_sec"), dict) else {}
    if ("full_benchmark" in phases or "full_workload_warmup" in phases
            or "full_ms" in tel or tel.get("measurement_scope") == "full_workload"
            or message.startswith("insufficient full-bench speedup")):
        return False
    # Only the retired no-log watchdog emitted this pair. Cold startup can take
    # longer than 85s, and its real timeout and startup errors remain actionable.
    if "engine startup stalled (" in message and "fast-aborted" in message:
        return True
    if _SCREEN_PHASES.intersection(phases) or ("hot_apply" in phases and "cold_restart" not in phases):
        return True
    return message.startswith(("fastprobe ", "matchedwave ")) or any(text in message for text in (
        "fast-eval enforcement", "fast-eval role boundary", "weight-resident fast-iteration",
        "cpu hygiene gate: weight-resident", "hot commit was not acknowledged",
        "engine tier mismatch", "submission contract violation: missing `eval_mode",
        "submission contract violation: invalid `eval_mode", "cold-restart rate gate",
        "hot code swap failed", "hot sched update failed", "hot module deletion/replacement",
        "dead-branch fast reject", "evolved dead-symbol guardrail", "slo error in fastprobe",
        "fastprobe rejected", "fastprobe failed", "matchedwave rung-", "matchedwave screen",
    ))


def audit_only_rejection(mode, reason, telemetry=None, retired_rounds=()):
    return control_interruption(reason) or legacy_screen_failure(mode, reason, telemetry, retired_rounds)


def decision_telemetry(telemetry):
    """Keep cold telemetry in its original shape, leaving the journal untouched."""
    result = {}
    for key, value in (telemetry or {}).items():
        if key in _RETIRED_MEASUREMENTS or key.startswith(("probe_", "wave_")):
            continue
        if key in ("apply_mode", "eval_mode", "declared_eval_tier", "resolved_eval_tier") and value in _RETIRED_MODES:
            continue
        if key == "phases_sec" and isinstance(value, dict):
            value = {phase: sec for phase, sec in value.items() if phase not in _RETIRED_PHASES}
        result[key] = value
    return result


def decision_attempt(row):
    """Present the original accepted record or compact rejection without obsolete advice."""
    evidence = dict(row)
    for key in ("hypothesis", "target_scope", "reject_reason"):
        if key in evidence:
            text = clean_history_text(evidence[key] or "")
            evidence[key] = "" if retired_advice(text) else text
    if "eval_telemetry" not in row:
        return evidence
    tel = row.get("eval_telemetry") or {}
    if row.get("apply_mode") in _RETIRED_MODES:
        evidence.pop("apply_mode", None)
    phases = tel.get("phases_sec") if isinstance(tel.get("phases_sec"), dict) else {}
    if ("apply_mode" not in evidence or "probe_ms" in tel or "wave_ms" in tel or _RETIRED_PHASES.intersection(phases)):
        # The aggregate includes work that no longer runs. Independent timings remain useful.
        evidence.pop("gpu_eval_sec", None)
    evidence["eval_telemetry"] = decision_telemetry(tel)
    return evidence


def clean_history_text(text):
    """Strip obsolete annotations appended to otherwise useful Commit1 notes."""
    text = re.sub(r", mode=hot_\w+", "", text)
    return text.partition(" | call_counts=")[0].partition(" | WARNING: Rebound Python symbol")[0]


def retired_advice(text):
    """Old free-text notes can carry instructions even without an attempt ID."""
    raw = str(text or "")
    if control_interruption(raw) or control_interruption(raw.partition(" rejected: ")[2]):
        return True
    message = raw.lower()
    return legacy_screen_failure("", message) or any(term in message for term in (
        "hot-swap", "hot swap", "resident operator", "request_micro_probe", "weight-resident",
        "graph recapture", "recapture_decode_graph", "weight_cache_mode", "fastprobe", "matchedwave",
        "热更新", "热替换", "快速筛选",
    )) or any(mode in message for mode in _RETIRED_MODES)


def legacy_rejection_index(run_dir):
    """Join old notes to the journal. Bound ambiguous KB summaries by real non-screen failures."""
    rounds, retired, ordinary = set(), set(), Counter()
    journal = run_dir / "attempts.jsonl"
    if journal.is_file():
        with journal.open(encoding="utf-8", errors="replace") as rows:
            for line in rows:
                try:
                    attempt = json.loads(line)["attempt"]
                    if not isinstance(attempt, dict) or attempt.get("accepted"):
                        continue
                    reason = str(attempt.get("reject_reason") or "")
                    key = (attempt.get("role"), attempt.get("target_scope"), reason[:150])
                    if audit_only_rejection(attempt.get("apply_mode"), reason, attempt.get("eval_telemetry"), rounds):
                        rounds.add(attempt["seq_id"])
                        retired.add(key)
                    else:
                        ordinary[key] += 1
                except (KeyError, TypeError, ValueError):
                    continue  # A partially appended row must not prevent resume.
    return rounds, {key: ordinary[key] for key in retired}
