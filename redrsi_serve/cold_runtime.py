"""Policy shared by cold launches, restored snapshots and candidate validation."""

EVALUATION_MODE = "cold_only"
WORKER_EXTENSION = "orsi_vllm_worker.RSIWorkerExtension"
CACHE_DIRS = {
    "TRITON_CACHE_DIR": "triton",
    "TORCH_EXTENSIONS_DIR": "torch-ext",
    "SGLANG_CACHE_DIR": "sglang_cache",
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
    "SGLANG_JIT_DEEPGEMM_PRECOMPILE", "VLLM_SERVER_DEV_MODE",
    "TORCHINDUCTOR_FX_GRAPH_CACHE", "VLLM_USE_AOT_COMPILE",
}
STARTUP_FLAGS = {
    "weight_cache_mode", "weight_cache_socket", "weight_cache_sock", "weight_loader_prefetch_checkpoints",
    "skip_server_warmup", "skip_mm_profiling",
}


def startup_flags(launch):
    return {key for key, value in launch.items()
            if key.replace("-", "_") in STARTUP_FLAGS or
            (key.replace("-", "_") == "safetensors_load_strategy" and str(value).lower() == "prefetch")}


def clean_launch(launch):
    """Old snapshots may contain explicit prefetch and resident daemon settings."""
    for key in startup_flags(launch):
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
    req.resolved_eval_tier = "cold_restart"
    req.recapture_decode_graph = False


def validate_launch_command(argv):
    """Catch legacy acceleration switches supplied directly via --launch-cmd."""
    flags = {}
    for i, arg in enumerate(argv):
        if arg.startswith("--"):
            name, sep, value = arg[2:].partition("=")
            flags[name] = value if sep else (argv[i + 1] if i + 1 < len(argv) else True)
    blocked = startup_flags(flags)
    if blocked:
        raise ValueError(f"Cold evaluation disallows launch options {sorted(blocked)}")


def legacy_screen_failure(mode, reason):
    """A hot-only rejection is audit evidence, not a cold benchmark result."""
    if mode in {"hot_code", "hot_sched", "hot_cuda_cpp", "hot_graph", "hot_fast", "probe_reject"}:
        return True
    return any(text in reason.lower() for text in (
        "fast-eval", "weight-resident", "eval_mode", "hot code swap", "matchedwave",
        "cold-restart rate gate", "hot_graph", "hot_fast", "fastprobe",
    ))
