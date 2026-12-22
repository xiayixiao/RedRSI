"""Standalone vLLM worker extension for identity checks and profiler cleanup."""
import inspect
import json
import os
import pathlib
import sys


class RSIWorkerExtension:
    def orsi_control(self, serialized):
        command = json.loads(serialized)
        root = os.environ.get("OPEN_RSI_V12_CMD_DIR", "")
        if not root or command.get("run_dir") != root:
            raise ValueError("Worker belongs to a different experiment generation")
        generation = os.environ.get("OPEN_RSI_ENGINE_GENERATION", "")
        if not generation or command.get("generation") != generation:
            raise ValueError("Worker process generation mismatch")

        action = command.get("action")
        if action not in ("ping", "profile_detach"):
            raise ValueError("Cold-only worker does not support this control action")
        if action == "profile_detach":
            self.profiler = None
            return {"ok": True, "run_dir": root, "rank": int(self.rank),
                    "dp_rank": int(getattr(self.parallel_config, "data_parallel_rank", 0))}
        pid = os.getpid()
        birth = pathlib.Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
        pathlib.Path(root, f"hook_install_{pid}.json").write_text(json.dumps({
            "pid": pid, "starttime": birth, "target": "vllm_worker_extension", "patched": True}))
        parallel = self.parallel_config
        runner = self.model_runner
        cuda_device = None
        if str(self.device).startswith("cuda"):
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                prop = torch.cuda.get_device_properties(self.device)
                cuda_device = {"name": prop.name, "capability": [prop.major, prop.minor], "memory_bytes": prop.total_memory}
        module_types = {}
        model = getattr(runner, "model", None)
        if model is not None:
            modules = model.modules() if hasattr(model, "modules") else [model]
            for module in modules:
                cls = type(module); name = cls.__module__ + "." + cls.__qualname__
                if name in module_types:
                    continue
                try:
                    source = inspect.getsourcefile(cls)
                except (TypeError, OSError):
                    source = None
                module_types[name] = {"class": name, "source_file": source}
                if len(module_types) >= 128:
                    break
        graph_objects = {}
        for name, value in vars(runner).items():
            if "graph" in name and not name.startswith("__"):
                graph_objects[name] = {"type": type(value).__name__}
                if isinstance(value, (dict, list, tuple)):
                    graph_objects[name]["entries"] = len(value)
                elif isinstance(value, (str, int, bool, type(None))):
                    graph_objects[name]["value"] = value
        return {
            "ok": True, "run_dir": root, "generation": generation, "pid": pid, "starttime": birth,
            "rank": int(self.rank), "local_rank": int(self.local_rank),
            "dp_rank": int(getattr(parallel, "data_parallel_rank", 0)),
            "tensor_parallel_size": int(parallel.tensor_parallel_size),
            "data_parallel_size": int(parallel.data_parallel_size),
            "runner_class": type(runner).__module__ + "." + type(runner).__qualname__,
            "device": str(self.device), "graph_objects": graph_objects,
            "cuda_runtime_device": cuda_device,
            "loaded_module_types": list(module_types.values()),
            "graph_mode": str(self.compilation_config.cudagraph_mode),
            "compilation_mode": str(getattr(self.compilation_config, "mode", "")),
            "enforce_eager": bool(self.model_config.enforce_eager),
            "max_num_seqs": int(self.scheduler_config.max_num_seqs),
            "max_num_batched_tokens": int(self.scheduler_config.max_num_batched_tokens),
            "capabilities": {"inspection": True, "hot_update": False, "graph_recapture": False},
        }
