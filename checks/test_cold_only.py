"""CPU regression coverage for the live cold-only policy and its transaction boundaries."""
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from redrsi_serve.board import FileEdit, PatchRequest, SharedOptimizationBoard
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.deliverable import export_out_of_the_box_deliverable
from redrsi_serve.governance.sandbox import verify_role_write_acl_and_hygiene
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner
from redrsi_serve.vllm_observer import RSIWorkerExtension


class ColdEvaluation(unittest.TestCase):
    filename = "vllm/model_executor/layers/layernorm.py"
    original = "class Norm:\n    def __init__(self):\n        self.width = 4\n"
    changed = original.replace("4", "8")

    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = pathlib.Path(workspace.name)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        with patch("redrsi_serve.engine.detect_accelerator_profile",
                   return_value={"count": 1, "name": "test", "vendor": "cpu"}):
            self.engine = e = ResidentSGLangEngine(
                root / "run", model, pathlib.Path("auto"), engine_kind="vllm",
                python_bin=sys.executable, weight_resident_only=True,
                resident_prefill_capacity=8192, disable_hot_runtime=False,
            )
        e._install_hot_hook_shim()
        self.layer = e.engine_dir / self.filename
        self.layer.parent.mkdir(parents=True)
        self.layer.write_text(self.original)
        self.git("init", "-q")
        self.git("config", "user.name", "Regression")
        self.git("config", "user.email", "regression@example.invalid")
        self.git("add", self.filename)
        self.git("commit", "-qm", "base")
        self.base = e.current_git_head()
        e.launch_cfg = {"max_num_seqs": 32}
        e.baseline_startup_sec = 200
        self.board = SharedOptimizationBoard(e.run_dir, "test", "test", 1)
        self.board.set_baseline(self.base, 100, 1000, e.launch_cfg, {})
        self.req = PatchRequest(
            "case", "agent_norm", "kernel_norm", "Norm.__init__", "constructor change",
            edits=[FileEdit(self.filename, "Norm.__init__", "self.width = 4", "self.width = 8")],
            declared_eval_tier="hot_graph", recapture_decode_graph=True,
        )

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.engine.engine_dir, check=True, capture_output=True)

    def scheduler(self):
        scheduler = CentralGPUScheduler(self.engine, self.board)
        self.addCleanup(scheduler.stop, wait=True)
        return scheduler

    def mock_service(self):
        e = self.engine
        e.skip_runtime_profiling = True
        e.start_or_restart_server = Mock()
        e.stop_server = Mock()
        e.refresh_accepted_runtime_launch = Mock()
        e._run_golden_accuracy = Mock(return_value=(True, "ok", [], b""))
        e._run_speed_once = Mock(return_value={"latency_ms": 90, "output_tok_s": 1111, "error_rate": 0})
        for method in ("_run_matched_wave_screen", "_run_probe_once", "_run_speed_subset", "_send_hook_cmd",
                       "_needs_decode_graph_recapture", "_ensure_weight_cache_daemon"):
            setattr(e, method, Mock(side_effect=AssertionError(method)))

    def test_constructor_and_worker_control_cannot_enable_hot_updates(self):
        e = self.engine
        self.assertTrue(e.disable_hot_runtime)
        self.assertFalse(e.weight_resident_only or e.resident_prefill_capacity or e._has_hot_code_channel())
        self.assertFalse(e._supports_sglang_ipc_weight_cache({}))
        self.assertTrue(e._vllm_control_enabled)
        self.assertFalse(hasattr(RSIWorkerExtension, "_hot_code_vllm"))
        self.assertNotIn("_hot_code_vllm", (e.hook_dir / "orsi_vllm_worker.py").read_text())
        self.assertEqual(e.build_env()["VLLM_SERVER_DEV_MODE"], "0")
        self.assertFalse((e.hook_dir / "sitecustomize.py").exists())
        self.assertFalse((e.hook_dir / "sglang_hot_hook.py").exists())
        self.assertFalse(e._send_hook_cmd({"action": "hot_code"})[0])
        with patch.dict(os.environ, OPEN_RSI_V12_CMD_DIR=str(e.run_dir), OPEN_RSI_ENGINE_GENERATION="g"):
            for action in ("hot_code", "revert", "commit", "operator_probe"):
                request = {"action": action, "run_dir": str(e.run_dir), "generation": "g"}
                with self.assertRaises(ValueError):
                    RSIWorkerExtension().orsi_control(json.dumps(request))

    def test_caches_and_launch_overrides(self):
        e = self.engine
        e.initial_launch_overrides = {"safetensors_load_strategy": "prefetch", "skip_server_warmup": True}
        cfg = e._build_default_launch_cfg({})
        self.assertFalse(set(e.initial_launch_overrides).intersection(cfg))
        e.env_overrides.update(OPEN_RSI_V12_HOT_HOOK="1", VLLM_CACHE_ROOT="/shared", TEST_FLAG="retain")
        e._generation_id = "a"
        first = e.build_env()
        e._generation_id = "b"
        second = e.build_env()
        self.assertEqual(second["OPEN_RSI_V12_HOT_HOOK"], "0")
        self.assertEqual(second["TEST_FLAG"], "retain")
        for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "PYTHONPYCACHEPREFIX"):
            self.assertNotEqual(first[key], second[key])
            self.assertTrue(pathlib.Path(second[key]).is_relative_to(e.run_dir))

    def test_resume_removes_acceleration_from_all_stages(self):
        e = self.engine
        (e.engine_dir / "orsi_accepted_launch.json").write_text('{"weight_cache_mode":"client"}')
        (e.engine_dir / "orsi_accepted_stage_overrides.json").write_text(json.dumps({
            "prefill": {"weight_loader_prefetch_checkpoints": True, "max_prefill_tokens": 2048},
            "decode": {"skip_server_warmup": True},
            "env": {"VLLM_CACHE_ROOT": "/shared", "OTHER": "1"},
        }))
        self.mock_service()
        e.extract_cli_schema = Mock(return_value={})
        e._build_deterministic_inputs = Mock()
        e._lock_verified_golden_reference = Mock()
        e.collect_fast_profile_detailed = Mock(return_value={})
        e._start_async_checkpoint_page_cache_prewarm = Mock(side_effect=AssertionError("prewarm"))
        with patch("redrsi_serve.runtime.workspace.introspect_model_and_engine", return_value={}):
            e.resume_workspace_and_start({"safetensors_load_strategy": "prefetch"}, saved_probe_ms=20)
        self.assertNotIn("weight_cache_mode", e.launch_cfg)
        self.assertNotIn("safetensors_load_strategy", e.launch_cfg)
        self.assertEqual(e.prefill_overrides, {"max_prefill_tokens": 2048})
        self.assertEqual(e.decode_overrides, {})
        self.assertEqual(e.env_overrides, {"OTHER": "1"})
        self.assertEqual(e.best_probe_ms, 0)

    def test_init_edit_passes_both_prechecks_and_commits_after_full_measurement(self):
        e = self.engine
        self.mock_service()
        scheduler = self.scheduler()
        runner = ParallelNestedWorkflowRunner.__new__(ParallelNestedWorkflowRunner)
        runner.engine_dir, runner.board = e.engine_dir, self.board
        ok, error = runner._validate_candidate_on_cpu(self.req, {})
        self.assertTrue(ok, error)
        scheduler.start()
        rec = scheduler.submit(self.req).result(timeout=10)
        self.assertTrue(rec.accepted, rec.reject_reason)
        self.assertEqual(rec.apply_mode, "structural_reload")
        self.assertEqual(self.req.resolved_eval_tier, "cold_restart")
        self.assertFalse(self.req.recapture_decode_graph)
        self.assertEqual(self.layer.read_text(), self.changed)
        self.assertNotEqual(e.current_git_head(), self.base)
        self.assertEqual(e._run_speed_once.call_count, 2)
        e.start_or_restart_server.assert_called_once()
        e._run_golden_accuracy.assert_called_once()
        self.assertNotIn("probe_ms", rec.eval_telemetry)
        self.assertEqual(self.board.full_dict()["evaluation_mode"], "cold_only")

    def test_multiple_cold_candidates_can_queue_while_gpu_busy(self):
        scheduler = self.scheduler()
        self.board.set_gpu_lock_state(locked=True, holder="busy", stage="cold_restart")
        requests = [PatchRequest(str(i), "agent_norm", "kernel_norm", "env", "test",
                                 env_updates={"TEST_FLAG": str(i)}) for i in range(3)]
        for req in requests:
            future = concurrent.futures.Future()
            scheduler._validate_on_cpu_and_enqueue(req, future)
            self.assertFalse(future.done())
        self.assertEqual([scheduler._next_ready_item().req for _ in requests], requests)
        with self.assertRaises(RuntimeError):
            scheduler.submit_probe("agent_norm", "kernel_norm", {}).result()

    def test_acl_syntax_and_protected_cache_checks_remain(self):
        for edit, env in ((FileEdit("../unsafe.py"), {}), (FileEdit(self.filename, "Norm", "4", "("), {}),
                          (None, {"TRITON_CACHE_DIR": "/shared"})):
            self.req.edits = [edit] if edit else []
            self.req.env_updates = env
            ok, _, _ = verify_role_write_acl_and_hygiene(self.req, self.engine.engine_dir, cold_only_runtime=True)
            self.assertFalse(ok)

    def test_sglang_boot_cannot_reuse_resident_workers(self):
        e = self.engine
        e.engine_kind = "sglang"
        (e.hook_dir / "sitecustomize.py").write_text("# stale")
        e._install_hot_hook_shim()
        self.assertFalse(e._vllm_control_enabled)
        self.assertFalse((e.hook_dir / "sitecustomize.py").exists())
        e.launch_cfg = {"weight_cache_mode": "client", "skip_server_warmup": True,
                        "weight_loader_prefetch_checkpoints": True,
                        "chunked_prefill_size": 4096, "max_prefill_tokens": 4096}
        e.resident_prefill_capacity = 16384
        e._send_hook_cmd = Mock(side_effect=AssertionError("unexpected hot command"))
        e._ensure_weight_cache_daemon = Mock(side_effect=AssertionError("unexpected daemon"))
        e.stop_server = Mock()
        proc = Mock()
        proc.poll.return_value = None
        with patch("redrsi_serve.engine.subprocess.Popen", return_value=proc) as spawn, \
             patch("redrsi_serve.engine._http_json", return_value=True):
            e.start_or_restart_server()
        cmd = spawn.call_args.args[0]
        self.assertIn("sglang.launch_server", cmd)
        self.assertEqual(cmd[cmd.index("--chunked-prefill-size") + 1], "4096")
        self.assertFalse(set(cmd) & {"--weight-cache-mode", "--skip-server-warmup",
                                     "--weight-loader-prefetch-checkpoints"})
        e._ensure_weight_cache_daemon.assert_not_called()
        e._send_hook_cmd.assert_not_called()
        e.custom_launch_cmd = "python -m sglang.launch_server --weight-cache-mode=client"
        with self.assertRaises(ValueError):
            e._launch_module_args()

    def test_historical_hot_rejection_does_not_blacklist_a_cold_retry(self):
        self.board.record_attempt(self.req, accepted=False, apply_mode="precheck_reject",
                                  reject_reason="Fast-Eval Enforcement: hot_graph required")
        restored = SharedOptimizationBoard(self.engine.run_dir, "test", "test", 1)
        self.assertTrue(restored.restore_from_existing())
        self.assertIsNone(restored.check_duplicate(self.req))
        snap = restored.snapshot_for_agent("kernel_norm")
        self.assertEqual(snap["rejected_blacklist"], [])
        self.assertEqual(len(restored.rejected_ledger), 1)

    def test_export_uses_native_engine_without_observation_extension(self):
        e = self.engine
        e.launch_cfg = e._build_default_launch_cfg({})
        self.assertIn("worker_extension_cls", e.launch_cfg)
        export_out_of_the_box_deliverable(e, self.board)
        command = (e.run_dir / "deliverable" / "start_server.sh").read_text()
        self.assertIn("vllm.entrypoints.openai.api_server", command)
        self.assertNotIn("orsi_vllm", command)
        self.assertNotIn("--profiler-config", command)

    def test_unit_failure_and_accuracy_failure_restore_source(self):
        e = self.engine
        self.mock_service()
        self.req.unit_test_code = "assert False, 'forced failure'"
        result = e.apply_verify_and_commit_or_revert(self.req, {self.filename: self.changed}, 100)
        self.assertEqual(result["apply_mode"], "unit_test_reject")
        e.start_or_restart_server.assert_not_called()
        self.assertEqual(self.layer.read_text(), self.original)
        self.req.unit_test_code = ""
        e._run_golden_accuracy.return_value = (False, "mismatch", [], b"")
        result = e.apply_verify_and_commit_or_revert(self.req, {self.filename: self.changed}, 100)
        self.assertIn("mismatch", result["reject_reason"])
        self.assertEqual(self.layer.read_text(), self.original)
        self.assertEqual(e.current_git_head(), self.base)
        e._run_speed_once.assert_not_called()

    def test_startup_and_measurement_failures_allow_recovery(self):
        e = self.engine
        self.mock_service()
        self.req.launch_updates = {"max_num_seqs": 64}
        e.start_or_restart_server.side_effect = [RuntimeError("boot failed"), None, None]
        for expected in ("boot failed", "request failures"):
            e._run_speed_once.return_value["error_rate"] = 1
            result = e.apply_verify_and_commit_or_revert(self.req, {self.filename: self.changed}, 100)
            self.assertIn(expected, result["reject_reason"])
            self.assertTrue(e._server_dirty)
            self.assertEqual(e.launch_cfg, {"max_num_seqs": 32})
            self.assertEqual(self.layer.read_text(), self.original)
        e.ensure_accepted_service()
        self.assertEqual(e.start_or_restart_server.call_count, 3)
        self.assertEqual(e._run_golden_accuracy.call_count, 2)

    def test_rollback_stop_error_restores_files_metadata_and_all_overrides(self):
        self.mock_service()
        e = self.engine
        launch = e.engine_dir / "orsi_accepted_launch.json"
        stages = e.engine_dir / "orsi_accepted_stage_overrides.json"
        launch.write_bytes(b'{"max_num_seqs":32}\n')
        self.req.launch_updates = {"max_num_seqs": 64}
        self.req.env_updates = {"TRIAL_SETTING": "new"}
        self.req.prefill_launch_updates = {"max_num_seqs": 64}
        self.req.decode_launch_updates = {"max_num_seqs": 128}
        e.env_overrides = {"TRIAL_SETTING": "old"}
        e.prefill_overrides = {"max_num_seqs": 16}

        def fail_boot():
            self.assertEqual(self.layer.read_text(), self.changed)
            self.assertEqual(e.launch_cfg["max_num_seqs"], 64)
            launch.write_bytes(b"{}")
            stages.write_bytes(b"{}")
            raise RuntimeError("candidate failed to start")

        e.start_or_restart_server.side_effect = fail_boot
        e.stop_server.side_effect = [None, RuntimeError("failed to stop worker")]
        result = e.apply_verify_and_commit_or_revert(self.req, {self.filename: self.changed}, 100)
        self.assertFalse(result["accepted"])
        self.assertIn("candidate failed to start", result["reject_reason"])
        self.assertIn("failed to stop worker", result["eval_telemetry"]["rollback_error"])
        self.assertTrue(result["eval_telemetry"]["recovery_required"])
        self.assertEqual(self.layer.read_text(), self.original)
        self.assertEqual(launch.read_bytes(), b'{"max_num_seqs":32}\n')
        self.assertFalse(stages.exists())
        self.assertEqual(e.launch_cfg, {"max_num_seqs": 32})
        self.assertEqual(e.env_overrides, {"TRIAL_SETTING": "old"})
        self.assertEqual(e.prefill_overrides, {"max_num_seqs": 16})
        self.assertEqual(e.decode_overrides, {})
        self.assertEqual(e.current_git_head(), self.base)
        self.git("diff", "--cached", "--exit-code")

    def test_partial_restore_failure_does_not_skip_other_files(self):
        self.mock_service()
        e = self.engine
        other = self.layer.with_name("other.py")
        other.write_bytes(b"value = 1\n")
        e._run_golden_accuracy.return_value = False, "numerical mismatch", [], b""
        e.stop_server.side_effect = [None, RuntimeError("stop failed")]
        write = pathlib.Path.write_bytes

        def fail_one(path, data):
            if path == self.layer:
                raise OSError("cannot restore layer")
            return write(path, data)

        with patch.object(pathlib.Path, "write_bytes", fail_one):
            result = e.apply_verify_and_commit_or_revert(self.req, {
                self.filename: self.changed, str(other.relative_to(e.engine_dir)): "value = 2\n",
            }, 100)
        self.assertIn("numerical mismatch", result["reject_reason"])
        errors = result["eval_telemetry"]["rollback_error"]
        self.assertIn("stop failed", errors)
        self.assertIn("cannot restore layer", errors)
        self.assertEqual(other.read_bytes(), b"value = 1\n")
        self.assertEqual(e.stop_server.call_count, 2)

    def test_incomplete_rollback_stops_dispatch_and_releases_queued_agents(self):
        self.mock_service()
        e = self.engine
        scheduler = self.scheduler()
        e.start_or_restart_server.side_effect = RuntimeError("boot failure")
        e.stop_server.side_effect = [None, RuntimeError("shutdown failure")]
        self.board.set_cli_schema({"max_num_seqs": {}})
        followup = PatchRequest("next", "agent_schedule", "schedule", "launch", "second trial",
                                launch_updates={"max_num_seqs": 64})
        pending = [concurrent.futures.Future() for _ in range(2)]
        for req, fut in zip([self.req, followup], pending):
            scheduler._validate_on_cpu_and_enqueue(req, fut)
            self.assertFalse(fut.done())
        scheduler.start()
        rec = pending[0].result(timeout=10)
        self.assertFalse(rec.accepted)
        self.assertIn("boot failure", rec.reject_reason)
        self.assertIn("shutdown failure", rec.eval_telemetry["rollback_error"])
        self.assertEqual(self.board.status, "stopped_error")
        self.assertIn("shutdown failure", self.board.stop_reason)
        self.assertTrue(pending[1].cancelled())
        self.assertFalse(self.board.full_dict()["gpu_lock"]["locked"])
        self.assertEqual(self.layer.read_text(), self.original)
        e.start_or_restart_server.assert_called_once()

    def test_failed_git_commit_and_shutdown_leave_accepted_checkout_intact(self):
        self.mock_service()
        e = self.engine
        hook = e.engine_dir / ".git/hooks/pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        e.stop_server.side_effect = [None, OSError("stop failed")]
        result = e.apply_verify_and_commit_or_revert(self.req, {self.filename: self.changed}, 100)
        self.assertFalse(result["accepted"])
        self.assertIn("commit", result["reject_reason"])
        self.assertIn("stop failed", result["eval_telemetry"]["rollback_error"])
        self.assertEqual(self.layer.read_text(), self.original)
        self.assertEqual(e.current_git_head(), self.base)
        self.git("diff", "--cached", "--exit-code")
        for snapshot in ("orsi_accepted_launch.json", "orsi_accepted_stage_overrides.json"):
            self.assertFalse((e.engine_dir / snapshot).exists())

    def test_normal_rejection_allows_next_trial_on_restored_sources(self):
        self.mock_service()
        e = self.engine
        scheduler = self.scheduler()
        self.board.set_cli_schema({"max_num_seqs": {}})
        observed = []
        e.start_or_restart_server.side_effect = lambda: observed.append(self.layer.read_text())
        e._run_golden_accuracy.side_effect = [(False, "mismatch", [], b""), (True, "ok", [], b"")]
        scheduler.start()
        first = scheduler.submit(self.req).result(timeout=10)
        self.assertFalse(first.accepted)
        followup = PatchRequest("next", "agent_schedule", "schedule", "launch", "second trial",
                                launch_updates={"max_num_seqs": 64})
        second = scheduler.submit(followup).result(timeout=10)
        self.assertTrue(second.accepted, second.reject_reason)
        self.assertEqual(observed, [self.changed, self.original])
        self.git("diff", "--exit-code", "HEAD", "--", self.filename)

    def test_recovery_measurement_exception_requires_another_check(self):
        self.mock_service()
        e = self.engine
        e._server_dirty = True
        e.start_or_restart_server.side_effect = lambda: setattr(e, "_server_dirty", False)
        e._run_golden_accuracy.side_effect = [TimeoutError("verification timeout"), (True, "ok", [], b"")]
        with self.assertRaises(TimeoutError):
            e.ensure_accepted_service()
        self.assertTrue(e._server_dirty)
        e.ensure_accepted_service()
        self.assertFalse(e._server_dirty)
        self.assertEqual(e._run_golden_accuracy.call_count, 2)


if __name__ == "__main__":
    unittest.main()
