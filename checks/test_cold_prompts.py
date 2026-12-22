"""Offline model-boundary checks using the actual investigation, repair and decision paths."""

from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from redrsi_serve.board import PatchRequest, SharedOptimizationBoard
from redrsi_serve.cold_runtime import cold_evaluation_costs
from redrsi_serve.investigator import InvestigationToolbox
from redrsi_serve.orchestration.team import AGENT_TEAM_SPECS, DeepSeekAgentWorker
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver


class ColdPromptTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine = Path(directory.name) / "engine"
        self.engine.mkdir()
        self.board = SharedOptimizationBoard(Path(directory.name) / "run", "generic", "test", 1)
        self.board.set_baseline("base", 1000, 100, {"chunked_prefill_size": 1024}, {},
                                hotspots=[{"kernel": "rmsnorm_kernel"}])
        self.board.set_cli_schema({"chunked_prefill_size": {"choices": ["1024", "2048"]}})
        self.board.profiler_report = {
            "stage_waterfall": {"prefill_share_pct": 42},
            "full_workload_observation": {"live_batch_size": 8},
        }
        self.board.update_runtime_context(
            {"single": {"chunked_prefill_size": 1024}}, 240, {"single": 8192},
            {"hot_update": False, "workers": [{"graph_mode": "replay", "capabilities": {
                "inspection": True, "hot_update": False, "graph_recapture": False,
            }}]},
        )
        self.board.record_attempt(
            PatchRequest("previous", "peer", "schedule", "launch::max_running_requests", "Prefer hot_fast"),
            accepted=True, apply_mode="hot_sched", after_ms=950, after_tok_s=105, gpu_eval_sec=4.125,
            eval_telemetry={"probe_ms": 4, "declared_eval_tier": "hot_fast", "full_p95_ms": 970,
                            "phases_sec": {"hot_apply": 0.25}},
        )
        self.board.record_attempt(
            PatchRequest("cold", "peer", "schedule", "launch::max_num_seqs", "Tune admission"),
            accepted=True, apply_mode="structural_reload", after_ms=925, after_tok_s=108, gpu_eval_sec=251,
            eval_telemetry={"queue_wait_sec": 28, "cpu_precheck_sec": 1, "phases_sec": {"cold_restart": 239}},
        )
        self.prompts = []
        self.requests = []

    def submit(self, req):
        self.requests.append(req)
        result = Future()
        result.set_result(self.board.record_attempt(
            req, accepted=False, apply_mode="structural_reload", reject_reason="Full workload regression", gpu_eval_sec=281,
            eval_telemetry={"full_ms": 1010, "accuracy_check": "passed", "rebound_call_counts": {},
                            "phases_sec": {"cold_restart": 270, "rollback": 2}},
        ))
        return result

    def run_round(self, mode, *, static=False, investigation_only=False):
        def respond(system, user, **kwargs):
            self.prompts.append(system + "\n" + user)
            proposal = {"summary": "Adjust prefill batching"}
            if "Bounded Investigative Coding Agent" in system:
                if investigation_only:
                    proposal.update(action="propose_candidate", implementation={
                        "eval_mode": "hot_fast",
                        "launch_overrides": {"chunked_prefill_size": 2048, "skip_server_warmup": False},
                        "prefill_launch_updates": {"weight_cache_mode": "off"},
                    })
                elif len(self.prompts) == 1:
                    proposal = {"action": "tool", "tool": "inspect_runtime_state", "args": {"aspect": "runtime_context"}}
                else:
                    proposal["action"] = "propose_candidate"
            elif "Step 3/6: Implement" in system:
                value = 2048 if "CPU 快速预检阶段被拦截" in user else 999
                proposal["launch_overrides"] = {"chunked_prefill_size": value}
            return proposal, 0.0, 0.0

        dynamic = mode == "parallel" and not static
        spec = next(s for s in AGENT_TEAM_SPECS if s["role"] == "global_coordinator")
        runner = DeepSeekAgentWorker(
            spec=spec, llm=SimpleNamespace(chat_json_with_stats=respond), board=self.board,
            scheduler=SimpleNamespace(engine=SimpleNamespace(), submit=self.submit),
            engine_dir=self.engine, agent_mode=mode, team_mgr=SimpleNamespace(static_workflow_lock=static),
            evolver=WorkflowAndFleetEvolver(self.board.run_dir) if dynamic else None,
        ).workflow_runner
        with patch.object(runner, "_get_or_refresh_digest", return_value={}):
            runner.run_one_workflow_round(Event())

        self.assertEqual(len(self.requests), 1, runner.last_feedback)
        request = self.requests[0]
        self.assertEqual(request.launch_updates, {"chunked_prefill_size": 2048})
        self.assertEqual(request.resolved_eval_tier, "cold_restart")
        self.assertIn("Full workload regression", runner.last_feedback)
        self.assertIn("accuracy_check", runner.last_feedback)
        self.assertIn("full_ms", runner.last_feedback)
        self.assertIn('"gpu_eval_sec": 281', runner.last_feedback)
        self.assertIn('"rollback": 2', runner.last_feedback)
        rejected = self.board.snapshot_for_agent("schedule")["rejected_blacklist"][-1]
        self.assertEqual(rejected["phases_sec"]["cold_restart"], 270)
        for prompt in self.prompts:
            self.assertIn("cold_restart", prompt)
            self.assertIn("frozen numerical and SLO", prompt)
            self.assertIn("highest-ROI", prompt)
            self.assertIn("Never reject or deprioritize a candidate solely because it requires a restart", prompt)
            self.assertIn("excluded from the full-workload inference score", prompt)
        all_text = "\n".join(self.prompts + [runner.last_feedback])
        for term in (
            "resident operator", "request_micro_probe", "required_probe", "hot_fast", "hot_sched",
            "hot_resident_launch_keys", "cold_restart_launch_keys", "banned_dead_symbols", "dead_path_hits",
            "resident_buffer_rows", "graph_recapture", "hot_update", "hot_apply", '"gpu_eval_sec": 4.125',
            "eval_mode", "probe_ms", "rebound_call_counts", "matched_wave_screen", "fast_probe",
        ):
            self.assertNotIn(term, all_text, term)
        for term in ("read_file_range", "inspect_runtime_state", "valid_launch_flags_schema", "inspection",
                     "graph_mode", "gpu_queue", "live_batch_size", "rmsnorm_kernel", "full_p95_ms",
                     "launch::max_running_requests", '"observed_cold_start_sec": 240',
                     '"gpu_eval_sec": 251', '"queue_wait_sec": 28', '"cpu_precheck_sec": 1', '"cold_restart": 239'):
            self.assertIn(term, self.prompts[0], term)
        for term in ("fleet_actions", "fleet_health_summary", "available_specialist_roles",
                     "DYNAMIC FLEET AUTOSCALING"):
            self.assertEqual(term in all_text, dynamic, term)
        self.assertIn("expected benefit per total decision, queue, apply/recovery and evaluation time", self.prompts[0])
        if not investigation_only:
            self.assertIn("Avoid exact repeated proposals under unchanged conditions", all_text)
            self.assertIn("Temporary infrastructure failures are not negative performance evidence", all_text)
            self.assertIn("尚未测试过的合法高价值优化点", self.prompts[-1])
        self.assertEqual(self.board.accepted_ledger[0].eval_telemetry["probe_ms"], 4)
        self.assertEqual(self.board.accepted_ledger[0].hypothesis, "Prefer hot_fast")
        self.assertIn("hot_update", self.board.runtime_context["execution_capabilities"])
        return all_text

    def test_parallel_fused_repair_and_budget_exhaustion(self):
        text = self.run_round("parallel")
        self.assertIn("insufficient_evidence", text)
        self.assertNotIn("Step 2/6: Analyze", text)
        self.assertIn("Invalid enum value", self.prompts[-1])
        self.assertIn("Synthesize ONE highest-ROI lossless optimization", text)
        self.assertIn("avoid `in_flight_claims_by_peers` and `harmful_and_tested_ledger`", text)

    def test_serial_analysis_and_repair(self):
        text = self.run_round("serial")
        self.assertIn("Step 2/6: Analyze", text)
        self.assertIn("Invalid enum value", self.prompts[-1])
        self.assertIn("Select ONE highest-ROI lossless optimization", text)
        self.assertIn("and not in `harmful_and_tested_ledger`", text)

    def test_screened_restart_costs_do_not_bias_cold_decisions(self):
        for legacy in ({"probe_ms": 10}, {"wave_ms": 12}, {"phases_sec": {"fast_probe": 1}}):
            self.assertEqual(cold_evaluation_costs("structural_reload", 23, legacy), {})

    def test_static_team_has_no_scaling_actions(self):
        self.run_round("parallel", static=True)

    def test_schema_known_launch_preserves_cold_resolution(self):
        self.run_round("parallel", investigation_only=True)
        self.assertEqual(len(self.prompts), 1)
        self.assertEqual(self.requests[0].launch_updates, {"chunked_prefill_size": 2048})
        self.assertFalse(self.requests[0].prefill_launch_updates)

    def test_only_registered_tools_are_advertised(self):
        toolbox = InvestigationToolbox(engine_dir=self.engine, runtime_snapshot={})
        self.assertNotIn("read_diagnostic", toolbox.available_tools())
        self.assertNotIn("extend_budget", toolbox.available_tools())
        toolbox.diagnostic_files["log"] = self.engine / "engine.log"
        self.assertIn("read_diagnostic", toolbox.available_tools())
