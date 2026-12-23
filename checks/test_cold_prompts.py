"""Offline model-boundary checks using the actual investigation, repair and decision paths."""

import json
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from redrsi_serve.board import PatchRequest, SharedOptimizationBoard
from redrsi_serve.cold_runtime import decision_attempt
from redrsi_serve.engine_taxonomy import format_engine_optimization_guide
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
            {"hot_update": False, "decode": {"graph_recapture": True, "native_graph": True},
             "workers": [{"graph_mode": "replay", "capabilities": {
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
        self.reason = "Full workload regression"
        self.kb = Mock()
        self.kb.build_role_context.return_value = ("", [], 0)

    def submit(self, req):
        self.requests.append(req)
        result = Future()
        result.set_result(self.board.record_attempt(
            req, accepted=False, apply_mode="structural_reload", reject_reason=self.reason, gpu_eval_sec=281,
            eval_telemetry={"full_ms": 1010, "accuracy_check": "passed", "rebound_call_counts": {}, "queue_wait_sec": 7,
                            "apply_mode": "structural_reload", "engine_diagnostics": {"worker": "ready"},
                            "phases_sec": {"cold_restart": 270, "rollback": 2}},
        ))
        return result

    def execute_round(self, mode, *, static=False, investigation_only=False):
        dynamic = mode == "parallel" and not static
        implementation_sent = False

        def respond(system, user, **kwargs):
            nonlocal implementation_sent
            self.prompts.append(system + "\n" + user)
            implement = "Step 3/6: Implement" in system and not implementation_sent
            decision = "Step 2/6: Analyze" in system or (dynamic and implement)
            self.assertNotIn("ROI", system)
            self.assertEqual("ROI" in user, decision)
            self.assertEqual(runner.policy["coarse_to_fine_rules"][0] in user, decision)
            self.assertEqual("mem_cache/radix_cache.py" in user, implement)
            proposal = {"summary": "Adjust prefill batching"}
            if "Bounded Investigative Coding Agent" in system:
                if len(self.prompts) == 1:
                    context, _ = json.JSONDecoder().raw_decode(user, user.index("{"))
                    self.overview = context["runtime_overview"]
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
                # Submit an invalid enum first. Repair must receive the offending key and value.
                if implementation_sent:
                    self.assertIn("chunked_prefill_size", user)
                    self.assertIn("999", user)
                value = 2048 if implementation_sent else 999
                implementation_sent = True
                proposal["launch_overrides"] = {"chunked_prefill_size": value}
            return proposal, 0.0, 0.0

        spec = next(s for s in AGENT_TEAM_SPECS if s["role"] == "global_coordinator")
        runner = DeepSeekAgentWorker(
            spec=spec, llm=SimpleNamespace(chat_json_with_stats=respond), board=self.board,
            skills_kb=self.kb,
            scheduler=SimpleNamespace(engine=SimpleNamespace(), submit=self.submit),
            engine_dir=self.engine, agent_mode=mode, team_mgr=SimpleNamespace(static_workflow_lock=static),
            evolver=WorkflowAndFleetEvolver(self.board.run_dir) if dynamic else None,
        ).workflow_runner
        with patch.object(runner, "_get_or_refresh_digest", return_value={}):
            runner.run_one_workflow_round(Event())
        return runner

    def run_round(self, mode, *, static=False, investigation_only=False):
        runner = self.execute_round(mode, static=static, investigation_only=investigation_only)
        dynamic = mode == "parallel" and not static
        self.assertEqual(len(self.requests), 1, runner.last_feedback)
        request = self.requests[0]
        self.assertEqual(request.launch_updates, {"chunked_prefill_size": 2048})
        self.assertEqual(request.resolved_eval_tier, "cold_restart")
        self.assertIn(self.reason, runner.last_feedback)
        feedback, _ = json.JSONDecoder().raw_decode(runner.last_feedback, runner.last_feedback.index("{"))
        self.assertEqual(feedback["queue_wait_sec"], 7)
        self.assertEqual(feedback["phases_sec"]["rollback"], 2)
        self.assertEqual(feedback["engine_diagnostics"]["worker"], "ready")
        self.assertEqual(feedback["full_ms"], 1010)
        self.assertEqual(feedback["accuracy_check"], "passed")
        self.assertNotIn("gpu_eval_sec", feedback)
        self.non_adopt_streak = runner.consecutive_gpu_non_adopt
        all_text = "\n".join(self.prompts + [runner.last_feedback])
        for term in (
            "resident operator", "request_micro_probe", "required_probe", "hot_fast", "hot_sched",
            "hot_resident_launch_keys", "cold_restart_launch_keys", "banned_dead_symbols", "dead_path_hits",
            "resident_buffer_rows", "graph_recapture", "hot_update", "hot_apply",
            "eval_mode", "probe_ms", "rebound_call_counts", "matched_wave_screen", "fast_probe",
        ):
            self.assertNotIn(term, all_text, term)
        for term in ("read_file_range", "inspect_runtime_state", "valid_launch_flags_schema", "inspection",
                     "graph_mode", "gpu_queue", "live_batch_size", "rmsnorm_kernel"):
            self.assertIn(term, self.prompts[0], term)
        for term in ("fleet_actions", "fleet_health_summary", "available_specialist_roles",
                     "DYNAMIC FLEET AUTOSCALING"):
            self.assertEqual(term in all_text, dynamic, term)
        overview = self.overview
        self.assertTrue(overview["runtime_context"]["execution_capabilities"]["decode"]["native_graph"])
        self.assertEqual(overview["runtime_context"]["observed_cold_start_sec"], 240)
        historical, cold = overview["accepted_optimizations"]
        self.assertEqual(historical["target_scope"], "launch::max_running_requests")
        self.assertEqual(historical["eval_telemetry"]["full_p95_ms"], 970)
        self.assertNotIn("gpu_eval_sec", historical)
        self.assertEqual(cold["apply_mode"], "structural_reload")
        self.assertEqual(cold["gpu_eval_sec"], 251)
        self.assertEqual(cold["eval_telemetry"]["queue_wait_sec"], 28)
        self.assertEqual(cold["eval_telemetry"]["cpu_precheck_sec"], 1)
        self.assertEqual(cold["eval_telemetry"]["phases_sec"]["cold_restart"], 239)
        self.assertNotIn("phases_sec", cold)
        self.assertEqual(self.board.accepted_ledger[0].eval_telemetry["probe_ms"], 4)
        self.assertEqual(self.board.accepted_ledger[0].hypothesis, "Prefer hot_fast")
        self.assertIn("hot_update", self.board.runtime_context["execution_capabilities"])
        return all_text

    def test_parallel_fused_repair_and_budget_exhaustion(self):
        text = self.run_round("parallel")
        self.assertIn("insufficient_evidence", text)
        self.assertNotIn("Step 2/6: Analyze", text)
        self.assertIn("in_flight_claims_by_peers", text)
        self.assertIn("harmful_and_tested_ledger", text)

    def test_serial_analysis_and_repair(self):
        text = self.run_round("serial")
        self.kb.record_negative_experience.assert_called_once()
        self.assertEqual(self.non_adopt_streak, 1)
        self.assertIn("Step 2/6: Analyze", text)
        self.assertIn("harmful_and_tested_ledger", text)

    def test_screened_restart_costs_do_not_bias_cold_decisions(self):
        for legacy in ({"probe_ms": 10}, {"wave_ms": 12}, {"phases_sec": {"fast_probe": 1}}):
            result = decision_attempt({"apply_mode": "structural_reload", "gpu_eval_sec": 23,
                                       "eval_telemetry": {**legacy, "full_ms": 80, "queue_wait_sec": 3}})
            self.assertNotIn("gpu_eval_sec", result)
            self.assertEqual(result["apply_mode"], "structural_reload")
            self.assertEqual(result["eval_telemetry"]["full_ms"], 80)
            self.assertEqual(result["eval_telemetry"]["queue_wait_sec"], 3)
            self.assertNotIn("probe", json.dumps(result))
            self.assertNotIn("wave_ms", json.dumps(result))

    def test_timeout_is_feedback_without_negative_experience(self):
        self.reason = "Request timed out"
        self.run_round("parallel", investigation_only=True)
        self.assertEqual(self.board.consecutive_gpu_no_gain, 1)
        self.assertEqual(self.non_adopt_streak, 0)
        self.kb.record_negative_experience.assert_not_called()

    def test_interruption_is_feedback_without_a_negative_verdict(self):
        def interrupt(req):
            self.requests.append(req)
            result = Future()
            result.set_result(self.board.record_attempt(
                req, accepted=False, apply_mode=mode, reject_reason=reason,
            ))
            return result

        for mode, reason in (("runtime_error", "Scheduler error: temporary filesystem failure"),
                             ("precheck_reject", "System stopped: budget"),
                             ("structural_reload", "Runtime exception (rolled back): Engine startup cancelled")):
            with self.subTest(reason=reason), patch.object(self, "submit", side_effect=interrupt):
                runner = self.execute_round("parallel", investigation_only=True)
                self.assertIn("INTERRUPTED", runner.last_feedback)
                self.assertIn(reason, runner.last_feedback)
                self.assertEqual(runner.consecutive_gpu_non_adopt, 0)
                self.assertFalse(self.board.snapshot_for_agent("schedule")["rejected_blacklist"])
                self.assertIsNone(self.board.check_duplicate(self.requests[-1]))
                self.assertEqual(self.board.consecutive_gpu_no_gain, 0)
                self.kb.record_negative_experience.assert_not_called()
        notes = self.board.run_dir / "task_notes.json"
        if notes.exists():
            self.assertFalse(json.loads(notes.read_text())["falsified_hypotheses"])
        self.assertEqual(len(self.board.rejected_ledger), 3)

    def test_guide_uses_backend_and_live_role_schema(self):
        acl = {"allowed_launch_keys": ["max_num_seqs", "additional_config", "schedule_policy"],
               "valid_launch_flags_schema": {"max_num_seqs": {}, "schedule_policy": {}, "compilation_config": {}}}
        for kind in ("vllm", "vllm-ascend"):
            guide = format_engine_optimization_guide(kind, acl)
            for term in ("graph-replay", "vllm_ascend/worker", "@CustomOp.register", "max_num_seqs"):
                self.assertIn(term, guide)
            for term in ("eval_mode", "hot_fast", "hot_graph", "additional_config", "compilation_config", "schedule_policy"):
                self.assertNotIn(term, guide)
        self.assertIn("schedule_policy", format_engine_optimization_guide("sglang", acl))
        self.assertNotIn("schedule_policy", format_engine_optimization_guide("sglang", {**acl, "engine_internal_only": True}))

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
