"""Cold-run decision history and legacy audit retention. No workers or services required."""

import json
import pathlib
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from redrsi_serve.board import PatchRequest, SharedOptimizationBoard
from redrsi_serve.orchestration.workflow_helpers import summarize_board_breakers_and_ortho
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver


class ColdBoardHistory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.board = self.new_board()
        self.board.set_baseline("base", 100, 1000, {}, {})

    def new_board(self):
        return SharedOptimizationBoard(self.root, "test", "cpu", 1, max_consecutive_no_gain=3)

    @staticmethod
    def proposal(i):
        return PatchRequest(str(i), "agent_schedule", "schedule", "launch::max_num_seqs",
                            "test scheduling", launch_updates={"max_num_seqs": i})

    def reject(self, i, mode="structural_reload", reason="Insufficient full-bench speedup"):
        return self.board.record_attempt(self.proposal(i), accepted=False, apply_mode=mode,
                                         reject_reason=reason, gpu_eval_sec=2)

    def resume(self):
        self.board = self.new_board()
        self.assertTrue(self.board.restore_from_existing())
        return self.board

    def test_legacy_failures_and_duplicate_chains_are_audit_only(self):
        self.reject(1, "hot_code", "Dead-branch fast reject")
        self.reject(1, "precheck_reject", "Duplicate patch (already rejected in #1: Dead-branch fast reject)")
        self.reject(2, reason="SLO error in FastProbe: error_rate=1 > 0")
        self.reject(3, reason="MatchedWave Rung-1 screen rejected")
        self.reject(4, "hot_sched", "slower")
        self.reject(5, "hot_cuda_cpp", "failed")
        self.assertFalse(self.board.should_stop()[0])
        self.assertEqual(self.board.full_dict()["rejected_recent"], [])
        self.assertEqual(self.board.full_dict()["agents"][0]["consecutive_rejects"], 0)

        # Older controllers persisted aggregate stats even when the fingerprint was skipped.
        old = json.loads(self.board.board_file.read_text())
        old.pop("cold_counters_through_seq", None)
        old.update(consecutive_gpu_no_gain=5, best_probe_ms=25)
        old["agents"][0].update(consecutive_rejects=5, dead_path_hits=3, gpu_evals=5)
        self.board.board_file.write_text(json.dumps(old))
        audit = (self.root / "attempts.jsonl").read_bytes()
        b = self.resume()
        self.assertEqual((self.root / "attempts.jsonl").read_bytes(), audit)
        self.assertEqual(len(json.loads(b.board_file.read_text())["rejected_recent"]), 6)
        self.assertEqual(len(b.rejected_ledger), 6)
        for i in range(1, 6):
            self.assertIsNone(b.check_duplicate(self.proposal(i)))
        self.assertEqual(b.best_probe_ms, 0)
        self.assertEqual(b.consecutive_gpu_no_gain, 0)
        self.assertEqual(b.snapshot_for_agent("schedule")["rejected_blacklist"], [])
        b.update_agent_status("agent_schedule", "schedule", "starting")
        agent = b.snapshot_for_agent("global_coordinator")["fleet_health_summary"][0]
        self.assertEqual((agent["gpu_evals"], agent["consecutive_rejects"], agent["dead_path_hits"]), (0, 0, 0))
        self.reject(6, "precheck_reject", "Invalid native configuration")
        self.assertFalse(b.should_stop()[0])
        team = SimpleNamespace(_lock=threading.Lock(), remove_agent_online=Mock(), workers={
            "agent_" + role: SimpleNamespace(role=role) for role in ("schedule", "model_layer")
        })
        evolver = WorkflowAndFleetEvolver(self.root, min_agents=1, max_agents=2)
        evolver.autoscale_fleet(team_mgr=team, board=b, scheduler=None, force=True)
        team.remove_agent_online.assert_not_called()

    def test_cold_verdict_survives_legacy_window_and_restore(self):
        self.reject(1)
        self.reject(1, "precheck_reject", "Duplicate patch (already rejected in #1)")
        for i in range(2, 34):
            self.reject(i, "hot_code", "slower")
        self.reject(34)
        with (self.root / "attempts.jsonl").open("a") as rows:
            rows.write('{"attempt":')
        b = self.resume()
        self.assertIsNotNone(b.check_duplicate(self.proposal(1)))
        self.assertEqual([r["seq_id"] for r in b.full_dict()["rejected_recent"]], [1, 2, 35])
        self.assertEqual(b.agent_live["agent_schedule"]["submissions"], 3)
        self.assertEqual(b.consecutive_gpu_no_gain, 2)
        self.assertEqual(b.agent_live["agent_schedule"]["consecutive_rejects"], 2)
        self.assertEqual(self.reject(35).seq_id, 36)
        self.assertTrue(b.should_stop()[0])

    def test_runtime_timeout_counts_until_resume_but_precheck_timeout_does_not(self):
        for i, message in enumerate(("timed out", "Connection refused"), 1):
            self.reject(i, "precheck_reject", message)
            self.assertIsNone(self.board.check_duplicate(self.proposal(i)))
            self.reject(i + 10, "structural_reload", message)
            self.assertIsNotNone(self.board.check_duplicate(self.proposal(i + 10)))
        self.assertEqual(self.board.consecutive_gpu_no_gain, 2)
        self.assertEqual(len(self.board.snapshot_for_agent("schedule")["rejected_blacklist"]), 4)
        # Migrate a previous cold-only snapshot where runtime timeouts were exempt.
        old = json.loads(self.board.board_file.read_text())
        old.pop("cold_counter_policy")
        old["consecutive_gpu_no_gain"] = 0
        old["agents"][0].update(submissions=0, gpu_evals=0, consecutive_rejects=0)
        self.board.board_file.write_text(json.dumps(old))
        b = self.resume()
        for i in (1, 2, 11, 12):
            self.assertIsNone(b.check_duplicate(self.proposal(i)))
        self.assertEqual(b.consecutive_gpu_no_gain, 2)
        agent = b.full_dict()["agents"][0]
        self.assertEqual((agent["submissions"], agent["gpu_evals"], agent["consecutive_rejects"]), (2, 2, 2))
        self.reject(3, reason="Runtime exception (rolled back): Engine startup stalled (85s; fast-aborted)")
        self.assertTrue(b.should_stop()[0])

    def test_ordinary_rejection_rules_differ_for_counters_ledger_and_summary(self):
        for i, reason in enumerate(("System stopped: budget", "Scheduler error: lost", "unrecognized arguments: ----")):
            self.reject(i, reason=reason)
            self.assertIsNone(self.board.check_duplicate(self.proposal(i)))
        self.assertEqual(self.board.consecutive_gpu_no_gain, 0)
        self.assertEqual(self.board.full_dict()["agents"][0]["submissions"], 0)
        rows = self.board.snapshot_for_agent("schedule")["rejected_blacklist"]
        self.assertEqual([row["seq_id"] for row in rows], [1, 2])
        self.assertEqual(set(rows[0]), {"seq_id", "role", "target_scope", "hypothesis", "reject_reason"})
        self.reject(4, "precheck_reject", "Invalid value for eval_mode in application config")
        self.reject(4, "precheck_reject", "Duplicate patch (already rejected in #4)")
        self.assertEqual(self.board.full_dict()["agents"][0]["submissions"], 2)
        summary = summarize_board_breakers_and_ortho("schedule", self.board.full_dict(), self.root)
        self.assertEqual(summary["failed_attempt_counts_by_key"], {"max_num_seqs": 4})
        b = self.resume()
        self.assertIsNone(b.check_duplicate(self.proposal(0)))
        self.assertIsNotNone(b.check_duplicate(self.proposal(2)))

    def test_only_duplicates_of_retired_attempts_and_failed_screens_are_filtered(self):
        self.reject(1, "hot_code", "slower")
        self.reject(1, "precheck_reject", "Duplicate patch (already rejected in #1: slower)")
        self.reject(1, "precheck_reject", "Duplicate patch (already rejected in #2)")
        for i, phase in enumerate(("fast_probe", "matched_wave_screen", "full_benchmark"), 2):
            self.board.record_attempt(
                self.proposal(i), accepted=False, apply_mode="structural_reload", reject_reason="SLO violation",
                eval_telemetry={"probe_ms": 3, "phases_sec": {"fast_probe": 1, phase: 2, "rollback": 1}},
            )
        for b in (self.board, self.resume()):
            self.assertEqual([row["seq_id"] for row in b.full_dict()["rejected_recent"]], [6])
            self.assertEqual(b.consecutive_gpu_no_gain, 1)
            self.assertIsNone(b.check_duplicate(self.proposal(1)))
            self.assertIsNotNone(b.check_duplicate(self.proposal(4)))

    def test_resume_uses_last_thirty_non_retired_failures(self):
        for i in range(31):
            self.reject(i, "precheck_reject", "Invalid configuration")
        self.reject(32, "hot_code", "slower")
        b = self.resume()
        self.assertIsNone(b.check_duplicate(self.proposal(0)))
        self.assertIsNotNone(b.check_duplicate(self.proposal(1)))
        self.assertEqual(len(b.rejected_ledger), 32)
        self.assertEqual(b.full_dict()["rejected_count"], 30)
        self.assertEqual(b.full_dict()["agents"][0]["submissions"], 31)

    def test_migration_does_not_replace_saved_cold_totals_with_a_partial_journal(self):
        for i in range(32):
            self.reject(i, "precheck_reject", "Invalid configuration")
        old = json.loads(self.board.board_file.read_text())
        old.pop("cold_counter_policy")
        self.board.board_file.write_text(json.dumps(old))
        (self.root / "attempts.jsonl").write_text('{"attempt":')
        b = self.resume()
        self.assertEqual(b.full_dict()["agents"][0]["submissions"], 32)
        self.assertEqual(b.full_dict()["rejected_count"], 30)

    def test_evolution_counts_runtime_timeouts_but_not_noop_or_duplicate(self):
        ev = WorkflowAndFleetEvolver(self.root)
        for reason in ("timed out", "Connection refused", "Duplicate patch", "No effective runtime change"):
            ev.record_attempt_outcome(agent_id="a", role="schedule", target_scope="launch::max_num_seqs",
                                      accepted=False, speedup_pct=0, after_tok_s=None, reject_reason=reason,
                                      eval_telemetry={}, apply_mode="structural_reload", current_commit="base")
        self.assertEqual(ev.agent_stats["a"]["consecutive_rejects"], 2)

    def test_cold_only_resume_keeps_streak_since_last_acceptance(self):
        self.reject(1)
        self.board.record_attempt(self.proposal(2), accepted=True, apply_mode="structural_reload",
                                  after_ms=90, after_tok_s=1100, git_commit="accepted")
        self.reject(3)
        b = self.resume()
        self.assertEqual(b.consecutive_gpu_no_gain, 1)
        self.assertEqual(b.check_duplicate(self.proposal(2)), "already accepted in #2")
        self.assertEqual(b.agent_live["agent_schedule"]["gpu_evals"], 3)
        self.assertEqual(b.agent_live["agent_schedule"]["consecutive_rejects"], 1)

    def test_respawned_specialist_does_not_inherit_retired_workers_rejects(self):
        self.reject(1, "hot_code", "slower")
        self.reject(2)
        self.board.record_fleet_event("remove", "agent_schedule", "schedule")
        self.board.update_agent_status("agent_schedule", "schedule", "starting")
        self.reject(3)
        b = self.resume()
        self.assertEqual(b.consecutive_gpu_no_gain, 2)
        self.assertEqual(b.agent_live["agent_schedule"]["consecutive_rejects"], 1)

    def test_workflow_never_promotes_old_hook_failures_to_new_rules(self):
        self.reject(1, "hot_code", "Hot code swap failed")
        self.reject(2, reason="MatchedWave Rung-1 screen rejected")
        self.reject(3)
        raw = json.loads(self.board.board_file.read_text())
        summary = summarize_board_breakers_and_ortho("schedule", raw, self.root)
        self.assertEqual(summary["failed_attempt_counts_by_key"], {"max_num_seqs": 1})
        ev = WorkflowAndFleetEvolver(self.root)
        ev.record_preflight_block("a", "schedule", "Fast-Eval Enforcement")
        ev.record_attempt_outcome(agent_id="a", role="schedule", target_scope="launch::max_num_seqs",
                                  accepted=False, speedup_pct=0, after_tok_s=None, reject_reason="slower",
                                  eval_telemetry={"rebound_call_counts": {"scheduler:run": 0}},
                                  apply_mode="hot_code", current_commit="base")
        self.assertEqual(ev.agent_stats, {})
        self.assertEqual(ev.generation, 1)
        cfg = ev.get_agent_workflow_config("a", "schedule")
        self.assertEqual(cfg["evolved_guardrails"], [])
        self.assertEqual(cfg["dead_symbols"], [])

    def test_cli_schema_does_not_expose_fast_start(self):
        schema = {
            "max_num_seqs": {}, "startup_weight_load_mode": {}, "skip-server-warmup": {},
            "safetensors_load_strategy": {"choices": ["lazy", "prefetch"], "help": "lazy or prefetch"},
        }
        self.board.set_environment_metadata(schema, {}, {}, weight_resident_only=True)
        self.assertNotIn("startup_weight_load_mode", self.board.cli_schema)
        self.board.set_cli_schema(schema)
        acl = self.board.snapshot_for_agent("global_coordinator")["your_allowed_acl"]
        self.assertEqual(acl["allowed_launch_keys"], ["max_num_seqs", "safetensors_load_strategy"])
        self.assertNotIn("prefetch", json.dumps(acl["valid_launch_flags_schema"]))
        self.assertIn("prefetch", schema["safetensors_load_strategy"]["choices"])
