"""Agent admission and cross-round memory under cold-only evaluation."""
import json
import pathlib
import tempfile
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

from checks import test_cold_only
from redrsi_serve.board import PatchRequest, verify_role_write_acl_and_hygiene
from redrsi_serve.cold_runtime import clean_launch
from redrsi_serve.investigator import TaskNotesManager
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner
from redrsi_serve.skills_kb import RoleSkillsAndKnowledgeBase


class ColdDecisions(unittest.TestCase):
    def setUp(self):
        self.fixture = case = test_cold_only.ColdEvaluation()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.engine = case.engine
        self.board = case.board
        self.board.set_cli_schema({"max_num_seqs": {}, "max_num_batched_tokens": {}})

    def request(self, **changes):
        return PatchRequest("case", "agent_global_coordinator", "global_coordinator",
                            "single", "test", **changes)

    def test_parser_keeps_only_real_changes_in_auto_scope(self):
        runner = ParallelNestedWorkflowRunner(
            agent_id="agent_global_coordinator", role="global_coordinator", mission="test",
            llm=None, scheduler=self.fixture.scheduler(), board=self.board,
            engine_dir=self.engine.engine_dir, repo_root=pathlib.Path.cwd(), task_notes=None)
        proposal = {
            "eval_mode": "hot_graph",
            "launch_overrides": {"skip_server_warmup": False, "max_num_seqs": 64},
            "prefill_launch_updates": {"weight_cache_mode": "off", "max_num_batched_tokens": 4096},
            "decode_launch_updates": {"weight-loader-prefetch-checkpoints": True},
            "env_overrides": {"OPEN_RSI_V12_HOT_HOOK": "1", "SGLANG_JIT_CACHE_DIR": "/shared"},
        }
        req, _ = runner._parse_proposal_to_patch_request(proposal)
        self.assertEqual(req.target_scope, "launch::max_num_batched_tokens+max_num_seqs")
        self.assertEqual(req.resolved_eval_tier, "cold_restart")
        self.assertFalse(req.recapture_decode_graph)
        self.assertEqual(req.prefill_launch_updates, {"max_num_batched_tokens": 4096})
        self.assertFalse(req.env_updates or req.decode_launch_updates)
        self.assertIn("weight_cache_mode", proposal["prefill_launch_updates"])
        self.assertEqual(runner._validate_candidate_on_cpu(req, {}), (True, "ok"))

    def test_mixed_proposals_survive_all_scheduler_modes_and_deduplicate(self):
        self.fixture.mock_service()
        scheduler = self.fixture.scheduler()
        scheduler.start()
        for i, mode in enumerate(("parallel", "serial", "direct")):
            with self.subTest(mode=mode):
                scheduler.team_mgr_ref = SimpleNamespace(agent_mode=mode)
                clean = {"max_num_seqs": 64 + i}
                req = self.request(
                    launch_updates={**clean, "skip-server-warmup": False, "weight_cache_mode": None,
                                    "safetensors_load_strategy": "prefetch", "startup_weight_load_mode": "overlap"},
                    env_updates={"TRITON_CACHE_DIR": "/shared"}, declared_eval_tier="hot_fast",
                    recapture_decode_graph=True)
                result = scheduler.submit(req).result(timeout=10)
                self.assertEqual(result.apply_mode, "structural_reload", result.reject_reason)
                self.assertEqual(req.launch_updates, clean)
                self.assertFalse(req.env_updates)
                self.assertIsNotNone(self.board.check_duplicate(self.request(launch_updates=clean)))
        self.assertEqual(self.engine._run_golden_accuracy.call_count, 3)
        self.assertEqual(self.engine._run_speed_once.call_count, 6)

    def test_direct_rechecks_schema_only_at_rebase_and_keeps_cold_initialization(self):
        self.fixture.mock_service()
        self.board.set_cli_schema({"max_num_seqs": {"choices": ["32", "64"]},
                                   "enable_prefix_caching": {"is_bool": True}, "gpu_memory_utilization": {}})
        scheduler = self.fixture.scheduler()
        scheduler.team_mgr_ref = SimpleNamespace(agent_mode="direct")
        pending = []
        for updates in ({"max_num_seqs": 33}, {"enable_prefix_caching": "yes"},
                        {"gpu_memory_utilization": 0.99}, {"nonexistent": 1}):
            future = Future()
            scheduler._validate_on_cpu_and_enqueue(self.request(launch_updates=updates), future)
            self.assertFalse(future.done(), updates)
            pending.append(future)
        scheduler.start()
        for future in pending:
            rec = future.result(timeout=10)
            self.assertFalse(rec.accepted)
            self.assertEqual(rec.apply_mode, "precheck_reject")
            self.assertTrue(rec.reject_reason)
        self.engine.start_or_restart_server.assert_not_called()
        self.assertEqual(self.board.consecutive_gpu_no_gain, 0)
        req = self.request(edits=self.fixture.req.edits, declared_eval_tier="hot_graph", recapture_decode_graph=True)
        rec = scheduler.submit(req).result(timeout=10)
        self.assertTrue(rec.accepted, rec.reject_reason)
        self.assertEqual(req.resolved_eval_tier, "cold_restart")
        self.assertFalse(req.recapture_decode_graph)
        self.engine.start_or_restart_server.assert_called_once()
        self.engine._run_golden_accuracy.assert_called_once()
        self.assertEqual(self.engine._run_speed_once.call_count, 2)

    def test_ordinary_policy_still_applies_to_remaining_changes(self):
        for extra, expected in (({}, "Empty modification"), ({"max_model_len": 1}, "immutable"),
                                ({"unknown_option": 1}, "does NOT exist")):
            req = self.request(launch_updates={"skip_server_warmup": False, **extra})
            ok, reason, _ = verify_role_write_acl_and_hygiene(
                req, self.engine.engine_dir, cli_schema=self.board.cli_schema, cold_only_runtime=True)
            self.assertFalse(ok)
            self.assertIn(expected, reason)
        req = self.fixture.req
        req.launch_updates = {"skip_server_warmup": True}
        req.env_updates = {"VLLM_CACHE_ROOT": "/shared"}
        ok, reason, _ = verify_role_write_acl_and_hygiene(
            req, self.engine.engine_dir, cold_only_runtime=True, engine_internal_only=True)
        self.assertTrue(ok, reason)
        req.env_updates = {"CUDA_VISIBLE_DEVICES": "1"}
        self.assertFalse(verify_role_write_acl_and_hygiene(
            req, self.engine.engine_dir, cold_only_runtime=True)[0])

    def test_clean_compilation_config_preserves_code_generation_settings(self):
        cfg = {"compile_sizes": [48, 8192], "cache_dir": "/shared"}
        for value in (cfg, json.dumps(cfg)):
            updates = {"compilation_config": value}
            clean_launch(updates)
            remaining = updates["compilation_config"]
            self.assertEqual(json.loads(remaining) if isinstance(remaining, str) else remaining,
                             {"compile_sizes": [48, 8192]})
        self.assertIn("cache_dir", cfg)

    def test_vllm_worker_uses_explicit_non_prefetch_default_when_supported(self):
        e = self.engine
        e.stop_server = Mock()
        e._verify_vllm_workers = Mock()
        e._cli_schema_cache = {"safetensors_load_strategy": {"choices": ["lazy", "prefetch", "eager"]}}
        for value, expected in (("prefetch", "lazy"), ("eager", "eager")):
            e.launch_cfg = {"safetensors_load_strategy": value}
            with patch("redrsi_serve.engine.subprocess.Popen") as spawn, \
                    patch("redrsi_serve.engine._http_json", return_value=True):
                spawn.return_value.poll.return_value = None
                e.start_or_restart_server()
            argv = spawn.call_args.args[0]
            self.assertEqual(argv[argv.index("--safetensors-load-strategy") + 1], expected)


class ColdMemory(unittest.TestCase):
    def test_resumed_notes_and_role_experience_hide_interrupted_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            notes = TaskNotesManager(root)
            kb = RoleSkillsAndKnowledgeBase(root, root, "test")
            for i, reason in enumerate((
                "Runtime exception (rolled back): Engine startup stalled (85s; fast-aborted)",
                "Scheduler error: temporary failure", "System stopped: budget",
                "Runtime exception (rolled back): Engine startup cancelled",
                "Lossless accuracy gate failed: mismatch",
            ), 1):
                notes.record_round_outcome(round_num=i, outcome_class="CANDIDATE_REJECTED",
                                           hypothesis="norm", result_summary=reason)
                kb.record_negative_experience("kernel_norm", "model", "norm", reason)
            raw = {p: p.read_bytes() for p in (root / "task_notes.json", root / "scenario_experience.jsonl")}
            view = TaskNotesManager(root).to_dict()
            self.assertEqual([r["round"] for r in view["falsified_hypotheses"]], [5])
            self.assertEqual([r["round"] for r in view["round_journal"]], [5])
            text, _, hits = RoleSkillsAndKnowledgeBase(root, root, "test").build_role_context("kernel_norm")
            self.assertEqual(hits, 1)
            self.assertIn("mismatch", text)
            for path, original in raw.items():
                self.assertEqual(path.read_bytes(), original)

    def test_identical_legacy_and_cold_reasons_preserve_the_cold_finding_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            attempt = {"accepted": False, "role": "schedule", "target_scope": "batch", "reject_reason": "slow"}
            (root / "attempts.jsonl").write_text("\n".join(
                json.dumps({"attempt": {**attempt, "seq_id": seq, "apply_mode": mode}})
                for seq, mode in enumerate(("hot_sched", "structural_reload"), 1)
            ))
            entry = {"scenario_id": "test", "role": "schedule", "target_scope": "batch",
                     "kind": "negative_boundary", "summary": "[schedule] `batch` rejected: slow"}
            (root / "scenario_experience.jsonl").write_text((json.dumps(entry) + "\n") * 2)
            kb = RoleSkillsAndKnowledgeBase(root, root, "test")
            for _ in range(2):
                text, _, hits = kb.build_role_context("schedule")
                self.assertEqual(hits, 1)
                self.assertEqual(text.count("rejected: slow"), 1)

    def test_legacy_annotations_do_not_hide_ordinary_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            notes = TaskNotesManager(root)
            notes.record_round_outcome(round_num=1, outcome_class="CANDIDATE_ADOPTED", hypothesis="layout",
                                       result_summary="gain (mode=structural_reload, commit=abc)")
            notes.record_round_outcome(round_num=2, outcome_class="CANDIDATE_REJECTED", hypothesis="dispatch",
                                       result_summary="Insufficient full-bench speedup | call_counts={'op': 0}")
            notes.record_round_outcome(round_num=3, outcome_class="CANDIDATE_REJECTED", hypothesis="size",
                                       result_summary="Insufficient full-bench speedup | WARNING: Rebound Python symbol(s) x")
            raw = (root / "task_notes.json").read_bytes()
            view = TaskNotesManager(root).to_dict()
            self.assertIn("mode=structural_reload", view["confirmed_facts"][0])
            self.assertEqual([row["reason"] for row in view["falsified_hypotheses"]],
                             ["Insufficient full-bench speedup"] * 2)
            self.assertNotIn("call_counts", json.dumps(view))
            self.assertNotIn("Rebound", json.dumps(view))
            self.assertEqual((root / "task_notes.json").read_bytes(), raw)

    def test_retired_advice_removed_before_truncation_without_discarding_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            notes = TaskNotesManager(root)
            notes.add_fact("[R1 Adopted] fuse normalization (+1%, mode=hot_code, commit=abc)")
            notes.add_falsified("valid finding", "accuracy mismatch", 2)
            notes.add_falsified("old screen", "MatchedWave Rung-1", 3)
            notes.add_falsified("other historical result", "trial failed", 4)
            notes.update_open_clues(["profile hot paths", "try a graph recapture"])
            attempt = {"seq_id": 4, "role": "kernel_norm", "target_scope": "norm",
                       "apply_mode": "hot_code", "accepted": False, "reject_reason": "trial failed"}
            (root / "attempts.jsonl").write_text(json.dumps({"attempt": attempt}) + "\n{")
            original = (root / "task_notes.json").read_bytes()
            view = TaskNotesManager(root).render_markdown(max_items=1)
            self.assertIn("accuracy mismatch", view)
            self.assertIn("fuse normalization", view)
            self.assertIn("profile hot paths", view)
            for word in ("hot_code", "MatchedWave", "trial failed", "recapture"):
                self.assertNotIn(word, view)
            self.assertEqual((root / "task_notes.json").read_bytes(), original)
            entries = [{"scenario_id": "test", "role": "kernel_norm", "target_scope": "norm",
                        "kind": "negative_boundary", "summary": "[kernel_norm] `norm` rejected: " + reason}
                       for reason in ["accuracy mismatch", "trial failed"] + 14 * ["Hot code swap failed"]]
            (root / "scenario_experience.jsonl").write_text("\n".join(map(json.dumps, entries)))
            kb = RoleSkillsAndKnowledgeBase(root, root, "test")
            text, _, hits = kb.build_role_context("kernel_norm")
            self.assertEqual(hits, 1)
            self.assertIn("accuracy mismatch", text)
            self.assertNotIn("trial failed", text)
            self.assertNotIn("Hot code swap", text)
