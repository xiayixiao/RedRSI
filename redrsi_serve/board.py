"""Thread-Safe Shared Optimization Kanban Board (`redrsi_serve.board`).

Governance primitives (data contracts, zero-trust role write-ACLs, model/engine
introspection, and hardware roofline bounds) live under `redrsi_serve.governance`
and are re-exported here for full backward compatibility.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.cold_runtime import (
    EVALUATION_MODE, audit_only_rejection, cancelled_startup, clean_launch, cold_launch_schema,
    decision_attempt,
)
from redrsi_serve.governance.contracts import (
    ActiveClaim,
    AttemptRecord,
    CudaExtensionSpec,
    FileEdit,
    PatchRequest,
)
from redrsi_serve.governance.roofline import (
    HARDWARE_SPECS,
    _clean_hypothesis_text,
    _infer_bytes_per_weight,
    compute_roofline_bounds,
)
from redrsi_serve.governance.sandbox import (
    FROZEN_CORE_PATTERNS,
    HOT_RESIDENT_KEY_NAMES,
    IMMUTABLE_LAUNCH_KEYS,
    ROLE_WRITE_ACLS,
    _glob_matches,
    allowed_launch_keys_for_role,
    classify_file_to_role,
    introspect_model_and_engine,
    is_foreign_or_unused_file,
    verify_role_write_acl_and_hygiene,
)


# ---------------------------------------------------------------------------
# Shared Optimization Kanban Board (Thread-Safe Single Source of Truth)
# ---------------------------------------------------------------------------

_COUNTERS = ("submissions", "gpu_evals", "accepts", "consecutive_rejects", "dead_path_hits", "win_rate_pct")
_COLD_COUNTER_POLICY = 4
_FLEET_EVENT_WINDOW = 20


def _counts_on_board(rec: AttemptRecord) -> bool:
    """Commit1 live counters and fingerprints. A runtime timeout consumes a GPU trial."""
    if rec.accepted:
        return True
    if "unrecognized arguments: ----" in rec.reject_reason:
        return False
    return rec.apply_mode != "precheck_reject" or not any(
        t in rec.reject_reason for t in ("Connection refused", "timed out")
    )


def _counted_by_commit1(rec: AttemptRecord) -> bool:
    """Match historical submissions only when inferring a missing lifetime boundary."""
    # Commit 1 counted the 85s watchdog as a submission, but skipped these
    # controller failures even though it still wrote them to attempts.jsonl.
    if rec.accepted:
        return True
    return _counts_on_board(rec) and not any(
        token in rec.reject_reason for token in ("Cold-restart rate gate", "System stopped:", "Scheduler error:")
    )


def _count_attempt(agent: Dict[str, Any], rec: AttemptRecord) -> None:
    agent["submissions"] = int(agent.get("submissions") or 0) + 1
    if rec.apply_mode == "precheck_reject":
        return
    agent["gpu_evals"] = int(agent.get("gpu_evals") or 0) + 1
    if rec.accepted:
        agent["accepts"] = int(agent.get("accepts") or 0) + 1
        agent["consecutive_rejects"] = 0
    elif not cancelled_startup(rec.reject_reason):
        agent["consecutive_rejects"] = int(agent.get("consecutive_rejects") or 0) + 1
        if rec.apply_mode.startswith("hot_") and (rec.eval_telemetry or {}).get("dead_code_warning"):
            agent["dead_path_hits"] = int(agent.get("dead_path_hits") or 0) + 1
    agent["win_rate_pct"] = round((int(agent.get("accepts") or 0) / agent["gpu_evals"]) * 100.0, 1)


class SharedOptimizationBoard:
    def __init__(
        self,
        run_dir: pathlib.Path,
        model_name: str,
        gpu_name: str,
        tp_size: int,
        sol_stop_ratio: float = 0.88,
        max_consecutive_no_gain: int = 25,
    ) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.board_file = self.run_dir / "shared_board.json"
        self._lock = threading.RLock()

        self.model_name = model_name
        self.gpu_name = gpu_name
        self.tp_size = tp_size
        self.sol_stop_ratio = sol_stop_ratio
        self.max_consecutive_no_gain = max_consecutive_no_gain

        self.started_at = time.time()
        self.status = "initializing"
        self.stop_reason = ""
        self.base_commit = ""
        self.current_commit = ""

        self.baseline_ms = 0.0
        self.baseline_tok_s = 0.0
        self.current_best_ms = 0.0
        self.current_best_tok_s = 0.0
        self.best_probe_ms = 0.0
        self.topology_summary = f"{tp_size}x {gpu_name}"
        self.current_launch: Dict[str, Any] = {}
        self.roofline: Dict[str, Any] = {}
        self.hotspots: List[Dict[str, Any]] = []
        self.cli_schema: Dict[str, Dict[str, Any]] = {}
        self.accelerator_profile: Dict[str, Any] = {}
        self.model_introspection: Dict[str, Any] = {}
        self.profiler_report: Dict[str, Any] = {}
        self.fleet_events: List[Dict[str, Any]] = []
        self.weight_resident_only: bool = False
        self.engine_internal_only: bool = False
        self.runtime_context: Dict[str, Any] = {}
        self.workflow_evolution: Dict[str, Any] = {}

        self._seq = 0
        self.consecutive_gpu_no_gain = 0
        self.in_flight_claims: Dict[str, ActiveClaim] = {}
        self.accepted_ledger: List[AttemptRecord] = []
        self.rejected_ledger: List[AttemptRecord] = []
        self._decision_rejections: List[AttemptRecord] = []
        self._retired_rounds: set[int] = set()
        self._cold_counters: Dict[str, Dict[str, Any]] = {}
        # First eligible attempt in the current lifetime. None means an old
        # checkpoint did not retain the boundary, so keep its saved totals.
        self._agent_first_seq: Dict[str, Optional[int]] = {}
        self._incomplete_counter_journal = False
        self._seen_fingerprints: Dict[str, str] = {}

        self.agent_live: Dict[str, Dict[str, Any]] = {}
        self.deepseek_live: Dict[str, Any] = {
            "model": "",
            "api_base": "",
            "accelerator": "",
            "running_reqs": 0,
            "waiting_reqs": 0,
            "max_running_reqs": 32,
            "server_gen_tok_s": 0.0,
            "kv_usage_pct": 0.0,
            "spec_accept_len": 0.0,
            "total_calls": 0,
            "avg_client_tok_s": 0.0,
        }
        self.gpu_lock_live: Dict[str, Any] = {
            "locked": False,
            "holder": "",
            "stage": "idle",
            "target_scope": "",
            "since_ts": 0.0,
            "ready_queue_depth": 0,
            "gpu_busy_total_s": 0.0,
        }
        if not self.board_file.is_file():
            self._persist_unlocked()

    def _agent_views(self) -> List[Dict[str, Any]]:
        return [{**ag, **self._cold_counters.get(aid, {})} for aid, ag in self.agent_live.items()]

    def _restore_rejections(self, recent: List[Dict[str, Any]]) -> List[AttemptRecord]:
        """Recover failures beyond the dashboard window, up to the saved board checkpoint."""
        records = {r["seq_id"]: AttemptRecord(**r) for r in recent}
        checkpoint = max([*records, *(a.seq_id for a in self.accepted_ledger)], default=0)
        journal = self.run_dir / "attempts.jsonl"
        if journal.is_file():
            with journal.open(encoding="utf-8", errors="replace") as rows:
                for row in rows:
                    try:
                        rec = AttemptRecord(**json.loads(row)["attempt"])
                        if not rec.accepted and 0 < rec.seq_id <= checkpoint:
                            records.setdefault(rec.seq_id, rec)
                    except (TypeError, KeyError, ValueError):
                        # An interrupted journal append must not invalidate a complete snapshot.
                        continue
        return [records[seq] for seq in sorted(records)]

    def _index_rejection(self, rec: AttemptRecord) -> bool:
        """Separate audit-only records before each consumer applies its own policy."""
        if audit_only_rejection(rec.apply_mode, rec.reject_reason, rec.eval_telemetry, self._retired_rounds):
            self._retired_rounds.add(rec.seq_id)
            return False
        self._decision_rejections.append(rec)
        return True

    def _rebuild_cold_counters(self) -> None:
        """Replay a complete journal. A complete trial list does not prove agent identity."""
        self.consecutive_gpu_no_gain = 0
        for aid, agent in self.agent_live.items():
            if self._agent_first_seq.get(aid) is not None:
                agent.update(dict.fromkeys(_COUNTERS, 0))
        for rec in sorted(self.accepted_ledger + self.rejected_ledger, key=lambda r: r.seq_id):
            active = rec.seq_id not in self._retired_rounds
            if not ((active and _counts_on_board(rec)) or cancelled_startup(rec.reject_reason)):
                continue
            start = self._agent_first_seq.get(rec.agent_id)
            if rec.agent_id in self.agent_live and start is not None and rec.seq_id >= start:
                _count_attempt(self.agent_live[rec.agent_id], rec)
            if rec.accepted:
                self.consecutive_gpu_no_gain = 0
            elif active and rec.apply_mode != "precheck_reject":
                self.consecutive_gpu_no_gain += 1

    def _restore_cold_counters(self, snapshot: Dict[str, Any], seqs: List[int]) -> None:
        self._agent_first_seq = dict(snapshot.get("agent_counters_from_seq") or {})
        for aid in self.agent_live:
            self._agent_first_seq.setdefault(aid, None)
        self._incomplete_counter_journal = bool((snapshot.get("cold_counter_limits") or {}).get("incomplete_journal"))
        # Backfilling missing rows need not change the last sequence number.
        if (not self._incomplete_counter_journal
                and snapshot.get("cold_counter_policy") == _COLD_COUNTER_POLICY
                and snapshot.get("cold_counters_through_seq") == self._seq):
            return

        # A truncated trial journal cannot reconstruct even the global streak.
        self._incomplete_counter_journal = (
            len(set(seqs)) != self._seq or min(seqs, default=1) <= 0
            or (snapshot.get("cold_counters_through_seq") or 0) > self._seq
        )
        if self._incomplete_counter_journal:
            return
        if len(self.fleet_events) < _FLEET_EVENT_WINDOW:
            # A partial migration (including v3) can already have stored a null
            # boundary. Reconsider those IDs only, preserving any known starts.
            totals = Counter(
                r.agent_id for r in self.accepted_ledger + self.rejected_ledger if _counted_by_commit1(r)
            )
            removed = {e.get("agent_id") for e in self.fleet_events if e.get("op") == "remove"}
            for aid, ag in self.agent_live.items():
                if (self._agent_first_seq[aid] is None and aid not in removed
                        and totals[aid] == ag.get("submissions")):
                    self._agent_first_seq[aid] = 1
        self._rebuild_cold_counters()

    def restore_from_existing(self) -> bool:
        if not self.board_file.is_file():
            return False
        with self._lock:
            d = json.loads(self.board_file.read_text(encoding="utf-8"))
            self.started_at = time.time() - float(d.get("wall_sec") or 0.0)
            self.status = "running"
            self.stop_reason = ""
            self.base_commit = str(d.get("base_commit") or "")
            self.current_commit = str(d.get("current_commit") or "")
            self.baseline_ms = float(d.get("baseline_ms") or 0.0)
            self.baseline_tok_s = float(d.get("baseline_tok_s") or 0.0)
            self.current_best_ms = float(d.get("current_best_ms") or self.baseline_ms)
            self.current_best_tok_s = float(d.get("current_best_tok_s") or self.baseline_tok_s)
            self.best_probe_ms = 0.0
            self.topology_summary = str(d.get("topology_summary") or self.topology_summary)
            self.current_launch = dict(d.get("current_launch") or {})
            clean_launch(self.current_launch)
            self.roofline = dict(d.get("roofline") or {})
            self.hotspots = list(d.get("hotspots") or [])
            self.profiler_report = dict(d.get("profiler_report") or {})
            self.runtime_context = dict(d.get("runtime_context") or {})
            self.consecutive_gpu_no_gain = int(d.get("consecutive_gpu_no_gain") or 0)
            self.gpu_lock_live["gpu_busy_total_s"] = float((d.get("gpu_lock") or {}).get("gpu_busy_total_s") or 0.0)
            self.accepted_ledger = [AttemptRecord(**a) for a in (d.get("accepted_ledger") or [])]
            self.rejected_ledger = self._restore_rejections(d.get("rejected_recent") or [])
            self._decision_rejections.clear()
            self._retired_rounds.clear()
            for rec in self.rejected_ledger:
                self._index_rejection(rec)
            all_seqs = [x.seq_id for x in self.accepted_ledger + self.rejected_ledger]
            self._seq = max(all_seqs) if all_seqs else 0
            self._seen_fingerprints.clear()
            for a in self.accepted_ledger:
                self._seen_fingerprints[a.fingerprint] = f"already accepted in #{a.seq_id}"
            self.agent_live.clear()
            self._cold_counters.clear()
            for ag in (d.get("agents") or []):
                aid = str(ag.get("agent_id") or "")
                if aid:
                    self.agent_live[aid] = dict(ag)
            self.fleet_events = list(d.get("fleet_events") or [])
            self._restore_cold_counters(d, all_seqs)
            self._decision_rejections = self._decision_rejections[-30:]
            for r in self._decision_rejections:
                # Commit1 permits retrying connection failures on resume, even if
                # the original runtime trial was counted before the checkpoint.
                if not any(t in r.reject_reason for t in ("Connection refused", "timed out")):
                    self._seen_fingerprints[r.fingerprint] = f"already rejected in #{r.seq_id}: {r.reject_reason[:80]}"
            self._persist_unlocked()
            return self.baseline_tok_s > 0

    def set_environment_metadata(
        self,
        cli_schema: Dict[str, Dict[str, Any]],
        accelerator_profile: Dict[str, Any],
        model_introspection: Dict[str, Any],
        weight_resident_only: bool = False,
        profiler_report: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self.cli_schema = cold_launch_schema(cli_schema or {})
            self.accelerator_profile = dict(accelerator_profile or {})
            self.model_introspection = dict(model_introspection or {})
            self.weight_resident_only = False
            if profiler_report is not None:
                self.profiler_report = dict(profiler_report)

    def update_profiler_report(self, profiler_report: Dict[str, Any]) -> None:
        with self._lock:
            self.profiler_report = dict(profiler_report or {})
            if profiler_report.get("hotspots"):
                self.hotspots = list(profiler_report["hotspots"])
            self._persist_unlocked()

    def update_runtime_context(self, effective_launch: Dict[str, Any], cold_start_sec: float, resident_buffer_rows=None, execution_capabilities=None) -> None:
        with self._lock:
            self.runtime_context = {"effective_launch": effective_launch, "observed_cold_start_sec": cold_start_sec,
                                    "resident_buffer_rows": resident_buffer_rows or {},
                                    "execution_capabilities":execution_capabilities or {}}
            self._persist_unlocked()

    def record_fleet_event(self, op: str, agent_id: str, role: str, reason: str = "") -> None:
        with self._lock:
            self.fleet_events.append({
                "ts": round(time.time(), 2),
                "op": op,
                "agent_id": agent_id,
                "role": role,
                "reason": reason[:160],
            })
            if op == "remove":
                # Removal and attempt numbering share the lock. The next worker
                # can reuse this ID even after the removal leaves the event window.
                self._agent_first_seq[agent_id] = self._seq + 1
                self.agent_live.pop(agent_id, None)
                self._cold_counters.pop(agent_id, None)
                stale_claims = [k for k, c in self.in_flight_claims.items() if c.agent_id == agent_id]
                for k in stale_claims:
                    self.in_flight_claims.pop(k, None)
            self._persist_unlocked()

    def set_cli_schema(self, schema: Dict[str, Dict[str, Any]]) -> None:
        with self._lock:
            self.cli_schema = cold_launch_schema(schema)

    def set_baseline(
        self,
        commit_sha: str,
        latency_ms: float,
        output_tok_s: float,
        launch_cfg: Dict[str, Any],
        roofline_info: Dict[str, Any],
        hotspots: Optional[List[Dict[str, Any]]] = None,
        probe_ms: float = 0.0,
        topology_summary: str = "",
    ) -> None:
        with self._lock:
            self.base_commit = commit_sha
            self.current_commit = commit_sha
            self.baseline_ms = round(latency_ms, 2)
            self.baseline_tok_s = round(output_tok_s, 2)
            self.current_best_ms = round(latency_ms, 2)
            self.current_best_tok_s = round(output_tok_s, 2)
            if probe_ms > 0:
                self.best_probe_ms = round(probe_ms, 2)
            if topology_summary:
                self.topology_summary = topology_summary
            self.current_launch = dict(launch_cfg)
            clean_launch(self.current_launch)
            self.roofline = dict(roofline_info)
            if hotspots is not None:
                self.hotspots = list(hotspots)
            self.status = "running"
            self._persist_unlocked()

    def update_hotspots_and_roofline(
        self,
        hotspots: List[Dict[str, Any]],
        roofline_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            if hotspots:
                self.hotspots = list(hotspots)
            if roofline_info:
                self.roofline = dict(roofline_info)
            self._persist_unlocked()

    def update_deepseek_telemetry(self, info: Dict[str, Any]) -> None:
        with self._lock:
            self.deepseek_live.update(info)
            self._persist_unlocked()

    def update_agent_status(
        self,
        agent_id: str,
        role: str,
        state: str,
        detail: str = "",
        target: str = "",
        llm_tok_s: Optional[float] = None,
        think_sec: Optional[float] = None,
        skills: Optional[List[str]] = None,
        kb_hits: Optional[int] = None,
        hot_plugged: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if getattr(self,'_shutdown_complete',False):
                state='stopped'
                detail=self.stop_reason or 'Controller shutdown completed'
                target=''
            prev = self.agent_live.get(agent_id) or {"submissions": 0, "accepts": 0}
            self._agent_first_seq.setdefault(agent_id, self._seq + 1)
            think_cnt = int(prev.get("think_count") or 0)
            avg_t = float(prev.get("avg_think_sec") or 0.0)
            if think_sec is not None and think_sec > 0:
                think_cnt += 1
                avg_t = round(((avg_t * (think_cnt - 1)) + think_sec) / think_cnt, 2)
            self.agent_live[agent_id] = {
                **prev,
                "agent_id": agent_id,
                "role": role,
                "state": state,
                "detail": detail[:160],
                "target": target,
                "updated_ts": round(time.time(), 2),
                "submissions": int(prev.get("submissions") or 0),
                "accepts": int(prev.get("accepts") or 0),
                "llm_tok_s": round(llm_tok_s, 1) if llm_tok_s is not None else float(prev.get("llm_tok_s") or 0.0),
                "last_think_sec": round(think_sec, 2) if think_sec is not None else float(prev.get("last_think_sec") or 0.0),
                "avg_think_sec": avg_t,
                "think_count": think_cnt,
                "skills": skills if skills is not None else list(prev.get("skills") or []),
                "kb_hits": kb_hits if kb_hits is not None else int(prev.get("kb_hits") or 0),
                "hot_plugged": hot_plugged if hot_plugged is not None else bool(prev.get("hot_plugged", False)),
            }
            self._persist_unlocked()

    def record_agent_token_usage(self, agent_id: str, prompt_tokens: int, completion_tokens: int) -> None:
        if not agent_id:
            return
        with self._lock:
            self._agent_first_seq.setdefault(agent_id, self._seq + 1)
            ag = self.agent_live.setdefault(agent_id, {"agent_id": agent_id})
            ag["prompt_tokens"] = int(ag.get("prompt_tokens") or 0) + int(prompt_tokens or 0)
            ag["completion_tokens"] = int(ag.get("completion_tokens") or 0) + int(completion_tokens or 0)
            ag["total_tokens"] = ag["prompt_tokens"] + ag["completion_tokens"]
            ag["llm_calls"] = int(ag.get("llm_calls") or 0) + 1

    def set_gpu_lock_state(
        self,
        locked: bool,
        holder: str = "",
        stage: str = "idle",
        target_scope: str = "",
        ready_queue_depth: Optional[int] = None,
        add_busy_s: float = 0.0,
    ) -> None:
        with self._lock:
            same_owner = bool(locked and self.gpu_lock_live.get("locked") and self.gpu_lock_live.get("holder") == holder)
            self.gpu_lock_live["locked"] = locked
            self.gpu_lock_live["holder"] = holder
            self.gpu_lock_live["stage"] = stage
            self.gpu_lock_live["target_scope"] = target_scope
            if not same_owner:
                self.gpu_lock_live["since_ts"] = round(time.time(), 2) if locked else 0.0
            if ready_queue_depth is not None:
                self.gpu_lock_live["ready_queue_depth"] = int(ready_queue_depth)
            if add_busy_s > 0:
                self.gpu_lock_live["gpu_busy_total_s"] = round(
                    float(self.gpu_lock_live.get("gpu_busy_total_s") or 0.0) + add_busy_s, 2
                )
            self._persist_unlocked()

    def update_scheduler_state(self, state: Dict[str, Any]) -> None:
        """Queue telemetry must not overwrite the active transaction's lock owner."""
        with self._lock:
            self.gpu_lock_live['scheduler'] = dict(state)
            self.gpu_lock_live['ready_queue_depth'] = len(state.get('ready', []))
            self._persist_unlocked()

    def try_claim(self, agent_id: str, role: str, target_scope: str, hypothesis: str = "", ttl_s: float = 240.0) -> bool:
        now = time.time()
        with self._lock:
            expired = [k for k, c in self.in_flight_claims.items() if c.expires_at <= now]
            for k in expired:
                self.in_flight_claims.pop(k, None)
            existing = self.in_flight_claims.get(target_scope)
            if existing and existing.agent_id != agent_id:
                return False
            self.in_flight_claims[target_scope] = ActiveClaim(
                agent_id=agent_id,
                role=role,
                target_scope=target_scope,
                hypothesis=hypothesis[:140],
                claimed_at=now,
                expires_at=now + ttl_s,
            )
            self._persist_unlocked()
            return True

    def release_claim(self, agent_id: str, target_scope: str) -> None:
        with self._lock:
            cur = self.in_flight_claims.get(target_scope)
            if cur and cur.agent_id == agent_id:
                self.in_flight_claims.pop(target_scope, None)
                self._persist_unlocked()

    def check_duplicate(self, req: PatchRequest) -> Optional[str]:
        fp = req.normalized_fingerprint()
        with self._lock:
            return self._seen_fingerprints.get(fp)

    def record_attempt(
        self,
        req: PatchRequest,
        *,
        accepted: bool,
        apply_mode: str,
        after_ms: Optional[float] = None,
        after_tok_s: Optional[float] = None,
        byte_exact_passed: bool = False,
        unit_test_passed: bool = True,
        gpu_eval_sec: float = 0.0,
        reject_reason: str = "",
        git_commit: str = "",
        updated_launch: Optional[Dict[str, Any]] = None,
        eval_telemetry: Optional[Dict[str, Any]] = None,
    ) -> AttemptRecord:
        with self._lock:
            self._seq += 1
            before_ms = self.current_best_ms
            before_tok = self.current_best_tok_s
            speedup_pct = 0.0
            if after_tok_s and before_tok > 0:
                speedup_pct = round(((after_tok_s - before_tok) / before_tok) * 100.0, 2)
            elif after_ms and after_ms > 0 and before_ms > 0:
                speedup_pct = round(((before_ms - after_ms) / before_ms) * 100.0, 2)

            fp = req.normalized_fingerprint()
            tel_dict = dict(eval_telemetry or {})
            rec = AttemptRecord(
                seq_id=self._seq,
                req_id=req.req_id,
                agent_id=req.agent_id,
                role=req.role,
                target_scope=req.target_scope,
                fingerprint=fp,
                hypothesis=_clean_hypothesis_text(req.hypothesis, max_chars=1200),
                accepted=accepted,
                apply_mode=apply_mode,
                before_ms=before_ms,
                after_ms=round(after_ms, 2) if after_ms is not None else None,
                before_tok_s=before_tok,
                after_tok_s=round(after_tok_s, 2) if after_tok_s is not None else None,
                speedup_pct=speedup_pct,
                byte_exact_passed=byte_exact_passed,
                unit_test_passed=unit_test_passed,
                gpu_eval_sec=round(gpu_eval_sec, 2),
                reject_reason=reject_reason[:260],
                git_commit=git_commit,
                eval_telemetry=tel_dict,
            )
            self._agent_first_seq.setdefault(req.agent_id, rec.seq_id)
            ag_info = self.agent_live.setdefault(
                req.agent_id,
                {
                    "agent_id": req.agent_id,
                    "role": req.role,
                    "state": "idle",
                    "detail": "",
                    "target": "",
                    "submissions": 0,
                    "gpu_evals": 0,
                    "accepts": 0,
                    "consecutive_rejects": 0,
                    "dead_path_hits": 0,
                },
            )
            ag_info.setdefault("win_rate_pct", 0.0)
            active = accepted or self._index_rejection(rec)
            counted = active and _counts_on_board(rec)
            # An interrupted startup used a GPU slot but did not test the hypothesis.
            if counted or cancelled_startup(rec.reject_reason):
                _count_attempt(ag_info, rec)
                if req.agent_id in self._cold_counters:
                    _count_attempt(self._cold_counters[req.agent_id], rec)
            elif apply_mode.startswith("hot_"):
                # Legacy producers still inspect live raw counters. Keep their measurements
                # out of the coordinator, autoscaler and persisted decision counters.
                self._cold_counters.setdefault(req.agent_id, {k: ag_info.get(k, 0) for k in _COUNTERS})
                _count_attempt(ag_info, rec)

            if accepted and after_ms is not None and after_tok_s is not None:
                self.current_best_ms = round(after_ms, 2)
                self.current_best_tok_s = round(after_tok_s, 2)
                if git_commit:
                    self.current_commit = git_commit
                if updated_launch is not None:
                    self.current_launch = dict(updated_launch)
                    clean_launch(self.current_launch)
                self.accepted_ledger.append(rec)
                self._seen_fingerprints[fp] = f"already accepted in #{rec.seq_id}"
                self.consecutive_gpu_no_gain = 0
            else:
                self.rejected_ledger.append(rec)
                if counted:
                    self._seen_fingerprints[fp] = f"already rejected in #{rec.seq_id}: {rec.reject_reason[:80]}"
                if counted and apply_mode != "precheck_reject":
                    self.consecutive_gpu_no_gain += 1

            # Preserve every outcome, including failures beyond the TUI's last-30 window.
            with (self.run_dir / "attempts.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps({"attempt": dataclasses.asdict(rec), "request": dataclasses.asdict(req)}, ensure_ascii=False) + "\n")

            if active:
                self._evaluate_stopping_unlocked()
            self._persist_unlocked()
            return rec

    def current_sol_ratio(self) -> float:
        with self._lock:
            sol_ms = float(self.roofline.get("total_sol_ms") or 0.0)
            if sol_ms <= 0 or self.current_best_ms <= 0:
                return 0.0
            return min(0.999, round(sol_ms / self.current_best_ms, 4))

    def should_stop(self) -> Tuple[bool, str]:
        with self._lock:
            if self.status.startswith("stopped_"):
                return True, self.stop_reason
            return False, ""

    def request_manual_stop(self, reason: str = "Manual stop requested") -> None:
        with self._lock:
            self.status = "stopped_manual"
            self.stop_reason = reason
            self._persist_unlocked()

    def request_failure(self, reason: str) -> None:
        with self._lock:
            self.status = "stopped_error"
            self.stop_reason = reason
            self._persist_unlocked()

    def finalize_shutdown(self) -> None:
        """Late agent replies must not make a stopped controller look active."""
        with self._lock:
            self._shutdown_complete=True
            for agent in self.agent_live.values():
                agent.update(state='stopped',detail=self.stop_reason or 'Controller shutdown completed',
                             target='',updated_ts=round(time.time(),2))
            self._persist_unlocked()

    def _evaluate_stopping_unlocked(self) -> None:
        if self.status != "running":
            return
        sol_ms = float(self.roofline.get("total_sol_ms") or 0.0)
        raw_sol_ratio = (sol_ms / self.current_best_ms) if (sol_ms > 0 and self.current_best_ms > 0) else 0.0
        sol_ratio = self.current_sol_ratio()
        # Do not auto-stop on `stopped_roofline` if multi-replica DP or speculative decoding
        # shifted throughput >15% past the initial static single-stream SOL estimate (`raw_sol_ratio > 1.15`).
        if self.sol_stop_ratio > 0 and sol_ratio >= self.sol_stop_ratio and raw_sol_ratio <= 1.15 and len(self.accepted_ledger) >= 1:
            self.status = "stopped_roofline"
            self.stop_reason = (
                f"Reached {sol_ratio * 100:.1f}% of Hardware Speed-of-Light Roofline "
                f"(best={self.current_best_ms:.1f}ms vs SOL={self.roofline.get('total_sol_ms')}ms)"
            )
            return
        if self.max_consecutive_no_gain > 0 and self.consecutive_gpu_no_gain >= self.max_consecutive_no_gain:
            self.status = "stopped_converged"
            self.stop_reason = (
                f"Marginal gain converged across all specialized layers after {self.consecutive_gpu_no_gain} "
                f"consecutive accelerator evaluations (SOL={sol_ratio * 100:.1f}%)"
            )

    def bare_snapshot_for_direct_goal(self, engine_dir: pathlib.Path) -> Dict[str, Any]:
        """Zero-leakage snapshot for Direct-Goal baseline: strictly excludes RedRSI-Serve profiling,
        stage waterfall, roofline/SOL bounds, hotspots, Python hotpaths, CLI schema whitelists, and hot-resident keys.
        """
        with self._lock:
            out: Dict[str, Any] = {
                "model_name": self.model_name,
                "gpu_name": self.gpu_name,
                "topology_summary": self.topology_summary,
                "engine_dir": str(engine_dir),
                "current_launch": dict(self.current_launch),
                "baseline_tok_s": self.baseline_tok_s,
                "current_best_tok_s": self.current_best_tok_s,
            }
            protocol = self.run_dir / "search_protocol.json"
            if protocol.is_file():
                try:
                    p = json.loads(protocol.read_text(encoding="utf-8"))
                    out["search_elapsed_sec"] = round(max(0.0, time.time() - float(p.get("search_started_ts") or time.time())), 1)
                    out["search_budget_minutes"] = p.get("search_budget_minutes")
                except Exception:
                    pass
            return out

    def snapshot_for_agent(self, requesting_role: str) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            expired = [k for k, c in self.in_flight_claims.items() if c.expires_at <= now]
            for k in expired:
                self.in_flight_claims.pop(k, None)
            total_gain = (
                round(((self.current_best_tok_s - self.baseline_tok_s) / self.baseline_tok_s) * 100.0, 2)
                if self.baseline_tok_s > 0
                else 0.0
            )
            schema = cold_launch_schema(self.cli_schema)
            allowed_keys = allowed_launch_keys_for_role(
                requesting_role,
                schema,
                engine_internal_only=self.engine_internal_only,
            )
            all_py_hot = list((self.profiler_report or {}).get("live_python_hotpaths") or [])
            if requesting_role == "global_coordinator":
                role_py_hot = all_py_hot[:24]
            else:
                role_py_hot = [
                    hp for hp in all_py_hot
                    if any(_glob_matches(str(hp.get("file_path") or ""), g) for g in (ROLE_WRITE_ACLS.get(requesting_role, {}).get("allowed_file_globs") or []))
                ][:14]
            snap_out: Dict[str, Any] = {
                "evaluation_mode": EVALUATION_MODE,
                "model_name": self.model_name,
                "gpu_name": self.gpu_name,
                "tp_size": self.tp_size,
                "topology_summary": self.topology_summary,
                "is_disaggregated_1p1d": "1P1D" in self.topology_summary,
                "accelerator_profile": dict(self.accelerator_profile),
                "model_arch_summary": dict(self.model_introspection.get("arch_summary") or {}),
                "base_commit": self.base_commit,
                "current_commit": self.current_commit,
                "baseline_ms": self.baseline_ms,
                "baseline_tok_s": self.baseline_tok_s,
                "current_best_ms": self.current_best_ms,
                "current_best_tok_s": self.current_best_tok_s,
                "best_probe_ms": self.best_probe_ms,
                "cumulative_speedup_pct": total_gain,
                "sol_ratio_pct": round(self.current_sol_ratio() * 100.0, 2),
                "roofline": dict(self.roofline),
                "stage_waterfall": dict((self.profiler_report or {}).get("stage_waterfall") or {}),
                "current_launch": dict(self.current_launch),
                "runtime_context": {
                    "effective_launch": {stage: {k:v for k,v in values.items() if k in allowed_keys}
                                         for stage,values in self.runtime_context.get("effective_launch", {}).items()},
                    "observed_cold_start_sec": self.runtime_context.get("observed_cold_start_sec"),
                    "resident_buffer_rows": self.runtime_context.get("resident_buffer_rows", {}),
                    "execution_capabilities":self.runtime_context.get("execution_capabilities", {}),
                    "gpu_queue": dict(self.gpu_lock_live),
                    "hardware_utilization": self.hardware_utilization_snapshot(),
                },
                "hotspots": list(self.hotspots[:16]),
                "workload_observation":self.profiler_report.get("full_workload_observation"),
                "profile_status":{key:self.profiler_report.get(key) for key in
                    ('capture_status','profile_error','profile_cleanup','profile_cleanup_error','scope','source_commit') if key in self.profiler_report},
                "profiler_verified_python_hotpaths": role_py_hot,
                "in_flight_claims": [dataclasses.asdict(c) for c in self.in_flight_claims.values()],
                "accepted_optimizations": [decision_attempt(dataclasses.asdict(a)) for a in self.accepted_ledger[-15:]],
                "rejected_blacklist": [
                    decision_attempt({
                        "seq_id": r.seq_id,
                        "role": r.role,
                        "target_scope": r.target_scope,
                        "hypothesis": r.hypothesis,
                        "reject_reason": r.reject_reason,
                    })
                    for r in self._decision_rejections[-35:]
                    if "unrecognized arguments: ----" not in r.reject_reason
                ][-25:],
                "your_allowed_acl": {
                    "engine_internal_only": self.engine_internal_only,
                    "allow_cuda_cpp_extension": bool(ROLE_WRITE_ACLS.get(requesting_role, {}).get("allow_cuda_ext", False)),
                    "allowed_launch_keys": allowed_keys,
                    "hot_resident_launch_keys": [],
                    "cold_restart_launch_keys": allowed_keys,
                    "supports_1p1d_stage_launch_updates": "1P1D" in self.topology_summary,
                    "valid_launch_flags_schema": {
                        k: schema[k] for k in allowed_keys if k in schema
                    },
                    "allowed_file_globs": ROLE_WRITE_ACLS.get(requesting_role, {}).get("allowed_file_globs") or [],
                },
                "workflow_evolution": dict(self.workflow_evolution),
            }
            if requesting_role == "global_coordinator":
                snap_out["fleet_health_summary"] = [
                    {
                        "agent_id": ag.get("agent_id"),
                        "role": ag.get("role"),
                        "state": ag.get("state"),
                        "submissions": int(ag.get("submissions") or 0),
                        "gpu_evals": int(ag.get("gpu_evals") or 0),
                        "accepts": int(ag.get("accepts") or 0),
                        "win_rate_pct": float(ag.get("win_rate_pct") or 0.0),
                        "consecutive_rejects": int(ag.get("consecutive_rejects") or 0),
                        "dead_path_hits": int(ag.get("dead_path_hits") or 0),
                        "target": ag.get("target"),
                    }
                    for ag in self._agent_views()
                ]
                snap_out["available_specialist_roles"] = [r for r in ROLE_WRITE_ACLS if r != "global_coordinator"]
                snap_out["recent_fleet_events"] = list(self.fleet_events[-10:])
            return snap_out

    def hardware_utilization_snapshot(self) -> Dict[str, Any]:
        try:
            data = json.loads((self.run_dir/'hardware_utilization.json').read_text())
            age = max(0.0, time.time()-float(data['ts']))
            devices = (data.get('latest') or {}).get('devices') or []
            return {'available': age <= 20 and bool(devices), 'sample_age_sec': round(age, 2),
                    'mean_sampled_gpu_busy_pct': data.get('mean_sm_util_pct'),
                    'idle_device_sample_fraction': data.get('idle_device_sample_fraction'),
                    'latest_devices': devices, 'measurement': data.get('measurement'),
                    'scope': 'sampled device busy time, not achieved kernel occupancy or useful throughput'}
        except (OSError, ValueError, KeyError, TypeError):
            return {'available': False, 'scope': 'hardware observer missing; lock occupancy is not GPU utilization'}

    def full_dict(self, *, audit: bool = False) -> Dict[str, Any]:
        """Decision inputs by default. The on-disk dashboard also retains unfiltered audit rows."""
        with self._lock:
            rejections = self.rejected_ledger if audit else self._decision_rejections
            wall_s = max(0.1, time.time() - self.started_at)
            gpu_busy_s = float(self.gpu_lock_live.get("gpu_busy_total_s") or 0.0)
            if self.gpu_lock_live.get("locked") and self.gpu_lock_live.get("since_ts"):
                gpu_busy_s += max(0.0, time.time() - float(self.gpu_lock_live["since_ts"]))
            total_gain = (
                round(((self.current_best_tok_s - self.baseline_tok_s) / self.baseline_tok_s) * 100.0, 2)
                if self.baseline_tok_s > 0
                else 0.0
            )
            return {
                "version": "12.4.0",
                "evaluation_mode": EVALUATION_MODE,
                "status": self.status,
                "stop_reason": self.stop_reason,
                "started_ts": round(self.started_at, 2),
                "wall_sec": round(wall_s, 1),
                "model_name": self.model_name,
                "gpu_name": self.gpu_name,
                "tp_size": self.tp_size,
                "topology_summary": self.topology_summary,
                "accelerator_profile": self.accelerator_profile,
                "base_commit": self.base_commit,
                "current_commit": self.current_commit,
                "baseline_ms": self.baseline_ms,
                "baseline_tok_s": self.baseline_tok_s,
                "current_best_ms": self.current_best_ms,
                "current_best_tok_s": self.current_best_tok_s,
                "best_probe_ms": self.best_probe_ms,
                "cumulative_speedup_pct": total_gain,
                "sol_ratio_pct": round(self.current_sol_ratio() * 100.0, 2),
                "sol_stop_target_pct": round(self.sol_stop_ratio * 100.0, 1),
                "consecutive_gpu_no_gain": self.consecutive_gpu_no_gain,
                "roofline": self.roofline,
                "stage_waterfall": (self.profiler_report or {}).get("stage_waterfall") or {},
                "profiler_report":self.profiler_report,
                "runtime_context":self.runtime_context,
                "current_launch": self.current_launch,
                "hotspots": self.hotspots[:16],
                "fleet_events": self.fleet_events[-_FLEET_EVENT_WINDOW:],
                "workflow_evolution": dict(self.workflow_evolution),
                "deepseek_telemetry": dict(self.deepseek_live),
                "hardware_utilization": self.hardware_utilization_snapshot(),
                "gpu_lock": {
                    **self.gpu_lock_live,
                    "gpu_busy_ratio_pct": round(min(100.0, (gpu_busy_s / wall_s) * 100.0), 1),
                },
                "agents": self._agent_views(),
                "in_flight_claims": [dataclasses.asdict(c) for c in self.in_flight_claims.values()],
                "accepted_count": len(self.accepted_ledger),
                "rejected_count": len(rejections),
                "accepted_ledger": [dataclasses.asdict(a) for a in self.accepted_ledger],
                "rejected_recent": [dataclasses.asdict(r) for r in rejections[-30:]],
            }

    def _persist_unlocked(self) -> None:
        if not self.run_dir.is_dir():
            return
        tmp = self.board_file.with_suffix(".tmp")
        try:
            snapshot = self.full_dict(audit=True)
            snapshot["cold_counters_through_seq"] = self._seq
            snapshot["cold_counter_policy"] = _COLD_COUNTER_POLICY
            snapshot["agent_counters_from_seq"] = self._agent_first_seq
            unknown = sorted(aid for aid in self.agent_live if self._agent_first_seq.get(aid) is None)
            if self._incomplete_counter_journal or unknown:
                snapshot["cold_counter_limits"] = {
                    "incomplete_journal": self._incomplete_counter_journal,
                    "preserved_agent_totals": unknown,
                }
            tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.board_file)
        except OSError:
            pass
