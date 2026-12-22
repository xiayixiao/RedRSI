"""Cold-only queue and profiler decisions with a controlled clock."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from redrsi_serve.board import PatchRequest
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler, _QueuedItem


class ColdSchedulingTests(TestCase):
    def setUp(self):
        engine = SimpleNamespace(
            disable_hot_runtime=True, launch_cfg={}, gpu_count=1, gpu_name="cpu",
            model_path=None, speed_requests=1, speed_input_len=1, speed_output_len=1,
            collect_fast_profile=Mock(return_value=[]),
        )
        self.scheduler = CentralGPUScheduler(engine, Mock(current_commit="base"))
        self.scheduler._event = Mock()
        self.addCleanup(self.scheduler.stop, wait=True)

    def enqueue(self, seq, queued_at):
        req = PatchRequest(str(seq), "agent", "schedule", "scheduler", "test")
        item = _QueuedItem(2, seq, req, Future(), queued_at=queued_at)
        self.scheduler._ready_q.put(item)
        return item

    @patch("redrsi_serve.orchestration.scheduler.time.monotonic", return_value=159)
    def test_aging_does_not_require_intervening_hot_evaluations(self, clock):
        s = self.scheduler
        s._hot_evals_since_cold = 0
        slow = self.enqueue(1, 100)
        fast = self.enqueue(2, 150)
        # Cold estimates normally tie. Inject unequal costs to expose the aging boundary.
        with patch.object(s, "_estimated_seconds", side_effect=lambda job: 90 if job is slow else 10):
            self.assertIs(s._next_ready_item(), fast)
            clock.return_value = 160
            self.enqueue(3, 160)
            self.assertIs(s._next_ready_item(), slow)

    @patch("redrsi_serve.orchestration.scheduler.compute_roofline_bounds", return_value={})
    @patch("redrsi_serve.orchestration.scheduler.time.monotonic", return_value=100)
    def test_cold_profile_runs_before_next_queued_restart(self, clock, _roofline):
        s = self.scheduler
        s._last_dispatch_finished = 100
        waiting = self.enqueue(1, 99)
        s._schedule_profile()
        s._maybe_profile()
        s.engine.collect_fast_profile.assert_called_once()
        self.assertIsNone(s._pending_profile)
        self.assertIs(s._next_ready_item(), waiting)

        # A second acceptance can arrive inside the normal profile cooldown.
        clock.return_value = s._last_dispatch_finished = 110
        s._schedule_profile()
        s._maybe_profile()
        self.assertEqual(s.engine.collect_fast_profile.call_count, 2)
        self.assertIsNone(s._pending_profile)

    @patch("redrsi_serve.orchestration.scheduler.compute_roofline_bounds", return_value={})
    @patch("redrsi_serve.orchestration.scheduler.time.monotonic", return_value=100)
    def test_mixed_mode_profile_waits_for_idle_window_or_max_age(self, clock, _roofline):
        s = self.scheduler
        s.engine.disable_hot_runtime = False
        s._last_dispatch_finished = 99
        s._schedule_profile()
        s._maybe_profile()
        s.engine.collect_fast_profile.assert_not_called()
        clock.return_value = 101
        s._maybe_profile()
        s.engine.collect_fast_profile.assert_called_once()
        s._schedule_profile()
        clock.return_value = 160
        s._maybe_profile()
        self.assertEqual(s.engine.collect_fast_profile.call_count, 1)
        self.enqueue(1, 160)
        clock.return_value = 280
        s._schedule_profile()
        s._maybe_profile()
        self.assertEqual(s.engine.collect_fast_profile.call_count, 1)
        clock.return_value = 281
        s._maybe_profile()
        self.assertEqual(s.engine.collect_fast_profile.call_count, 2)
        self.assertIsNone(s._pending_profile)
