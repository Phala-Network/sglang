"""Grammar budget diagnostics, the scheduler's internal-state readback of them,
and the typed statuses of grammar failures that are not the request's fault."""

import json
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

from test_grammar_admission import Backend, Grammar, key, manager, request

from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)

SECRET = "synthetic-private-schema"


class TestBudgetSnapshot(unittest.TestCase):
    def test_singleflight_counts_compiles_not_waiters(self):
        b = Backend()
        futures = [
            b.get_cached_or_future_value(key(SECRET), False)[0] for _ in range(8)
        ]
        snapshot = b.budget_snapshot()
        self.assertTrue(snapshot["available"])
        self.assertEqual(snapshot["cache_lookup_misses"], 8)
        self.assertEqual(snapshot["pending_requests"], 8)
        self.assertEqual(snapshot["inflight_compiles"], 1)
        self.assertEqual(snapshot["compiles_started"], 0)
        self.assertNotIn(SECRET, json.dumps(snapshot))

        b.executor.run()
        for future in futures:
            b.set_cache(key(SECRET), future.result().copy())
            b.release_future(future)
        b.get_cached_or_future_value(key(SECRET), False)
        before = b.budget_snapshot()
        self.assertEqual(before["cache_lookup_hits"], 1)
        self.assertEqual(
            (before["compiles_started"], before["compiles_finished"]), (1, 1)
        )
        self.assertEqual(
            (before["pending_requests"], before["inflight_compiles"]), (0, 0)
        )
        self.assertEqual(before["cache_entries"], 1)
        self.assertGreater(before["approx_cache_bytes"], 0)
        self.assertGreaterEqual(before["compile_queue_seconds"], 0)

        b.reset()  # counters last for the backend's lifetime
        after = b.budget_snapshot()
        self.assertEqual((after["cache_entries"], after["approx_cache_bytes"]), (0, 0))
        for name in ("cache_lookup_hits", "cache_lookup_misses", "compiles_finished"):
            self.assertEqual(after[name], before[name])

    def test_capacity_rejection_is_not_a_compile(self):
        b = Backend()
        b.max_pending_bytes = 1
        future, _ = b.get_cached_or_future_value(key("a"), False)
        self.assertEqual(future.result().status_code, 503)
        snapshot = b.budget_snapshot()
        self.assertEqual(snapshot["capacity_rejections"], 1)
        self.assertEqual(snapshot["compiles_started"], 0)
        self.assertEqual(snapshot["pending_requests"], 0)

    def test_compile_exception_still_finishes(self):
        b = Backend()
        b.dispatch_json = lambda key_string: 1 / 0
        future, _ = b.get_cached_or_future_value(key("a"), False)
        with self.assertRaises(ZeroDivisionError):
            b.executor.run()
        snapshot = b.budget_snapshot()
        self.assertEqual(
            (snapshot["compiles_started"], snapshot["compiles_finished"]), (1, 1)
        )

    def test_snapshot_does_not_wait_for_the_compile_lock(self):
        b = Backend()
        held, release = threading.Event(), threading.Event()

        def hold():
            with b._lock:
                held.set()
                release.wait(5)

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            self.assertTrue(held.wait(5))
            self.assertEqual(
                b.budget_snapshot(), {"available": False, "reason": "busy"}
            )
        finally:
            release.set()
            holder.join(5)
        self.assertTrue(b.budget_snapshot()["available"])


def internal_state(backend):
    scheduler = SimpleNamespace(
        grammar_manager=SimpleNamespace(grammar_backend=backend)
    )
    state = {}
    with patch(
        "sglang.srt.managers.scheduler_components.internal_state.get_parallel",
        return_value=SimpleNamespace(tp_rank=3),
    ):
        SchedulerInternalStateController(scheduler, False)._add_grammar_budget(state)
    return json.loads(json.dumps(state, allow_nan=False))["grammar_budget"]


class TestInternalState(unittest.TestCase):
    def test_reports_this_ranks_budget(self):
        b = Backend()
        b.set_cache(key(SECRET), Grammar(SECRET))
        snapshot = internal_state(b)
        self.assertTrue(snapshot["available"])
        self.assertEqual((snapshot["cache_entries"], snapshot["tp_rank"]), (1, 3))
        self.assertNotIn(SECRET, json.dumps(snapshot))

    def test_no_backend_is_unknown_not_zero(self):
        self.assertEqual(
            internal_state(None),
            {"available": False, "reason": "backend_disabled", "tp_rank": 3},
        )


class TestTypedFailures(unittest.TestCase):
    def test_compiler_exception_is_an_uncached_500(self):
        b = Backend()
        mgr = manager(b)
        req = request(SECRET, "r1")
        mgr.process_req_with_grammar(req)
        future = Future()
        future.set_exception(RuntimeError(SECRET))
        req.grammar = future
        _, error, cacheable = mgr._resolve_future(req)
        self.assertEqual(error[1:], (500, "InternalServerError"))
        self.assertFalse(cacheable)
        self.assertNotIn(SECRET, error[0])

    def test_cancelled_compile_is_a_retryable_503(self):
        mgr = manager(Backend())
        req = request(SECRET, "r1")
        mgr.process_req_with_grammar(req)
        req.grammar.cancel()
        _, error, cacheable = mgr._resolve_future(req)
        self.assertEqual(error[1:], (503, "ServiceUnavailableError"))
        self.assertFalse(cacheable)

    def test_timeout_is_a_504_without_the_grammar(self):
        b = Backend()
        mgr = manager(b)
        mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 1
        req = request(SECRET, "r1")
        mgr.process_req_with_grammar(req)
        self.assertEqual(mgr.get_ready_grammar_requests(), [req])
        args, kwargs = req.set_finish_with_abort.call_args
        self.assertIn("timed out", args[0])
        self.assertNotIn(SECRET, args[0])
        self.assertEqual(
            (kwargs["status_code"], kwargs["err_type"]), (504, "TimeoutError")
        )


if __name__ == "__main__":
    unittest.main()
