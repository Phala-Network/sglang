"""Grammar compile singleflight, pending admission and cache bounds."""

import gc
import unittest
import weakref
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
)
from sglang.srt.constrained.grammar_manager import GrammarManager


class Grammar(BaseGrammarObject):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag
        self.reasoning = None

    def copy(self):
        return Grammar(self.tag)

    def maybe_init_reasoning(self, reasoning):
        self.reasoning = reasoning

    def memory_size_bytes(self):
        return 1


class ManualExecutor:
    """Runs a submitted compile only when the test says so."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        future = Future()
        self.jobs.append((future, fn, args))
        return future

    def run(self, index=0):
        future, fn, args = self.jobs.pop(index)
        future.set_running_or_notify_cancel()
        future.set_result(fn(*args))


class Backend(BaseGrammarBackend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.executor = ManualExecutor()
        self.compiled = []

    def dispatch_json(self, key_string):
        self.compiled.append(key_string)
        if key_string == "bad":
            return InvalidGrammarObject("bad schema")
        return Grammar(key_string)


def key(name):
    return ("json", name)


class TestSingleflight(unittest.TestCase):
    def test_same_cold_key_compiles_once_with_independent_copies(self):
        b = Backend()
        futures = [b.get_cached_or_future_value(key("a"), r)[0] for r in (0, 1, 0)]
        self.assertEqual(len(b.executor.jobs), 1)
        b.executor.run()
        values = [f.result() for f in futures]
        self.assertEqual(b.compiled, ["a"])
        self.assertEqual(len({id(v) for v in values}), 3)
        self.assertEqual([v.reasoning for v in values], [0, 1, 0])

    def test_cancelled_waiter_does_not_affect_peer(self):
        b = Backend()
        first, _ = b.get_cached_or_future_value(key("a"), False)
        second, _ = b.get_cached_or_future_value(key("a"), False)
        self.assertTrue(first.cancel())
        b.release_future(first)
        b.executor.run()
        self.assertTrue(first.cancelled())
        self.assertEqual(second.result().tag, "a")

    def test_compile_skipped_when_every_waiter_abandoned(self):
        b = Backend()
        future, _ = b.get_cached_or_future_value(key("a"), False)
        future.cancel()
        b.release_future(future)
        b.executor.run()
        self.assertEqual(b.compiled, [])
        self.assertEqual((len(b._pending), b._pending_bytes), (0, 0))
        # A later request gets a new compile.
        later, _ = b.get_cached_or_future_value(key("a"), False)
        b.executor.run()
        self.assertEqual(later.result().tag, "a")

    def test_late_flight_is_not_removed_by_skipped_one(self):
        b = Backend()
        old, _ = b.get_cached_or_future_value(key("a"), False)
        old.cancel()
        b.release_future(old)
        b.executor.run()  # skipped; the flight is gone
        new, _ = b.get_cached_or_future_value(key("a"), False)
        source = b._inflight[key("a")]
        self.assertIs(new._grammar_source, source)
        b.executor.run()
        self.assertEqual(new.result().tag, "a")
        self.assertNotIn(key("a"), b._inflight)

    def test_compiled_grammar_freed_without_cyclic_gc(self):
        b = Backend()
        future, _ = b.get_cached_or_future_value(key("a"), False)
        gc.disable()
        try:
            b.executor.run()
            value = future.result()
            original = weakref.ref(future._grammar_source.result())
            b.release_future(future)
            del future
            self.assertIsNone(original())
            self.assertEqual(value.tag, "a")
        finally:
            gc.enable()


class TestPendingAdmission(unittest.TestCase):
    def backend(self, compiles=2, nbytes=1 << 20):
        with (
            patch.object(BaseGrammarBackend, "MAX_PENDING_COMPILES", compiles),
            patch.object(BaseGrammarBackend, "MAX_PENDING_BYTES", nbytes),
        ):
            return Backend()

    def test_over_limit_is_an_uncached_503(self):
        b = self.backend(compiles=2)
        b.get_cached_or_future_value(key("a"), False)
        b.get_cached_or_future_value(key("a"), False)
        rejected, hit = b.get_cached_or_future_value(key("b"), False)
        self.assertFalse(hit)
        value = rejected.result()
        self.assertIsInstance(value, InvalidGrammarObject)
        self.assertEqual(value.status_code, 503)
        self.assertEqual(len(b.executor.jobs), 1)
        b.set_cache(key("b"), value)
        self.assertNotIn(key("b"), b.cache)

    def test_key_bytes_limit(self):
        b = self.backend(nbytes=BaseGrammarBackend.key_bytes(key("a")) + 1)
        b.get_cached_or_future_value(key("a"), False)
        rejected, _ = b.get_cached_or_future_value(key("bb"), False)
        self.assertEqual(rejected.result().status_code, 503)

    def test_slot_held_until_compile_done_and_released(self):
        b = self.backend(compiles=1)
        future, _ = b.get_cached_or_future_value(key("a"), False)
        future.cancel()
        b.release_future(future)  # aborted while queued: still holds the slot
        rejected, _ = b.get_cached_or_future_value(key("b"), False)
        self.assertEqual(rejected.result().status_code, 503)
        b.executor.run()
        accepted, _ = b.get_cached_or_future_value(key("b"), False)
        self.assertFalse(accepted.done())

    def test_unconsumed_result_holds_slot(self):
        b = self.backend(compiles=1)
        future, _ = b.get_cached_or_future_value(key("a"), False)
        b.executor.run()
        self.assertTrue(future.done())
        self.assertEqual(
            b.get_cached_or_future_value(key("b"), False)[0].result().status_code,
            503,
        )
        b.release_future(future)
        self.assertEqual((len(b._pending), b._pending_bytes), (0, 0))

    def test_pipeline_parallel_has_no_pending_limit(self):
        parallel = SimpleNamespace(pp_size=2)
        with (
            patch.object(BaseGrammarBackend, "MAX_PENDING_COMPILES", 1),
            patch(
                "sglang.srt.constrained.base_grammar_backend.get_parallel",
                return_value=parallel,
            ),
        ):
            b = Backend()
        for name in "abc":
            future, _ = b.get_cached_or_future_value(key(name), False)
            self.assertFalse(future.done())


class TestCacheBounds(unittest.TestCase):
    def test_entry_bound(self):
        with patch.object(BaseGrammarBackend, "CACHE_MAX_ENTRIES", 2):
            b = Backend()
        for name in "abc":
            b.set_cache(key(name), Grammar(name))
        self.assertEqual(list(b.cache), [key("b"), key("c")])

    def test_invalid_entries_have_their_own_bound(self):
        with patch.object(BaseGrammarBackend, "INVALID_CACHE_MAX_ENTRIES", 2):
            b = Backend()
        b.set_cache(key("good"), Grammar("good"))
        for i in range(5):
            b.set_cache(key(f"bad{i}"), InvalidGrammarObject("bad"))
        self.assertEqual(list(b.cache), [key("good"), key("bad3"), key("bad4")])
        self.assertEqual(len(b._invalid_keys), 2)
        b.discard_cache(key("bad3"))
        self.assertEqual(b._invalid_cache_bytes, b._cache_entry_bytes[key("bad4")])

    def test_invalid_byte_bound(self):
        with patch.object(BaseGrammarBackend, "INVALID_CACHE_MAX_BYTES", 1):
            b = Backend()
        b.set_cache(key("bad"), InvalidGrammarObject("bad"))
        self.assertEqual((len(b.cache), b._invalid_cache_bytes), (0, 0))


def manager(backend):
    parallel = SimpleNamespace(
        attn_dp_enabled=False,
        attn_cp_size=1,
        pp_rank=0,
        pp_size=1,
        pp_async_batch_depth=0,
    )
    group = SimpleNamespace(world_size=1, first_rank=0, is_first_rank=True)
    scheduler = SimpleNamespace(
        server_args=None,
        dp_tp_group=group,
        dp_tp_cpu_group=None,
        attn_cp_group=None,
        pp_group=None,
    )
    with (
        patch(
            "sglang.srt.constrained.grammar_manager.get_parallel", return_value=parallel
        ),
        patch(
            "sglang.srt.constrained.grammar_manager.get_serving",
            return_value=SimpleNamespace(skip_tokenizer_init=True),
        ),
    ):
        mgr = GrammarManager(scheduler)
    mgr.grammar_backend = backend
    mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 0.001
    return mgr


def request(schema, rid):
    req = MagicMock(rid=rid, owner_list=None)
    req.sampling_params.json_schema = schema
    req.sampling_params.regex = None
    req.sampling_params.ebnf = None
    req.sampling_params.structural_tag = None
    req.sampling_params.custom_params = None
    req.require_reasoning = False
    req.grammar = None
    req.grammar_wait_ct = 0
    req.finished.return_value = False
    return req


class TestManager(unittest.TestCase):
    def test_consumed_and_aborted_requests_release_slots(self):
        b = Backend()
        mgr = manager(b)
        done, aborted = request("a", "r1"), request("a", "r2")
        self.assertTrue(mgr.process_req_with_grammar(done))
        self.assertTrue(mgr.process_req_with_grammar(aborted))
        mgr._abort(SimpleNamespace(matches=lambda rid: rid == "r2"))
        aborted.finished.return_value = True
        b.executor.run()
        self.assertEqual(mgr.get_ready_grammar_requests(), [done, aborted])
        self.assertEqual(done.grammar.tag, "a")
        self.assertEqual((len(b._pending), b._pending_bytes), (0, 0))
        self.assertIn(key("a"), b.cache)

    def test_capacity_rejection_aborts_with_503(self):
        with patch.object(BaseGrammarBackend, "MAX_PENDING_COMPILES", 1):
            b = Backend()
        mgr = manager(b)
        first, second = request("a", "r1"), request("b", "r2")
        mgr.process_req_with_grammar(first)
        mgr.process_req_with_grammar(second)
        self.assertEqual(mgr.get_ready_grammar_requests(), [second])
        kwargs = second.set_finish_with_abort.call_args.kwargs
        self.assertEqual(kwargs["status_code"], 503)
        self.assertNotIn(key("b"), b.cache)

    def test_invalid_schema_is_a_cached_400(self):
        b = Backend()
        mgr = manager(b)
        req = request("bad", "r1")
        mgr.process_req_with_grammar(req)
        b.executor.run()
        mgr.get_ready_grammar_requests()
        self.assertEqual(req.set_finish_with_abort.call_args.kwargs["status_code"], 400)
        self.assertIn(key("bad"), b.cache)


if __name__ == "__main__":
    unittest.main()
