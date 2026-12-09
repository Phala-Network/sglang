"""SGLANG_CHUNKED_PREFILL_SHORT_RESERVE, its host-hit margin and the mid boost: a
continuing chunked prefill leaves part of the chunk budget to waiting requests."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.phala_admission import PhalaAdmission
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefResult,
    IncLockRefResult,
    TreeLock,
)
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

CHUNK = 8192
PAGE = 64


def _make_req(rid, num_tokens, prefix_len=0, wait_since=0.0):
    req = MagicMock(spec=Req)
    type(req).extend_len = Req.extend_len
    req.kv = ReqKvInfo()
    req.rid = rid
    req.owner_list = None
    req.pp_linker_verdict_pending = False
    req.cache_request_handle = CacheRequestHandle(rid, 0)
    req.priority = 0
    req.origin_input_ids = list(range(num_tokens))
    req.output_ids = []
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.prefix_len = prefix_len
    req.bidir_prefix_len = -1
    req.input_embeds = None
    req.token_indices_to_pool = None
    req.lora_id = None
    req.extend_end = None
    req.sampling_params = SimpleNamespace(max_new_tokens=8, ignore_eos=False)
    req.time_stats = SimpleNamespace(wait_queue_entry_time=wait_since)
    req.retracted_stain = False
    req.host_hit_length = 0
    req.window_host_hit_lengths = {}
    req.mamba_host_hit_length = 0
    req.storage_hit_length = 0
    req.host_loaded_length = 0
    req.materialized_host_hit_len.return_value = 0
    req.fulfilled_storage_hit_len.return_value = 0
    req.needs_host_load_back.return_value = False
    req.finished.return_value = False
    req.beam_group = None
    req.last_node = MagicMock()
    req.admission_refused_at = None
    return req


def _tree_cache():
    tree_cache = MagicMock()
    tree_cache.evictable_size.return_value = 0
    tree_cache.full_evictable_size.return_value = 0
    tree_cache.supports_mamba.return_value = False
    tree_cache.disable = False
    tree_cache.inc_lock_ref.return_value = IncLockRefResult()
    tree_cache.dec_lock_ref.return_value = DecLockRefResult()
    tree_cache.lock.side_effect = lambda node: TreeLock(
        node, tree_cache.inc_lock_ref(node).to_dec_params()
    )
    tree_cache.buffer_pipeline = None
    tree_cache.storage_prefetch_retries = None
    tree_cache.window_checkpoint_interval.return_value = 0
    tree_cache.logical_page_size = PAGE
    return tree_cache


def _allocator():
    allocator = MagicMock()
    allocator.pools_share_memory = False
    allocator.has_window_pool = False
    allocator.state_slots = None
    allocator.available_size.return_value = 1_000_000
    allocator.full_available_size.return_value = 1_000_000
    allocator.page_size = PAGE
    allocator.swa_req_ring = False
    allocator.request_slot_reserve.return_value = 0
    allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
        PrefillBudget(allocator, tree_cache, **kwargs)
    )
    return allocator


def _admission(**knobs):
    admission = PhalaAdmission()
    admission.scheduler = SimpleNamespace(
        page_size=PAGE, truncation_align_size=None, waiting_queue=[], tree_cache=None
    )
    for name, value in knobs.items():
        setattr(admission, name, value)
    return admission


class TestPrefillAdderChunkCap(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def _case(self, *, remaining=32768, cap=None, tree_disabled=False):
        """A long prompt mid chunked prefill: one chunk done."""
        tree_cache = _tree_cache()
        tree_cache.disable = tree_disabled
        adder = PrefillAdder(
            page_size=PAGE,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=_allocator(),
            running_batch=MagicMock(reqs=[]),
            new_token_ratio=1.0,
            rem_input_tokens=2 * CHUNK,
            rem_chunk_tokens=CHUNK,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
            waiting_queue_len=1,
        )
        adder.chunked_req_cap = cap
        chunked = _make_req("long-prompt", CHUNK + remaining, prefix_len=CHUNK)
        return adder, chunked

    def test_no_cap_keeps_whole_chunk(self):
        adder, chunked = self._case()
        self.assertIs(adder.add_chunked_req(chunked), chunked)
        self.assertEqual(chunked.extend_end - chunked.prefix_len, CHUNK)
        short = _make_req("short", 1000)
        self.assertEqual(
            adder.add_one_req(short, has_chunked_req=True, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.assertEqual(adder.can_run_list, [chunked])

    def test_cap_admits_only_whole_waiting_reqs(self):
        adder, chunked = self._case(cap=CHUNK - 2048)
        self.assertIs(adder.add_chunked_req(chunked), chunked)
        self.assertEqual(chunked.extend_end - chunked.prefix_len, CHUNK - 2048)
        self.assertEqual(adder.rem_chunk_tokens, 2048)

        short = _make_req("short", 1000)
        self.assertEqual(
            adder.add_one_req(short, has_chunked_req=True, truncation_align_size=None),
            AddReqResult.CONTINUE,
        )
        # Needs truncation, but the continuing request owns the chunk slot.
        longer = _make_req("longer", 5000)
        self.assertEqual(
            adder.add_one_req(longer, has_chunked_req=True, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.assertEqual(adder.can_run_list, [chunked, short])
        self.assertIsNone(adder.new_chunked_req)

    def test_cap_refuses_second_chunked_ignore_eos_req(self):
        adder, chunked = self._case(cap=CHUNK - 2048, tree_disabled=True)
        adder.add_chunked_req(chunked)
        longer = _make_req("longer", 5000)
        longer.sampling_params.ignore_eos = True
        self.assertEqual(
            adder.add_one_req(longer, has_chunked_req=True, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.assertEqual(adder.can_run_list, [chunked])
        self.assertIsNone(adder.new_chunked_req)

    def test_cap_keeps_last_chunk_whole(self):
        adder, chunked = self._case(remaining=7000, cap=CHUNK - 2048)
        self.assertIsNone(adder.add_chunked_req(chunked))
        self.assertEqual(chunked.extend_end - chunked.prefix_len, 7000)


class TestChunkCap(CustomTestCase):
    def _adder(self, waiting_queue_len=1, grid=1):
        return SimpleNamespace(
            waiting_queue_len=waiting_queue_len,
            dllm_config=None,
            kv_shard_granule=None,
            mamba_chunk_grid=grid,
            rem_chunk_tokens=CHUNK,
            rem_total_tokens=1_000_000,
        )

    def test_cap_is_aligned(self):
        # (reserve, truncation_align_size) -> cap
        cases = {
            (2000, None): 6144,  # page-aligned down
            (2048, 4096): 4096,  # truncation-aligned down
            (6144, 4096): None,  # nothing aligned left: no cap
            (8192, None): None,  # the reserve covers the whole chunk: no cap
        }
        for (reserve, align), expected in cases.items():
            with self.subTest(reserve=reserve, truncation_align_size=align):
                admission = _admission(short_reserve=reserve)
                admission.scheduler.truncation_align_size = align
                admission.scheduler.waiting_queue = [_make_req("short", 1)]
                self.assertEqual(admission.chunk_cap(self._adder(), None), expected)

    def test_off_or_nothing_waiting_has_no_cap(self):
        admission = _admission()
        admission.scheduler.waiting_queue = [_make_req("short", 1)]
        self.assertIsNone(admission.chunk_cap(self._adder(), None))
        admission.short_reserve = 2048
        self.assertIsNone(admission.chunk_cap(self._adder(waiting_queue_len=0), None))

    def test_only_a_head_that_may_fit_gets_the_reserve(self):
        admission = _admission(short_reserve=2048)
        queue = admission.scheduler.waiting_queue
        queue[:] = [_make_req("longer", 5000), _make_req("short", 1000)]
        self.assertIsNone(admission.chunk_cap(self._adder(), None))
        # A cached prefix counts toward the fit.
        queue[:] = [_make_req("cached", 6000, prefix_len=5000)]
        self.assertEqual(admission.chunk_cap(self._adder(), None), CHUNK - 2048)

    def test_host_hit_may_fit_reserve(self):
        tier_hit = _make_req("tier-hit", 6000)
        tier_hit.host_hit_length = 5000
        admission = _admission(short_reserve=2048)
        admission.scheduler.waiting_queue = [_make_req("longer", 5000), tier_hit]
        adder = self._adder()
        self.assertIsNone(admission.chunk_cap(adder, None))
        admission.host_hit_margin = 1000
        self.assertEqual(admission.chunk_cap(adder, None), CHUNK - 2048)
        # Its KV must fit beside the chunk with the margin to spare.
        adder.rem_total_tokens = CHUNK + 1000 + 6000
        self.assertIsNone(admission.chunk_cap(adder, None))

    def test_boost_leaves_the_chunk_one_aligned_step(self):
        admission = _admission()
        self.assertEqual(admission.chunk_cap(self._adder(), 16384), PAGE)
        admission.scheduler.truncation_align_size = 256
        self.assertEqual(admission.chunk_cap(self._adder(), 16384), 256)

    def test_cap_lands_on_the_mamba_chunk_grid(self):
        admission = _admission(short_reserve=2000)
        admission.scheduler.waiting_queue = [_make_req("short", 1)]
        # 8192 - 2000 = 6192: on the page grid 6144, on a 4096 chunk grid 4096.
        self.assertEqual(admission.chunk_cap(self._adder(grid=4096), None), 4096)
        self.assertEqual(admission.chunk_cap(self._adder(grid=4096), 16384), 4096)
        admission.short_reserve = 6144
        self.assertIsNone(admission.chunk_cap(self._adder(grid=4096), None))


class TestMidBoost(CustomTestCase):
    def _admission(self, waiting, chunked_left=4 * CHUNK):
        admission = _admission(
            short_reserve=2048,
            mid_boost_chunk=2 * CHUNK,
            mid_boost_wait_s=2.0,
            mid_boost_min_remain=2 * CHUNK,
        )
        queue = IndexedReqList(ListKind.WAITING)
        move(waiting, queue)
        admission.scheduler.waiting_queue = queue
        admission.scheduler.chunked_req = _make_req(
            "long-prompt", CHUNK + chunked_left, prefix_len=CHUNK
        )
        return admission, queue

    def test_waited_mid_size_request_moves_to_the_head(self):
        short, longer, mid = (
            _make_req("short", 1000, wait_since=1.0),
            _make_req("longer", 5 * CHUNK, wait_since=1.0),
            _make_req("mid", 5000, wait_since=1.0),
        )
        admission, queue = self._admission([short, longer, mid])
        self.assertEqual(admission.mid_boost(), 2 * CHUNK)
        self.assertEqual([r.rid for r in queue], ["mid", "short", "longer"])

    def test_no_boost(self):
        import time

        fresh = _make_req("fresh", 5000, wait_since=time.perf_counter())
        admission, queue = self._admission([fresh])
        self.assertIsNone(admission.mid_boost())
        # Near the end of the chunked prompt.
        admission, _ = self._admission(
            [_make_req("mid", 5000, wait_since=1.0)], chunked_left=CHUNK
        )
        self.assertIsNone(admission.mid_boost())
        admission.mid_boost_chunk = 0
        self.assertIsNone(admission.mid_boost())

    def test_boost_limit_leaves_the_chunk_one_grid_step(self):
        # A 16384 boost chunk with a 4096 chunk grid admits up to 12288 whole.
        fits = _make_req("fits", 12288, wait_since=1.0)
        over = _make_req("over", 12289, wait_since=1.0)
        with patch(
            "sglang.srt.managers.scheduler_components.phala_admission."
            "mamba_prefill_chunk_grid",
            return_value=4096,
        ):
            admission, queue = self._admission([over, fits])
            self.assertEqual(admission.mid_boost(), 2 * CHUNK)
            self.assertEqual([r.rid for r in queue], ["fits", "over"])
            admission, _ = self._admission([over])
            self.assertIsNone(admission.mid_boost())
        # On the page grid alone the limit is 16384 - 64.
        admission, _ = self._admission([over])
        self.assertEqual(admission.mid_boost(), 2 * CHUNK)


class _BatchBuilt(Exception):
    pass


class TestSchedulerPass(CustomTestCase):
    """The knobs through Scheduler._get_new_batch_prefill_raw with a real PrefillAdder."""

    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def _scheduler(self, chunked_req, waiting):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([chunked_req], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.policy = Mock(
            _bounded_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
        )
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.policy.prefill_token_budget.return_value = None
        s.policy.can_join_continuing_chunk.return_value = True
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = CHUNK
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.page_size = PAGE
        s.tree_cache = _tree_cache()
        s.token_to_kv_pool_allocator = _allocator()
        s.new_token_ratio_tracker = SimpleNamespace(current=1.0)
        s.max_prefill_tokens = 4 * CHUNK
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 100
        s.dllm_config = None
        s.enable_lora = False
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.get_num_allocatable_reqs = lambda *args, **kwargs: 100
        s.req_to_token_pool = SimpleNamespace()
        s.model_config = None
        s.spec_algorithm = None
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def _prefill(self, waiting, **knobs):
        chunked = _make_req("long-prompt", 5 * CHUNK, prefix_len=CHUNK)
        s = self._scheduler(chunked, waiting)
        s.phala_admission = PhalaAdmission()
        s.phala_admission.scheduler = s
        for name, value in knobs.items():
            setattr(s.phala_admission, name, value)
        built = []

        def capture(can_run_list, *args, **kwargs):
            built.extend((r.rid, r.extend_len) for r in can_run_list)
            raise _BatchBuilt

        with (
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            self.assertRaises(_BatchBuilt),
        ):
            s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))
        return s, built

    def test_reserve_off_keeps_whole_chunk(self):
        short = _make_req("short", 1000)
        s, built = self._prefill([short])
        self.assertEqual(built, [("long-prompt", CHUNK)])
        self.assertEqual(list(s.waiting_queue), [short])

    def test_short_waiting_req_joins_with_reserve(self):
        short, longer = _make_req("short", 1000), _make_req("longer", 5000)
        s, built = self._prefill([short, longer], short_reserve=2048)
        self.assertEqual(built, [("long-prompt", CHUNK - 2048), ("short", 1000)])
        self.assertEqual(list(s.waiting_queue), [longer])

    def test_short_behind_long_head_keeps_whole_chunk(self):
        longer, short = _make_req("longer", 5000), _make_req("short", 1000)
        s, built = self._prefill([longer, short], short_reserve=2048)
        self.assertEqual(built, [("long-prompt", CHUNK)])
        self.assertEqual(list(s.waiting_queue), [longer, short])

    def test_mid_size_request_overtakes_chunked_prefill(self):
        longer = _make_req("longer", 5 * CHUNK, wait_since=1.0)
        mid = _make_req("mid", 5000, wait_since=1.0)
        s, built = self._prefill(
            [longer, mid],
            short_reserve=2048,
            mid_boost_chunk=CHUNK,
            mid_boost_wait_s=2.0,
            mid_boost_min_remain=2 * CHUNK,
        )
        self.assertEqual(built, [("long-prompt", PAGE), ("mid", 5000)])
        self.assertEqual(list(s.waiting_queue), [longer])

    def test_kv_refusal_skips_to_the_next_request(self):
        refused, short = _make_req("refused", 1500), _make_req("short", 1000)
        add_one_req = PrefillAdder.add_one_req

        def add(adder, req, **kwargs):
            if req is refused:
                return AddReqResult.NO_TOKEN
            return add_one_req(adder, req, **kwargs)

        with patch.object(PrefillAdder, "add_one_req", add):
            _, built = self._prefill([refused, short], short_reserve=2048)
            self.assertEqual(built, [("long-prompt", CHUNK - 2048)])
            self.assertIsNone(refused.admission_refused_at)
            s, built = self._prefill(
                [refused, short], short_reserve=2048, skip_no_token_s=30.0
            )
        self.assertEqual(built, [("long-prompt", CHUNK - 2048), ("short", 1000)])
        self.assertEqual(list(s.waiting_queue), [refused])
        self.assertIsNotNone(refused.admission_refused_at)


class TestSkipKvRefusal(CustomTestCase):
    def test_refused_request_is_skipped_for_a_while(self):
        admission = _admission(skip_no_token_s=30.0)
        req = SimpleNamespace(admission_refused_at=None)
        adder = SimpleNamespace(can_run_list=[])
        with patch(
            "sglang.srt.managers.scheduler_components.phala_admission.time.perf_counter"
        ) as clock:
            for now, skipped in ((100.0, True), (130.0, True), (130.5, False)):
                clock.return_value = now
                self.assertEqual(admission.skip_kv_refusal(req, adder), skipped)

    def test_partly_admitted_or_off_is_not_skipped(self):
        admission = _admission(skip_no_token_s=30.0)
        req = SimpleNamespace(admission_refused_at=None)
        self.assertFalse(
            admission.skip_kv_refusal(req, SimpleNamespace(can_run_list=[req]))
        )
        admission.skip_no_token_s = 0.0
        self.assertFalse(
            admission.skip_kv_refusal(req, SimpleNamespace(can_run_list=[]))
        )


class TestEnv(CustomTestCase):
    def test_env_and_rank_guard(self):
        with (
            envs.SGLANG_CHUNKED_PREFILL_SHORT_RESERVE.override(6144),
            envs.SGLANG_ADMISSION_SKIP_NO_TOKEN_S.override(30.0),
            patch(
                "sglang.srt.managers.scheduler_components.phala_admission.get_parallel"
            ) as parallel,
        ):
            parallel.return_value = SimpleNamespace(tp_size=1, pp_size=1)
            admission = PhalaAdmission(Mock())
            self.assertEqual(admission.short_reserve, 6144)
            self.assertEqual(admission.skip_no_token_s, 30.0)
            parallel.return_value = SimpleNamespace(tp_size=2, pp_size=1)
            with self.assertRaises(ValueError):
                PhalaAdmission(Mock())


if __name__ == "__main__":
    unittest.main()
