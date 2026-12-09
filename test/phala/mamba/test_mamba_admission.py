"""Mamba state slots at prefill admission: a request that would find none is
refused and stays queued (a static pool's pre-match gate, a copy-on-write that
finds no slot), and a hybrid SSM pass retries admission."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import Req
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
from sglang.srt.mem_cache.allocation import alloc_req_slots
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MambaCowAllocError
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.streaming_session import SessionSlot
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    node_device_lock_ref,
)


class _Req:
    owner_list = None
    pp_linker_verdict_pending = False

    def __init__(self, rid, cow_fails=False):
        self.rid = rid
        self.cow_fails = cow_fails
        self.origin_input_ids = [0] * 4
        self.output_ids = []
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.num_matched_prefix_tokens = 0
        self.prefix_len = 0
        self.arrival_processed_tokens = 0
        self.admission_refused_at = None
        self.cache_request_handle = None
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv = SimpleNamespace(holds_kv=False)
        self.session = None
        self.beam_group = None
        self.token_indices_to_pool = None
        self.input_embeds = None
        self.bidir_prefix_len = -1

    @property
    def seqlen(self):
        return len(self.origin_input_ids)

    def init_next_round_input(self, tree_cache=None, **_):
        if self.cow_fails:
            raise MambaCowAllocError("Can not alloc mamba cache")


class _Adder(PrefillAdder):
    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = 0
        self.running_batch = kwargs.get("running_batch", args[3] if args else None)

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _BatchBuilt(Exception):
    pass


def _scheduler(waiting, *, hybrid_ssm=True):
    s = Scheduler.__new__(Scheduler)
    s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
    s.enable_priority_preemption = False
    s.is_hybrid_swa = False
    s.is_hybrid_ssm = hybrid_ssm
    s.waiting_queue = IndexedReqList(ListKind.WAITING)
    move(waiting, s.waiting_queue)
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.min_free_slots_delayer = None
    s.invariant_checker = Mock()
    s.policy = Mock(
        _bounded_active=False,
        calc_priority=lambda waiting, *args, **kwargs: list(waiting),
        admission_candidates=lambda waiting: iter(waiting),
    )
    s.policy.shortest_prefill_chunk_limit.return_value = None
    s.policy.prefill_token_budget.return_value = None
    s.processed_tokens_counter = 0
    s.chunked_prefill_size = 8192
    s.dynamic_chunk_sizer = None
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
    )
    s.get_prefill_adder_class = lambda: _Adder
    s.page_size = 1
    s.tree_cache = SimpleNamespace(
        buffer_pipeline=None,
        storage_prefetch_retries=None,
        supports_mamba=lambda: True,
    )
    s.token_to_kv_pool_allocator = SimpleNamespace(
        state_slots=None, pools_share_memory=False
    )
    s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
    s.max_prefill_tokens = 1 << 20
    s.is_mixed_chunk = False
    s.priority_scheduling_preemption_threshold = 0
    s.max_prefill_bs = 0
    s.max_running_requests = 8
    s.dllm_config = None
    s.enable_lora = False
    s.disagg_prefill_bootstrap_queue = None
    s.disagg_prefill_transfer_queue = []
    s.enable_hicache_storage = False
    s.enable_lmcache = False
    s.enable_unified_cache_external_linker = False
    s.truncation_align_size = None
    s.model_config = None
    s.spec_algorithm = None
    s.req_to_token_pool = SimpleNamespace(available_size=lambda: 8)
    s.beam_coordinator = SimpleNamespace(
        pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
    )
    s.running_reqs = KeyedReqList(ListKind.DECODING)
    s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
    s.prefill_admission_no_token = False
    return s


def _run(s, running_batch):
    """One prefill admission pass: the admitted rids, or None without a batch."""

    def capture(can_run_list, *args, **kwargs):
        raise _BatchBuilt([r.rid for r in can_run_list])

    with (
        get_context().override_server_args(pp_max_micro_batch_size=8),
        patch.object(ScheduleBatch, "init_new", side_effect=capture),
        patch("sglang.srt.managers.scheduler.set_time_batch"),
    ):
        try:
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        except _BatchBuilt as built:
            return built.args[0]
    return None


class TestCowRefusal(CustomTestCase):
    def _scheduler(self, waiting, **kwargs):
        s = _scheduler(waiting, **kwargs)
        s._drop_unadmitted_match = Mock()
        return s

    def test_cow_refusal_keeps_the_request_queued(self):
        ok, refused, after = _Req("ok"), _Req("refused", cow_fails=True), _Req("after")
        s = self._scheduler([ok, refused, after])
        self.assertEqual(_run(s, ScheduleBatch(reqs=[])), ["ok"])
        self.assertEqual([r.rid for r in s.waiting_queue], ["refused", "after"])
        s._drop_unadmitted_match.assert_called_once_with(refused)
        self.assertTrue(s.prefill_admission_no_token)

    def test_skip_no_token_passes_over_a_cow_refusal(self):
        # qwen38 sets SGLANG_ADMISSION_SKIP_NO_TOKEN_S=30.
        refused, after = _Req("refused", cow_fails=True), _Req("after")
        s = self._scheduler([refused, after])
        s.phala_admission = PhalaAdmission()
        s.phala_admission.skip_no_token_s = 30
        self.assertEqual(_run(s, ScheduleBatch(reqs=[])), ["after"])
        self.assertEqual([r.rid for r in s.waiting_queue], ["refused"])
        s._drop_unadmitted_match.assert_called_once_with(refused)
        self.assertIsNotNone(refused.admission_refused_at)
        self.assertFalse(s.prefill_admission_no_token)

    def test_hybrid_ssm_retries_after_a_refusal(self):
        for hybrid_ssm, admitted in ((True, ["waiting"]), (False, None)):
            with self.subTest(hybrid_ssm=hybrid_ssm):
                running = ScheduleBatch(reqs=[_Req("running")])
                running.batch_is_full = True
                s = self._scheduler([_Req("waiting")], hybrid_ssm=hybrid_ssm)
                self.assertEqual(_run(s, running), admitted)


def _req(rid, tokens):
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=4),
    )


class TestStaticMambaPool(CustomTestCase):
    """A real UnifiedRadixCache on a static HybridReqToTokenPool: by default 4
    Mamba slots, 3 held by running requests and 1 by a cached state."""

    def setUp(self):
        self._build()

    def _build(self, *, extra_buffer=False, slots=4, running=3):
        page = 64 if extra_buffer else 1
        cfg = CacheConfig(
            components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=extra_buffer,
            mamba_cache_size=slots,
            page_size=page,
            kv_size=2048,
            max_num_reqs=10,
            max_context_len=512,
            num_layers=2,
            full_attention_layer_ids=(0,),
        )
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            self.cache, self.allocator, self.pool = build_fixture(cfg)
        self.storage = kv_storage_of(self.pool, self.allocator)
        self.running = [
            _req(f"r{i}", range(100 * i, 100 * i + 8)) for i in range(1, running + 1)
        ]
        self._acquire(self.running)
        cached_state = self.pool.state.slots.alloc(1)
        self.prefix = list(range(500, 500 + max(16, page)))
        self.node = self.cache.insert(
            InsertParams(
                key=RadixKey(array("q", self.prefix)),
                value=self.allocator.alloc(len(self.prefix)),
                mamba_value=cached_state,
            )
        ).last_device_node

    def _acquire(self, reqs):
        return alloc_req_slots(self.storage, self.pool.state, reqs, self.cache)

    def free_slots(self):
        return self.pool.mamba_allocator.available_size()

    def lock_ref(self):
        return node_device_lock_ref(self.cache, self.node, ComponentType.MAMBA)

    def _scheduler(self, waiting):
        s = _scheduler(waiting)
        s.tree_cache = self.cache
        s.req_to_token_pool = self.pool
        s.token_to_kv_pool_allocator = self.allocator
        s.get_prefill_adder_class = lambda: PrefillAdder
        return s

    def test_locked_states_leave_the_request_queued(self):
        # The cached state is locked, as by a pending write-through backup.
        lock = self.cache.inc_lock_ref(self.node)
        waiting = _req("waiting", range(900, 908))
        s = self._scheduler([waiting])
        running = ScheduleBatch(reqs=self.running)
        for _ in range(3):
            self.assertIsNone(_run(s, running))
            self.assertEqual(list(s.waiting_queue), [waiting])
            self.assertTrue(s.prefill_admission_no_token)
            self.assertEqual(self.free_slots(), 0)
            self.assertFalse(waiting.kv.holds_mamba)
        # Acked: the state is evictable again, and the next pass takes its slot.
        self.cache.dec_lock_ref(self.node, lock.to_dec_params())
        self.assertEqual(_run(s, running), ["waiting"])
        self._acquire([waiting])
        self.assertTrue(waiting.kv.holds_mamba)

    def test_admitted_requests_share_the_free_slots(self):
        self.cache.inc_lock_ref(self.node)
        for req in self.running[1:]:
            self.storage.release_state_slot(req)
        self.assertEqual(self.free_slots(), 2)
        waiting = [_req(f"w{i}", range(900 + 10 * i, 908 + 10 * i)) for i in range(3)]
        s = self._scheduler(waiting)
        admitted = _run(s, ScheduleBatch(reqs=self.running[:1]))
        self.assertEqual(admitted, ["w0", "w1"])
        self.assertEqual(list(s.waiting_queue), waiting[2:])
        self._acquire(waiting[:2])
        self.assertEqual(self.free_slots(), 0)

    def test_tracking_slots_are_counted(self):
        # With the extra buffer a request takes its state and T tracking slots.
        self._build(extra_buffer=True, slots=8, running=1)
        per_req = 1 + self.pool.mamba_initial_tracking_slots
        self.assertGreater(per_req, 1)
        self.cache.inc_lock_ref(self.node)
        self.assertEqual(self.free_slots(), 8 - per_req - 1)
        self.assertLess(self.free_slots(), 2 * per_req)
        waiting = [_req(f"w{i}", range(900 + 10 * i, 908 + 10 * i)) for i in range(2)]
        s = self._scheduler(waiting)
        self.assertEqual(_run(s, ScheduleBatch(reqs=self.running)), ["w0"])
        self.assertEqual(list(s.waiting_queue), waiting[1:])
        self._acquire(waiting[:1])

    def test_a_resuming_session_turn_borrows_its_record_slots(self):
        # An idle session record holds the slot a running request freed; the
        # cached state is locked, so the pool has no slot to give.
        record = self.running.pop()
        tokens = list(record.origin_input_ids)
        self.pool.write(
            (record.kv.req_pool_idx, slice(0, len(tokens))),
            self.allocator.alloc(len(tokens)),
        )
        record.kv.kv_committed_len = record.kv.kv_allocated_len = len(tokens)
        record.kv.cache_protected_len = 0
        self.cache.session.slots["s"] = SessionSlot(kv=record.kv)
        self.cache.inc_lock_ref(self.node)
        self.assertEqual(self.free_slots(), 0)
        turn = _req("turn", tokens + [7, 7, 7, 7])
        turn.session = SimpleNamespace(session_id="s", streaming=True)
        s = self._scheduler([turn])
        self.assertEqual(_run(s, ScheduleBatch(reqs=self.running)), ["turn"])
        self.assertIs(turn.kv, record.kv)
        self.assertEqual(turn.prefix_len, len(tokens))

    def test_cow_refusals_leave_locks_and_slots_unchanged(self):
        req = _req("cow", self.prefix + [1, 2, 3, 4])
        key = array("q", req.origin_input_ids)
        for _ in range(3):
            with self.assertRaises(MambaCowAllocError):
                match_kv_cache(req, self.cache, key, cow_mamba=True)
            self.assertEqual(self.lock_ref(), 0)
            self.assertEqual(self.free_slots(), 0)
            self.assertFalse(req.kv.holds_mamba)
        # A running request finishes: its slot serves the copy.
        self.storage.release_state_slot(self.running.pop())
        match = match_kv_cache(req, self.cache, key, cow_mamba=True)
        self.assertEqual(match.device_prefix_len, len(self.prefix))
        self.assertTrue(req.kv.holds_mamba)
        self.assertIsNotNone(req.kv.mamba_cow_src_index)
        self.assertEqual(self.free_slots(), 0)
        self.assertEqual(self.lock_ref(), 0)


if __name__ == "__main__":
    unittest.main()
