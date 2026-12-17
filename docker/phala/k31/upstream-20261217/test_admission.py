"""Exercise the scheduler loop with separate state slots and Mooncake-style L3."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.managers import scheduler
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent


class Admitted(Exception):
    """Stop after queue transfer, before GPU batch construction."""


class Slots:
    def __init__(self):
        self.free = [7]
        self.groups = 0
        self.pins = 0

    def alloc_group_begin(self, count):
        assert count == 1 and self.groups == 0
        self.groups += 1

    def alloc_group_end(self):
        self.groups -= 1

    def take_state_slots(self, pool, count):
        assert self.groups == 1 and count == 1
        return [self.free.pop()] if self.free else None

    def release_state_slot(self, req):
        self.free.append(req.kv.mamba_pool_idx)
        req.kv.mamba_pool_idx = None

    def inc_lock_ref(self, node):
        self.pins += 1
        return SimpleNamespace(to_dec_params=lambda: node)

    def dec_lock_ref(self, node, receipt):
        assert receipt == node
        self.pins -= 1


class Waiting(list):
    def reorder(self, order):
        self[:] = order


@pytest.fixture
def admission(monkeypatch):
    slots = Slots()
    cache = Mock(buffer_pipeline=None, storage_prefetch_retries=None)
    cache.inc_lock_ref = slots.inc_lock_ref
    cache.dec_lock_ref = slots.dec_lock_ref
    cache.supports_mamba.return_value = True
    cache.check_prefetch_progress.return_value = True
    cache.pop_prefetch_loaded_span.return_value = (0, 0)
    component = object.__new__(MambaComponent)
    component.cache = cache
    component.tree_core = Mock()
    component.tree_core.get_component_device_value.return_value = 19
    component._state = lambda: (slots, None)
    req = Mock(kv=ReqKvInfo(), session=None, beam_group=None, input_embeds=None,
               bidir_prefix_len=-1)

    def match(tree, *, defer_cow_slot):
        assert tree is cache and not defer_cow_slot
        component.finalize_match_result_in_cache(
            SimpleNamespace(req=req, cow_mamba=True, defer_cow_slot=defer_cow_slot),
            SimpleNamespace(best_match_node=5),
        )

    req.init_next_round_input = match
    batch = Mock(reqs=[object()], batch_is_full=False)
    batch.is_empty.return_value = False
    adder = Mock(can_run_list=[], counted_reqs=[], chunked_req_waits=False,
                 preempt_list=[], new_chunked_req=None)
    adder.memory_budget.has_state_slots = False
    adder.should_defer.return_value = False
    adder.batch_is_full_after_rejection.return_value = True
    state = SimpleNamespace(kv_available=True, slots=slots, req=req, cache=cache)

    def admit(candidate, **kwargs):
        if not state.kv_available:
            return scheduler.AddReqResult.NO_TOKEN
        adder.can_run_list.append(candidate)
        return scheduler.AddReqResult.CONTINUE

    adder.add_one_req.side_effect = admit
    engine = object.__new__(scheduler.Scheduler)
    engine.__dict__.update(
        chunked_reqs=[], waiting_queue=Waiting([req]), grammar_manager=Mock(),
        enable_priority_preemption=False, is_hybrid_swa=False, is_hybrid_ssm=True,
        tree_cache=cache, min_free_slots_delayer=None, schedule_planner=Mock(),
        disagg_prefill_bootstrap_queue=None, processed_tokens_counter=0,
        chunked_prefill_size=8192, max_prefill_tokens=8192, is_mixed_chunk=False,
        tp_worker=Mock(), page_size=64, new_token_ratio_tracker=Mock(),
        priority_scheduling_preemption_threshold=0, max_prefill_bs=16, dllm_config=None,
        disagg_prefill_transfer_queue=[], enable_lora=False, enable_hicache_storage=True,
        mamba_truncation_align_size=None, truncation_align_size=None,
        token_to_kv_pool_allocator=SimpleNamespace(state_slots=slots),
        req_to_token_pool=Mock(), prefill_launched_reqs=[], invariant_checker=Mock(),
        get_num_allocatable_reqs=lambda *args, **kwargs: 15,
        get_max_running_requests=lambda: 16, get_prefill_adder_class=lambda: lambda *a, **k: adder,
        _ack_waiting_health_checks=Mock(), _maybe_log_schedule_decision=Mock(),
        _prefetch_after_device_hit_loss=lambda req: False,
    )
    engine.grammar_manager.has_waiting_grammars.return_value = False
    engine.schedule_planner.bounded_lpm_active = False
    engine.schedule_planner.calc_priority.return_value = [req]
    monkeypatch.setattr(scheduler, "shares_memory", lambda allocator: False)
    monkeypatch.setattr(scheduler, "kv_storage_of", lambda *args: slots)
    monkeypatch.setattr(scheduler, "get_schedule", lambda: SimpleNamespace(prefill_max_requests=None))

    def launch(requests, destination):
        assert requests == [req] and destination is engine.prefill_launched_reqs
        engine.waiting_queue.remove(req)
        destination.append(req)
        raise Admitted

    monkeypatch.setattr(scheduler, "move", launch)
    state.waiting = engine.waiting_queue
    state.step = lambda: engine._get_new_batch_prefill_raw(None, batch)
    return state


def test_kv_refusal_retries_and_admits(admission):
    admission.kv_available = False
    for _ in range(2):
        admission.step()
        assert admission.waiting == [admission.req]
        assert admission.slots.free == [7]
        assert admission.req.kv.mamba_cow_src_index is None
        assert admission.slots.groups == admission.slots.pins == 0
    admission.kv_available = True
    with pytest.raises(Admitted):
        admission.step()
    assert not admission.waiting
    assert admission.req.kv.mamba_pool_idx == 7


def test_cow_exhaustion_queues_then_recovers(admission):
    admission.slots.free.clear()
    admission.step()
    admission.cache.evict_for_alloc.assert_called_once()
    assert admission.waiting == [admission.req]
    assert admission.slots.groups == admission.slots.pins == 0
    admission.slots.free.append(9)
    with pytest.raises(Admitted):
        admission.step()
    assert admission.req.kv.mamba_pool_idx == 9
    assert admission.req.kv.mamba_cow_src_index == 19
    assert admission.slots.groups == admission.slots.pins == 0


def test_session_keeps_its_slot_on_refusal(admission):
    admission.req.session = object()
    admission.req.kv.mamba_pool_idx = 11
    admission.kv_available = False
    admission.step()
    assert admission.req.kv.mamba_pool_idx == 11
    assert admission.slots.free == [7]
    assert admission.slots.groups == admission.slots.pins == 0
