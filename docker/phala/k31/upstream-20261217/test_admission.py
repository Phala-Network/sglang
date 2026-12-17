from types import SimpleNamespace

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder


def test_refused_deferred_cow_can_retry_on_idle_scheduler():
    req = SimpleNamespace(kv=SimpleNamespace(
        mamba_cow_src_index=42, mamba_needs_clear=True, holds_mamba=False
    ))
    adder = object.__new__(PrefillAdder)
    adder.can_run_list = []
    adder.running_batch = SimpleNamespace(is_empty=lambda: True)
    Scheduler._drop_unadmitted_match(object.__new__(Scheduler), req)
    assert req.kv.mamba_cow_src_index is None
    assert not req.kv.mamba_needs_clear
    assert not adder.batch_is_full_after_rejection(req)
    adder.can_run_list.append(req)
    assert adder.batch_is_full_after_rejection(req)
