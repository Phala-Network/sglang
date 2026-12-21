import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.speculative.dspark_components import dspark_kv_inject
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _ring_marks(*, resets, token_indices=None, mrope=False):
    """Places and injects a three-request prefill; returns the marks it leaves."""
    marks = torch.full((8,), -1, dtype=torch.int64)
    pool = SimpleNamespace(
        swa_valid_from=marks,
        set_swa_valid_from=lambda slots, valid_from: marks.index_copy_(
            0, slots, valid_from
        ),
    )
    spaces = {
        kind: IdSpace(key=kind, write=lambda ids: ids)
        for kind in (IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW)
    }
    runner_ids = SimpleNamespace(space=spaces.get)
    req_pool_indices = torch.tensor([5, 2, 7])
    seq_lens = torch.tensor([2, 514, 258])
    runner_ids.own_plan = lambda batch: IterationIds(
        source=runner_ids,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        write_virtual=batch.out_cache_loc,
    )
    injector = TargetHiddenKvInjector(
        draft_model=SimpleNamespace(
            write_target_hidden_kv=lambda **kwargs: None, is_mrope_enabled=mrope
        ),
        draft_model_runner=SimpleNamespace(
            token_to_kv_pool=pool, runner_ids=runner_ids
        ),
        model_runner=SimpleNamespace(
            device=torch.device("cpu"),
            prefill_attention_backend_str="dsv4",
            runner_ids=runner_ids,
        ),
        device=torch.device("cpu"),
        verify_num_draft_tokens=3,
        block_pos_offsets=torch.arange(3),
    )
    placement = injector.place_prefill(
        SimpleNamespace(
            extend_lens=[2, 2, 2],
            prefix_lens=[0, 512, 256],
            out_cache_loc=torch.arange(6),
            req_pool_indices=req_pool_indices,
            encoder_swa_reset=resets,
            seq_lens_cpu=seq_lens,
        )
    )
    # The target forward runs here. Under Confidential Computing a host copy
    # queued after it blocks until the whole forward has run.
    with patch.object(
        dspark_kv_inject, "async_h2d", side_effect=AssertionError("late host copy")
    ):
        injector.inject_prefill(
            placement,
            req_pool_indices=req_pool_indices,
            target_hidden=torch.ones(6 if token_indices is None else 2, 4),
            token_indices=token_indices,
            target_hidden_is_projected=False,
        )
    return {i: mark for i, mark in enumerate(marks.tolist()) if mark >= 0}


class TestDsparkPrefillPlacement(CustomTestCase):
    def test_packed_lengths_place_the_same_tokens(self):
        """The one-launch form carries both length lists; swapping or misaligning
        them would write the draft's KV at other positions."""
        with (
            patch.object(
                dspark_kv_inject,
                "ints_by_kernel",
                side_effect=lambda ints, *, dtype, **_: torch.tensor(ints, dtype=dtype),
            ),
            patch.object(
                dspark_kv_inject,
                "compute_position",
                wraps=dspark_kv_inject.compute_position,
            ) as placed,
            patch.object(
                dspark_kv_inject.ForwardBatch,
                "extend_mrope_positions_cpu",
                return_value=torch.zeros(3, 6),
            ) as host_mrope,
        ):
            # A multimodal draft's positions still take the host copy.
            _ring_marks(resets=None, mrope=True)
        host_mrope.assert_called_once()
        _, prefix_lens, extend_lens, _ = placed.call_args.args
        self.assertEqual(prefix_lens.tolist(), [0, 512, 256])
        self.assertEqual(extend_lens.tolist(), [2, 2, 2])

    def test_new_requests_are_marked_without_a_late_host_copy(self):
        self.assertEqual(_ring_marks(resets=[True, False, True]), {5: 0, 7: 256})

    def test_token_selection_keeps_every_mark(self):
        # The selected tokens are per token; the marks are per request.
        marks = _ring_marks(
            resets=[True, False, True], token_indices=torch.tensor([1, 5])
        )
        self.assertEqual(marks, {5: 0, 7: 256})

    def test_continued_requests_keep_their_marks(self):
        self.assertEqual(_ring_marks(resets=[False] * 3), {})


if __name__ == "__main__":
    unittest.main()
