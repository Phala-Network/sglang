"""What each prefill graph bucket of the CUDA DeepSeek V4 backend keeps alive."""

import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DSV4AttnMetadata,
    DSV4Metadata,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.models.deepseek_v4 import MQALayer
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

HEADS, HEAD_DIM = 64, 8


def _core(rows: int) -> DSV4AttnMetadata:
    core = DSV4AttnMetadata(
        page_size=256,
        page_table=torch.zeros(rows, 4, dtype=torch.int32),
        raw_out_loc=torch.arange(rows),
        cuda_int32_kwargs={},
        seq_lens_casual=torch.arange(rows, dtype=torch.int32),
        positions_casual=torch.arange(rows, dtype=torch.int32),
        swa_page_indices=torch.zeros(rows, 128, dtype=torch.int32),
        swa_topk_lengths=torch.ones(rows, dtype=torch.int32),
        index_topk=512,
        present_ratios=(),
        swa_out_cache_loc=torch.zeros(rows, dtype=torch.int32),
    )
    core.c4_sparse_topk_lengths = None
    core.c0_flashmla_metadata = object()
    core.c4_flashmla_metadata = core.c128_flashmla_metadata = None
    return core


def _backend() -> DeepseekV4AttnBackend:
    ratios = [0]
    pool = DeepSeekV4TokenToKVPool(
        max_num_reqs=2,
        swa_size=1024,
        c4_size=0,
        c128_size=0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=256,
        swa_page_size=256,
        dtype=torch.float8_e4m3fn,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=len(ratios),
        device="cpu",
        enable_memory_saver=False,
        compression_ratios=ratios,
        full_size=1024,
    )
    backend = DeepseekV4AttnBackend(
        SimpleNamespace(
            device="cpu",
            dtype=torch.bfloat16,
            page_size=256,
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros(2, 1024, dtype=torch.int32), row_width=1024
            ),
            hisparse_coordinator=None,
            is_draft_worker=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            model_config=SimpleNamespace(
                head_dim=512,
                v_head_dim=512,
                context_len=1024,
                hf_text_config=SimpleNamespace(
                    model_type="deepseek_v41", index_n_heads=32
                ),
            ),
        )
    )

    def build(batch, *, max_seq_len_override, use_prefill_cuda_graph):
        metadata = DSV4Metadata(_core(batch.rows), indexer_metadata=None)
        metadata.low_ratio_k_slots = {1: torch.zeros(1024, dtype=torch.int64)}
        metadata.low_ratio_index_plans = {}
        return metadata

    # The page and index planners need CUDA kernels.
    backend._build_forward_metadata = build
    backend._prefill_graph_context_width = lambda batch: 1024
    return backend


def _padded_q(backend, rows: int) -> torch.Tensor:
    x = torch.zeros(rows, 2, dtype=torch.bfloat16)
    layer = SimpleNamespace(head_dim=HEAD_DIM)
    with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
        return MQALayer._zero_padded_q(layer, x, HEADS, backend)


def _capture(backend, rows: int):
    batch = SimpleNamespace(rows=rows)
    metadata = backend.init_forward_metadata_for_breakable_cuda_graph_capture(batch)
    return metadata, _padded_q(backend, rows)


def _replay(backend, metadata, rows: int) -> None:
    backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
        metadata, SimpleNamespace(rows=rows)
    )


class TestPrefillGraphBucketMemory(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(page_size=256)
        override.install()
        self.addCleanup(override.restore)

    def test_buckets_share_the_largest_padded_query_buffer(self):
        backend = _backend()
        captured = [_capture(backend, rows) for rows in (32, 16, 4)]
        pointers = {q.data_ptr() for _, q in captured}
        self.assertEqual(len(pointers), 1)
        self.assertEqual([q.shape[0] for _, q in captured], [32, 16, 4])
        # A replay reads the captured address, whichever bucket ran before it.
        for (metadata, q), rows in zip(captured, (32, 16, 4)):
            _replay(backend, metadata, rows)
            self.assertEqual(_padded_q(backend, rows).data_ptr(), q.data_ptr())

    def test_a_larger_later_capture_keeps_the_captured_buffer(self):
        backend = _backend()
        small, small_q = _capture(backend, 4)
        small.q_pad_captured = True
        large, large_q = _capture(backend, 16)
        self.assertNotEqual(small_q.data_ptr(), large_q.data_ptr())
        self.assertEqual(small.q_pad_buffer.data_ptr(), small_q.data_ptr())
        self.assertEqual(large.q_pad_buffer.shape[0], 16)

    def test_only_the_last_bucket_holds_replay_tensors(self):
        backend = _backend()
        first, _ = _capture(backend, 32)
        second, _ = _capture(backend, 16)
        self.assertIsNone(first.core_attn_metadata.page_table)

        _replay(backend, first, 32)
        first.sparse_prefill_cache = SimpleNamespace(rows=torch.zeros(32))
        core = first.core_attn_metadata
        held = [
            weakref.ref(t)
            for t in (
                core.page_table,
                core.swa_page_indices,
                first.low_ratio_k_slots[1],
                first.sparse_prefill_cache.rows,
            )
        ]
        address_stable = core.swa_out_cache_loc, core.raw_out_loc

        _replay(backend, second, 16)
        self.assertEqual([ref() for ref in held], [None] * len(held))
        self.assertIs(core.swa_out_cache_loc, address_stable[0])
        self.assertIs(core.raw_out_loc, address_stable[1])
        self.assertEqual(second.core_attn_metadata.page_table.shape[0], 16)

        _replay(backend, first, 32)
        self.assertEqual(core.page_table.shape[0], 32)
        self.assertIs(backend.forward_metadata, first)


if __name__ == "__main__":
    unittest.main()
