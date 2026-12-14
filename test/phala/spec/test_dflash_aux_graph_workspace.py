"""DFLASH aux CUDA graphs: dropped once the fused KV workspace moves, captured on a private stream."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

HIDDEN, KV_HEADS, HEAD_DIM = 256, 2, 64


def _layer():
    kv_size = KV_HEADS * HEAD_DIM
    rope = SimpleNamespace(rotary_dim=HEAD_DIM, is_neox_style=True)
    return SimpleNamespace(
        self_attn=SimpleNamespace(
            num_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            rotary_emb=rope,
            q_size=kv_size,
            kv_size=kv_size,
            qkv_proj=SimpleNamespace(
                weight=torch.randn(3 * kv_size, HIDDEN, device="cuda").bfloat16()
            ),
            k_norm=SimpleNamespace(
                weight=torch.ones(HEAD_DIM, device="cuda").bfloat16(),
                variance_epsilon=1e-6,
            ),
        )
    )


class TestAuxGraphWorkspace(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_generation_moves_only_when_workspace_grows(self):
        from sglang.kernels.ops.speculative.fused_kv_materialize import (
            FusedKVMaterializeHelper,
        )

        rope = SimpleNamespace(
            rotary_dim=HEAD_DIM,
            is_neox_style=True,
            cos_sin_cache=torch.randn(1024, HEAD_DIM, device="cuda"),
        )
        helper = FusedKVMaterializeHelper(
            [_layer(), _layer()], rope, KV_HEADS, HEAD_DIM, torch.device("cuda"), 1024
        )

        def materialize(rows):
            hidden = torch.randn(rows, HIDDEN, device="cuda").bfloat16()
            positions = torch.arange(rows, device="cuda")
            helper.materialize(hidden, positions, lambda *_: None)
            return helper.generation

        start = materialize(8)
        self.assertEqual(materialize(4), start)
        self.assertGreater(materialize(64), start)

    def test_stale_graphs_dropped(self):
        helper = SimpleNamespace(generation=0)
        worker = SimpleNamespace(
            _fused_kv_helper=helper, _aux_graphs={}, _aux_graphs_epoch=None
        )
        drop = lambda: DFlashWorkerV2._drop_stale_aux_graphs(worker)

        drop()
        worker._aux_graphs["rows=8"] = object()
        drop()
        self.assertIn("rows=8", worker._aux_graphs)

        helper.generation += 1
        drop()
        self.assertEqual(worker._aux_graphs, {})

        worker._aux_graphs["rows=8"] = object()
        worker._fused_kv_helper = None
        drop()
        self.assertEqual(worker._aux_graphs, {})

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_capture_stream_is_not_pooled(self):
        worker = SimpleNamespace(_aux_capture_stream=None, device=torch.device("cuda"))
        stream = DFlashWorkerV2._get_aux_capture_stream(worker)
        self.assertIs(DFlashWorkerV2._get_aux_capture_stream(worker), stream)
        pooled = {torch.cuda.Stream().cuda_stream for _ in range(64)}
        self.assertNotIn(stream.cuda_stream, pooled)


if __name__ == "__main__":
    unittest.main()
