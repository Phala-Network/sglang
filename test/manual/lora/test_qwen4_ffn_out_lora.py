"""CPU regression test for the engine installed in the Phala Qwen4 image."""

import unittest

import torch
from torch import nn

from sglang.srt.lora.backend.torch_backend import (
    TorchNativeLoRABackend,
    TorchNativeLoRABatchInfo,
)
from sglang.srt.lora.layers import get_lora_layer


class TestIdentityWithLoRA(unittest.TestCase):
    def setUp(self):
        self.backend = TorchNativeLoRABackend(
            max_loras_per_batch=3, device=torch.device("cpu")
        )
        self.layer = get_lora_layer(nn.Identity(), self.backend)
        self.x = torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, -2.0], [5.0, 6.0, 1.0], [7.0, 8.0, 2.0]]
        )
        self.b = torch.tensor([0.5, -0.5, 0.0])
        self.other_b = torch.tensor([0.0, 0.5, -0.5])
        self.directions = torch.stack([self.b, self.other_b, self.b])
        self.alpha = 2.0

    def prepare(self, slots, lengths, *, alpha, scaling=1.0, dtype=torch.float32):
        # Provide CPU metadata directly because the backend's serving setup
        # uses pinned host memory to transfer routing metadata to an accelerator.
        alphas = torch.tensor([alpha, 1.0, 2.0])
        num_slots, hidden_size = self.directions.shape
        # Leave nonzero rank tails to catch reads beyond the active rank.
        a = torch.ones(num_slots, 2, hidden_size, dtype=dtype)
        b = torch.ones(num_slots, hidden_size, 2, dtype=dtype)
        a[:, 0, :] = self.directions
        b[:, :, 0] = -(self.directions * alphas[:, None])
        self.layer.set_lora_info(a, b)
        lengths = torch.tensor(lengths, dtype=torch.int32)
        slots = torch.tensor(slots, dtype=torch.int32)
        ranks = torch.tensor([1, 1, 0], dtype=torch.int32)
        scalings = torch.tensor([scaling, 1.0, 1.0])
        indptr = torch.cat([lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)])
        self.backend.batch_info = TorchNativeLoRABatchInfo(
            use_cuda_graph=False,
            bs=len(slots),
            num_segments=len(slots),
            seg_indptr=indptr,
            weight_indices=slots,
            lora_ranks=ranks,
            scalings=scalings,
            max_len=int(lengths.max()),
            seg_lens=lengths,
            has_active_lora=True,
            lora_ranks_cpu=ranks,
            seg_indptr_cpu=indptr,
            seg_lens_cpu=lengths,
            weight_indices_cpu=slots,
            scalings_cpu=scalings,
        )

    def test_zero_adapter_and_unprepared_batch_are_identity(self):
        self.prepare([0], [4], alpha=0.0)
        expected = self.x.clone()
        torch.testing.assert_close(self.layer(self.x), expected, rtol=0, atol=0)

        self.backend.reset_batch_state()
        self.assertIs(self.layer(self.x), self.x)

    def test_bf16_rank_one_reflection_is_in_place(self):
        scaling = 0.5
        x = self.x.to(torch.bfloat16)
        self.prepare([0], [4], alpha=self.alpha, scaling=scaling, dtype=x.dtype)
        expected = self.x - scaling * self.alpha * torch.outer(self.x @ self.b, self.b)
        self.assertIs(self.layer(x), x)
        torch.testing.assert_close(x, expected.to(x.dtype), rtol=0, atol=0)

    def test_mixed_batch_routes_each_request(self):
        self.prepare([1, 2, 0], [2, 1, 1], alpha=self.alpha)
        expected = self.x.clone()
        expected[:2] -= torch.outer(self.x[:2] @ self.other_b, self.other_b)
        expected[3:] -= self.alpha * torch.outer(self.x[3:] @ self.b, self.b)
        torch.testing.assert_close(self.layer(self.x), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
