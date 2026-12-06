"""CPU checks for persistent legacy Triton LoRA decode routing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.lora.backend import triton_backend
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTritonDecodeMetadataReuse(CustomTestCase):
    def make_backend(self, width):
        backend = triton_backend.TritonLoRABackend(2, torch.device("cpu"))
        backend.is_moe_lora = True
        backend.moe_cg_buffers = {
            "adapter_enabled": torch.zeros(2, dtype=torch.int32),
            "token_lora_mapping": torch.full((4 * width,), -1, dtype=torch.int32),
        }
        backend.init_decode_cuda_graph_batch_info(4, width)
        return backend

    def prepare(self, backend, slots, ranks, scales, width, *, graph=True):
        batch = SimpleNamespace(
            batch_size=len(slots),
            forward_mode=ForwardMode.DECODE
            if width == 1
            else ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(draft_token_num=width),
        )
        tensor = torch.tensor

        def unpinned_tensor(*args, pin_memory=False, **kwargs):
            return tensor(*args, **kwargs)

        with patch.object(torch, "tensor", unpinned_tensor):
            backend.prepare_lora_batch(batch, slots, ranks, scales, graph)
        return backend.batch_info

    def test_decode_and_verify_reuse_routing_after_eager_forward(self):
        for width in (1, 6):
            with self.subTest(width=width):
                backend = self.make_backend(width)
                args = ([1, 0, 1], [0, 45], [0.0, 0.5], width)
                info = self.prepare(backend, *args)
                buffers = [info.weight_indices, info.moe_lora_info.token_lora_mapping]
                grouped = backend.sgemm_batch_info
                if width == 1:
                    self.assertEqual(grouped.permutation[:3].tolist(), [1, 0, 2])
                    buffers.append(grouped.permutation)
                versions = [buffer._version for buffer in buffers]

                self.prepare(backend, [0], [0, 0], [0.0, 0.0], width, graph=False)
                self.assertIs(self.prepare(backend, *args), info)
                self.assertIs(backend.sgemm_batch_info, grouped)
                self.assertEqual([buffer._version for buffer in buffers], versions)
                self.assertEqual(info.expected_tokens, 3 * width)
                self.assertEqual(
                    info.moe_lora_info.token_lora_mapping.tolist(),
                    [1] * width + [-1] * width + [1] * width,
                )

    def test_verify_misses_keep_tp2_rank_routing_in_sync(self):
        width = 6
        backends = [self.make_backend(width) for _ in range(2)]
        batches = (
            ([0, 1], [0, 45], [0.0, 0.5]),
            ([1, 0], [0, 45], [0.0, 0.5]),
            ([1, 0], [0, 32], [0.0, 0.5]),
            ([1, 0], [0, 32], [0.0, 1.0]),
            ([1], [0, 32], [0.0, 1.0]),
        )
        for slots, ranks, scales in batches:
            for rank, backend in enumerate(backends):
                with get_parallel().override(tp_size=2, tp_rank=rank):
                    info = self.prepare(backend, slots, ranks, scales, width)
                self.assertEqual(
                    info.weight_indices.tolist(), slots + [0] * (4 - len(slots))
                )
                self.assertEqual(info.lora_ranks.tolist(), ranks)
                self.assertEqual(info.scalings.tolist(), scales)
                self.assertEqual(
                    backend.moe_cg_buffers["token_lora_mapping"].tolist(),
                    [slot if slot else -1 for slot in slots for _ in range(width)]
                    + [-1] * ((4 - len(slots)) * width),
                )
        with self.assertRaisesRegex(AssertionError, "width"):
            self.prepare(backends[0], *batches[-1], width + 1)

    def test_slot_update_and_capture_refresh_unchanged_routing(self):
        width = 6
        backend = self.make_backend(width)
        args = ([1], [0, 45], [0.0, 0.5], width)
        info = self.prepare(backend, *args)
        slots = info.weight_indices
        manager = LoRAManager.__new__(LoRAManager)
        manager.lora_backend = backend
        manager.lora_modules = []
        for invalidate in (
            lambda: manager._notify_lora_slots_updated({1}),
            backend.reset_routing_cache,
        ):
            version = slots._version
            invalidate()
            self.prepare(backend, *args)
            self.assertGreater(slots._version, version)

        with patch.object(triton_backend, "get_is_capture_mode", return_value=True):
            for _ in range(2):
                version = slots._version
                self.prepare(backend, *args)
                self.assertGreater(slots._version, version)

        # DP-attention graph preparation continues to refresh the local buffers.
        with get_parallel().override(attn_dp_size=2):
            backend.init_dp_attention_cuda_graph_batch_info(4 * width)
        for _ in range(2):
            version = slots._version
            self.prepare(backend, *args)
            self.assertGreater(slots._version, version)


if __name__ == "__main__":
    unittest.main()
