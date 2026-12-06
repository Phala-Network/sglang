"""Regression tests for base-only LoRA routing fast paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import capture_lora_variant
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _InactiveSkippingBackend:
    skip_inactive_lora_batches = True

    def __init__(self):
        self.batch_info = object()
        self.prepare_called = False

    def reset_batch_state(self):
        self.batch_info = None

    def init_decode_cuda_graph_batch_info(self, **kwargs):
        pass

    def resize_cuda_graph_moe_buffers(self, max_moe_tokens):
        return False

    def prepare_lora_batch(self, *args, **kwargs):
        self.batch_info = SimpleNamespace()
        self.prepare_called = True


class TestUnoInactiveLoRABatch(CustomTestCase):
    def test_all_base_batch_clears_stale_routing_before_graph_metadata(self):
        backend = _InactiveSkippingBackend()
        manager = LoRAManager.__new__(LoRAManager)
        manager.lora_backend = backend
        forward_batch = SimpleNamespace(lora_ids=[None], batch_size=1)

        manager.prepare_lora_batch(forward_batch)

        self.assertIsNone(backend.batch_info)
        self.assertFalse(backend.prepare_called)

    def test_base_decode_replay_clears_adapter_capture_routing(self):
        backend = _InactiveSkippingBackend()
        backend.skip_inactive_lora_batches = False
        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = nn.Linear(1, 1)
        manager.lora_backend = backend
        manager.attn_dp_enabled = False
        manager.max_loras_per_batch = 1
        manager.memory_pool = SimpleNamespace(uid_to_buffer_id={})
        manager.init_decode_cuda_graph_batch_info(1, 1, nolora_graph=True)
        batch = SimpleNamespace(
            lora_ids=[None], batch_size=1, forward_mode=ForwardMode.DECODE
        )

        with (
            patch(
                "sglang.srt.lora.lora_manager.get_is_capture_mode", return_value=True
            ),
            capture_lora_variant("lora"),
        ):
            manager.prepare_lora_batch(batch)
        self.assertFalse(backend.batch_info.has_active_lora)

        manager.prepare_lora_batch(batch)
        self.assertIsNone(backend.batch_info)


if __name__ == "__main__":
    unittest.main()
