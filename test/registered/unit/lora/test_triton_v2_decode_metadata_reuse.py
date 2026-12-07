"""CPU tests for Triton V2 decode-graph LoRA metadata reuse."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.lora.backend import triton_v2_backend as triton
from sglang.srt.lora.dense.plan import DenseLoraKind, Overlap
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.utils import Phase
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import capture_lora_variant
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDecodeMetadataReuse(CustomTestCase):
    def setUp(self):
        self.backend = triton.TritonV2LoRABackend(3, torch.device("cpu"))
        self.backend.init_decode_cuda_graph_batch_info(4, 1)
        self.capture = self.enterContext(
            patch.object(triton, "get_is_capture_mode", return_value=False)
        )
        self.parallel = self.enterContext(patch.object(triton, "get_parallel"))
        self.parallel.return_value.attn_dp_enabled = False
        self.fill = self.enterContext(patch.object(self.backend, "_fill_batch"))
        self.mapping = self.enterContext(
            patch.object(triton, "_compute_token_lora_mapping")
        )

    def prepare(
        self,
        slots=(0, 1),
        ranks=(1, 1, 0),
        scalings=(1.0, 1.0, 0.0),
        width=1,
        graph=True,
    ):
        mode = ForwardMode.DECODE if width == 1 else ForwardMode.TARGET_VERIFY
        batch = SimpleNamespace(
            batch_size=len(slots),
            forward_mode=mode,
            spec_info=SimpleNamespace(draft_token_num=width),
        )
        self.backend.prepare_lora_batch(
            batch,
            list(slots),
            list(ranks),
            list(scalings),
            graph,
        )

    def assert_writes(self, count):
        self.assertEqual(self.fill.call_count, count)
        self.assertEqual(self.mapping.call_count, count)

    def test_hit_rebinds_after_eager_and_reset(self):
        self.prepare()
        decode = self.backend.batch_info
        self.prepare(graph=False)
        self.assertIsNot(self.backend.batch_info, decode)
        self.backend.reset_batch_state()
        self.prepare()
        self.assertIs(self.backend.batch_info, decode)
        self.assertEqual(self.backend.runner.num_tokens, 2)
        self.assertEqual(
            self.backend.runner.token_slots.data_ptr(), decode.token_slots.data_ptr()
        )
        self.assert_writes(2)

    def test_batch_size_indices_ranks_scalings_and_width_change_miss(self):
        self.prepare()
        self.prepare(slots=(1, 0))
        self.prepare(slots=(1,))
        self.prepare(slots=(1,), ranks=(1, 2, 0))
        self.prepare(slots=(1,), ranks=(1, 2, 0), scalings=(1.0, 2.0, 0.0))
        self.assert_writes(5)
        with self.assertRaisesRegex(ValueError, "does not match captured width"):
            self.prepare(width=2)
        self.backend.init_decode_cuda_graph_batch_info(4, 2)
        self.prepare(width=2)
        self.prepare(width=2)
        self.assert_writes(6)

    def test_target_verify_reuses_decode_metadata_for_its_width(self):
        self.backend.init_decode_cuda_graph_batch_info(4, 4)

        self.prepare(width=4)
        self.assertEqual(self.backend.runner.phase, Phase.DECODE)
        self.assertEqual(self.backend.runner.num_tokens, 8)
        self.prepare(width=4)
        self.assert_writes(1)

    def test_target_verify_selects_decode_dense_plan(self):
        self.backend.init_decode_cuda_graph_batch_info(4, 4)
        self.prepare(width=4)

        plan = self.backend.runner.plan_for(
            DenseLoraKind.LINEAR,
            max_rank=1,
            in_features=8192,
            out_features=16384,
            num_tokens=8,
        )
        self.assertEqual(self.backend.runner.phase, Phase.DECODE)
        self.assertEqual(plan.overlap, Overlap.A)
        self.assertGreater(int(plan.a_tiles["SPLIT_K"]), 1)

    def test_slot_notification_and_route_reset_invalidate(self):
        self.prepare()
        manager = LoRAManager.__new__(LoRAManager)
        manager.lora_backend = self.backend
        manager.lora_modules = []
        manager._notify_lora_slots_updated({1})
        self.prepare()
        self.backend.reset_routing_cache()
        self.prepare()
        self.assert_writes(3)

    def test_capture_always_writes(self):
        self.prepare()
        self.capture.return_value = True
        self.prepare()
        self.prepare()
        self.capture.return_value = False
        self.prepare()
        self.prepare()
        self.assert_writes(4)

    def test_attention_dp_always_writes(self):
        self.parallel.return_value.attn_dp_enabled = True
        self.prepare()
        self.prepare()
        self.assert_writes(2)

    def test_base_decode_replay_skips_preparation_only_with_dual_graphs(self):
        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = nn.Linear(1, 1)
        manager.lora_backend = self.backend
        manager.attn_dp_enabled = False
        manager.max_loras_per_batch = 3
        manager.memory_pool = SimpleNamespace(uid_to_buffer_id={})
        batch = SimpleNamespace(
            lora_ids=[None], batch_size=1, forward_mode=ForwardMode.DECODE
        )

        manager.init_decode_cuda_graph_batch_info(4, 1)
        manager.prepare_lora_batch(batch)
        self.assertIsNotNone(self.backend.batch_info)

        manager.init_decode_cuda_graph_batch_info(4, 1, nolora_graph=True)
        with (
            patch(
                "sglang.srt.lora.lora_manager.get_is_capture_mode", return_value=True
            ),
            capture_lora_variant("lora"),
        ):
            manager.prepare_lora_batch(batch)
        self.assertFalse(self.backend.batch_info.has_active_lora)

        manager.prepare_lora_batch(batch)
        self.assertIsNone(self.backend.batch_info)


if __name__ == "__main__":
    unittest.main()
