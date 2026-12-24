"""Qwen4-Exp BF16 packed GDN in_proj + gfx950 row-major shape registration."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
from sglang.srt.arg_groups.fields.lora import SUPPORTED_LORA_TARGET_MODULES
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.lora.backend.torch_backend import TorchNativeLoRABackend
from sglang.srt.lora.layers import LoRAIdentity, get_lora_layer
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen3_5 as q35
from sglang.srt.models.qwen4_exp import (
    _GFX950_ROWMAJOR_WEIGHTS,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _text_config():
    return Qwen4ExpTextConfig(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hidden_size=64,
        num_attention_heads=4,
        head_dim=32,
        linear_num_key_heads=4,
        linear_key_head_dim=16,
        linear_num_value_heads=8,
        linear_value_head_dim=16,
        vocab_size=16,
    )


class TestQwen4ExpPackedInProjGfx950(CustomTestCase):
    def test_qwen4_exp_text_is_in_rocm_packed_fp8_types(self):
        # The early ROCm gate in finalize_fused_in_proj uses this allowlist for
        # both Quark FP8 and BF16 packed in_proj.
        self.assertIn("qwen4_exp_text", q35._QWEN3_5_ROCM_PACKED_FP8_MODEL_TYPES)
        self.assertNotIn("qwen4_exp_text", q35._QWEN3_5_ROCM_PACKED_MODEL_TYPES)

    def test_rowmajor_table_covers_qwen4_35b_shapes(self):
        keys = {(n, k) for n, k, _ in gemm.ROW_MAJOR}
        for n, k in ((12352, 2048), (12288, 2048), (9216, 2048), (256, 2048)):
            self.assertIn((n, k), keys)
        self.assertEqual(
            _GFX950_ROWMAJOR_WEIGHTS, ((9216, 2048), (256, 2048), (12288, 2048))
        )

    def test_conditional_generation_forwards_prepare_before_cuda_graph_capture(self):
        called = []

        class _Text:
            def prepare_before_cuda_graph_capture(self, model_runner):
                called.append(model_runner)

        wrapper = Qwen4ExpForConditionalGeneration.__new__(
            Qwen4ExpForConditionalGeneration
        )
        wrapper.model = _Text()
        runner = MagicMock()
        wrapper.prepare_before_cuda_graph_capture(runner)
        self.assertEqual(called, [runner])

    def test_qwen4_ffn_out_lora_target_has_hidden_dim(self):
        self.assertIn("out_proj", SUPPORTED_LORA_TARGET_MODULES)
        self.assertIn("ffn_out", SUPPORTED_LORA_TARGET_MODULES)
        dims = Qwen4ExpModel.get_hidden_dim(
            SimpleNamespace(hidden_size=32), "ffn_out", 0
        )
        self.assertEqual(dims, (32, 32))
        backend = TorchNativeLoRABackend(2, torch.device("cpu"))
        with self.assertRaisesRegex(Exception, "No corresponding LoRA layer"):
            get_lora_layer(nn.Identity(), backend)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "CUDA")
    def test_lora_only_bypasses_packing_for_wrapped_inputs(self):
        with published_topology(
            enable_lora=True, max_lora_rank=1, lora_target_modules=["out_proj"]
        ):
            gdn = q35.Qwen3_5GatedDeltaNet(_text_config(), 0).bfloat16().cuda()
            gdn.in_proj_qkvz.weight.data.zero_()
            gdn.in_proj_ba.weight.data.zero_()
            gdn.finalize_fused_in_proj()
            self.assertIsNotNone(gdn._fused_in_proj_weight)
            backend = TorchNativeLoRABackend(2, torch.device("cuda"))
            backend.prepare_lora_batch(
                SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1),
                [1],
                [0, 1],
                [0.0, 1.0],
                False,
            )
            x = torch.ones(1, 64, dtype=torch.bfloat16, device="cuda")
            widths = (gdn.in_proj_qkvz.output_size, gdn.in_proj_ba.output_size)
            for idx, name in enumerate(("in_proj_qkvz", "in_proj_ba")):
                base = getattr(gdn, name)
                wrapped = get_lora_layer(base, backend)
                # One rank-one factor for each merged Q/K/V/Z or B/A slice.
                wrapped.set_lora_info(
                    x.new_ones(2, len(base.output_partition_sizes), 64),
                    x.new_ones(2, base.output_size, 1),
                )
                with patch.object(gdn, name, wrapped):
                    outputs = gdn._forward_input_proj(x)
                torch.testing.assert_close(
                    outputs[idx], x.new_full((1, widths[idx]), 64)
                )
                torch.testing.assert_close(
                    outputs[1 - idx], x.new_zeros(1, widths[1 - idx])
                )

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "CUDA")
    def test_qwen4_r3_mixed_batch(self):
        # PhalaCloud/Qwen4-35B-A3B-Uncensored-LoRA @ 80ad1914, reduced width.
        targets = ["o_proj", "out_proj", "ffn_out"]
        with published_topology(lora_strict_loading=True) as args:
            config = Qwen4ExpConfig(
                text_config=_text_config(), language_model_only=True
            )
            # Build the serving wrapper and its text model on a decoder-only
            # pipeline stage, retaining just the projections targeted by R3.
            gdn, attn = nn.Module(), nn.Module()
            gdn.ple = attn.ple = None
            gdn.linear_attn = nn.Module()
            gdn.linear_attn.out_proj = RowParallelLinear(128, 64, bias=False)
            attn.o_proj = RowParallelLinear(128, 64, bias=False)
            gdn.ffn_out, attn.ffn_out = LoRAIdentity(), LoRAIdentity()
            with (
                get_parallel().override(
                    pp_group=SimpleNamespace(is_first_rank=False, is_last_rank=False)
                ),
                patch.object(
                    q35,
                    "make_pp_layers",
                    return_value=(nn.ModuleList([gdn, attn]), 0, 2),
                ),
            ):
                model = Qwen4ExpForConditionalGeneration(config).bfloat16().cuda()
            manager = LoRAManager(
                model,
                model.config,
                2,
                None,
                torch.bfloat16,
                args,
                lora_backend="triton_v2",
                max_lora_rank=1,
                target_modules=targets,
            )
            weights = {}
            for i, path in enumerate(("linear_attn.out_proj", "self_attn.o_proj")):
                for site, width in ((path, 128), ("ffn_out", 64)):
                    prefix = f"base_model.model.model.language_model.layers.{i}.{site}"
                    a = torch.zeros(1, width)
                    a[0, 0] = 1
                    weights[f"{prefix}.lora_A.weight"] = a
                    weights[f"{prefix}.lora_B.weight"] = torch.full((64, 1), -1.0 - i)
            result = manager.load_lora_adapter_from_tensors(
                LoRARef("r3", "r3", "r3", False),
                weights,
                dict(peft_type="LORA", r=1, lora_alpha=1, target_modules=targets),
            )
            self.assertTrue(result.success, result.error_message)
            manager.fetch_new_loras({None, "r3"})
            manager.prepare_lora_batch(
                SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=3,
                    lora_ids=["r3", None, "r3"],
                )
            )
            for i, (layer, projection) in enumerate(
                ((gdn, gdn.linear_attn.out_proj), (attn, attn.o_proj))
            ):
                x = torch.ones(3, 128, device="cuda", dtype=torch.bfloat16)
                projection.weight.data.zero_()
                expected = x.new_zeros(3, 64)
                expected[::2] = -1 - i
                torch.testing.assert_close(projection(x)[0], expected)
                y = x.new_ones(3, 64)
                self.assertIs(layer.ffn_out(y), y)
                torch.testing.assert_close(y, 1 + expected)
            manager.reset_lora_batch()
            self.assertIs(gdn.ffn_out(y), y)
            torch.testing.assert_close(y, 1 + expected)


if __name__ == "__main__":
    unittest.main()
