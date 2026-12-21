"""Exercise real LoRA routing with CPU matmuls in place of CUDA kernels."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
    _should_record_nolora_graph,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestDeepSeekLoRA(CustomTestCase):
    def setUp(self):
        self.args = self.enterContext(get_context().override_server_args())
        self.enterContext(get_parallel().override(tp_rank=0))
        # CPU containers have no CUDA pinned allocator.
        for name in ("empty", "tensor"):
            factory = getattr(torch, name)
            self.enterContext(
                patch.object(
                    torch,
                    name,
                    lambda *args, fn=factory, pin_memory=False, **kw: fn(*args, **kw),
                )
            )
        self.targets = ["attn.wq_b", "wkv", "wq_a", "wo_b", "down_proj"]
        self.weights = {}
        rng = torch.Generator().manual_seed(17)
        for name in self.targets:
            path = (
                "mlp.shared_experts.down_proj"
                if name == "down_proj"
                else "attn." + name.split(".")[-1]
            )
            prefix = f"base_model.model.layers.0.{path}"
            self.weights[f"{prefix}.lora_A.weight"] = torch.randn(45, 8, generator=rng)
            self.weights[f"{prefix}.lora_B.weight"] = torch.randn(8, 45, generator=rng)

    def manager(self, backend):
        model = nn.Module()
        model.config = SimpleNamespace(
            model_type="deepseek_v41",
            num_hidden_layers=1,
            vocab_size=8,
            hidden_size=8,
            head_dim=8,
            num_attention_heads=1,
            q_lora_rank=8,
            o_groups=1,
            o_lora_rank=8,
            n_shared_experts=1,
            intermediate_size=8,
            moe_intermediate_size=8,
        )
        layer = nn.Module()
        model.layers = nn.ModuleList([layer])
        attn = layer.self_attn = nn.Module()
        attn.wq_a = ReplicatedLinear(8, 8, bias=False)
        attn.wkv = ReplicatedLinear(8, 8, bias=False)
        layer.mlp = nn.Module()
        routed = layer.mlp.experts = FusedMoE.__new__(FusedMoE)
        nn.Module.__init__(routed)
        routed.moe_runner_config = SimpleNamespace(is_gated=True)
        shared = layer.mlp.shared_experts = nn.Module()
        with patch("sglang.srt.layers.linear._resolve_linear_group", return_value=None):
            attn.wq_b = ColumnParallelLinear(8, 8, bias=False)
            attn.wo_b = RowParallelLinear(8, 8, bias=False)
            shared.down_proj = RowParallelLinear(8, 8, bias=False)
        manager = LoRAManager(
            model,
            model.config,
            2,
            None,
            torch.float32,
            self.args,
            lora_backend=backend,
            max_lora_rank=45,
            target_modules=self.targets,
        )
        result = manager.load_lora_adapter_from_tensors(
            LoRARef("unc", "unc", "unc", False),
            self.weights.copy(),
            {
                "peft_type": "LORA",
                "r": 45,
                "lora_alpha": 45,
                "target_modules": self.targets,
            },
        )
        self.assertTrue(result.success, result)
        manager.fetch_new_loras({None, "unc"})
        self.assertEqual(set(manager.memory_pool.A_buffer), manager.target_modules)
        return manager

    def test_mixed_decode_and_verify(self):
        legacy = self.manager("triton")
        v2 = self.manager("triton_v2")
        runner = SimpleNamespace(lora_manager=v2)
        switch = envs.SGLANG_ENABLE_LORA_DUAL_GRAPH
        with switch.override(False):
            self.assertFalse(_should_record_nolora_graph(runner))
        with switch.override(True):
            self.assertTrue(_should_record_nolora_graph(runner))
        with patch.object(switch, "is_set", return_value=False):
            runner.record_nolora_graph = _should_record_nolora_graph(runner)
            self.assertTrue(runner.record_nolora_graph)
            self.assertFalse(
                _should_record_nolora_graph(SimpleNamespace(lora_manager=legacy))
            )
        for width in (1, 6):
            legacy.init_decode_cuda_graph_batch_info(4, width)
            v2.init_decode_cuda_graph_batch_info(4, width, nolora_graph=True)
            for ids in (
                [None, "unc"],
                [None, None],
                [None, "unc"],
                ["unc", None],
                ["unc"],
            ):
                batch = SimpleNamespace(
                    batch_size=len(ids),
                    lora_ids=ids,
                    forward_mode=ForwardMode.DECODE
                    if width == 1
                    else ForwardMode.TARGET_VERIFY,
                    spec_info=SimpleNamespace(draft_token_num=width),
                )
                variant = DecodeCudaGraphRunner._resolve_lora_variant(runner, batch)
                self.assertEqual(variant, "lora" if any(ids) else "nolora")
                legacy.prepare_lora_batch(batch)
                v2.prepare_lora_batch(batch)
                if not any(ids):
                    self.assertIsNone(v2.lora_backend.batch_info)
                    continue
                info = legacy.lora_backend.batch_info
                slots = info.weight_indices[: len(ids)].repeat_interleave(
                    info.seg_lens[: len(ids)]
                )
                dense = v2.lora_backend.runner
                self.assertTrue(
                    (
                        v2.lora_backend.batch_info.token_slots[len(ids) * width :] == -1
                    ).all()
                )
                for key in legacy.target_modules:
                    x = torch.arange(len(ids) * width * 8, dtype=torch.float32).view(
                        -1, 8
                    )
                    outputs = []
                    for manager, mapping, scales in (
                        (legacy, slots, info.scalings),
                        (v2, dense.token_slots, dense.scalings),
                    ):
                        pool = manager.memory_pool
                        a, b = pool.A_buffer[key][0], pool.B_buffer[key][0]
                        y = x.clone()
                        for row, slot in enumerate(mapping.tolist()):
                            if slot >= 0:
                                y[row] += scales[slot] * (b[slot] @ (a[slot] @ x[row]))
                        outputs.append(y)
                    torch.testing.assert_close(*outputs)
                    for i, uid in enumerate(ids):
                        rows = slice(i * width, (i + 1) * width)
                        self.assertEqual(
                            torch.equal(outputs[1][rows], x[rows]), uid is None
                        )
