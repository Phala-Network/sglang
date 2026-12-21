"""Load the pinned :unc PEFT layout into both TP2/EP2 ranks, at reduced width."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import get_normalized_target_modules
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.utils import get_hidden_dim
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import published_topology

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

# PhalaCloud/DeepSeek-V4.1-Flash-1017-Uncensored-LoRA @ 1ae3dff7.
PEFT = {
    "peft_type": "LORA",
    "r": 45,
    "lora_alpha": 45,
    "target_modules": ["attn.wq_b", "down_proj", "wkv", "wo_b", "wq_a"],
}


def _model(group):
    model = nn.Module()
    model.config = SimpleNamespace(
        model_type="deepseek_v41",
        vocab_size=16,
        intermediate_size=16,
        first_k_dense_replace=0,
        num_hidden_layers=1,
        hidden_size=16,
        q_lora_rank=12,
        head_dim=4,
        num_attention_heads=4,
        o_groups=2,
        o_lora_rank=4,
        n_shared_experts=1,
        n_routed_experts=4,
        moe_intermediate_size=10,
    )
    model.model = nn.Module()
    layer = nn.Module()
    model.model.layers = nn.ModuleList([layer])
    attn = layer.self_attn = nn.Module()
    attn.wq_a = ReplicatedLinear(16, 12, bias=False)
    attn.wkv = ReplicatedLinear(16, 4, bias=False)
    with patch("sglang.srt.layers.linear._resolve_linear_group", return_value=group):
        attn.wq_b = ColumnParallelLinear(12, 16, bias=False)
        attn.wo_b = RowParallelLinear(8, 16, bias=False)
    attn.indexer = nn.Module()
    attn.indexer.wq_b = ReplicatedLinear(12, 4, bias=False)
    layer.mlp = nn.Module()
    shared = layer.mlp.shared_experts = nn.Module()
    with patch("sglang.srt.layers.linear._resolve_linear_group", return_value=None):
        shared.down_proj = RowParallelLinear(10, 16, bias=False)
    layer.mlp.experts = FusedMoE(
        num_experts=4, hidden_size=16, intermediate_size=10, layer_id=0, top_k=1
    )
    return model


@pytest.mark.parametrize("rank", [0, 1])
def test_pinned_adapter_loads_into_rank_local_buffers(tmp_path, rank):
    (tmp_path / "adapter_config.json").write_text(json.dumps(PEFT))
    with (
        published_topology() as args,
        patch.object(LoRAManager, "load_lora_weights"),
        patch.object(LoRAManager, "init_memory_pool"),
        patch.object(LoRAManager, "update_lora_info"),
    ):
        model = _model(SimpleNamespace(rank_in_group=rank, world_size=2))
        # Exercise shape inference and wrapping before loading the rank-local weights below.
        manager = LoRAManager(
            model,
            model.config,
            1,
            None,
            torch.float32,
            args,
            lora_paths=[LoRARef("unc", "unc", str(tmp_path), False)],
        )
    config = manager.configs["unc"]
    targets = {
        "self_attn.wq_b",
        "down_proj",
        "self_attn.wkv",
        "self_attn.wo_b",
        "self_attn.wq_a",
    }
    assert manager.target_modules == targets
    assert manager.max_lora_rank == 45
    assert {n.rsplit(".", 1)[-1] for n in manager.lora_modules[0]} == {
        target.split(".")[-1] for target in targets
    }
    assert len(manager.lora_modules[0]) == len(targets)
    assert isinstance(model.model.layers[0].self_attn.indexer.wq_b, ReplicatedLinear)

    weights = {}
    reference = {}
    for target in sorted(targets):
        width, out = get_hidden_dim(target, model.config, model, 0)
        path = "mlp.shared_experts" if target == "down_proj" else "attn"
        prefix = f"base_model.model.layers.0.{path}.{target.split('.')[-1]}"
        a = torch.arange(45 * width, dtype=torch.float32).reshape(45, width)
        b = torch.arange(out * 45, dtype=torch.float32).reshape(out, 45)
        weights[f"{prefix}.lora_A.weight"] = a
        weights[f"{prefix}.lora_B.weight"] = b
        reference[target] = (
            a.chunk(2, dim=1)[rank] if target == "self_attn.wo_b" else a,
            b.chunk(2, dim=0)[rank] if target == "self_attn.wq_b" else b,
        )
    adapter = LoRAAdapter(
        "unc",
        config,
        model.config,
        LoadConfig(model_loader_extra_config={"enable_multithread_load": False}),
        manager.lora_backend,
        model,
    )
    if rank == 0:
        save_file(weights, str(tmp_path / "adapter_model.safetensors"))
        loader_config = SimpleNamespace(
            weight_loader_disable_mmap=False,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
            weight_loader_drop_cache_after_load=False,
        )
        with (
            patch("sglang.srt.model_loader.loader.get_server_args", return_value=None),
            patch(
                "sglang.srt.model_loader.loader.get_model", return_value=loader_config
            ),
        ):
            adapter.initialize_weights()
    else:
        adapter.initialize_weights_from_tensors(weights)

    parallel = SimpleNamespace(
        tp_size=2,
        tp_rank=rank,
        attn_tp_size=2,
        moe_ep_size=2,
        moe_ep_rank=rank,
        moe_tp_size=1,
        moe_tp_rank=0,
    )
    with patch("sglang.srt.lora.mem_pool.get_parallel", return_value=parallel):
        pool = LoRAMemoryPool(
            base_hf_config=model.config,
            max_device_loras=1,
            dtype=torch.float32,
            max_lora_rank=45,
            target_modules=manager.target_modules,
            base_model=model,
            eviction_policy="lru",
            lora_added_tokens_size=0,
            lora_layer_ids=[0],
            has_embed_tokens_lora=False,
            has_lm_head_lora=False,
            strict_loading=True,
        )
    assert pool.can_support(config)
    assert pool.A_buffer.keys() == pool.B_buffer.keys() == targets
    pool.load_lora_weight_to_buffer("unc", 0, adapter, manager.lora_modules, None, None)
    for target, (a, b) in reference.items():
        torch.testing.assert_close(pool.A_buffer[target][0][0], a)
        torch.testing.assert_close(pool.B_buffer[target][0][0], b)


def test_checkpoint_aliases_and_indexer_namespace():
    config = SimpleNamespace(model_type="deepseek_v41")
    assert get_normalized_target_modules(
        ["mlp.shared_experts.w1", "mlp.shared_experts.w2", "mlp.shared_experts.w3"],
        config,
    ) == {"gate_up_proj", "down_proj"}
    assert get_normalized_target_modules(["wq_b", "attn.wq_b"], config) == {
        "self_attn.wq_b"
    }
    with pytest.raises(ValueError, match="indexer.wq_b"):
        get_normalized_target_modules(["indexer.wq_b"], config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
