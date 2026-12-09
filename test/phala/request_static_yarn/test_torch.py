"""Real Torch/kernel checks; CUDA cases run only on an actual GPU."""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.request_static_yarn import RequestStaticYarnConfig
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode

PARAMETERS = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 64,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": True,
}


def rope(factor=None, dtype=torch.float32):
    params = dict(PARAMETERS)
    if factor is None:
        params["request_static_factors"] = [1, 2, 4]
    elif factor == 1:
        params["rope_type"] = "default"
    else:
        params["factor"] = factor
    # Without CUDA, build the module as on the CPU engine (no native fallback).
    with patch(
        "sglang.srt.layers.rotary_embedding.base._is_cpu",
        not torch.cuda.is_available(),
    ):
        return get_rope(
            head_size=256,
            rotary_dim=256,
            max_position=256,
            base=10000000,
            rope_scaling=params,
            partial_rotary_factor=0.25,
            dtype=dtype,
        )


def inputs(device, order=(1, 2, 4), vision=True):
    gen = torch.Generator(device=device).manual_seed(71983)
    positions = torch.cat(
        [
            torch.randint(0, int(64 * factor), (3, 4), generator=gen, device=device)
            for factor in order
        ],
        dim=1,
    )
    if not vision:
        positions = positions[0:1].expand(3, -1).contiguous()
    q = torch.randn(12, 512, generator=gen, device=device)
    k = torch.randn(12, 256, generator=gen, device=device)
    return positions, q, k


@pytest.mark.parametrize("vision", [False, True])
def test_combined_native_matches_isolated_static_and_native_1x(vision):
    combined = rope()
    positions, q, k = inputs("cpu", vision=vision)
    offsets = torch.tensor(
        [combined.scaling_factor_to_offset[f] for f in (1, 2, 4)]
    ).repeat_interleave(4)
    actual = combined.forward_native(positions + offsets, q.clone(), k.clone())
    for index, factor in enumerate((1, 2, 4)):
        sl = slice(index * 4, (index + 1) * 4)
        expected = rope(factor).forward_native(
            positions[:, sl], q[sl].clone(), k[sl].clone()
        )
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result[sl], reference, rtol=0, atol=0)
    assert torch.equal(actual[0][:, 64:256], q[:, 64:256])


@pytest.mark.parametrize(
    "mode,lengths,padding",
    [
        (ForwardMode.EXTEND, [1, 3, 2], 0),
        (ForwardMode.MIXED, [5, 1, 1], 0),
        (ForwardMode.DECODE, [1, 1, 1], 0),
        (ForwardMode.TARGET_VERIFY, [4, 4, 4], 0),
        (ForwardMode.TARGET_VERIFY, [2, 4, 1], 3),
    ],
)
def test_real_forward_batch_offsets_preserve_physical_and_vision_positions(
    mode, lengths, padding
):
    config = RequestStaticYarnConfig.from_hf_config(
        SimpleNamespace(
            rope_parameters={**PARAMETERS, "request_static_factors": [1, 2, 4]}
        )
    )
    profiles = [config.select(1, f) for f in (4, 1, 2)]
    ragged = mode.is_target_verify() and len(set(lengths)) > 1
    n = sum(lengths) + padding
    physical = torch.arange(n)
    original = torch.stack((physical, physical + 2, physical + 5))
    # Exercise the actual ForwardBatch method without constructing unrelated
    # scheduler resources or replacing its implementation with a simulator.
    fb = object.__new__(ForwardBatch)
    fb.forward_mode = mode
    fb.ragged_verify_layout = None
    if ragged:
        fb.ragged_verify_layout = SimpleNamespace(verify_lens=torch.tensor(lengths))
    fb.extend_seq_lens = torch.tensor(lengths, dtype=torch.int32)
    fb.positions = physical.clone()
    fb.mrope_positions = original.clone()
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rope_profile=p) for p in profiles], extend_lens=lengths
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(request_static_yarn_config=config)
    )
    fb._apply_request_static_yarn_offsets(runner, batch)
    expected_offsets = torch.tensor([p.offset for p in profiles]).repeat_interleave(
        torch.tensor(lengths)
    )
    expected_offsets = torch.cat(
        (expected_offsets, torch.zeros(padding, dtype=torch.int64))
    )
    assert torch.equal(fb.mrope_positions, original + expected_offsets)
    assert torch.equal(fb.positions, physical)


def yarn_runner():
    config = RequestStaticYarnConfig.from_hf_config(
        SimpleNamespace(
            rope_parameters={**PARAMETERS, "request_static_factors": [1, 2, 4]}
        )
    )
    return config, SimpleNamespace(
        device="cpu", model_config=SimpleNamespace(request_static_yarn_config=config)
    )


@pytest.mark.parametrize("factor", [1, 4])
def test_single_profile_batch_adds_a_scalar(factor):
    config, runner = yarn_runner()
    profile = config.select(1, factor)
    fb = object.__new__(ForwardBatch)
    fb.forward_mode = ForwardMode.DECODE
    fb.ragged_verify_layout = None
    fb.mrope_positions = torch.arange(6).expand(3, -1)
    batch = SimpleNamespace(reqs=[SimpleNamespace(rope_profile=profile)] * 6)
    with patch("sglang.srt.model_executor.forward_batch_info.async_h2d") as h2d:
        fb._apply_request_static_yarn_offsets(runner, batch)
    h2d.assert_not_called()
    assert torch.equal(
        fb.mrope_positions, torch.arange(6).expand(3, -1) + profile.offset
    )


def test_text_only_spec_verify_positions_get_offsets():
    config, runner = yarn_runner()
    profiles = [config.select(1, f) for f in (2, 1, 4)]
    fb = object.__new__(ForwardBatch)
    fb.forward_mode = ForwardMode.TARGET_VERIFY
    fb.ragged_verify_layout = None
    fb.seq_lens = torch.tensor([10, 20, 30])
    positions = torch.arange(12)
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rope_profile=p) for p in profiles],
        multimodal_inputs=[None, None, None],
        spec_info=SimpleNamespace(positions=positions),
    )
    fb.compute_spec_mrope_positions(runner, batch)
    fb._apply_request_static_yarn_offsets(runner, batch)
    offsets = torch.tensor([p.offset for p in profiles]).repeat_interleave(4)
    assert torch.equal(fb.mrope_positions, (positions + offsets).expand(3, -1))
    # init_new applies the offsets after every mRoPE branch, prepared spec
    # positions included.
    source = inspect.getsource(ForwardBatch.init_new)
    apply = source.index("ret._apply_request_static_yarn_offsets(")
    for branch in (
        "ret.mrope_positions = spec_mrope_positions",
        "ret.mrope_positions = extend_position_info[2]",
        "ret.compute_spec_mrope_positions(model_runner, batch)",
        "ret._compute_mrope_positions(model_runner, batch)",
    ):
        assert source.index(branch) < apply


def test_forward_batch_rejects_missing_profile_and_bad_layout():
    config = RequestStaticYarnConfig.from_hf_config(
        SimpleNamespace(
            rope_parameters={**PARAMETERS, "request_static_factors": [1, 2, 4]}
        )
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(request_static_yarn_config=config)
    )
    fb = object.__new__(ForwardBatch)
    fb.forward_mode = ForwardMode.TARGET_VERIFY
    fb.ragged_verify_layout = None
    fb.mrope_positions = torch.zeros(3, 5, dtype=torch.int64)
    profile = SimpleNamespace(rope_profile=config.select(1))
    with pytest.raises(RuntimeError, match="missing"):
        fb._apply_request_static_yarn_offsets(
            runner, SimpleNamespace(reqs=[profile, SimpleNamespace(rope_profile=None)])
        )
    with pytest.raises(RuntimeError, match="not uniform"):
        fb._apply_request_static_yarn_offsets(
            runner,
            SimpleNamespace(
                reqs=[profile, SimpleNamespace(rope_profile=config.select(1, 2))]
            ),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA device required")
@pytest.mark.parametrize("vision", [False, True])
def test_cuda_mixed_profiles_match_isolated_tables(vision):
    combined = rope().to("cuda")
    positions, q, k = inputs("cuda", vision=vision)
    offsets = torch.tensor(
        [combined.scaling_factor_to_offset[f] for f in (1, 2, 4)], device="cuda"
    ).repeat_interleave(4)
    actual = combined.forward_cuda(positions + offsets, q.clone(), k.clone())
    for index, factor in enumerate((1, 2, 4)):
        sl = slice(index * 4, (index + 1) * 4)
        expected = (
            rope(factor)
            .to("cuda")
            .forward_cuda(positions[:, sl], q[sl].clone(), k[sl].clone())
        )
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result[sl], reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA device required")
def test_cuda_graph_replays_new_mixed_profile_positions():
    combined = rope().to("cuda")
    positions, q, k = inputs("cuda")
    position_buffer = torch.zeros_like(positions)
    q_buffer, k_buffer = q.clone(), k.clone()
    for _ in range(3):
        combined.forward_cuda(position_buffer, q_buffer, k_buffer)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = combined.forward_cuda(position_buffer, q_buffer, k_buffer)
    for order in [(1, 2, 4), (4, 1, 2), (2, 4, 1)]:
        positions, q, k = inputs("cuda", order=order)
        offsets = torch.tensor(
            [combined.scaling_factor_to_offset[f] for f in order], device="cuda"
        ).repeat_interleave(4)
        encoded = positions + offsets
        expected = combined.forward_cuda(encoded, q.clone(), k.clone())
        position_buffer.copy_(encoded)
        q_buffer.copy_(q)
        k_buffer.copy_(k)
        graph.replay()
        torch.cuda.synchronize()
        for actual_tensor, expected_tensor in zip(result, expected):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def fused_inputs(order=(1, 2, 4), vision=True):
    """Ordinary 27B head layout; tables stay small to isolate kernel/layout math."""
    positions = torch.cat(
        [
            torch.tensor(
                [
                    [0, 1, 64 * factor - 2, 64 * factor - 1],
                    [0, 3, 64 * factor - 1, 64 * factor - 2],
                    [1, 0, 64 * factor - 3, 64 * factor - 1],
                ],
                device="cuda",
            )
            for factor in order
        ],
        dim=1,
    )
    if not vision:
        positions = positions[0:1].expand(3, -1).contiguous()
    gen = torch.Generator(device="cuda").manual_seed(71984)
    q_gate = torch.randn(
        12, 24 * 2 * 256, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    k = torch.randn(12, 4 * 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    q_weight = torch.randn(256, device="cuda", dtype=torch.bfloat16, generator=gen)
    k_weight = torch.randn(256, device="cuda", dtype=torch.bfloat16, generator=gen)
    return positions, q_gate, k, q_weight, k_weight


def call_actual_qwen_fused(rotary, positions, q_gate, k, q_weight, k_weight):
    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
        fused_qk_gemma_rmsnorm_rope_gate,
    )

    return fused_qk_gemma_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        rotary.cos_sin_cache,
        positions,
        1e-6,
        24,
        4,
        256,
        64,
        has_gate=True,
        mrope_axis_map=rotary.axis_map,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA device required")
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vision", [False, True])
def test_actual_qwen_fused_mixed_profiles_match_isolated_tables(table_dtype, vision):
    combined = rope(dtype=table_dtype).to(device="cuda", dtype=table_dtype)
    positions, q_gate, k, q_weight, k_weight = fused_inputs(vision=vision)
    offsets = torch.tensor(
        [combined.scaling_factor_to_offset[f] for f in (1, 2, 4)], device="cuda"
    ).repeat_interleave(4)
    actual = call_actual_qwen_fused(
        combined, positions + offsets, q_gate, k, q_weight, k_weight
    )
    for index, factor in enumerate((1, 2, 4)):
        sl = slice(index * 4, (index + 1) * 4)
        isolated = rope(factor, dtype=table_dtype).to(device="cuda", dtype=table_dtype)
        expected = call_actual_qwen_fused(
            isolated, positions[:, sl], q_gate[sl], k[sl], q_weight, k_weight
        )
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result[sl], reference, rtol=0, atol=0)
    torch.testing.assert_close(
        actual[2], q_gate.view(12, 24, 512)[..., 256:], rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA device required")
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
def test_actual_qwen_fused_graph_replays_profile_reordering(table_dtype):
    combined = rope(dtype=table_dtype).to(device="cuda", dtype=table_dtype)
    positions, q_gate, k, q_weight, k_weight = fused_inputs()
    position_buffer = torch.zeros_like(positions)
    q_gate_buffer, k_buffer = q_gate.clone(), k.clone()
    for _ in range(3):
        call_actual_qwen_fused(
            combined, position_buffer, q_gate_buffer, k_buffer, q_weight, k_weight
        )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call_actual_qwen_fused(
            combined, position_buffer, q_gate_buffer, k_buffer, q_weight, k_weight
        )
    for order in [(1, 2, 4), (4, 1, 2), (2, 4, 1)]:
        positions, q_gate, k, _q_weight, _k_weight = fused_inputs(order=order)
        offsets = torch.tensor(
            [combined.scaling_factor_to_offset[f] for f in order], device="cuda"
        ).repeat_interleave(4)
        position_buffer.copy_(positions + offsets)
        q_gate_buffer.copy_(q_gate)
        k_buffer.copy_(k)
        graph.replay()
        torch.cuda.synchronize()
        for index, factor in enumerate(order):
            sl = slice(index * 4, (index + 1) * 4)
            isolated = rope(factor, dtype=table_dtype).to(
                device="cuda", dtype=table_dtype
            )
            expected = call_actual_qwen_fused(
                isolated, positions[:, sl], q_gate[sl], k[sl], q_weight, k_weight
            )
            for actual_tensor, expected_tensor in zip(result, expected):
                torch.testing.assert_close(
                    actual_tensor[sl], expected_tensor, rtol=0, atol=0
                )
