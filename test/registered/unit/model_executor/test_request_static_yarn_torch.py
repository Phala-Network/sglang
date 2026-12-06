"""Real Torch/kernel checks; CUDA cases run only on an actual GPU."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.request_static_yarn import RequestStaticYarnConfig
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("feature", [False, True])
def test_actual_tokenizer_budget_path_cannot_clip_request_static_budget(feature):
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    manager = object.__new__(TokenizerManager)
    manager.context_len = 1000
    manager.allow_auto_truncate = True
    manager.validate_total_tokens = True
    manager.num_reserved_tokens = 0
    manager.model_config = SimpleNamespace(
        request_static_yarn_config=object() if feature else None,
        joint_head_config=None,
        pointer_head=None,
    )
    req = SimpleNamespace(sampling_params={"max_new_tokens": 2})
    execution = SimpleNamespace(
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
    )
    with patch(
        "sglang.srt.managers.tokenizer_manager.get_exec", return_value=execution
    ):
        if feature:
            with pytest.raises(ValueError, match="maximum context length"):
                manager._validate_token_budget(req, list(range(999)))
            assert req.sampling_params["max_new_tokens"] == 2
        else:
            manager._validate_token_budget(req, list(range(999)))
            assert req.sampling_params["max_new_tokens"] == 1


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


@pytest.mark.parametrize("uniform,lengths", [(False, [1, 3, 2]), (True, [4, 4, 4])])
def test_real_forward_batch_offsets_preserve_physical_and_vision_positions(
    uniform, lengths
):
    config = RequestStaticYarnConfig.from_hf_config(
        SimpleNamespace(
            rope_parameters={**PARAMETERS, "request_static_factors": [1, 2, 4]}
        )
    )
    profiles = [config.select(1, f) for f in (4, 1, 2)]
    n = sum(lengths)
    physical = torch.arange(n)
    original = torch.stack((physical, physical + 2, physical + 5))
    # Exercise the actual ForwardBatch method without constructing unrelated
    # scheduler resources or replacing its implementation with a simulator.
    fb = object.__new__(ForwardBatch)
    fb.positions = physical.clone()
    fb.mrope_positions = original.clone()
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rope_profile=p) for p in profiles], extend_lens=lengths
    )
    fb._apply_request_static_yarn_offsets(batch, uniform=uniform)
    expected_offsets = torch.tensor([p.offset for p in profiles]).repeat_interleave(
        torch.tensor(lengths)
    )
    assert torch.equal(fb.mrope_positions, original + expected_offsets)
    assert torch.equal(fb.positions, physical)
