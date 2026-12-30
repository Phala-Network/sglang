"""Run on one Hopper GPU in the candidate image, without a model or network."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    candidate_block_mask,
    select_candidate_block_ids,
    torch_topk,
)
from sglang.kernels.ops.attention.dsv4.candidate_scores import candidate_scores
from sglang.kernels.ops.attention.dsv4.fp4_indexer import fp4_index_logits_paged
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    _publish_tile_blocks,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 candidate qualification",
)


@pytest.fixture(autouse=True)
def device():
    with (
        torch.random.fork_rng(devices=[0]),
        torch.inference_mode(),
        torch.device("cuda:0"),
    ):
        torch.cuda.default_generators[0].manual_seed(1214)
        yield


@pytest.mark.parametrize("width", [16384, 16385, 131071, 786529])
def test_publish_keeps_ties_and_masks_following_token_selection(width):
    scores = torch.randn(12, width + 17)[:, :width].round_()
    lengths = torch.tensor(
        [0, 1, 7, 8, 9, 15, 63, 64, 65, 16383, width - 1, width], dtype=torch.int32
    )
    # Ensure signed ties and a non-finite block even with a different seed.
    scores[:, :8] = torch.tensor([-1.0, 0.0, -1.0, -0.0, -0.0, -1.0, -1.0, -1.0])
    scores[:, 11] = torch.nan
    masked = scores.masked_fill(
        torch.arange(width)[None] >= lengths[:, None], -torch.inf
    )
    expected = select_candidate_block_ids(masked, lengths[:, None], 2048, 8)
    data = SimpleNamespace(
        rows_per_request=[12], lens_per_request=[width], compress_lens=lengths
    )
    actual = torch.empty_like(expected)
    with envs.SGLANG_OPT_DSV41_SM90_CANDIDATES.override(True):
        _publish_tile_blocks(
            data=data,
            tile=slice(0, 12),
            logits=scores,
            blocks=actual,
            topk_blocks=2048,
            block_size=8,
            topk_op=torch_topk,
        )
    assert torch.equal(actual, expected)
    assert torch.equal(scores.view(torch.int32), masked.view(torch.int32))


def test_weighting_preserves_bf16_rounding_and_padding():
    rows, context = 27, 32769
    k = torch.randn(context, 128, dtype=torch.bfloat16)
    q = torch.randn(rows, 32, 128, dtype=torch.bfloat16)
    weights = torch.randn(rows, 64, dtype=torch.bfloat16)[:, ::2]
    blocks = torch.randint(0, (context + 7) // 8, (rows, 2048), dtype=torch.int32)
    lengths = context - torch.arange(rows, dtype=torch.int32)
    lengths[:5] = torch.tensor([0, 1, 7, 8, 9])
    blocks[:, 0] = (lengths - 1) // 8
    blocks[:, -1] = -1
    args = q, k, weights, blocks, lengths
    expected = candidate_scores(*args)
    actual = candidate_scores(*args, fuse_weight=True)
    assert torch.isfinite(expected).any()
    assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))


@pytest.mark.parametrize("group", [1, 6])
def test_graph_replay_switches_per_row_and_replaces_stale_positions(group):
    rows, page, width = 12, 64, 1048576
    count = rows // group
    requests = torch.randperm(count, dtype=torch.int32).repeat_interleave(group)
    physical = torch.randperm(count * width // page, dtype=torch.int32)
    slots = (physical[:, None] * page + torch.arange(page, dtype=torch.int32)).view(
        count, width
    )
    table = torch.randint(0, 256, (len(physical), page * 68), dtype=torch.uint8)
    table[:, page * 64 :].random_(121, 129)
    q = torch.randn(rows, 32, 128, dtype=torch.bfloat16)
    weights = torch.randn(rows, 32, dtype=torch.bfloat16)
    lens = torch.zeros(rows, dtype=torch.int32)
    blocks = torch.full((rows, 2048), -1, dtype=torch.int32)
    mask = candidate_block_mask(blocks, width, 8)
    args = q, weights, requests, slots, lens, table, page, width, 1, mask

    def optimized():
        return fp4_index_logits_paged(
            *args, rows_per_request=group, candidate_blocks=blocks
        )

    # Empty capture, then mixed lengths including the grouped crossover within
    # a single request. A subsequent replay invalidates previously written IDs.
    optimized()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = optimized()
    boundary = torch.tensor(
        [0, 1, 7, 8, 9, 16384, 16385, 28671, 28672, 28673, 131072, width],
        dtype=torch.int32,
    )
    for sizes in (boundary, boundary.flip(0)):
        lens.copy_(sizes)
        end = (lens[:, None] + 7) // 8
        ranks = torch.rand(rows, width // 8)
        columns = torch.arange(width // 8)[None, :]
        ranks.masked_fill_(columns >= end, -1)
        ranks.masked_fill_(columns == end - 1, 2)
        values, indices = ranks.topk(2048, sorted=False)
        blocks.copy_(indices.int().masked_fill_(values < 0, -1))
        mask.copy_(candidate_block_mask(blocks, width, 8))
        graph.replay()
        visible = torch.arange(width)[None, :] < lens[:, None]
        expected = fp4_index_logits_paged(*args)
        assert torch.equal(
            result[visible].view(torch.int32), expected[visible].view(torch.int32)
        )
        assert torch.equal(torch.isfinite(result[visible]), mask[visible])
