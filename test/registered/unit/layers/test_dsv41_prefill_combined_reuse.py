"""Sparse prefill layers may share a combined index table only while it holds the
top-k they would read: a stale table attends to another layer's history."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils as utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

ROWS, TOPK = 3, 512


def _combine(topk_indices, *, compressed_base, out_indices, out_lens, **_):
    """CPU stand-in for the Triton kernel: depends on the top-k and the layout."""
    out_indices.fill_(-1)
    out_indices[:, :TOPK] = topk_indices + compressed_base[0]
    out_lens.copy_(topk_indices[:, 0])
    return out_indices, out_lens


def _cache():
    zeros = torch.zeros(1, dtype=torch.int32)
    cache = utils.SparsePrefillChunkCache(
        num_reqs=1,
        num_qo_tokens=ROWS,
        max_seq_len=ROWS,
        swa_window_size=128,
        swa_page_size=256,
        seq_lens=zeros,
        query_start_loc=zeros,
        query_pos=zeros,
        swa_token_ids=zeros,
        swa_first_pos=zeros,
        swa_gather_lens=zeros,
        swa_offsets=zeros,
    )
    for ratio in (1, 2):
        cache.compressed[ratio] = utils.CompressedGather(
            flat_token_ids=zeros, compressed_base=zeros + 1000 * ratio, swa_base=zeros
        )
    return cache


class TestCombinedIndexReuse(CustomTestCase):
    def _run(self, ratios, index_sources, passes=1):
        """Runs every layer with and without reuse; returns the reusing combines."""
        shared = utils.low_ratio_index_sources(ratios, index_sources)
        raw = {ratio: torch.zeros(ROWS, TOPK, dtype=torch.int32) for ratio in (1, 2)}
        core = SimpleNamespace(page_table=None, sparse_raw_indices=raw.get)
        reusing, plain = _cache(), _cache()
        step = 0
        with patch.object(
            utils, "combine_topk_swa_indices", side_effect=_combine
        ) as combine:
            for _ in range(passes):
                for layer_id, ratio in enumerate(ratios):
                    if ratio == 0:
                        continue
                    if layer_id in index_sources:
                        step += 1
                        raw[ratio].fill_(step)
                    expected = plain.layer_inputs(ratio, core, 64)
                    actual = reusing.layer_inputs(
                        ratio,
                        core,
                        64,
                        layer_id=layer_id,
                        index_source=shared.get(layer_id),
                    )
                    for a, e in zip(actual, expected, strict=True):
                        self.assertTrue(torch.equal(a, e), layer_id)
            layers = passes * sum(ratio > 0 for ratio in ratios)
            return combine.call_count - layers

    def test_flash_layers_combine_once_per_index_source(self):
        ratios = [0] * 2 + [2] * 18 + [1] * 20
        sources = [2, 8, 14, 20, 24, 28, 32, 36]
        self.assertEqual(self._run(ratios, sources), 8)

    def test_repeated_pass_over_one_cache_sees_new_topk(self):
        # Graph warmup and capture run the layers again over the same metadata.
        self.assertEqual(self._run([1, 1, 1], [0], passes=3), 3)

    def test_interleaved_ratios_share_one_buffer(self):
        # Each combine overwrites the other ratio's table.
        self.assertEqual(self._run([1, 2, 1, 2], [0, 1]), 4)

    def test_layers_before_any_index_source_always_combine(self):
        self.assertEqual(self._run([1, 1, 1], [2]), 3)


if __name__ == "__main__":
    unittest.main()
