"""The prefill graph's candidate table must not depend on whether the source's rows
are padded before or after its block table and schedule are built."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.v41_indexer import sparse_table
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import DeepGEMMPrefillData
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

PAD = torch.iinfo(torch.int32).max
BLOCKS = 4
PAGE = 64


def _row_lens(lens, topk_blocks):
    blocks = (lens + 7) // 8
    kept = blocks.clamp_max(topk_blocks)
    return blocks, 8 * (kept - 1) + (lens - 1) % 8 + 1


def _sort(blocks, lens, page_table, page_size):
    """candidate_block_table.cuh on the CPU: ascending ids and their pool slots."""
    pages = torch.full_like(blocks, PAD)
    per_page = page_size // 8
    for row, length in enumerate(lens.tolist()):
        count = (length + 7) // 8
        ids = (
            torch.arange(count, dtype=torch.int32)
            if count <= BLOCKS
            else blocks[row].sort().values
        )
        blocks[row] = PAD
        blocks[row, : len(ids)] = ids
        slots = page_table[row, ids.long() // per_page] * per_page + ids % per_page
        pages[row, : len(ids)] = slots
    return pages


def _schedule(blocks, lens, page_table, page_size, q_dtype, request_ids):
    """Any function of all of DeepGEMM's inputs, in row order."""
    parts = (blocks, lens, page_table, request_ids)
    return torch.cat([t.reshape(-1).to(torch.int64) for t in parts])


def _select(*, data, out_blocks, **_):
    for row, length in enumerate(data.compress_lens.tolist()):
        generator = torch.Generator().manual_seed(row)
        count = (length + 7) // 8
        ids = torch.randperm(count, generator=generator)[:BLOCKS]
        out_blocks[row] = -1
        out_blocks[row, : len(ids)] = ids.to(torch.int32)


class TestPrefillCandidateBuild(CustomTestCase):
    def _publish(self, *, single_build, num_rows):
        # Two requests of three and two rows; the first row fits the table whole.
        lens = torch.tensor([9, 300, 301, 170, 171], dtype=torch.int32)
        data = DeepGEMMPrefillData(
            k_slots=torch.arange(8),
            request_starts=torch.zeros(5, dtype=torch.int32),
            lens_per_request=[301, 171],
            rows_per_request=[3, 2],
            compress_lens=lens,
            q_fp4=torch.zeros(5, 2, 64, dtype=torch.int8),
            q_sf=torch.zeros(5, 2, dtype=torch.int32),
            weights=torch.zeros(5, 2),
        )
        page_table = torch.tensor([[3, 9]] * 3 + [[5, 4]] * 2, dtype=torch.int32)
        inputs = SimpleNamespace(
            layer_id=20,
            compress_ratio=1,
            kv_page_table=page_table,
            out_raw_indices=torch.zeros(5, 32, dtype=torch.int32),
            out_page_indices=None,
            row_shard=None,
            reset_outputs=lambda: None,
        )
        pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: PAGE,
            get_low_ratio_index_k_fp4=lambda layer_id, slots: None,
        )
        with (
            envs.SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD.override(single_build),
            patch.object(sparse_table, "get_deep_gemm_prefill_data", lambda _: data),
            patch.object(sparse_table, "select_prefill_rows", _select),
            patch.object(sparse_table, "candidate_row_lens", _row_lens),
            patch.object(sparse_table, "build_sparse_indexer_schedule", _schedule),
            patch.object(sparse_table, "sort_candidate_blocks", side_effect=_sort) as s,
            patch.object(torch.cuda, "Event"),
        ):
            backend = sparse_table.SparseTableBackend(
                token_to_kv_pool=pool,
                page_size=256,
                candidate_topk_blocks=BLOCKS,
                candidate_block_size=8,
                selector=SimpleNamespace(can_overlap_streams=False),
            )
            backend.publish_prefill_graph(inputs, num_rows, None)
        return backend._graph_tables[20][0], s.call_count

    def test_padding_first_writes_the_same_table(self):
        for num_rows in (5, 8):
            with self.subTest(num_rows=num_rows):
                expected, _ = self._publish(single_build=False, num_rows=num_rows)
                actual, builds = self._publish(single_build=True, num_rows=num_rows)
                self.assertEqual(builds, 1)
                for a, e in zip(actual, expected, strict=True):
                    self.assertEqual(a.dtype, e.dtype)
                    self.assertTrue(torch.equal(a, e))
                blocks, _, phys_blocks, valid_lens = actual
                self.assertEqual(blocks[0].tolist(), [0, 1, PAD, PAD])
                # Padding rows repeat the last live row, never another request's.
                for t in (blocks, phys_blocks, valid_lens):
                    self.assertEqual(t.shape[0], num_rows)
                    self.assertTrue((t[4:] == t[4]).all())


if __name__ == "__main__":
    unittest.main()
