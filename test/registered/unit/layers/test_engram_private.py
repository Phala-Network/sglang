"""CPU tests for TD-private Engram table loading, shard ownership and history."""

import mmap
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.layers.engram import EngramEmbedding, EngramHasher, EngramLayout
from sglang.srt.layers.engram_staging import EngramPrivateStager
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYOUT = EngramLayout(
    max_ngram_size=4,
    layer_ids=(1, 14),
    num_embeddings=(112, 252),
    primes=(((11, 13), (17, 19), (23, 29)), ((31, 37), (41, 43), (47, 53))),
    n_heads=2,
    head_dim=128,
)


def tiny_hasher(device):
    vocab = {str(i): i for i in range(16)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab)))
    hasher = EngramHasher(LAYOUT, tokenizer, 0, len(vocab)).to(device)
    hasher.init_history(16, device)
    return hasher


def load_tables(mxfp4):
    """Use identical checkpoint tensors on every rank, including nonuniform scales."""
    get_context().override(
        "test", engram_config=EngramConfig.from_dict({"placement": "cpu_private"})
    )
    gen = torch.Generator().manual_seed(147)
    tables, embeds = [], []
    for i, rows in enumerate(LAYOUT.num_embeddings):
        embed = EngramEmbedding(
            rows,
            LAYOUT.head_dim,
            LAYOUT.layer_ids[i],
            LAYOUT.column_bounds(i),
            mxfp4=mxfp4,
        )
        if mxfp4:
            weight = torch.randint(
                256, (rows, embed.row_bytes), dtype=torch.uint8, generator=gen
            )
        else:
            weight = torch.randn(rows, embed.dim, generator=gen).to(torch.float8_e4m3fn)
        scale = torch.randint(
            100,
            141,
            (rows, embed.dim // FP8_BLOCK_SIZE),
            dtype=torch.uint8,
            generator=gen,
        )
        scale[0, 0] = 0
        scale = scale.view(torch.float8_e8m0fnu)
        embed.weight.weight_loader(embed.weight, weight)
        embed.scale.weight_loader(embed.scale, scale)
        embeds.append(embed)
        tables.append((weight, scale))
    return embeds, tables


class TestEngramPrivate(CustomTestCase):
    def test_placement_and_collective(self):
        private = {"placement": "cpu_private"}
        expected = EngramConfig(placement="cpu_private")
        self.assertEqual(EngramConfig.from_dict(private), expected)
        self.assertEqual(
            EngramConfig.from_dict({**private, "lookup": "collective"}), expected
        )
        self.assertEqual(
            EngramConfig.from_dict({**private, "lookup": "all_reduce"}).lookup,
            "all_reduce",
        )
        for key, value in (
            ("replication", "per_node"),
            ("replication", "group_shards"),
            ("lookup", "peer_read"),
            ("lookup", "reduce_scatter"),
            ("lookup", "all_to_all"),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, value):
                EngramConfig.from_dict({**private, key: value})

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_host_shards_and_gather(self):
        for rank in (0, 1):
            with published_topology(tp_size=2, ranks={"world_rank": rank}):
                for mxfp4 in (False, True):
                    embeds, tables = load_tables(mxfp4)
                    for embed in embeds:
                        self.assertIsNone(embed.host_table.device_ptr)
                        self.assertFalse(embed.records.is_pinned())
                        self.assertEqual(embed.host_table.nbytes, embed.records.numel())
                        self.assertEqual(
                            embed.weight.data_ptr(), embed.records.data_ptr()
                        )
                        self.assertEqual(embed.lookup, "all_reduce")
                    for n in (13, 513):
                        hasher = tiny_hasher("cpu")
                        tokens = torch.arange(n * 4).view(n, 4) % 16
                        ids, _ = hasher.hash_windows(
                            tokens, torch.zeros_like(tokens, dtype=torch.bool)
                        )
                        with patch.object(torch.cuda, "Stream"):
                            stager = EngramPrivateStager(
                                hasher, embeds, torch.device("cpu"), n
                            )
                        self.assertEqual(stager.col_lo, rank * 3)
                        self.assertEqual(stager.cols, 3)
                        out = torch.empty_like(stager.static)
                        with stager.pool:
                            stager.gather(stager.local_ids(ids), out)
                        for i, (weight, scale) in enumerate(tables):
                            all_records = torch.cat(
                                (weight.view(torch.uint8), scale.view(torch.uint8)),
                                dim=1,
                            )
                            want = all_records[
                                ids[:, i, stager.col_lo : stager.col_lo + stager.cols]
                            ]
                            self.assertTrue(torch.equal(out[:, i], want))

    def test_private_rows_rebuilt_after_retraction(self):
        from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
            NgramEmbeddingManager,
        )

        with (
            published_topology(tp_size=2, ranks={"world_rank": 0}),
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "stream"),
        ):
            embeds, _ = load_tables(False)
            stager = EngramPrivateStager(
                tiny_hasher("cpu"), embeds, torch.device("cpu"), 4
            )
            manager = NgramEmbeddingManager(
                enabled=False, table=None, n=0, engram_stager=stager
            )
            batch = SimpleNamespace(
                reqs=[
                    SimpleNamespace(full_untruncated_fill_ids=ids)
                    for ids in ([1, 2], [3, 4])
                ],
                forward_mode=ForwardMode.EXTEND,
                encoder_swa_reset=None,
                prefix_lens=[0, 0],
                extend_lens=[2, 2],
            )
            with stager.pool:
                manager.prepare_for_forward(batch, chunked_req=None)
                records, copied = batch.engram_staged_rows
                expected = records[2:].clone()
                batch.reqs.pop(0)
                batch.prefix_lens.pop(0)
                batch.extend_lens.pop(0)
                manager.prepare_for_forward(batch, chunked_req=None)
                copied.synchronize.assert_called_once()
                self.assertTrue(torch.equal(batch.engram_staged_rows[0], expected))
                batch.forward_mode = ForwardMode.DECODE
                manager.prepare_for_forward(batch, chunked_req=None)
                self.assertIsNone(batch.engram_staged_rows)

    def test_hash_peek_preserves_decode_history(self):
        hasher = tiny_hasher("cpu")
        hasher.history[:2] = torch.tensor([[0, 1, 2], [2, 3, 4]])
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.arange(2),
            positions=torch.tensor([4, 6]),
            out_cache_loc=torch.tensor([3, 0]),
        )
        tokens = torch.tensor([5, 7])
        history = hasher.history.clone()
        peek = hasher(tokens, batch, commit=False)
        self.assertTrue(torch.equal(history, hasher.history))
        self.assertTrue(torch.equal(peek, hasher(tokens, batch)))
        self.assertEqual(hasher.history[:2].tolist(), [[1, 2, 5], [2, 3, 4]])


if __name__ == "__main__":
    unittest.main()
