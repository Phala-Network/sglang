"""CPU tests for TD-private Engram table loading, shard ownership and history."""

import mmap
import random
import threading
import unittest
from array import array
from concurrent.futures import Future
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.environ import envs
from sglang.srt.layers import engram, engram_staging
from sglang.srt.layers.engram import EngramEmbedding, EngramHasher, EngramLayout
from sglang.srt.layers.engram_staging import EngramPrivateStager
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4 import DeepseekV4Model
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


def private_stager(embeds, *, native, image_token_id=None, pipelined=False):
    hasher = tiny_hasher("cpu")
    hasher.image_token_id = image_token_id
    with (
        patch.object(torch.cuda, "Stream"),
        envs.SGLANG_OPT_ENGRAM_PRIVATE_NATIVE_STAGING.override(native),
        envs.SGLANG_OPT_ENGRAM_PRIVATE_PIPELINED_STAGING.override(pipelined),
    ):
        stager = EngramPrivateStager(hasher, embeds, torch.device("cpu"), 1)
    return stager


def stage_rows(stager, batch):
    with patch.object(torch.cuda, "stream", return_value=nullcontext()):
        records, _ = stager.stage(batch)
    return records.clone()  # On the CPU the staged rows alias the host buffer.


def extend_batch(rows, *, vocab, seed=0):
    """One request per (prefix, extend) pair, over tokens drawn from ``vocab``."""
    draw = random.Random(seed)
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        encoder_swa_reset=None,
        prefix_lens=[prefix for prefix, _ in rows],
        extend_lens=[extend for _, extend in rows],
        reqs=[
            SimpleNamespace(
                full_untruncated_fill_ids=array(
                    "q", draw.choices(vocab, k=prefix + extend)
                )
            )
            for prefix, extend in rows
        ],
    )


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

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_native_staging_matches_the_torch_path(self):
        text = list(range(16))
        # Image pads clamp to the image token and cut every older predecessor.
        media = [*text, 9, 9, MM_PAD_SHIFT_VALUE, MM_PAD_SHIFT_VALUE + 77]
        cases = [
            ([(0, 1)], None, text),
            ([(4, 128)], None, [-16, -1, 0, 15]),
            ([(1, 2), (2, 63), (300, 1), (5, 64), (0, 700)], None, text),
            ([(0, 3), (2, 900), (17, 300)], 9, media),
        ]
        for rank in (0, 1):
            with published_topology(tp_size=2, ranks={"world_rank": rank}):
                for mxfp4 in (False, True):
                    embeds, _ = load_tables(mxfp4)
                    for rows, image, vocab in cases:
                        batch = extend_batch(rows, vocab=vocab)
                        native, plain = (
                            private_stager(embeds, native=on, image_token_id=image)
                            for on in (True, False)
                        )
                        self.assertIsNotNone(native.native)
                        self.assertIsNone(plain.native)
                        with self.subTest(rank=rank, mxfp4=mxfp4, rows=rows):
                            want = stage_rows(plain, batch)
                            self.assertEqual(want.shape[0], sum(n for _, n in rows))
                            self.assertTrue(
                                torch.equal(stage_rows(native, batch), want)
                            )

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_native_staging_rejects_out_of_range_tokens_like_torch(self):
        with published_topology(tp_size=2, ranks={"world_rank": 0}):
            embeds, _ = load_tables(False)
            for native in (False, True):
                stager = private_stager(embeds, native=native)
                self.assertEqual(stager.native is not None, native)
                for token in (-17, 16):
                    with (
                        self.subTest(native=native, token=token),
                        self.assertRaises(IndexError),
                    ):
                        stage_rows(stager, extend_batch([(4, 3)], vocab=[token]))

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_native_staging_owns_the_host_buffer_while_writing(self):
        """No worker writes before the previous copy ends or after stage raises."""
        with published_topology(tp_size=2, ranks={"world_rank": 0}):
            embeds, _ = load_tables(False)
            stager = private_stager(embeds, native=True)
            batch = extend_batch([(0, 256)], vocab=list(range(16)))
            steps, late_worker = [], threading.Event()

            def stage(tokens, blocked, out, lo, hi):
                if lo == 0:
                    late_worker.set()
                    raise RuntimeError("worker failed")
                late_worker.wait(5)
                threading.Event().wait(0.05)
                steps.append("write")

            stager.native = SimpleNamespace(stage=stage)
            stager._copied["extend"] = SimpleNamespace(
                synchronize=lambda: steps.append("fence")
            )
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                stage_rows(stager, batch)
            self.assertEqual(steps, ["fence", "write", "write", "write"])

            # A rejected second submit must also fence the first worker.
            steps.clear()
            submit = stager.pool.submit
            late_worker.clear()

            def write(*args):
                late_worker.wait(5)
                steps.append("write")

            def reject_second(fn, *args):
                if args[-2] != 0:
                    late_worker.set()
                    raise RuntimeError("submit failed")
                return submit(fn, *args)

            stager.native = SimpleNamespace(stage=write)

            with (
                patch.object(stager.pool, "submit", reject_second),
                self.assertRaisesRegex(RuntimeError, "submit failed"),
            ):
                stage_rows(stager, batch)
            self.assertEqual(steps, ["fence", "write"])

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_pipelined_staging_matches_the_native_path(self):
        """Sizes around the part size, with several batches in flight."""
        part = engram_staging._PIPELINE_PART_TOKENS
        vocab = [*range(16), MM_PAD_SHIFT_VALUE + 77]
        rows = [
            [(0, 1)],
            [(3, 64), (0, 1)],
            [(1, 4 * part - 1), (300, 2), (0, part)],
            [(0, 5 * part)],
        ]
        for rank in (0, 1):
            with published_topology(tp_size=2, ranks={"world_rank": rank}):
                for mxfp4 in (False, True):
                    embeds, _ = load_tables(mxfp4)
                    plain, pipelined = (
                        private_stager(
                            embeds, native=True, image_token_id=9, pipelined=on
                        )
                        for on in (False, True)
                    )
                    batches = [
                        extend_batch(row, vocab=vocab, seed=i)
                        for i, row in enumerate(rows)
                    ]
                    wants = [stage_rows(plain, batch) for batch in batches]
                    with (
                        self.subTest(rank=rank, mxfp4=mxfp4),
                        patch.object(torch.cuda, "stream", return_value=nullcontext()),
                    ):
                        futures = [pipelined.stage(batch) for batch in batches]
                        # Retraction and output appends change a request's ids in place.
                        for batch in batches:
                            for req in batch.reqs:
                                req.full_untruncated_fill_ids[:] = array(
                                    "q", [5] * len(req.full_untruncated_fill_ids)
                                )
                        for want, layers in zip(wants, futures, strict=True):
                            for i, layer in enumerate(layers):
                                records, _ = layer.result(30)
                                self.assertTrue(torch.equal(records[:, 0], want[:, i]))

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_pipelined_staging_fences_its_host_buffers(self):
        """A batch's workers write only after the previous batch's copies end, each
        part is copied after its gathers, and a failure reaches every layer."""
        with published_topology(tp_size=2, ranks={"world_rank": 0}):
            embeds, _ = load_tables(False)
            stager = private_stager(embeds, native=True, pipelined=True)
            steps = []
            events = [
                SimpleNamespace(synchronize=partial(steps.append, f"fence {i}"))
                for i in range(2)
            ]
            stager.copy_stream = SimpleNamespace(
                record_event=lambda: events[sum(s == "copied" for s in steps) - 1],
                synchronize=lambda: steps.append("drain"),
            )
            real_copy = stager._copy_layer

            def copy_layer(*args):
                steps.append("copied")
                return real_copy(*args)

            stager._copy_layer = copy_layer
            batch = extend_batch([(0, 40)], vocab=list(range(16)))
            with patch.object(torch.cuda, "stream", return_value=nullcontext()):
                for layer in stager.stage(batch):
                    layer.result(30)
                self.assertEqual(steps, ["copied", "copied"])
                steps.clear()

                def fail(*args):
                    steps.append("write")
                    raise RuntimeError("worker failed")

                stager.layer_natives = [SimpleNamespace(stage=fail)] * 2
                for layer in stager.stage(batch):
                    with self.assertRaisesRegex(RuntimeError, "worker failed"):
                        layer.result(30)
                self.assertEqual(steps[:2], ["fence 0", "fence 1"])
                self.assertEqual(steps[-1], "drain")

                # A rejected submit must also wait for the workers already running.
                steps.clear()
                started, rejected = threading.Event(), threading.Event()
                submit = stager.pool.submit

                def write(*args):
                    started.set()
                    rejected.wait(5)
                    steps.append("write")

                def reject_second(fn, *args):
                    if steps.count("submit"):
                        started.wait(5)
                        rejected.set()
                        raise RuntimeError("submit failed")
                    steps.append("submit")
                    return submit(fn, *args)

                stager.layer_natives = [SimpleNamespace(stage=write)] * 2
                with patch.object(stager.pool, "submit", reject_second):
                    for layer in stager.stage(batch):
                        with self.assertRaisesRegex(RuntimeError, "submit failed"):
                            layer.result(30)
                self.assertEqual(steps[-3:], ["submit", "write", "drain"])

                # The forward blocks on these futures, so a failed drain must not
                # leave one pending.
                stager.layer_natives = [SimpleNamespace(stage=fail)] * 2
                stager.copy_stream.synchronize = fail
                for layer in stager.stage(batch):
                    with self.assertRaisesRegex(RuntimeError, "worker failed"):
                        layer.result(30)

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_lookup_reads_its_own_pipelined_layer(self):
        with published_topology(tp_size=2, ranks={"world_rank": 0}):
            embeds, _ = load_tables(False)
            rows = [Future(), Future()]
            stream = SimpleNamespace(wait_event=lambda event: waited.append(event))
            waited, seen = [], []
            for i, layer in enumerate(rows):
                records = torch.full((3, 1, 3, 132), i, dtype=torch.uint8)
                records.record_stream = lambda stream: None
                layer.set_result((records, f"copied {i}"))
            with (
                patch.object(torch.cuda, "current_stream", return_value=stream),
                patch.object(
                    engram,
                    "engram_dequant_private",
                    side_effect=lambda records, layer, *_: seen.append(
                        int(records[0, layer, 0, 0])
                    ),
                ),
                patch.object(EngramEmbedding, "_reduce_owned_rows", lambda _, out: out),
            ):
                for i, embed in enumerate(embeds):
                    embed.private_lookup(torch.zeros(3, 6, dtype=torch.int64), i, rows)
            self.assertEqual(seen, [0, 1])
            self.assertEqual(waited, ["copied 0", "copied 1"])

    def test_lookup_break_commits_the_live_batch_history(self):
        """Decode hashes from this history: a hash that moves into the lookup break
        must commit the replayed batch's rows, not the capture-time batch's."""
        own, moved = tiny_hasher("cpu"), tiny_hasher("cpu")
        ids = torch.tensor([3, 4, 5, 6, 7, 8, 0, 0])
        rows = SimpleNamespace(
            embed_rows=lambda ids, batch, cp: torch.zeros(ids.shape[0], 1)
        )
        for slots, lens, history in (
            ([2, 5], [4, 2], [[0, 0, 0], [9, 9, 9]]),
            ([5, 7], [1, 5], [[1, 2, 3], [3, 4, 5]]),
        ):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor(slots),
                extend_seq_lens=torch.tensor(lens),
                extend_seq_lens_cpu=lens,
                extend_start_loc=torch.tensor([0, lens[0]]),
                positions=torch.arange(8) + 3,
                out_cache_loc=torch.tensor([1] * 6 + [0] * 2),
                engram_history=torch.tensor(history, dtype=torch.int32),
            )
            own(ids, batch)
            with patch.object(
                engram,
                "get_tc_piecewise_forward_context",
                return_value=SimpleNamespace(forward_batch=batch),
            ):
                engram._bcg_engram_embed.run_eager(
                    rows, torch.zeros(8, 6), False, torch.empty(8, 1), moved, ids
                )
            self.assertTrue(own.history[slots].any(-1).all())
            self.assertTrue(torch.equal(moved.history, own.history))

    def test_only_a_full_private_lookup_break_takes_the_hash(self):
        """Anywhere else the hash would be lost, or its ids are read."""

        def can_hash(*, records=object(), breaks=True, late=20, on=True):
            layer = SimpleNamespace(
                embed=SimpleNamespace(records=records), breaks_graph=lambda _: breaks
            )
            model = SimpleNamespace(
                start_layer=0,
                end_layer=3,
                late_layer_start=late,
                layers=[SimpleNamespace(engram=e) for e in (None, layer, layer)],
            )
            with envs.SGLANG_OPT_ENGRAM_HASH_IN_LOOKUP.override(on):
                return DeepseekV4Model._engram_lookup_can_hash(model, None)

        self.assertTrue(can_hash())
        self.assertTrue(can_hash(late=None))
        for kwargs in (
            {"on": False},
            {"records": None},
            {"breaks": False},
            {"late": 1},
        ):
            with self.subTest(**kwargs):
                self.assertFalse(can_hash(**kwargs))

    @unittest.skipUnless(hasattr(mmap, "MADV_HUGEPAGE"), "Linux anonymous mappings")
    def test_native_build_failure_keeps_the_torch_path(self):
        with published_topology(tp_size=2, ranks={"world_rank": 0}):
            embeds, _ = load_tables(False)
            with (
                patch.object(
                    engram_staging, "load_engram_native", side_effect=OSError("no g++")
                ),
                self.assertLogs(engram_staging.logger, "WARNING") as logs,
            ):
                stager = private_stager(embeds, native=True, pipelined=True)
            self.assertNotIn("no g++", "".join(logs.output))
            self.assertIsNone(logs.records[0].exc_info)
            self.assertIsNone(stager.native)
            self.assertIn("pipelined staging is off", logs.output[-1])
            batch = extend_batch([(0, 70)], vocab=list(range(16)))
            self.assertEqual(stage_rows(stager, batch).shape[0], 70)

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
