"""TD-private engram tables (placement cpu_private): the CPU gather of a rank's
hash columns plus the dequantize of the staged records equals the device-table
lookup, summed over the TP shards. CPU only."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.layers.engram import EngramEmbedding, EngramHasher, shard_range
from sglang.srt.layers.engram_staging import EngramPrivateStager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

DIM = 256
RECORD = DIM + DIM // FP8_BLOCK_SIZE
# Two layers, six hash columns of uneven sizes each.
BOUNDS = [(0, 37, 80, 101, 150, 173, 211), (0, 29, 61, 110, 131, 170, 197)]


def _table(rows: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    weight = torch.randn(rows, DIM, generator=gen).to(torch.float8_e4m3fn)
    # e8m0 bytes 100..140 (scales 2**-27..2**13), byte 0 included for the 2**-127 case.
    scale = torch.randint(100, 141, (rows, DIM // FP8_BLOCK_SIZE), generator=gen)
    scale[0, 0] = 0
    return weight, scale.to(torch.uint8).view(torch.float8_e8m0fnu)


def _device_embed(weight, scale, row_start, rows) -> EngramEmbedding:
    """The device-table layout of one rank, for its torch lookup path."""
    e = EngramEmbedding.__new__(EngramEmbedding)
    nn.Module.__init__(e)
    e.dim, e.tp_size, e.host_table, e.records = DIM, 1, None, None
    e._sort_host_reads = False
    e.row_start, e.rows = row_start, rows
    e.weight = nn.Parameter(weight[row_start : row_start + rows], requires_grad=False)
    e.scale = nn.Parameter(scale[row_start : row_start + rows], requires_grad=False)
    return e


def _private_embed(weight, scale, row_start, rows, col_lo, cols) -> EngramEmbedding:
    """The cpu_private layout of one rank: interleaved records of its shard."""
    e = EngramEmbedding.__new__(EngramEmbedding)
    nn.Module.__init__(e)
    e.dim, e.tp_size, e.host_table = DIM, 1, None
    e.row_start, e.rows, e.col_lo, e._cols_per_rank = row_start, rows, col_lo, cols
    e.records = torch.cat(
        [
            weight[row_start : row_start + rows].view(torch.uint8),
            scale[row_start : row_start + rows].view(torch.uint8),
        ],
        dim=1,
    )
    return e


def _stager(embeds, threads: int, inline_tokens: int = 0) -> EngramPrivateStager:
    stager = EngramPrivateStager.__new__(EngramPrivateStager)
    stager.embeds = embeds
    stager.col_lo, stager.cols, stager.record = (
        embeds[0].col_lo,
        embeds[0]._cols_per_rank,
        RECORD,
    )
    starts = torch.tensor([e.row_start for e in embeds]).view(1, -1, 1)
    stager.row_starts = {"cpu": starts}
    stager.threads, stager.inline_tokens = threads, inline_tokens
    # No pool when every gather runs inline: using it would fail.
    stager.pool = ThreadPoolExecutor(threads) if inline_tokens == 0 else None
    return stager


class TestEngramPrivateConfig(CustomTestCase):
    def test_private_defaults_and_explicit_values(self):
        expected = EngramConfig("cpu_private", "none", "collective")
        self.assertEqual(EngramConfig.from_dict({"placement": "cpu_private"}), expected)
        self.assertEqual(
            EngramConfig.from_dict(
                {
                    "placement": "cpu_private",
                    "replication": "none",
                    "lookup": "collective",
                }
            ),
            expected,
        )

    def test_private_rejects_incompatible_options(self):
        for key, value in (("replication", "per_node"), ("lookup", "peer_read")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, value):
                EngramConfig.from_dict({"placement": "cpu_private", key: value})


class TestEngramPrivateLookup(CustomTestCase):
    def _check(
        self, tp_size: int, num_tokens: int, threads: int, inline_tokens: int = 0
    ):
        gen = torch.Generator().manual_seed(tp_size * 1000 + num_tokens)
        tables = [_table(b[-1], gen) for b in BOUNDS]
        columns = len(BOUNDS[0]) - 1
        # Random row ids inside each column's segment, as the hash produces them.
        ids = torch.stack(
            [
                torch.stack(
                    [
                        torch.randint(b[c], b[c + 1], (num_tokens,), generator=gen)
                        for c in range(columns)
                    ],
                    dim=-1,
                )
                for b in BOUNDS
            ],
            dim=1,
        )
        cols = columns // tp_size
        private_sum = device_sum = 0
        for rank in range(tp_size):
            device, private = [], []
            for (weight, scale), b in zip(tables, BOUNDS):
                lo, hi = shard_range(b[-1], b, rank, tp_size)
                device.append(_device_embed(weight, scale, lo, hi - lo))
                private.append(
                    _private_embed(weight, scale, lo, hi - lo, rank * cols, cols)
                )
            stager = _stager(private, threads, inline_tokens)
            staged = torch.empty(
                num_tokens, len(BOUNDS), cols, RECORD, dtype=torch.uint8
            )
            stager.gather(stager.local_ids(ids), staged)
            for layer, e in enumerate(private):
                e.private_records = staged
                got = e.private_lookup(ids[:, layer], layer, None)
                want = device[layer]._owned_rows(ids[:, layer])
                # Bit for bit: the all-reduce of both layouts sums the same values.
                self.assertTrue(torch.equal(got, want), (tp_size, rank, layer))
                private_sum = private_sum + got.float()
                device_sum = device_sum + want.float()
        # The shards together are the whole lookup (each row owned by one rank).
        full = torch.stack(
            [
                _device_embed(w, s, 0, b[-1])._owned_rows(ids[:, layer]).float()
                for layer, ((w, s), b) in enumerate(zip(tables, BOUNDS))
            ]
        ).sum(0)
        torch.testing.assert_close(private_sum, device_sum, rtol=0, atol=0)
        torch.testing.assert_close(private_sum, full, rtol=0, atol=0)

    def test_single_rank(self):
        self._check(tp_size=1, num_tokens=50, threads=2)

    def test_two_ranks(self):
        self._check(tp_size=2, num_tokens=300, threads=4)

    def test_three_ranks_uneven_chunks(self):
        self._check(tp_size=3, num_tokens=1001, threads=8)

    def test_small_forward_gathers_inline(self):
        self._check(tp_size=2, num_tokens=300, threads=4, inline_tokens=512)

    def test_staged_records_past_the_forward_are_ignored(self):
        """A graph reads the static buffer for its padded token count; rows past
        the real tokens hold an older forward's records and stay finite."""
        gen = torch.Generator().manual_seed(7)
        weight, scale = _table(BOUNDS[0][-1], gen)
        e = _private_embed(weight, scale, 0, BOUNDS[0][-1], 0, 6)
        stager = _stager([e], 2)
        ids = torch.randint(0, 37, (8, 1, 6), generator=gen)
        staged = torch.zeros(16, 1, 6, RECORD, dtype=torch.uint8)
        stager.gather(stager.local_ids(ids), staged[:8])
        e.private_records = staged
        got = e.private_lookup(torch.zeros(16, 6, dtype=torch.int64), 0, None)
        want = _device_embed(weight, scale, 0, BOUNDS[0][-1])._owned_rows(ids[:, 0])
        self.assertTrue(torch.equal(got[:8], want))
        self.assertTrue(torch.isfinite(got[8:].float()).all())
        # Scheduler-staged records hold only the real tokens: padding reads zeros.
        e.private_records = staged[:8]
        padded = e.private_lookup(torch.zeros(16, 6, dtype=torch.int64), 0, None)
        self.assertTrue(torch.equal(padded[:8], want))
        self.assertFalse(padded[8:].any())

    def test_load_writes_the_shard_into_records(self):
        gen = torch.Generator().manual_seed(11)
        weight, scale = _table(BOUNDS[1][-1], gen)
        lo, hi = shard_range(BOUNDS[1][-1], BOUNDS[1], 1, 2)
        e = _private_embed(weight, scale, lo, hi - lo, 3, 3)
        e.records.zero_()
        e.weight = nn.Parameter(
            e.records[:, :DIM].view(torch.float8_e4m3fn), requires_grad=False
        )
        e.scale = nn.Parameter(
            e.records[:, DIM:].view(torch.float8_e8m0fnu), requires_grad=False
        )
        e._load_rows(e.weight, weight)
        e._load_rows(e.scale, scale)
        self.assertTrue(
            torch.equal(e.records[:, :DIM], weight[lo:hi].view(torch.uint8))
        )
        self.assertTrue(torch.equal(e.records[:, DIM:], scale[lo:hi].view(torch.uint8)))


class TestEngramHashWithoutCommit(CustomTestCase):
    def test_decode_peek_matches_and_keeps_history(self):
        hasher = EngramHasher.__new__(EngramHasher)
        nn.Module.__init__(hasher)
        hasher.max_ngram_size = 3
        hasher.pad_id = 0
        hasher.image_token_id = None
        hasher.token_map = torch.arange(16)
        hasher.multipliers = torch.tensor([[3, 5, 7]])
        hasher.primes = torch.tensor([[[11, 13], [17, 19]]])
        hasher.offsets = torch.zeros(1, 4, dtype=torch.int64)
        hasher._cpu_hash_params = None
        hasher.init_history(num_req_slots=2, device="cpu")
        hasher.history[:2] = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)

        class _Mode:
            def is_idle(self):
                return False

            def is_extend(self):
                return False

            def is_decode(self):
                return True

        batch = type("FB", (), {})()
        batch.forward_mode = _Mode()
        batch.req_pool_indices = torch.tensor([0, 1])
        batch.positions = torch.tensor([5, 9])
        batch.out_cache_loc = torch.tensor([10, 11])
        before = hasher.history.clone()
        peek = hasher(torch.tensor([6, 7]), batch, commit=False)
        self.assertTrue(torch.equal(hasher.history, before))
        ids = hasher(torch.tensor([6, 7]), batch)
        self.assertTrue(torch.equal(peek, ids))
        self.assertFalse(torch.equal(hasher.history, before))


if __name__ == "__main__":
    unittest.main()
