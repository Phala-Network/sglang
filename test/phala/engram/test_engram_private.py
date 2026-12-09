"""TD-private engram tables (placement cpu_private): the CPU gather of a rank's
hash columns plus the dequantize of the staged records equals the device-table
lookup, summed over the TP shards. CPU only."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.arg_groups.engram_config import EngramConfig, EngramPlacement
from sglang.srt.environ import envs
from sglang.srt.layers import engram_staging
from sglang.srt.layers.engram import (
    Engram,
    EngramEmbedding,
    EngramHasher,
    shard_range,
)
from sglang.srt.layers.engram_staging import EngramPrivateStager, EngramRowStager
from sglang.test.test_utils import CustomTestCase

DIM = 256
SCALES = DIM // FP8_BLOCK_SIZE
RECORD = DIM + SCALES
# Two layers, six hash columns of uneven sizes each.
BOUNDS = [(0, 37, 80, 101, 150, 173, 211), (0, 29, 61, 110, 131, 170, 197)]


def _table(
    rows: int, gen: torch.Generator, mxfp4: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    if mxfp4:
        weight = torch.randint(0, 256, (rows, DIM // 2), generator=gen)
        weight = weight.to(torch.uint8)
    else:
        weight = torch.randn(rows, DIM, generator=gen).to(torch.float8_e4m3fn)
    # e8m0 bytes 100..140 (scales 2**-27..2**13), byte 0 included for the 2**-127 case.
    scale = torch.randint(100, 141, (rows, SCALES), generator=gen)
    scale[0, 0] = 0
    return weight, scale.to(torch.uint8).view(torch.float8_e8m0fnu)


def _device_embed(weight, scale, row_start, rows) -> EngramEmbedding:
    """The device-table layout of one rank, for its torch lookup path."""
    e = EngramEmbedding.__new__(EngramEmbedding)
    nn.Module.__init__(e)
    e.dim, e.tp_size, e.host_table, e.records = DIM, 1, None, None
    e.mxfp4 = weight.dtype == torch.uint8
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
    e.mxfp4 = weight.dtype == torch.uint8
    e.row_bytes = weight.shape[1]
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
        embeds[0].records.shape[1],
    )
    starts = torch.tensor([e.row_start for e in embeds]).view(1, -1, 1)
    stager.row_starts = {"cpu": starts}
    stager.threads, stager.inline_tokens = threads, inline_tokens
    # No pool when every gather runs inline: using it would fail.
    stager.pool = ThreadPoolExecutor(threads) if inline_tokens == 0 else None
    return stager


class TestEngramPrivateLookup(CustomTestCase):
    def _check(
        self,
        tp_size: int,
        num_tokens: int,
        threads: int,
        inline_tokens: int = 0,
        mxfp4: bool = False,
    ):
        gen = torch.Generator().manual_seed(tp_size * 1000 + num_tokens)
        tables = [_table(b[-1], gen, mxfp4) for b in BOUNDS]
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
                num_tokens, len(BOUNDS), cols, stager.record, dtype=torch.uint8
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

    def test_mxfp4_records(self):
        self._check(tp_size=2, num_tokens=100, threads=2, mxfp4=True)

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


class TestEngramPrivateConfig(CustomTestCase):
    def test_cpu_private_needs_unreplicated_all_reduce(self):
        config = EngramConfig.from_dict({"placement": "cpu_private"})
        self.assertEqual(config.placement, EngramPlacement.CPU_PRIVATE)
        EngramConfig.from_dict({"placement": "cpu_private", "lookup": "all_reduce"})
        for bad in (
            {"lookup": "peer_read"},
            {"lookup": "all_to_all"},
            {"replication": "per_node"},
            {"replication": "group_shards", "group_size": 8, "group_store": "/x"},
        ):
            with self.assertRaises(ValueError, msg=bad):
                EngramConfig.from_dict({"placement": "cpu_private", **bad})


def _hook_cfg(**overrides):
    cfg = dict(
        engram_config={"placement": "cpu_private"},
        tp_size=2,
        attn_dp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        enable_prefill_cp=False,
        enable_nvidia_megakernel=False,
        nnodes=1,
        pp_size=1,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


class TestEngramPrivateHook(CustomTestCase):
    """deepseek_v4_hook._resolve_engram_config on a dsv41-like model with 16 hash
    columns (8 heads, max n-gram 3)."""

    def _resolve(self, **overrides):
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            hf_text_config=SimpleNamespace(engram_n_heads=8, engram_max_ngram_size=3),
        )
        platform = SimpleNamespace(is_cuda=True, is_hip=False)
        with (
            mock.patch.object(
                deepseek_v4_hook, "resolving_view", return_value=_hook_cfg(**overrides)
            ),
            mock.patch.object(
                deepseek_v4_hook, "model_config_of", return_value=model_config
            ),
            mock.patch.object(deepseek_v4_hook, "get_platform", return_value=platform),
            mock.patch.object(deepseek_v4_hook, "is_npu", return_value=False),
            mock.patch.object(deepseek_v4_hook, "declare_resolution") as declare,
        ):
            deepseek_v4_hook._resolve_engram_config(object())
        return declare.call_args.kwargs["engram_config"]

    def test_accepts_tp2(self):
        config = self._resolve()
        self.assertEqual(config.placement, EngramPlacement.CPU_PRIVATE)

    def test_rejects_unsupported_layouts(self):
        for bad in (
            {"enable_prefill_cp": True},
            {"dcp_size": 2},
            {"attn_dp_size": 2},
            {"enable_nvidia_megakernel": True},
            {"tp_size": 3},  # 16 columns do not divide over 3 ranks
        ):
            with self.subTest(**bad), self.assertRaises(ValueError):
                self._resolve(**bad)


class _Body(nn.Module):
    def __init__(self, engram_layers: list[int], num_layers: int, late=None):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = nn.Module()
            layer.engram = None
            if i in engram_layers:
                engram = Engram.__new__(Engram)
                nn.Module.__init__(engram)
                engram.layer_hash_index = engram_layers.index(i)
                gen = torch.Generator().manual_seed(i)
                weight, scale = _table(BOUNDS[0][-1], gen)
                engram.embed = _private_embed(weight, scale, 0, BOUNDS[0][-1], 0, 6)
                layer.engram = engram
            self.layers.append(layer)
        self.late_layer_start = late


class TestEngramPrivateStagerWiring(CustomTestCase):
    def test_from_model_picks_private_stager_without_host_staging(self):
        model = nn.Module()
        model.model = _Body([0, 2], 4)
        with (
            envs.SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING.override(False),
            mock.patch.object(engram_staging, "EngramPrivateStager") as private,
        ):
            stager = EngramRowStager.from_model(model, "hasher", torch.device("cpu"))
        self.assertIs(stager, private.return_value)
        hasher, embeds, _ = private.call_args.args
        self.assertEqual(hasher, "hasher")
        self.assertEqual(
            embeds,
            [model.model.layers[0].engram.embed, model.model.layers[2].engram.embed],
        )

    def test_from_model_rejects_engram_on_the_replay_tail(self):
        model = nn.Module()
        model.model = _Body([0, 2], 4, late=2)
        with (
            mock.patch.object(engram_staging, "EngramPrivateStager"),
            self.assertRaises(AssertionError),
        ):
            EngramRowStager.from_model(model, None, torch.device("cpu"))

    def test_stage_forward_skips_staged_idle_and_empty_batches(self):
        stager = EngramPrivateStager.__new__(EngramPrivateStager)
        stager.hasher = mock.Mock(side_effect=AssertionError("hashed"))

        def batch(staged=None, idle=False, num_tokens=4):
            return SimpleNamespace(
                engram_staged_rows=staged,
                forward_mode=SimpleNamespace(is_idle=lambda: idle),
                input_ids=torch.zeros(num_tokens, dtype=torch.int64),
            )

        for forward_batch in (
            batch(staged=(torch.empty(0), None)),
            batch(idle=True),
            batch(num_tokens=0),
        ):
            stager.stage_forward(forward_batch)
        stager.hasher.assert_not_called()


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
