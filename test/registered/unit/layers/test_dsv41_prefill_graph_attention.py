"""Prefill work kept inside the CUDA graph runs over padding rows, so replays must
neutralize those rows' inputs and outputs whatever an earlier request left."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend as backend_module
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DSV4AttnMetadata,
    DSV4Metadata,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

LIMIT = 16
HEADS = 64


def _core(rows: int, fill: int, low_ratios: tuple) -> DSV4AttnMetadata:
    core = DSV4AttnMetadata(
        page_size=256,
        page_table=torch.zeros(rows, 4, dtype=torch.int32),
        raw_out_loc=torch.arange(rows),
        cuda_int32_kwargs={},
        seq_lens_casual=torch.arange(rows, dtype=torch.int32),
        positions_casual=torch.arange(rows, dtype=torch.int32),
        # Padding rows hold this forward's values too: nothing upstream clears them.
        swa_page_indices=torch.full((rows, 128), fill, dtype=torch.int32),
        swa_topk_lengths=torch.full((rows,), 100, dtype=torch.int32),
        index_topk=512,
        present_ratios=low_ratios,
        swa_out_cache_loc=torch.zeros(rows, dtype=torch.int32),
    )
    core.c4_sparse_topk_lengths = None
    core.c0_flashmla_metadata = object()
    core.c4_flashmla_metadata = core.c128_flashmla_metadata = None
    for ratio in low_ratios:
        core.set_sparse_topk(
            ratio,
            page_indices=torch.full((rows, 512), -1, dtype=torch.int32),
            topk_lengths=torch.full((rows,), 512, dtype=torch.int32),
            raw_indices=torch.full((rows, 512), -1, dtype=torch.int32),
        )
    core.c1_flashmla_metadata = core.c2_flashmla_metadata = object()
    return core


def _batch(rows: int, live: int, fill: int):
    positions = torch.arange(rows) + fill
    positions[live:] = 0
    return SimpleNamespace(
        rows=rows,
        positions=positions,
        fill=fill,
        global_num_token_non_padded_cpu=live,
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=None,
        encoder_swa_replay=False,
        out_cache_loc=torch.zeros(rows, dtype=torch.int64),
    )


def _backend(limit: int = LIMIT, ratios=(0, 0, 0)) -> DeepseekV4AttnBackend:
    ratios = list(ratios)
    pool = DeepSeekV4TokenToKVPool(
        max_num_reqs=2,
        swa_size=1024,
        c4_size=0,
        c128_size=0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=256,
        swa_page_size=256,
        dtype=torch.float8_e4m3fn,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=len(ratios),
        device="cpu",
        enable_memory_saver=False,
        compression_ratios=ratios,
        kv_source_layers=[ratios.index(r) for r in (1, 2) if r in ratios],
        full_size=1024,
    )
    backend = DeepseekV4AttnBackend(
        SimpleNamespace(
            device="cpu",
            dtype=torch.bfloat16,
            page_size=256,
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros(2, 1024, dtype=torch.int32), row_width=1024
            ),
            hisparse_coordinator=None,
            is_draft_worker=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            model_config=SimpleNamespace(
                head_dim=512,
                v_head_dim=512,
                context_len=1024,
                hf_text_config=SimpleNamespace(
                    model_type="deepseek_v41",
                    index_n_heads=32,
                    index_head_dim=8,
                    index_source_layer_ids=[],
                ),
            ),
        )
    )
    # The constructor admits CUDA only.
    backend._graph_attention_max_rows = limit

    def build(batch, *, max_seq_len_override, use_prefill_cuda_graph):
        core = _core(batch.rows, batch.fill, backend.low_ratios)
        metadata = DSV4Metadata(core, indexer_metadata=None)
        metadata.low_ratio_req_indices = torch.zeros(batch.rows, dtype=torch.int64)
        metadata.low_ratio_pos_i64 = batch.positions
        return metadata

    # The page and index planners need CUDA kernels.
    backend._build_forward_metadata = build
    backend._prefill_graph_context_width = lambda batch: 1024
    return backend


class _Recorder(TorchDispatchMode):
    """A CUDA graph on the CPU: ``replay`` runs the same ops on the same addresses."""

    def __init__(self):
        super().__init__()
        self._ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self._ops.append((func, args, kwargs or {}, out))
        return out

    def replay(self):
        for func, args, kwargs, out in self._ops:
            new = func(*args, **kwargs)
            if new.data_ptr() != out.data_ptr():
                out.copy_(new)


class _PrefillGraphCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(page_size=256)
        override.install()
        self.addCleanup(override.restore)

    def _capture(self, backend, rows):
        batch = _batch(rows, live=rows, fill=1)
        return backend.init_forward_metadata_for_breakable_cuda_graph_capture(batch)

    def _replay(self, backend, metadata, *, rows, live, fill):
        batch = _batch(rows, live=live, fill=fill)
        backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
            metadata, batch
        )
        return batch


class TestPrefillGraphAttention(_PrefillGraphCase):
    def test_only_small_buckets_leave_the_sparse_path(self):
        backend = _backend()
        for rows, captured in ((LIMIT + 1, False), (LIMIT, True), (4, True)):
            with self.subTest(rows=rows):
                metadata = self._capture(backend, rows)
                batch = self._replay(backend, metadata, rows=rows, live=2, fill=3)
                self.assertEqual(backend.captures_prefill_attention(), captured)
                self.assertEqual(
                    backend._use_sparse_prefill(batch, num_qo_tokens=rows),
                    not captured,
                )
                # Paged attention reads pool slots, which the top-k breaks skip
                # writing when only the sparse path consumes them.
                self.assertEqual(
                    backend._low_ratio_prefill_reads_page_indices(batch), captured
                )

    def test_replays_refresh_the_captured_addresses(self):
        backend = _backend()
        large, small = self._capture(backend, LIMIT), self._capture(backend, 4)
        # A kernel captured for each bucket keeps these views.
        views = [
            (m.prefill_graph_inputs.swa_page_indices, m.prefill_graph_inputs.padding)
            for m in (large, small)
        ]
        self._replay(backend, large, rows=LIMIT, live=LIMIT, fill=7)
        self.assertTrue((views[0][0] == 7).all())
        for bucket, (metadata, rows, live) in enumerate(
            ((small, 4, 3), (large, LIMIT, 5), (small, 4, 0), (large, LIMIT, LIMIT))
        ):
            self._replay(backend, metadata, rows=rows, live=live, fill=20 + bucket)
            core = metadata.core_attn_metadata
            indices, padding = views[0 if metadata is large else 1]
            self.assertEqual(core.swa_page_indices.data_ptr(), indices.data_ptr())
            self.assertTrue((indices[:live] == 20 + bucket).all())
            # No slot of an earlier request, nor of this batch, in padding rows.
            self.assertTrue((indices[live:] == 0).all())
            self.assertTrue((core.swa_topk_lengths[:live] == 100).all())
            self.assertTrue((core.swa_topk_lengths[live:] == 1).all())
            self.assertEqual(padding.tolist(), [r >= live for r in range(rows)])

    def test_every_pass_plans_once_and_zeroes_padding(self):
        backend = _backend()
        metadata = self._capture(backend, 4)
        batch = self._replay(backend, metadata, rows=4, live=3, fill=5)
        plans = []

        def attend(*, q, layer, **_):
            plan = backend.forward_metadata.core_attn_metadata.c0_flashmla_metadata
            plans.append((layer.layer_id, plan))
            out = torch.ones(4, HEADS, 512)
            out[3] = float("nan")
            return out

        with (
            patch.object(backend, "forward", side_effect=attend),
            patch.object(backend_module, "_create_flashmla_metadata", object),
        ):
            for _ in range(2):  # warmup, then capture over the same metadata
                for layer_id in range(3):
                    out = backend.forward_captured_prefill(
                        torch.zeros(4, HEADS, 512),
                        SimpleNamespace(layer_id=layer_id),
                        batch,
                        compress_ratio=0,
                        attn_sink=torch.zeros(HEADS),
                    )
                    self.assertTrue((out[:3] == 1).all())
                    self.assertTrue((out[3] == 0).all())
        first, second = [p for _, p in plans[:3]], [p for _, p in plans[3:]]
        self.assertEqual(len(set(map(id, first))), 1)
        self.assertEqual(len(set(map(id, second))), 1)
        self.assertIsNot(first[0], second[0])

    def _record_pass(self, backend, rows, breaks, kernel_reads):
        """Captures a full top-k layer (1), then a candidate source (2) and its
        consumer (3), as two segments; the top-k breaks run before each segment."""
        batch = _batch(rows, live=rows, fill=1)
        core = backend.forward_metadata.core_attn_metadata
        table = torch.zeros(rows, 512, dtype=torch.int32)

        def attend(layer_id, ratio):
            backend.forward_captured_prefill(
                torch.zeros(rows, HEADS, 512),
                SimpleNamespace(layer_id=layer_id, tp_q_head_num=HEADS, v_head_dim=512),
                batch,
                compress_ratio=ratio,
                attn_sink=torch.zeros(HEADS),
            )

        def flash_mla(*, q, indices, extra_indices_in_kvcache, **_):
            # Clones are recorded too: a replay shows what its kernels would read.
            kernel_reads.append((indices.clone(), extra_indices_in_kvcache.clone()))
            return (torch.ones(rows, 1, HEADS, 512),)

        # The constructor binds the kernel on CUDA only.
        backend._swa_interleaved = False
        backend._flash_mla_with_kvcache = flash_mla
        backend.prefill_candidates = SimpleNamespace(
            # Scores every bucket row from the published table, as the selector does.
            consume_prefill_captured=lambda inputs, _: inputs.out_page_indices.copy_(
                table
            )
        )
        with _Recorder() as first:
            attend(1, 2)
        with _Recorder() as second:
            attend(2, 1)
            backend._low_ratio_index_topk_captured(
                SimpleNamespace(layer_id=3, compress_ratio=1, indexer=None), None, None
            )
            attend(3, 1)
        breaks[rows] = (core, table, first, second)

    def test_padding_rows_name_no_compressed_slot(self):
        """A padding row must not read a request's compressed KV, whichever writer
        filled its top-k and whatever bucket ran before."""
        backend = _backend(ratios=(0, 2, 1, 1))
        self.assertEqual(backend.low_ratios, (1, 2))
        # DeepGEMM's index pool is not built on the CPU.
        pool = backend.token_to_kv_pool
        breaks, reads, metadata = {}, {LIMIT: [], 4: []}, {}
        with (
            patch.object(backend_module, "_maybe_precompute_flashmla_sched_meta"),
            patch.object(backend_module, "_create_flashmla_metadata", object),
            patch.object(pool, "get_index_k_page_size", return_value=64),
        ):
            for rows in (LIMIT, 4):
                metadata[rows] = self._capture(backend, rows)
                self._record_pass(backend, rows, breaks, reads[rows])
        for step, (rows, per_request) in enumerate(
            (
                (LIMIT, [LIMIT]),  # fills every shared row
                (4, [2]),  # one request, right after a bucket switch
                (LIMIT, [3, 1, 5]),  # several, right after a switch back
                (4, [1, 2]),
                (4, [4]),
                (LIMIT, [6]),
            )
        ):
            with self.subTest(rows=rows, per_request=per_request):
                live = sum(per_request)
                self._replay(backend, metadata[rows], rows=rows, live=live, fill=50)
                core, table, first, second = breaks[rows]
                request = torch.repeat_interleave(torch.tensor(per_request))
                slots = 10_000 * (step + 1) + 1000 * request[:, None]
                slots = (slots + torch.arange(512)).to(torch.int32)
                # A full top-k break writes the live rows only.
                core.sparse_page_indices(2)[:live] = slots
                first.replay()
                core.sparse_page_indices(1)[:live] = slots + 1
                # The candidate source pads its table with the last live row.
                table[:] = slots[torch.arange(rows).clamp_max(live - 1)] + 2
                second.replay()
                self.assertEqual(len(reads[rows]), 3)
                for layer, (swa, compressed) in enumerate(reads[rows]):
                    swa, compressed = swa[:, 0], compressed[:, 0]
                    self.assertTrue(torch.equal(compressed[:live], slots + layer))
                    self.assertTrue((compressed[live:] == -1).all())
                    self.assertTrue((swa[:live] == 50).all())
                    self.assertTrue((swa[live:] == 0).all())


class TestPrefillGraphProjections(_PrefillGraphCase):
    def test_replays_project_live_rows_and_zero_padding(self):
        rows, hidden = LIMIT, 6
        generator = torch.Generator().manual_seed(0)
        weight = lambda n: torch.randn(hidden, n, generator=generator)
        kv, score, q, w = weight(512), weight(512), weight(32 * 8), weight(32)
        layer = SimpleNamespace(
            layer_id=2,
            compress_ratio=2,
            freqs_cis=torch.arange(1.0, 65.0),
            compressor=SimpleNamespace(
                use_fused_gate=False, project=lambda x: (x @ kv, x @ score)
            ),
            indexer=SimpleNamespace(
                uses_candidates=True,
                queries=lambda x, f: (x @ q).view(-1, 32, 8) * f.view(-1, 1, 1),
                head_weights=lambda x: x @ w,
            ),
        )
        # Attention stays at its breaks: only the projections need the padding flags.
        backend = _backend(limit=0)
        backend.low_ratios = (2,)
        x, q_lora = torch.zeros(rows, hidden), torch.zeros(rows, hidden)
        with (
            envs.SGLANG_OPT_DSV41_PREFILL_GRAPH_SOURCE_PROJECTIONS.override(True),
            patch.object(DeepseekV4AttnBackend, "low_ratio_prefill_graph", True),
            patch.object(backend, "_low_ratio_in_prefill_graph", return_value=True),
            patch.object(backend, "_low_ratio_compress_torch") as compress,
            patch.object(backend, "_low_ratio_index_topk_captured") as index,
            patch.object(
                backend_module,
                "_bcg_low_ratio_source_projections",
                side_effect=AssertionError("the projections ended a graph segment"),
            ),
        ):
            metadata = self._capture(backend, rows)
            self.assertFalse(backend.captures_prefill_attention())
            with _Recorder() as graph:
                backend.forward_low_ratio_sources(
                    layer=layer,
                    x=x,
                    q_lora=q_lora,
                    positions=metadata.low_ratio_pos_i64,
                    forward_batch=_batch(rows, live=rows, fill=1),
                )
            projected = (
                *compress.call_args.kwargs["projected"],
                *index.call_args.args[1:],
            )
            for live in (rows, 5, 0, 9):
                batch = self._replay(
                    backend, metadata, rows=rows, live=live, fill=10 + live
                )
                for source in (x, q_lora):
                    source.normal_(generator=generator)
                    source[live:] = float("nan")
                graph.replay()
                freqs = layer.freqs_cis[batch.positions]
                expected = (
                    x @ kv,
                    x @ score,
                    layer.indexer.queries(q_lora, freqs),
                    x @ w,
                )
                for got, want in zip(projected, expected, strict=True):
                    torch.testing.assert_close(got[:live], want[:live].to(got.dtype))
                    self.assertTrue((got[live:] == 0).all())


if __name__ == "__main__":
    unittest.main()
