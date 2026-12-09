"""Scheduler-side staging of DeepSeek-V4.1 engram rows from host tables.

Without ATS the forward's gather of random host rows is slow (_sorted_host_reads).
The scheduler knows an extend batch's tokens before its forward, so it hashes them
on the CPU, gathers each layer's rows into pinned memory, and copies them to the GPU
on a side stream while the previous forward runs; the layer only dequantizes them.

TD-private tables (placement cpu_private) cannot be read by the GPU at all, so every
forward's rows come from the CPU (EngramPrivateStager): extend batches as above,
decode and verify (whose newest tokens exist only on the GPU) right before the
forward, from the hash ids the GPU computes.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.engram import (
    Engram,
    EngramEmbedding,
    EngramHasher,
)
from sglang.srt.model_executor.encoder_swa_replay import replay_len
from sglang.srt.runtime_context import get_parallel, get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

# Per engram layer: device table rows (fp8, or packed MXFP4), device e8m0 scales,
# and the event of their copy.
SharedStagedRows = list[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]]
# cpu_private: device records [T, layers, cols_per_rank, record] and their copy's event.
PrivateStagedRows = tuple[torch.Tensor, torch.cuda.Event]
StagedRows = Union[SharedStagedRows, PrivateStagedRows]

_GATHER_THREADS = 16


class EngramRowStager:
    def __init__(
        self,
        hasher: EngramHasher,
        embeds: list[EngramEmbedding],
        device: torch.device,
    ):
        self.hasher = hasher
        # fp8 and e8m0 have no CPU index_select; the gather moves bytes.
        self.tables = [
            (e.weight.data.view(torch.uint8), e.scale.data.view(torch.uint8))
            for e in embeds
        ]
        self.device = device
        self.pool = ThreadPoolExecutor(_GATHER_THREADS)
        # The schedule stream waits on the running forward (the WAR barrier), so
        # copies there would not overlap it; each layer waits on its copy's event.
        self.copy_stream = torch.cuda.Stream(device)

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, hasher: EngramHasher, device: torch.device
    ) -> Optional[EngramRowStager]:
        """A stager when every engram table is shared_host_table_without_ats, or
        the private stager when they are cpu_private."""
        engrams = sorted(
            (m for m in model.modules() if isinstance(m, Engram)),
            key=lambda m: m.layer_hash_index,
        )
        embeds = [m.embed for m in engrams]
        if embeds and all(e.private for e in embeds):
            # The private lookup reads rows by token position, so no Engram layer may
            # run on the decoder SWA replay tail's row subset.
            body = getattr(model, "model", model)
            late = getattr(body, "late_layer_start", None)
            layers = [
                i
                for i, x in enumerate(body.layers)
                if getattr(x, "engram", None) is not None
            ]
            assert late is None or max(layers) < late, (
                f"cpu_private engram layers {layers} must precede the replay tail "
                f"(layer {late}); disable decoder SWA bounded replay"
            )
            return EngramPrivateStager(hasher, embeds, device)
        if not envs.SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING.get():
            return None
        if (
            not embeds
            # Prefill CP hashes the whole prompt and keeps this rank's rows.
            or get_parallel().attn_cp_size > 1
            or not all(e.shared_host_table_without_ats for e in embeds)
        ):
            return None
        for e in embeds:
            e.enable_scheduler_staging()
        return cls(hasher, embeds, device)

    def stage(self, batch: ScheduleBatch) -> Optional[StagedRows]:
        """Stage every engram layer's rows for an extend batch, None to leave the
        lookup to the forward."""
        if not batch.forward_mode.is_extend_without_speculative():
            return None
        debug = envs.SGLANG_DEBUG_ENGRAM_STAGING.get()
        t0 = time.perf_counter() if debug else 0.0
        windows = self._windows(batch)
        if windows is None:
            return None
        ids, _ = self.hasher.hash_windows(*windows)
        if debug:
            t1 = time.perf_counter()
            staged = self._stage_ids(ids)
            logger.info(
                "engram staging: %d tokens, hash %.1f ms, gather + copy issue %.1f ms",
                ids.shape[0],
                (t1 - t0) * 1e3,
                (time.perf_counter() - t1) * 1e3,
            )
            return staged
        return self._stage_ids(ids)

    def stage_forward(self, forward_batch: ForwardBatch) -> None:
        """Shared tables need nothing before a forward: the forward gathers."""

    def _stage_ids(self, ids: torch.Tensor) -> StagedRows:
        staged = []
        for layer, (weight, scale) in enumerate(self.tables):
            layer_ids = ids[:, layer].reshape(-1)
            rows = self._gather(weight, layer_ids)
            scales = self._gather(scale, layer_ids)
            with torch.cuda.stream(self.copy_stream):
                rows = rows.to(self.device, non_blocking=True)
                scales = scales.to(self.device, non_blocking=True)
                copied = torch.cuda.Event()
                copied.record()
            staged.append((rows, scales, copied))
        return staged

    def _windows(
        self, batch: ScheduleBatch
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The host twin of the windows EngramHasher builds on the device: tokens
        [T, n], column s the s-th predecessor, and blocked [T, n], the look-back
        past the sequence start. None unless every extend token is on the host."""
        max_ngram_size = self.hasher.max_ngram_size
        lookback = max_ngram_size - 1
        tokens, positions = [], []
        # The forward's rows: an encoder SWA replay hit extends from its replay
        # start (fold_encoder_swa_replay).
        resets = batch.encoder_swa_reset or []
        replay = [replay_len(p) if r else 0 for r, p in zip(resets, batch.prefix_lens)]
        replay += [0] * (len(batch.reqs) - len(replay))
        for req, prefix, extend, head in zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens, replay, strict=True
        ):
            start, length = prefix - head, extend + head
            fill_ids = req.full_untruncated_fill_ids
            if start + length > len(fill_ids):
                # A decode row's newest token can still be on the device.
                return None
            if length == 0:
                continue
            lo = max(0, start - lookback)
            seg = np.asarray(fill_ids[lo : start + length], dtype=np.int64)
            seg = np.concatenate([np.zeros(lookback - (start - lo), np.int64), seg])
            tokens.append(
                np.lib.stride_tricks.sliding_window_view(seg, max_ngram_size)[:, ::-1]
            )
            positions.append(np.arange(start, start + length))
        if not tokens:
            return None
        positions = torch.from_numpy(np.concatenate(positions))
        blocked = positions.unsqueeze(-1) < torch.arange(max_ngram_size)
        return torch.from_numpy(np.concatenate(tokens)), blocked

    def _gather(self, table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            (ids.numel(), table.shape[1]), dtype=table.dtype, pin_memory=True
        )
        step = -(-ids.numel() // _GATHER_THREADS)
        chunks = [
            self.pool.submit(
                torch.index_select, table, 0, ids[i : i + step], out=out[i : i + step]
            )
            for i in range(0, ids.numel(), step)
        ]
        for chunk in chunks:
            chunk.result()
        return out


class EngramPrivateStager(EngramRowStager):
    """Rows of TD-private engram tables (placement cpu_private). Each rank owns
    whole hash columns of every layer; the CPU gathers its columns' records of a
    forward's tokens into one [T, layers, cols_per_rank, record] buffer, moved by
    one H2D, and the layers dequantize from it (EngramEmbedding.private_lookup).

    Extend batches whose tokens are all on the host are staged by the scheduler on
    a side stream (stage). Every other forward is staged by stage_forward right
    before it runs: the hash ids come from the GPU (verify rows depend on the draft
    tokens), so this waits for the GPU once per forward. It writes into a static
    device buffer, which the captured decode / verify graphs read.
    """

    def __init__(
        self,
        hasher: EngramHasher,
        embeds: list[EngramEmbedding],
        device: torch.device,
    ):
        self.hasher = hasher
        self.embeds = embeds
        self.device = device
        e = embeds[0]
        self.col_lo, self.cols = e.col_lo, e._cols_per_rank
        self.record = e.records.shape[1]
        assert all(
            (x.col_lo, x._cols_per_rank, x.records.shape[1])
            == (self.col_lo, self.cols, self.record)
            for x in embeds
        )
        starts = torch.tensor([x.row_start for x in embeds]).view(1, -1, 1)
        self.row_starts = {"cpu": starts, device.type: starts.to(device)}
        self.threads = max(1, envs.SGLANG_ENGRAM_PRIVATE_GATHER_THREADS.get())
        self.inline_tokens = envs.SGLANG_ENGRAM_PRIVATE_INLINE_TOKENS.get()
        self.pool = ThreadPoolExecutor(self.threads)
        self.copy_stream = torch.cuda.Stream(device)
        capacity = max(get_schedule().chunked_prefill_size or 0, 8192)
        # Zeroed: graph capture reads it before any forward stages rows.
        self.static = torch.zeros(
            self._shape(capacity), dtype=torch.uint8, device=device
        )
        # Host buffers, reused: a pageable H2D returns once its source is consumed.
        # One for the scheduler (stage), one for the forward (stage_forward).
        self._host = {"stage": None, "forward": None}
        for x in embeds:
            x.staged_by_scheduler = True
            x.private_records = x.private_static = self.static

    def _shape(self, num_tokens: int) -> tuple[int, ...]:
        return (num_tokens, len(self.embeds), self.cols, self.record)

    def _host_buffer(self, purpose: str, num_tokens: int) -> torch.Tensor:
        buf = self._host[purpose]
        if buf is None or buf.shape[0] < num_tokens:
            buf = torch.empty(self._shape(max(num_tokens, 1024)), dtype=torch.uint8)
            self._host[purpose] = buf
        return buf[:num_tokens]

    def local_ids(self, hash_ids: torch.Tensor) -> torch.Tensor:
        """[T, layers, cols_per_rank] row ids into this rank's shards."""
        own = hash_ids[:, :, self.col_lo : self.col_lo + self.cols]
        return (own - self.row_starts[own.device.type]).to(torch.int32)

    def gather(self, local: torch.Tensor, out: torch.Tensor) -> None:
        """out [T, layers, cols, record] = each layer's records at local [T, layers,
        cols], in token chunks (index_select cannot write the strided per-layer
        slices, so each chunk goes through a small contiguous buffer). Small
        forwards (decode, verify) gather inline: the pool's handoff costs more."""
        num_tokens = local.shape[0]
        step = max(64, -(-num_tokens // self.threads))

        def chunk(lo: int) -> None:
            hi = min(lo + step, num_tokens)
            tmp = torch.empty((hi - lo) * self.cols, self.record, dtype=torch.uint8)
            for layer, e in enumerate(self.embeds):
                torch.index_select(
                    e.records, 0, local[lo:hi, layer].reshape(-1), out=tmp
                )
                out[lo:hi, layer].copy_(tmp.view(hi - lo, self.cols, self.record))

        starts = range(0, num_tokens, step)
        if num_tokens <= self.inline_tokens:
            for lo in starts:
                chunk(lo)
            return
        for f in [self.pool.submit(chunk, lo) for lo in starts]:
            f.result()

    def _stage_ids(self, ids: torch.Tensor) -> PrivateStagedRows:
        host = self._host_buffer("stage", ids.shape[0])
        self.gather(self.local_ids(ids), host)
        with torch.cuda.stream(self.copy_stream):
            records = host.to(self.device, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
        return records, copied

    def stage_forward(self, forward_batch: ForwardBatch) -> None:
        """Stage the rows of a forward the scheduler did not stage."""
        if (
            forward_batch.engram_staged_rows is not None
            or forward_batch.forward_mode.is_idle()
        ):
            return
        input_ids = forward_batch.input_ids
        num_tokens = input_ids.shape[0]
        if num_tokens == 0:
            return
        hash_ids = self.hasher(input_ids, forward_batch, commit=False)
        local = self.local_ids(hash_ids).cpu()  # waits for the GPU
        host = self._host_buffer("forward", num_tokens)
        self.gather(local, host)
        if num_tokens <= self.static.shape[0]:
            records = self.static
        else:
            # Only eager forwards are this large; captured graphs read the static buffer.
            records = torch.empty(
                self._shape(num_tokens), dtype=torch.uint8, device=self.device
            )
        records[:num_tokens].copy_(host)
        for e in self.embeds:
            e.private_records = records
