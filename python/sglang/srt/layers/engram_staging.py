"""Staging of DeepSeek-V4.1 Engram rows from shared and TD-private host tables.

Without ATS the forward's gather of random host rows is slow (_sorted_host_reads).
The scheduler knows an extend batch's tokens before its forward, so it hashes them
on the CPU, gathers each layer's rows into pinned memory, and copies them to the GPU
on a side stream while the previous forward runs; the layer only dequantizes them.

Private tables are inaccessible to the GPU. Decode and verify hash their device
tokens before the forward, then copy the selected records into a graph-stable buffer.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch

from sglang.srt.arg_groups.engram_config import EngramPlacement
from sglang.srt.environ import envs
from sglang.srt.layers.engram import (
    Engram,
    EngramEmbedding,
    EngramHasher,
)
from sglang.srt.layers.engram_native import load_engram_native
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
from sglang.srt.model_executor.encoder_swa_replay import replay_len
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    max_speculative_num_draft_tokens,
)
from sglang.srt.utils.framework_log_privacy import safe_exception_type

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

# Per engram layer: device table rows (fp8, or packed MXFP4), device e8m0 scales,
# and the event of their copy.
SharedStagedRows = list[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]]
PrivateStagedRows = tuple[torch.Tensor, torch.cuda.Event]
StagedRows = SharedStagedRows | PrivateStagedRows

_GATHER_THREADS = 16


class EngramRowStager:
    # Whether each target forward blocks the host until its token ids are computed.
    forward_waits_for_ids = False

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
        """Find the model's Engram layers in checkpoint hash order."""
        config = get_exec().offload.engram_config
        private = config is not None and config.placement == EngramPlacement.CPU_PRIVATE
        if not private and not envs.SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING.get():
            return None
        engrams = sorted(
            (m for m in model.modules() if isinstance(m, Engram)),
            key=lambda m: m.layer_hash_index,
        )
        embeds = [m.embed for m in engrams]
        if private and embeds:
            body = getattr(model, "model", model)
            late = getattr(body, "late_layer_start", None)
            if late is not None and any(
                getattr(layer, "engram", None) is not None
                for layer in body.layers[late:]
            ):
                raise ValueError(
                    "cpu_private Engram layers must precede the decoder SWA replay tail"
                )
            # Positional lookup requires the same ordering as the model's hash output.
            if [m.layer_hash_index for m in engrams] != list(range(len(engrams))):
                raise ValueError(
                    "cpu_private needs all Engram layers on the same pipeline stage"
                )
            graph_bs = get_exec().graph.cuda_graph_config.decode.bs or [1]
            capacity = max(graph_bs) * (max_speculative_num_draft_tokens() or 1)
            return EngramPrivateStager(hasher, embeds, device, capacity)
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
    """Stage interleaved records for the rank's hash columns in all Engram layers."""

    forward_waits_for_ids = True

    def __init__(
        self,
        hasher: EngramHasher,
        embeds: list[EngramEmbedding],
        device: torch.device,
        capacity: int,
    ):
        self.hasher = hasher
        self.embeds = embeds
        self.device = device
        first = embeds[0]
        self.col_lo, self.cols = first.col_lo, first._cols_per_rank
        self.record = first.records.shape[1]
        assert all(
            (e.col_lo, e._cols_per_rank, e.records.shape[1])
            == (self.col_lo, self.cols, self.record)
            for e in embeds
        )
        starts = torch.tensor([e.row_start for e in embeds], device="cpu").view(
            1, -1, 1
        )
        self.row_starts = {"cpu": starts, device.type: starts.to(device)}
        self.threads = envs.SGLANG_ENGRAM_PRIVATE_GATHER_THREADS.get()
        self.inline_tokens = envs.SGLANG_ENGRAM_PRIVATE_INLINE_TOKENS.get()
        self.pool = ThreadPoolExecutor(self.threads)
        self.copy_stream = torch.cuda.Stream(device)
        self.static = torch.zeros(
            self._shape(capacity), dtype=torch.uint8, device=device
        )
        # Keep host buffers pageable on confidential GPUs. The scheduler and
        # forward own separate buffers. Fence each H2D before reusing its source.
        self._host = {}
        self._copied = {}
        self.native = (
            self._native_stager()
            if envs.SGLANG_OPT_ENGRAM_PRIVATE_NATIVE_STAGING.get()
            else None
        )
        for e in embeds:
            e.staged_by_scheduler = True
            e.private_records = e.private_static = self.static

    def _native_stager(self) -> Optional[Any]:
        """The GIL-free hash and gather, or None to keep the torch path."""
        hasher = self.hasher
        try:
            module = load_engram_native()
        except Exception as exc:
            logger.warning(
                "Engram native staging build failed (%s). Using the torch path.",
                safe_exception_type(exc),
            )
            return None
        params = (hasher.token_map, hasher.multipliers, hasher.primes, hasher.offsets)
        image = hasher.image_token_id
        return module.Stager(
            *(p.cpu().contiguous().numpy() for p in params),
            [e.records.numpy() for e in self.embeds],
            [e.row_start for e in self.embeds],
            self.col_lo,
            self.cols,
            hasher.pad_id,
            -1 if image is None else image,
            MM_PAD_SHIFT_VALUE,
        )

    def _shape(self, count: int) -> tuple[int, int, int, int]:
        return count, len(self.embeds), self.cols, self.record

    def local_ids(self, ids: torch.Tensor) -> torch.Tensor:
        own = ids[:, :, self.col_lo : self.col_lo + self.cols]
        return (own - self.row_starts[ids.device.type]).to(torch.int32)

    def gather(self, local: torch.Tensor, out: torch.Tensor) -> None:
        n = local.shape[0]
        step = max(64, -(-n // self.threads))

        def chunk(lo):
            hi = min(lo + step, n)
            tmp = torch.empty(
                (hi - lo) * self.cols, self.record, dtype=torch.uint8, device="cpu"
            )
            for layer, e in enumerate(self.embeds):
                torch.index_select(
                    e.records, 0, local[lo:hi, layer].reshape(-1), out=tmp
                )
                out[lo:hi, layer].copy_(tmp.view(hi - lo, self.cols, self.record))

        starts = range(0, n, step)
        if n <= self.inline_tokens:
            for lo in starts:
                chunk(lo)
        else:
            for future in [self.pool.submit(chunk, lo) for lo in starts]:
                future.result()

    def _gather_native(
        self, tokens: torch.Tensor, blocked: torch.Tensor, out: torch.Tensor
    ) -> None:
        n = tokens.shape[0]
        step = max(64, -(-n // self.threads))
        args = tokens.contiguous().numpy(), blocked.contiguous().numpy(), out.numpy()
        chunks = []
        try:
            for lo in range(0, n, step):
                chunks.append(
                    self.pool.submit(self.native.stage, *args, lo, min(lo + step, n))
                )
        finally:
            # Submitted workers still own the host buffer if a later submit fails.
            wait(chunks)
        for chunk in chunks:
            chunk.result()

    def _host_rows(self, purpose: str, n: int) -> torch.Tensor:
        """The purpose's host buffer, once its previous copy no longer reads it."""
        if purpose in self._copied:
            self._copied[purpose].synchronize()
        host = self._host.get(purpose)
        if host is None or host.shape[0] < n:
            host = torch.empty(self._shape(n), dtype=torch.uint8, device="cpu")
            self._host[purpose] = host
        return host[:n]

    def _gather_host(self, purpose: str, ids: torch.Tensor) -> torch.Tensor:
        local = self.local_ids(ids).cpu()
        host = self._host_rows(purpose, ids.shape[0])
        self.gather(local, host)
        return host

    def stage(self, batch: ScheduleBatch) -> Optional[PrivateStagedRows]:
        if not batch.forward_mode.is_extend_without_speculative():
            return None
        windows = self._windows(batch)
        if windows is None:
            return None
        if self.native is not None:
            host = self._host_rows("extend", windows[0].shape[0])
            self._gather_native(*windows, host)
        else:
            ids, _ = self.hasher.hash_windows(*windows)
            host = self._gather_host("extend", ids)
        with torch.cuda.stream(self.copy_stream):
            records = host.to(self.device, non_blocking=True)
            copied = self.copy_stream.record_event()
        self._copied["extend"] = copied
        return records, copied

    def stage_forward(self, batch: ForwardBatch, *, replay: bool) -> None:
        if batch.engram_staged_rows is not None or batch.forward_mode.is_idle():
            return
        n = batch.input_ids.shape[0]
        if n == 0:
            return
        ids = self.hasher(batch.input_ids, batch, commit=False)
        host = self._gather_host("forward", ids)
        if n <= self.static.shape[0]:
            records = self.static
        else:
            assert not replay, "Engram staging must cover every captured decode bucket"
            records = torch.empty(self._shape(n), dtype=torch.uint8, device=self.device)
        records[:n].copy_(host, non_blocking=True)
        self._copied["forward"] = torch.cuda.current_stream(self.device).record_event()
        for e in self.embeds:
            e.private_records = records
