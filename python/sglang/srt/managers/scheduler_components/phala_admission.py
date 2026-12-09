"""Optional admission policy knobs for long chunked prefills, all off by default.

Ported from the qwen3.8-27b production hot patch, where a cold prompt of
hundreds of thousands of tokens runs for minutes:

- short reserve (and its host-hit margin): a continuing chunk leaves part of
  the chunk budget to a waiting request that fits whole;
- mid boost: a mid-size request that waited long enough prefills whole in a
  larger step while the chunked request keeps one page;
- skip on KV refusal: a request refused for KV does not block the requests
  behind it for a while;
- prefill OOM retract: a prefill allocation miss retracts running decodes and
  retries instead of killing the server;
- prefill decode time: a long prefill step defers prefill for a share of its
  time so running requests decode.
"""

from __future__ import annotations

import logging
import math
import time
from functools import partial
from http import HTTPStatus
from itertools import islice
from typing import TYPE_CHECKING, Callable, List, Optional

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import retract_all
from sglang.srt.managers.schedule_policy import mamba_prefill_chunk_grid
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# Waiting requests the host-hit margin looks at.
_HOST_HIT_SCAN = 16


def _extend_len(req: Req) -> int:
    return len(req.origin_input_ids) + len(req.output_ids) - req.prefix_len


class PhalaAdmission:
    """The knobs of one scheduler. Built without a scheduler, every knob is off."""

    short_reserve = 0
    host_hit_margin = 0
    mid_boost_chunk = 0
    mid_boost_wait_s = 0.0
    mid_boost_min_remain = 0
    skip_no_token_s = 0.0
    oom_retract = False
    decode_time_ratio = 0.0
    decode_time_min_s = 0.0

    def __init__(self, scheduler: Optional[Scheduler] = None):
        self.scheduler = scheduler
        self._prefill_started_at: Optional[float] = None
        self._prefill_deferred_until = 0.0
        if scheduler is None:
            return
        self.short_reserve = envs.SGLANG_CHUNKED_PREFILL_SHORT_RESERVE.get()
        self.host_hit_margin = (
            envs.SGLANG_CHUNKED_PREFILL_SHORT_RESERVE_HOST_HIT_MARGIN.get()
        )
        self.mid_boost_chunk = envs.SGLANG_CHUNKED_PREFILL_MID_BOOST_CHUNK.get()
        self.mid_boost_wait_s = envs.SGLANG_CHUNKED_PREFILL_MID_BOOST_WAIT_S.get()
        self.mid_boost_min_remain = (
            envs.SGLANG_CHUNKED_PREFILL_MID_BOOST_MIN_REMAIN.get()
        )
        self.skip_no_token_s = envs.SGLANG_ADMISSION_SKIP_NO_TOKEN_S.get()
        self.oom_retract = envs.SGLANG_PREFILL_OOM_RETRACT.get()
        self.decode_time_ratio = envs.SGLANG_PREFILL_DECODE_TIME_RATIO.get()
        self.decode_time_min_s = envs.SGLANG_PREFILL_DECODE_TIME_MIN_S.get()
        if (
            self.mid_boost_chunk > 0
            or self.skip_no_token_s > 0
            or self.decode_time_ratio > 0
        ) and (get_parallel().tp_size > 1 or get_parallel().pp_size > 1):
            # These decide on wall-clock time, which ranks would see differently.
            raise ValueError(
                "SGLANG_CHUNKED_PREFILL_MID_BOOST_CHUNK, SGLANG_ADMISSION_SKIP_NO_TOKEN_S "
                "and SGLANG_PREFILL_DECODE_TIME_RATIO require tp_size 1 and pp_size 1"
            )

    # Chunk budget beside a continuing chunked prefill

    def _step(self, chunk_grid: int) -> int:
        """The aligned step a chunk cut lands on: the page, the truncation
        alignment and the mamba chunk grid."""
        s = self.scheduler
        return math.lcm(s.page_size, s.truncation_align_size or 1, chunk_grid)

    def mid_boost(self) -> Optional[int]:
        """The chunk size of this pass if a mid-size request is boosted, which
        then heads the waiting queue; None otherwise.

        Only one request prefills in chunks at a time, so while a cold prompt
        runs for minutes, a request needing more than the short reserve waits
        for all of it. Called after the priority sort: the chunk cap and
        admission must see the same request.
        """
        s = self.scheduler
        if self.mid_boost_chunk <= 0:
            return None
        chunked = s.chunked_req
        if (
            chunked is None
            or len(chunked.origin_input_ids) - chunked.prefix_len
            < self.mid_boost_min_remain
        ):
            return None
        # The chunked request keeps one aligned step of the boost chunk.
        limit = self.mid_boost_chunk - self._step(
            mamba_prefill_chunk_grid(s.tree_cache)
        )
        deadline = time.perf_counter() - self.mid_boost_wait_s
        queue = list(s.waiting_queue.items())
        for i, req in enumerate(queue):
            if (
                self.short_reserve < _extend_len(req) <= limit
                and 0 < req.time_stats.wait_queue_entry_time <= deadline
            ):
                queue.insert(0, queue.pop(i))
                s.waiting_queue.reorder(queue)
                return self.mid_boost_chunk
        return None

    def chunk_cap(
        self, adder: PrefillAdder, boost_chunk: Optional[int]
    ) -> Optional[int]:
        """Cap on a non-final continuing chunk, leaving the rest of the chunk
        budget to waiting requests that fit whole; None for no cap.

        Unlike upstream's ``chunked_req_limit``, the cap does not commit the
        chunk's unfinished rest to the KV budget: as in the fork, a later miss
        relies on SGLANG_PREFILL_OOM_RETRACT."""
        if (
            (boost_chunk is None and self.short_reserve <= 0)
            or adder.waiting_queue_len <= 0
            or adder.dllm_config is not None
            or adder.kv_shard_granule
        ):
            return None
        align = self._step(adder.mamba_chunk_grid)
        if boost_chunk is not None:
            # The chunked request keeps one aligned step.
            return align
        if not self._short_reserve_may_fit(adder):
            return None
        cap = ((adder.rem_chunk_tokens or 0) - self.short_reserve) // align * align
        # Unless that would leave the chunk no aligned length.
        return cap if cap > 0 else None

    def _short_reserve_may_fit(self, adder: PrefillAdder) -> bool:
        """Whether a waiting request may fit whole in the short reserve.

        Admission takes the sorted queue in order and stops at the first request
        that would need cutting, so the head decides. Its prefix not matched yet
        counts as 0, which over-estimates the extend length. With a host-hit
        margin, a request among the first few whose host-tier hit leaves at most
        the reserve to prefill also counts, if its KV fits beside the chunk with
        the margin to spare.
        """
        queue = self.scheduler.waiting_queue
        if len(queue) and _extend_len(next(iter(queue))) <= self.short_reserve:
            return True
        if self.host_hit_margin <= 0:
            return False
        room = (
            int(adder.rem_total_tokens)
            - (adder.rem_chunk_tokens or 0)
            - self.host_hit_margin
        )
        return any(
            req.host_hit_length > 0
            and _extend_len(req) - req.host_hit_length <= self.short_reserve
            and _extend_len(req) < room
            for req in islice(queue, _HOST_HIT_SCAN)
        )

    def skip_kv_refusal(self, req: Req, adder: PrefillAdder) -> bool:
        """Whether admission skips a request refused for KV (NO_TOKEN) and goes
        on to the requests behind it. After that long since its first refusal it
        blocks the queue again, so it cannot starve."""
        if self.skip_no_token_s <= 0 or (
            adder.can_run_list and req is adder.can_run_list[-1]
        ):
            return False
        now = time.perf_counter()
        if req.admission_refused_at is None:
            req.admission_refused_at = now
        return now - req.admission_refused_at <= self.skip_no_token_s

    # Prefill and decode

    def defer_prefill(self, running_batch: ScheduleBatch) -> bool:
        """Whether prefill waits for a share of the last long prefill step's time."""
        if self.decode_time_ratio <= 0:
            return False
        now = time.monotonic()
        if self._prefill_started_at is not None:
            took = now - self._prefill_started_at
            self._prefill_started_at = None
            if took >= self.decode_time_min_s:
                self._prefill_deferred_until = now + self.decode_time_ratio * took
        return (
            now < self._prefill_deferred_until
            and not running_batch.is_empty()
            and not running_batch.is_prefill_only
        )

    def note_batch(self, batch: Optional[ScheduleBatch]) -> None:
        if (
            self.decode_time_ratio > 0
            and batch is not None
            and batch.forward_mode.is_extend()
        ):
            self._prefill_started_at = time.monotonic()

    def oom_reclaim(self, running_batch: ScheduleBatch) -> Optional[Callable[[], bool]]:
        """What a prefill allocation miss calls before it retries, or None."""
        if not self.oom_retract:
            return None
        return partial(self._retract_decodes_for_prefill, running_batch)

    def _retract_decodes_for_prefill(self, running_batch: ScheduleBatch) -> bool:
        """Free KV for a prefill allocation that missed.

        Admission counts the evictable tree, but the allocation can still miss
        and the error would kill the server. Retract decode requests as
        update_running_batch does, the last one too: retract_decode always
        keeps one, and one decode beside a chunked prefill can hold the pool.
        Returns whether any request left the batch.
        """
        s = self.scheduler
        running_batch.filter_batch(
            reqs_to_exclude=s._reqs_finishing_inflight(running_batch)
        )
        if running_batch.is_empty() or (
            running_batch.batch_size() == 1
            and running_batch.reqs[0].beam_group is not None
        ):
            return False
        if s.decode_offload_manager is not None:
            # Pending offload copies may still read the device KV that retraction frees.
            s.decode_offload_manager.drain_before_retraction()
        old_available_tokens = s.token_to_kv_pool_allocator.available_size()
        if running_batch.batch_size() > 1:
            retracted, new_token_ratio, aborted = running_batch.retract_decode(
                s.request_retirer
            )
            s.new_token_ratio_tracker.current = new_token_ratio
        else:
            req = running_batch.reqs[0]
            # retract_decode always keeps one; retract it as retract_all does.
            aborted = retract_all(
                reqs=[req],
                tree_cache=running_batch.tree_cache,
                request_retirer=s.request_retirer,
            )
            retracted = [] if aborted else [req]
            running_batch.filter_batch(keep_indices=[])
        running_batch.batch_is_full = False
        self._settle_retraction(retracted, aborted)
        logger.warning(
            "Prefill out of memory. Retract decode requests. #retracted_reqs: %d, "
            "#aborted_reqs: %d, #new_tokens_gained: %d, #decoding_left: %d",
            len(retracted),
            len(aborted),
            s.token_to_kv_pool_allocator.available_size() - old_available_tokens,
            running_batch.batch_size(),
        )
        return bool(retracted or aborted)

    def _settle_retraction(self, retracted: List[Req], aborted: List[Req]) -> None:
        """As update_running_batch after its retraction: metrics, aborts, requeue."""
        s = self.scheduler
        reporter = s.metrics_reporter
        reporter.num_retracted_reqs = len(retracted)
        if reporter.enable_metrics:
            if retracted:
                reporter.metrics_collector.increment_retracted_reqs(
                    num_retracted_reqs=len(retracted),
                    num_retracted_input_tokens=sum(
                        len(r.origin_input_ids) for r in retracted
                    ),
                    num_retracted_output_tokens=sum(
                        len(r.output_ids) for r in retracted
                    ),
                )
            num_unresumable = sum(
                req.to_finish.status_code == HTTPStatus.SERVICE_UNAVAILABLE
                for req in aborted
            )
            if num_unresumable:
                reporter.metrics_collector.increment_retraction_aborts(num_unresumable)
        for req in aborted:
            s.request_retirer.abort_retracted(req, reason=req.to_finish)
        for req in retracted:
            s._add_request_to_queue(req, is_retracted=True)
