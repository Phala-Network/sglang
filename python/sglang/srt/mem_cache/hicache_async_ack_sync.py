"""phala: pipelined HiCache ready-count sync (SGLANG_ENABLE_HICACHE_ASYNC_ACK_SYNC).

check_hicache_events MIN-reduces each rank's ready ack counts every step, a
blocking collective on the critical path. With the env set, the reduce is
issued without waiting in step N and consumed in step N + 1, for the D2H/H2D
ack queues and the L3 storage queues alike:

- Acks finish in queue order and queues only grow at the tail, so a prefix
  ready on every rank in step N is still there in step N + 1. The scheduler
  thread is the only consumer of every counted queue.
- Write/load acks are consumed up to the agreed ack object, so a blocking
  drain in between (write_back eviction) is never counted twice.
- Storage queues are counted after this step's drain, and every consumer
  outside the step (reset, linker or storage attach/detach) drops the pending
  round first; a dropped round only leaves its entries for the next one, and
  the first step after a drop drains nothing.
- The digest (reclaim victims, live `timeout` prefetches) is asserted when
  the round is consumed, so the prefetch-deadline vote runs then, over the
  fixed set of prefetches that digest covered, instead of over the live set.
  The vote and _drain_backup's written-prefix reduce stay blocking
  collectives on steps with live L3 prefetches or backup acks.

A late drain keeps host locks, staging and a prefetch's completion one step
longer. Unsupported modes keep the synchronous sync. Drop this module once
upstream #45795 (async ready-count sync, L2 only for now) covers the storage
queues.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


def _consume_count(queue, snapshot, agreed: int) -> int:
    """Acks to pop from the head of ``queue``: up to and including the agreed
    last ready ack, or 0 if a blocking drain consumed it in between."""
    if agreed <= 0:
        return 0
    target = snapshot[agreed - 1]
    for i, ack in enumerate(queue):
        if ack is target:
            return i + 1
    return 0


class HiCacheAsyncAckSync:
    def __init__(self, cache: UnifiedRadixCache, group):
        self.cache = cache
        self.group = group
        # (work, counts, write_snap, load_snap, extra_pool_names, digest, voting)
        self.pending: Optional[tuple] = None
        # The consumed round's live timeout prefetches, voted on this step.
        self._voting: tuple = ()
        self._logged_fallback = False

    @classmethod
    def create(cls, cache: UnifiedRadixCache) -> Optional[HiCacheAsyncAckSync]:
        if not envs.SGLANG_ENABLE_HICACHE_ASYNC_ACK_SYNC.get():
            return None
        groups = [
            g
            for g in (cache.attn_cp_group, cache.attn_tp_group)
            if g is not None and dist.get_world_size(group=g) > 1
        ]
        group = groups[0] if len(groups) == 1 else None
        if not groups and cache.tp_world_size > 1:
            group = cache.tp_group
        reason = None
        if cache.cache_controller is None:
            reason = "no host cache controller"
        elif cache.pp_size > 1:
            reason = "pipeline parallelism"
        elif get_parallel().dp_size > 1:
            reason = "data parallelism"
        elif get_disagg().disaggregation_mode != "null":
            reason = "PD disaggregation"
        elif cache.host_memory_mode != "cache":
            reason = "buffer-only host memory"
        elif group is None:
            reason = "a single attention rank or several attention groups"
        if reason is not None:
            logger.info("HiCache async ack sync not applied (%s)", reason)
            return None
        ranks = dist.get_process_group_ranks(group)
        logger.info("HiCache async ack sync on a gloo group over ranks %s", ranks)
        return cls(
            cache,
            dist.new_group(ranks, backend="gloo", use_local_synchronization=True),
        )

    def active(self) -> bool:
        """Whether this step takes the pipelined sync; drops the pending round
        when it does not, so the synchronous sync counts from scratch."""
        cache = self.cache
        policy = get_memory().hicache_write_policy
        if (
            policy in ("write_through", "write_through_selective")
            and cache.cache_controller.write_policy == policy
            and not cache.is_write_back
            and cache.buffer_pipeline is None
            and cache.linker is None
            and not cache.storage_kv_events_enabled
        ):
            return True
        self.drop()
        if not self._logged_fallback:
            logger.info("HiCache async ack sync: this cache mode stays synchronous")
            self._logged_fallback = True
        return False

    def drop(self, wait: bool = True) -> None:
        if self.pending is not None and wait:
            self.pending[0].wait()
        self.pending = None
        self._voting = ()

    def consume(self) -> tuple[int, int, tuple[int, ...], tuple]:
        """The previous step's agreed counts, shaped like _sync_hicache_ready_counts."""
        if self.pending is None:
            return 0, 0, (), ()
        work, counts, write_snap, load_snap, extra_pool_names, digest, voting = (
            self.pending
        )
        self.pending = None
        work.wait()
        values = list(map(int, counts.tolist()))
        if not digest == values[-2] == -values[-1]:
            raise RuntimeError(
                "write_back duplicate-reclaim victims or live storage prefetches "
                "diverged across TP ranks"
            )
        self._voting = voting
        cc = self.cache.cache_controller
        return (
            _consume_count(cc.ack_write_queue, write_snap, values[0]),
            _consume_count(cc.ack_load_queue, load_snap, values[1]),
            tuple(values[2:-2]),
            extra_pool_names,
        )

    def vote_prefetch_deadlines(self) -> None:
        """UnifiedRadixCache._vote_prefetch_deadlines over the prefetches the
        consumed digest covered: the same length on every rank. One retired
        since votes 0 and is left alone."""
        operations, self._voting = self._voting, ()
        if not operations:
            return
        cache = self.cache
        live = []
        for operation in operations:
            info = cache.ongoing_prefetch.get(operation.handle)
            live.append(info is not None and info.operation is operation)
        verdicts = torch.tensor(
            [
                int(is_live and cache._prefetch_deadline_expired(operation))
                for operation, is_live in zip(operations, live)
            ],
            dtype=torch.int,
            device="cpu",
        )
        cache._all_reduce(verdicts, dist.ReduceOp.MAX)
        for operation, is_live, verdict in zip(operations, live, verdicts.tolist()):
            if verdict and is_live:
                cache._mark_prefetch_deadline_expired(operation)
                cache.cache_controller.terminate_prefetch(operation)

    def issue(self) -> None:
        """Start this step's reduce, after this step's drain."""
        assert self.pending is None
        cache = self.cache
        cc = cache.cache_controller
        write_snap = cc.ack_write_queue[: cache._count_ready_acks(cc.ack_write_queue)]
        load_snap = cc.ack_load_queue[: cache._count_ready_acks(cc.ack_load_queue)]
        storage_queue_sizes = ()
        extra_pool_names = ()
        if cache.enable_storage:
            extra_release_queues = getattr(cc, "extra_host_mem_release_queues", {})
            extra_pool_names = tuple(extra_release_queues)
            storage_queue_sizes = (
                cc.prefetch_hit_queue.qsize(),
                cc.ack_prefetch_queue.qsize(),
                cc.ack_backup_queue.qsize(),
                cc.host_mem_release_queue.qsize(),
                *(extra_release_queues[name].qsize() for name in extra_pool_names),
            )
        digest = cache._hicache_sync_digest()
        # What the digest covers of the live set (see _hicache_sync_digest).
        voting = ()
        if cache.enable_storage and cache.prefetch_stop_policy == "timeout":
            voting = tuple(info.operation for info in cache.ongoing_prefetch.values())
        counts = torch.tensor(
            [len(write_snap), len(load_snap), *storage_queue_sizes, digest, -digest],
            dtype=torch.int64,
            device="cpu",
        )
        work = dist.all_reduce(
            counts, op=dist.ReduceOp.MIN, group=self.group, async_op=True
        )
        self.pending = (
            work,
            counts,
            write_snap,
            load_snap,
            extra_pool_names,
            digest,
            voting,
        )
