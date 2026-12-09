"""SGLANG_ENABLE_HICACHE_ASYNC_ACK_SYNC: the per-step ready-count sync, one step late."""

import os
import tempfile
import unittest
from collections import namedtuple
from datetime import timedelta
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.mem_cache import hicache_async_ack_sync as ack_sync
from sglang.srt.mem_cache.hicache_async_ack_sync import (
    HiCacheAsyncAckSync,
    _consume_count,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.hicache_write_back_fixtures import write_back_cache

_STORAGE_QUEUES = (
    "prefetch_hit_queue",
    "ack_prefetch_queue",
    "ack_backup_queue",
    "host_mem_release_queue",
)


def _memory(policy="write_through_selective"):
    return SimpleNamespace(hicache_write_policy=policy, enable_hierarchical_cache=True)


class _Ack:
    def __init__(self, name, ready=False):
        self.name = name
        self.ready = ready
        self.finish_event = self

    def query(self):
        return self.ready

    def synchronize(self):
        assert self.ready, f"{self.name} consumed before it finished"


class _StrictQueue(Queue):
    def get(self, block=True, timeout=None):
        assert not self.empty(), "drained past the end of a storage queue"
        return super().get(block=False)


class _FakeGroup:
    """Pairs each rank's n-th all_reduce; MIN-reduces when a rank waits."""

    def __init__(self, world_size):
        self.world_size = world_size
        self.rounds = []
        self.issued = [0] * world_size

    def all_reduce(self, rank, tensor):
        idx = self.issued[rank]
        self.issued[rank] += 1
        if idx == len(self.rounds):
            self.rounds.append({})
        self.rounds[idx][rank] = tensor
        peers = self.rounds[idx]
        group = self

        class _Work:
            def wait(self):
                assert len(peers) == group.world_size, "waited before every issue"
                tensor.copy_(torch.stack(list(peers.values())).min(dim=0).values)

        return _Work()


class _Rank:
    """The state UnifiedRadixCache.check_hicache_events reads, real sync wiring."""

    check_hicache_events = UnifiedRadixCache.check_hicache_events
    attach_storage_backend = UnifiedRadixCache.attach_storage_backend
    detach_storage_backend = UnifiedRadixCache.detach_storage_backend
    shutdown = UnifiedRadixCache.shutdown
    _count_ready_acks = UnifiedRadixCache._count_ready_acks

    def __init__(self, rank, group, enable_storage=False):
        self.rank = rank
        self.group = group
        self.linker = None
        self.buffer_pipeline = None
        self.is_write_back = False
        self.storage_kv_events_enabled = False
        self.enable_storage = enable_storage
        self.enable_storage_metrics = False
        self._storage_attachment = None
        self.prefetch_stop_policy = "best_effort"
        self.ongoing_prefetch = {}
        self.digest = 7
        self.sync_calls = 0
        self.written, self.loaded, self.drained = [], [], []
        self.refused_drops = []
        self.cache_controller = SimpleNamespace(
            write_policy="write_through_selective",
            ack_write_queue=[],
            ack_load_queue=[],
            extra_host_mem_release_queues={"mamba": _StrictQueue()},
            **{name: _StrictQueue() for name in _STORAGE_QUEUES},
        )
        self._async_ack_sync = HiCacheAsyncAckSync(self, group=object())

    def _raise_if_storage_workers_died(self):
        pass

    def _bound_async_work(self):
        pass

    def flush_pending_backups(self):
        pass

    def drop_refused_host_nodes(self):
        # What this step had consumed when refused host nodes were dropped.
        self.refused_drops.append(list(self.written))

    def _hicache_sync_digest(self):
        return self.digest

    def _sync_hicache_ready_counts(self):
        self.sync_calls += 1
        return 0, 0, (), ()

    def writing_check(self, write_back=False, finish_count=None):
        queue = self.cache_controller.ack_write_queue
        if write_back:
            for ack in queue:
                ack.ready = True
                self.written.append(ack.name)
            queue.clear()
            return
        for _ in range(finish_count):
            ack = queue.pop(0)
            ack.finish_event.synchronize()
            self.written.append(ack.name)

    def loading_check(self, finish_count=None):
        queue = self.cache_controller.ack_load_queue
        for _ in range(finish_count):
            ack = queue.pop(0)
            ack.finish_event.synchronize()
            self.loaded.append(ack.name)

    def _drain_storage_control_queues_impl(
        self,
        n_storage_hit,
        n_ack_prefetch,
        n_backup,
        n_release,
        extra_release_counts,
        log_metrics,
    ):
        cc = self.cache_controller
        counts = (n_storage_hit, n_ack_prefetch, n_backup, n_release)
        step = []
        for name, n in zip(_STORAGE_QUEUES, counts):
            step.append([getattr(cc, name).get() for _ in range(n)])
        for pool, n in extra_release_counts.items():
            step.append(
                [cc.extra_host_mem_release_queues[pool].get() for _ in range(n)]
            )
        self.drained.append(step)

    def step(self, policy="write_through_selective"):
        def all_reduce(tensor, op=None, group=None, async_op=False):
            assert op == dist.ReduceOp.MIN and async_op
            return self.group.all_reduce(self.rank, tensor)

        with (
            mock.patch.object(dist, "all_reduce", all_reduce),
            mock.patch.object(ack_sync, "get_memory", lambda: _memory(policy)),
        ):
            self.check_hicache_events()


def _ranks(n=2, enable_storage=False):
    group = _FakeGroup(n)
    return [_Rank(r, group, enable_storage) for r in range(n)]


def _step_all(ranks, **kwargs):
    for rank in ranks:
        rank.step(**kwargs)


def _enqueue(ranks, kind, names):
    """The same acks on every rank (separate objects), not ready yet."""
    out = []
    for rank in ranks:
        acks = [_Ack(name) for name in names]
        getattr(rank.cache_controller, f"ack_{kind}_queue").extend(acks)
        out.append(acks)
    return out


class TestConsumeCount(unittest.TestCase):
    def test_counts_relative_to_the_current_head(self):
        a, b, c = _Ack("a"), _Ack("b"), _Ack("c")
        snap = [a, b, c]
        self.assertEqual(_consume_count([a, b, c], snap, 0), 0)
        self.assertEqual(_consume_count([a, b, c], snap, 2), 2)
        self.assertEqual(_consume_count([b, c], snap, 2), 1)
        # A blocking drain already took the agreed ack.
        self.assertEqual(_consume_count([c], snap, 2), 0)
        self.assertEqual(_consume_count([], snap, 3), 0)


class TestAsyncAckSync(unittest.TestCase):
    def test_counts_are_consumed_one_step_later(self):
        ranks = _ranks()
        for acks in _enqueue(ranks, "write", ["w0", "w1"]):
            for ack in acks:
                ack.ready = True
        _step_all(ranks)
        self.assertEqual([r.written for r in ranks], [[], []])
        _step_all(ranks)
        self.assertEqual([r.written for r in ranks], [["w0", "w1"]] * 2)
        self.assertEqual([r.sync_calls for r in ranks], [0, 0])
        # Refused host nodes are dropped after the step's lagged acks applied.
        self.assertEqual([r.refused_drops for r in ranks], [[[], ["w0", "w1"]]] * 2)

    def test_ranks_stay_in_lockstep_under_skew(self):
        ranks = _ranks()
        writes = _enqueue(ranks, "write", ["w0", "w1", "w2"])
        loads = _enqueue(ranks, "load", ["l0", "l1"])
        for ack in writes[0] + loads[0]:
            ack.ready = True
        writes[1][0].ready = loads[1][0].ready = True
        _step_all(ranks)  # agrees on 1 write, 1 load
        for ack in writes[1] + loads[1]:
            ack.ready = True
        _enqueue(ranks, "write", ["w3"])
        _step_all(ranks)
        self.assertEqual([r.written for r in ranks], [["w0"]] * 2)
        self.assertEqual([r.loaded for r in ranks], [["l0"]] * 2)
        _step_all(ranks)
        self.assertEqual([r.written for r in ranks], [["w0", "w1", "w2"]] * 2)
        self.assertEqual([r.loaded for r in ranks], [["l0", "l1"]] * 2)

    def test_a_blocking_drain_in_between_is_not_counted_twice(self):
        ranks = _ranks()
        for acks in _enqueue(ranks, "write", ["w0", "w1"]):
            for ack in acks:
                ack.ready = True
        _step_all(ranks)
        for rank in ranks:
            rank.writing_check(write_back=True)
        _enqueue(ranks, "write", ["w2"])
        _step_all(ranks)
        self.assertEqual([r.written for r in ranks], [["w0", "w1"]] * 2)

    def test_storage_queues_drain_one_step_late_without_over_draining(self):
        ranks = _ranks(enable_storage=True)

        def put(rank, n):
            cc = rank.cache_controller
            queues = [getattr(cc, name) for name in _STORAGE_QUEUES]
            for i, queue in enumerate(
                queues + [cc.extra_host_mem_release_queues["mamba"]]
            ):
                for _ in range(n):
                    queue.put(len(queue.queue) + sum(len(d[i]) for d in rank.drained))

        put(ranks[0], 3)
        put(ranks[1], 1)
        _step_all(ranks)
        self.assertEqual([len(r.drained) for r in ranks], [0, 0])
        put(ranks[1], 2)
        _step_all(ranks)  # drains the agreed 1 of each queue
        _step_all(ranks)  # drains the remaining 2; the strict queues never run dry
        for rank in ranks:
            self.assertEqual([len(q) for q in rank.drained[0]], [1] * 5)
            self.assertEqual([len(q) for q in rank.drained[1]], [2] * 5)
        self.assertEqual(ranks[0].drained, ranks[1].drained)

    def test_digest_divergence_is_caught_one_step_later(self):
        ranks = _ranks()
        ranks[1].digest = 8
        _step_all(ranks)
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            ranks[0].step()

    def test_unsupported_mode_drops_the_round_and_syncs(self):
        ranks = _ranks()
        for acks in _enqueue(ranks, "write", ["w0"]):
            acks[0].ready = True
        _step_all(ranks)
        _step_all(ranks, policy="write_through")  # controller policy differs
        self.assertEqual([r.sync_calls for r in ranks], [1, 1])
        self.assertEqual([r.written for r in ranks], [[], []])
        self.assertTrue(all(r._async_ack_sync.pending is None for r in ranks))

    def test_attach_detach_and_shutdown_drop_the_pending_round(self):
        for call in (
            lambda r: r.attach_storage_backend("file"),
            lambda r: r.detach_storage_backend(),
            lambda r: r.shutdown(),
        ):
            ranks = _ranks()
            _step_all(ranks)
            for rank in ranks:
                call(rank)
                self.assertIsNone(rank._async_ack_sync.pending)

    def test_create_guards(self):
        cache = SimpleNamespace(
            attn_cp_group=None,
            attn_tp_group="tp",
            tp_group="tp",
            tp_world_size=2,
            cache_controller=object(),
            pp_size=1,
            host_memory_mode="cache",
        )
        parallel = SimpleNamespace(dp_size=1)
        disagg = SimpleNamespace(disaggregation_mode="null")
        with (
            mock.patch.object(ack_sync, "get_memory", _memory),
            mock.patch.object(ack_sync, "get_parallel", lambda: parallel),
            mock.patch.object(ack_sync, "get_disagg", lambda: disagg),
            mock.patch.object(dist, "get_world_size", lambda group: 2),
            mock.patch.object(dist, "get_process_group_ranks", lambda g: [0, 1]),
            mock.patch.object(dist, "new_group", return_value="g") as new_group,
        ):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SGLANG_ENABLE_HICACHE_ASYNC_ACK_SYNC", None)
                self.assertIsNone(HiCacheAsyncAckSync.create(cache))
            with mock.patch.dict(
                os.environ, {"SGLANG_ENABLE_HICACHE_ASYNC_ACK_SYNC": "1"}
            ):
                self.assertEqual(HiCacheAsyncAckSync.create(cache).group, "g")
                new_group.assert_called_once_with(
                    [0, 1], backend="gloo", use_local_synchronization=True
                )
                for field, value in (
                    ("pp_size", 2),
                    ("host_memory_mode", "buffer_only"),
                    ("cache_controller", None),
                ):
                    with mock.patch.dict(cache.__dict__, {field: value}):
                        self.assertIsNone(HiCacheAsyncAckSync.create(cache))
                disagg.disaggregation_mode = "decode"
                self.assertIsNone(HiCacheAsyncAckSync.create(cache))


class _Work:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


def _pending(sync):
    work = _Work()
    sync.pending = (work, None, [], [], (), 0, ())
    return work


class TestRealCacheDrops(unittest.TestCase):
    def _cache(self):
        cache, _, _ = write_back_cache("python", device_tokens=64, host_tokens=64)
        cache.cache_controller.reset = lambda: None  # not on the fake controller
        cache._async_ack_sync = HiCacheAsyncAckSync(cache, group=object())
        return cache, cache._async_ack_sync

    def test_reset_drops_the_pending_round(self):
        cache, sync = self._cache()
        work = _pending(sync)
        cache.reset()
        self.assertTrue(work.waited)
        self.assertIsNone(sync.pending)

    def test_init_cache_linker_drops_the_pending_round(self):
        cache, sync = self._cache()
        work = _pending(sync)
        with mock.patch(
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedCacheLinkerWrapper"
        ):
            cache.init_cache_linker(SimpleNamespace(load_mode="load"))
        self.assertTrue(work.waited)
        self.assertIsNone(sync.pending)


class _RealDrainRank(_Rank):
    """The real storage drain, over real Queues of host pages to release."""

    _drain_storage_control_queues_impl = (
        UnifiedRadixCache._drain_storage_control_queues_impl
    )

    def __init__(self, rank, group):
        super().__init__(rank, group, enable_storage=True)
        self.host_memory_mode = "cache"
        self.page_size = 1
        self.freed = []
        cc = self.cache_controller
        for name in _STORAGE_QUEUES:
            setattr(cc, name, Queue())
        cc.extra_host_mem_release_queues = {"mamba": Queue()}
        cc.mem_pool_host = SimpleNamespace(
            free=lambda pages, pool=None: self.freed.append((pool, pages.tolist()))
        )

    def release(self, pages, pool=None):
        cc = self.cache_controller
        queue = (
            cc.extra_host_mem_release_queues[pool]
            if pool
            else cc.host_mem_release_queue
        )
        queue.put(torch.tensor(pages))


class TestRealStorageDrain(unittest.TestCase):
    def test_host_releases_drain_one_step_late_in_lockstep(self):
        group = _FakeGroup(2)
        ranks = [_RealDrainRank(r, group) for r in range(2)]
        ranks[0].release([0, 1])
        ranks[0].release([2], pool="mamba")
        _step_all(ranks)  # rank 1 holds none yet: agrees on 0
        ranks[1].release([0, 1])
        ranks[1].release([2], pool="mamba")
        ranks[0].release([3])
        _step_all(ranks)  # drains the 0 agreed last step
        self.assertEqual([r.freed for r in ranks], [[], []])
        _step_all(ranks)  # drains the 1 + 1 agreed last step
        self.assertEqual(
            [r.freed for r in ranks], [[(None, [0, 1]), ("mamba", [2])]] * 2
        )
        self.assertEqual(ranks[0].cache_controller.host_mem_release_queue.qsize(), 1)


def _gloo_worker(rank, world_size, init_file):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        cache = SimpleNamespace(
            attn_cp_group=None,
            attn_tp_group=dist.group.WORLD,
            tp_world_size=world_size,
            pp_size=1,
            host_memory_mode="cache",
            enable_storage=False,
            cache_controller=SimpleNamespace(
                ack_write_queue=[_Ack(f"w{i}", ready=True) for i in range(2 - rank)],
                ack_load_queue=[],
            ),
            _count_ready_acks=lambda q: UnifiedRadixCache._count_ready_acks(None, q),
            _hicache_sync_digest=lambda: 17,
        )
        with (
            mock.patch.dict(os.environ, {"SGLANG_ENABLE_HICACHE_ASYNC_ACK_SYNC": "1"}),
            mock.patch.object(ack_sync, "get_memory", _memory),
            mock.patch.object(
                ack_sync, "get_parallel", lambda: SimpleNamespace(dp_size=1)
            ),
            mock.patch.object(
                ack_sync,
                "get_disagg",
                lambda: SimpleNamespace(disaggregation_mode="null"),
            ),
        ):
            sync = HiCacheAsyncAckSync.create(cache)
        sync.issue()
        assert sync.consume() == (1, 0, (), ())
        assert sync.pending is None
    finally:
        dist.destroy_process_group()


class TestGloo(unittest.TestCase):
    def test_two_rank_gloo_min_reduce(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _gloo_worker,
                args=(2, os.path.join(tmp, "init")),
                nprocs=2,
                join=True,
            )


_Handle = namedtuple("_Handle", "rid attempt_id")


class _GlooRank(_Rank):
    """Real gloo collectives, digest and deadline vote of UnifiedRadixCache."""

    _all_reduce = UnifiedRadixCache._all_reduce
    _all_reduce_attn_groups = UnifiedRadixCache._all_reduce_attn_groups
    _pp_sync = UnifiedRadixCache._pp_sync
    _hicache_sync_digest = UnifiedRadixCache._hicache_sync_digest
    _prefetch_deadline_expired = UnifiedRadixCache._prefetch_deadline_expired
    _mark_prefetch_deadline_expired = UnifiedRadixCache._mark_prefetch_deadline_expired

    def __init__(self, rank, live, expired):
        super().__init__(rank, None, enable_storage=True)
        self.attn_cp_group = None
        self.attn_tp_group = dist.group.WORLD
        self.tp_world_size = dist.get_world_size()
        self.pp_rank, self.pp_size = 0, 1
        self.prefetch_stop_policy = "timeout"
        self.tree_core = SimpleNamespace(write_back_duplicate_reclaim_digest=17)
        self.storage_prefetch_retries = SimpleNamespace(cancel=lambda rid: None)
        self.terminated = []
        self.cache_controller.terminate_prefetch = lambda op: self.terminated.append(
            op.handle.rid
        )
        self._storage_prefetch_wait = {}
        self.ops = {}
        for rid in live:
            self.register(rid, expired=rid in expired)
        self._async_ack_sync = HiCacheAsyncAckSync(
            self, group=dist.new_group([0, 1], backend="gloo")
        )

    def register(self, rid, expired=False):
        handle = _Handle(rid, 0)
        op = SimpleNamespace(handle=handle, host_indices=None, deadline_expired=False)
        self.ops[rid] = op
        self.ongoing_prefetch[handle] = SimpleNamespace(operation=op)
        if expired:
            self._storage_prefetch_wait[handle] = SimpleNamespace(expired=True)

    def retire(self, rid):
        del self.ongoing_prefetch[self.ops[rid].handle]

    def step(self):
        with mock.patch.object(ack_sync, "get_memory", _memory):
            self.check_hicache_events()


def _vote_worker(rank, world_size, init_file, scenario, out_dir):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )
    try:
        if scenario == "diverged":
            # Rank 1 has no live prefetch: the next step's digest catches it
            # before any vote, instead of pairing mismatched collectives.
            cache = _GlooRank(rank, ["a"] if rank == 0 else [], expired=())
            cache.step()
            try:
                cache.step()
                result = "no assertion"
            except RuntimeError as e:
                result = "diverged" if "diverged" in str(e) else str(e)
        else:
            # Rank 1's deadlines expired for a, b and c; rank 0's for none.
            cache = _GlooRank(
                rank, ["a", "b", "c"], expired=("a", "b", "c") if rank else ()
            )
            cache.step()  # nothing consumed yet: no vote
            assert cache.terminated == []
            if rank == 0:
                # Rank-local changes after the snapshot; the vote keeps its
                # length and leaves alone what is no longer the voted operation.
                cache.retire("b")
                cache.register("c")  # same handle, a new operation
                cache.register("d", expired=True)  # not in the snapshot
            cache.step()
            result = f"{','.join(cache.terminated)}|{cache.ops['a'].deadline_expired}"
        Path(out_dir, str(rank)).write_text(result)
    finally:
        dist.destroy_process_group()


class TestGlooDeadlineVote(unittest.TestCase):
    def _run(self, scenario):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _vote_worker,
                args=(2, os.path.join(tmp, "init"), scenario, tmp),
                nprocs=2,
                join=True,
            )
            return [Path(tmp, str(r)).read_text() for r in range(2)]

    def test_divergent_live_prefetch_sets_raise_before_a_vote(self):
        self.assertEqual(self._run("diverged"), ["diverged", "diverged"])

    def test_vote_runs_over_the_digested_set_one_step_late(self):
        self.assertEqual(self._run("vote"), ["a|True", "a,b,c|True"])


if __name__ == "__main__":
    unittest.main()
