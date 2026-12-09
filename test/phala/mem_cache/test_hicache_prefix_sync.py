"""CPU/Gloo coverage for hybrid storage prefix agreement across ranks."""

import multiprocessing
import sys
import tempfile
import threading
import time
import unittest
from datetime import timedelta
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodePrefixMatch,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.test.test_utils import CustomTestCase

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "registered/unit/mem_cache")
)
from test_storage_prefetch_lifecycle import _staged_fixture  # noqa: E402

_PAGE_SIZE = 4
_TOKENS = list(range(4 * _PAGE_SIZE))
_HASHES = [f"{page:064x}" for page in range(1, 5)]
_COLLECTIVE_TIMEOUT = timedelta(seconds=30)
_WORKER_TIMEOUT = 90


def _file_backend(directory: str, rank: int) -> HiCacheFile:
    size = dist.get_world_size()
    # Each rank has its own temporary directory.
    return HiCacheFile(
        HiCacheStorageConfig(
            tp_rank=rank,
            tp_size=size,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="moonshotai/Kimi-K3",
            extra_config={"enable_metadata_cache": False},
        ),
        file_path=directory,
    )


def _controller(groups, storage_backend=None):
    # Construct only the state read by _storage_hit_query,
    # _sync_prefetch_hit_query, prefetch_thread_func and _sync_trailing_keys.
    # Page hashing is the sole mocked boundary below; File queries, queues,
    # collectives and endpoint intersection remain production implementations.
    controller = HybridCacheController.__new__(HybridCacheController)
    controller.page_size = _PAGE_SIZE
    controller.prefetch_hits_sync_groups = groups
    controller.prefetch_completion_sync_groups = groups
    controller.get_hash_str = get_hash_str
    controller.storage_backend = storage_backend
    controller.mem_pool_host = SimpleNamespace(entry_map={})
    controller._host_pool_schemas = []
    controller.prefetch_queue = Queue()
    controller.prefetch_hit_queue = Queue()
    controller.storage_stop_event = threading.Event()
    return controller


def _decode_assume_stored(pool_transfers) -> bool:
    """Whether the decode L3 prefetch (decode_hicache_mixin) submits its span
    as assumed stored: its hit end comes from a KV-only storage query."""
    cache, pipeline, req = _staged_fixture()
    pipeline.staged_prefetches.clear()
    cache.get_last_hash_value = lambda node: None
    cache.hicache_storage_pass_prefix_keys = False
    cache._build_sidecar_transfers = Mock(return_value=pool_transfers or [])
    req.origin_input_ids = list(range(10))
    req.kv_hints = None
    match = DecodePrefixMatch(
        prefix_indices=torch.arange(2),
        l2_host_hit_length=0,
        l3_storage_hit_length=8,
        last_device_node=0,
        last_host_node=0,
    )
    DecodeHiCachePreallocMixin._start_hicache_prefetch(
        SimpleNamespace(tree_cache=cache), req, match
    )
    return cache.ongoing_prefetch[req.cache_request_handle].operation.assume_stored


def _check_file_prefetch(rank, groups, scenario):
    """Exercise real file queries and the full hit-queue handoff, without GPUs."""
    kv_pages = 4
    checkpoints = (4,)
    terminated = False
    if scenario == "aligned":
        expected = 4
    elif scenario == "disjoint":
        checkpoints = (4,) if rank % 2 == 0 else (3,)
        expected = 0
    elif scenario in ("earlier_common", "assumed_hybrid"):
        checkpoints = (1, 4) if rank % 2 == 0 else (1, 3)
        expected = 1
    elif scenario == "kv_bound":
        kv_pages = 4 if rank % 2 == 0 else 3
        checkpoints = (1, 3, 4) if rank % 2 == 0 else (1, 2, 4)
        expected = 1
    elif scenario == "zero_hit":
        kv_pages = 0 if rank == 0 else 4
        expected = 0
    elif scenario == "terminated":
        terminated = rank == 0
        expected = 0
    else:
        raise AssertionError(f"Unknown scenario: {scenario}")

    hashes = _HASHES
    # Native hashing is Linux-only and independent of prefix agreement. Use
    # fixed page keys; file lookup, controller logic and collectives stay real.
    with (
        tempfile.TemporaryDirectory() as directory,
        patch("sglang.srt.mem_cache.utils.get_native_hash", return_value=hashes),
    ):
        backend = _file_backend(directory, rank)
        for name, pages in (
            (PoolName.KV, range(1, kv_pages + 1)),
            (PoolName.MAMBA, checkpoints),
        ):
            for page in pages:
                (
                    Path(backend.file_path)
                    / f"{backend._get_component_key(hashes[page - 1], name)}.bin"
                ).touch()

        controller = _controller(groups, backend)
        operation = PrefetchOperation(
            CacheRequestHandle("request", 0),
            _TOKENS,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=hashes[-1:],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        if scenario == "assumed_hybrid":
            operation.assume_stored = _decode_assume_stored(operation.pool_transfers)
        if terminated:
            operation.mark_terminate()

        controller.prefetch_queue.put(operation)
        # The production loop; queries after a stop are answered as misses.
        worker = threading.Thread(target=controller.prefetch_thread_func)
        worker.start()
        try:
            result = controller.prefetch_hit_queue.get(timeout=_WORKER_TIMEOUT)
        finally:
            controller.storage_stop_event.set()
            worker.join()
        assert result is operation
        assert result.storage_hit_count == expected * _PAGE_SIZE, (
            rank,
            scenario,
            result.storage_hit_count,
        )
        assert result.hash_value == hashes[:expected], (rank, scenario)
        assert controller.prefetch_hit_queue.empty()
        if operation.pool_transfers and expected:
            assert expected in operation.pool_storage_result.restorable_prefix_pages
            controller._sync_trailing_keys(
                operation.pool_transfers, operation.all_hash_values, expected
            )
            assert operation.pool_transfers[0].keys == hashes[expected - 1 : expected]
            assert (
                Path(backend.file_path)
                / f"{backend._get_component_key(hashes[expected - 1], PoolName.MAMBA)}.bin"
            ).is_file()


def _prefix_sync_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=_COLLECTIVE_TIMEOUT,
    )
    try:
        groups = [dist.group.WORLD]
        for scenario in (
            "aligned",
            "disjoint",
            "earlier_common",
            "kv_bound",
            "zero_hit",
            "terminated",
            "assumed_hybrid",
        ):
            _check_file_prefetch(rank, groups, scenario)
    finally:
        dist.destroy_process_group()


class TestHiCachePrefixSync(CustomTestCase):
    def test_decode_prefetch_assumes_only_a_kv_only_span_stored(self):
        self.assertTrue(_decode_assume_stored(None))
        self.assertFalse(
            _decode_assume_stored(
                [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        keys=_HASHES[-1:],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    )
                ]
            )
        )

    def test_trailing_windows_follow_selected_endpoint(self):
        controller = _controller([])
        hashes = _HASHES
        for endpoint in (0, 1, 3):
            with self.subTest(endpoint=endpoint):
                transfers = [
                    PoolTransfer(
                        name=pool,
                        keys=hashes[-window:],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    )
                    for pool, window in ((PoolName.MAMBA, 1), (PoolName.SWA, 2))
                ]
                controller._sync_trailing_keys(transfers, hashes, endpoint)
                self.assertEqual(
                    transfers[0].keys, hashes[max(0, endpoint - 1) : endpoint]
                )
                self.assertEqual(
                    transfers[1].keys, hashes[max(0, endpoint - 2) : endpoint]
                )

    def _run_distributed(self, world_size):
        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Gloo is required for CPU prefix synchronization")
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = Path(directory, "rendezvous").as_uri()
            workers = [
                context.Process(
                    target=_prefix_sync_worker,
                    args=(rank, world_size, rendezvous),
                )
                for rank in range(world_size)
            ]
            try:
                for worker in workers:
                    worker.start()
                deadline = time.monotonic() + _WORKER_TIMEOUT
                for rank, worker in enumerate(workers):
                    worker.join(max(0, deadline - time.monotonic()))
                    self.assertFalse(worker.is_alive(), f"Rank {rank} timed out")
                    self.assertEqual(worker.exitcode, 0, f"Rank {rank} failed")
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                    if worker.pid is not None:
                        worker.join(timeout=5)

    def test_two_ranks(self):
        self._run_distributed(2)

    def test_four_ranks(self):
        self._run_distributed(4)


if __name__ == "__main__":
    unittest.main()
