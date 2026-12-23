"""/flush_cache clears the preprocess cache of every tokenizer worker, or fails."""

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import zmq
import zmq.asyncio

from sglang.srt.managers.communicator import FanOutCommunicator
from sglang.srt.managers.io_struct import (
    ClearPreprocessCacheBroadcastReq,
    ClearPreprocessCacheReqOutput,
    FlushCacheReqOutput,
)
from sglang.srt.managers.multi_tokenizer_mixin import (
    MultiTokenizerRouter,
    SocketMapping,
)
from sglang.srt.managers.preprocess_cache_broadcast import PreprocessCacheBroadcaster
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.multimodal.cache.preprocess_cache import MultimodalPreprocessCache
from sglang.srt.utils import TypeBasedDispatcher
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

NUM_WORKERS = 4


class _Cluster:
    """The real router loop and worker receive loops, over ZMQ sockets."""

    def __init__(self, directory, *, ack_timeout_s=5.0):
        self.context = zmq.asyncio.Context()
        self.tasks = []
        self.sockets = []
        router_ipc = f"ipc://{directory}/router"
        self.router = object.__new__(MultiTokenizerRouter)
        self.router.receive_from_worker = self._socket(zmq.PULL, router_ipc, bind=True)
        self.router.all_worker_ipcs = set()
        self.router.socket_mapping = SocketMapping()
        self.router.preprocess_cache_broadcaster = PreprocessCacheBroadcaster(
            send=self.router.socket_mapping.send_output,
            expected_workers=NUM_WORKERS,
            ack_timeout_s=ack_timeout_s,
        )
        self._run(self.router.router_worker_obj())
        self.workers = [
            self._worker(f"ipc://{directory}/worker{index}", router_ipc)
            for index in range(NUM_WORKERS)
        ]

    def _socket(self, kind, endpoint, *, bind):
        socket = self.context.socket(kind)
        socket.bind(endpoint) if bind else socket.connect(endpoint)
        self.sockets.append(socket)
        return socket

    def _run(self, coroutine):
        self.tasks.append(asyncio.create_task(coroutine))

    def _worker(self, ipc_name, router_ipc):
        worker = object.__new__(TokenizerManager)
        worker.tokenizer_ipc_name = ipc_name
        worker.recv_from_detokenizer = self._socket(zmq.PULL, ipc_name, bind=True)
        worker.send_to_scheduler = self._socket(zmq.PUSH, router_ipc, bind=False)
        worker.pushed_to_ranks = None
        worker.soft_watchdog = SimpleNamespace(disable=nullcontext, feed=lambda: None)
        worker.auto_create_handle_loop = lambda: None
        cache = MultimodalPreprocessCache(1 << 20)
        cache.put("image", b"features", 8)
        worker.mm_processor = SimpleNamespace(
            mm_preprocess_cache=cache, clear_preprocess_cache=cache.clear
        )
        worker.scheduler_flushes = 0

        async def flush_scheduler(_req):
            worker.scheduler_flushes += 1
            return [FlushCacheReqOutput(success=True)]

        worker.flush_cache_communicator = flush_scheduler
        worker.clear_preprocess_cache_communicator = FanOutCommunicator(
            worker._dispatch_to_scheduler, 1
        )
        worker._result_dispatcher = TypeBasedDispatcher(
            [
                (
                    ClearPreprocessCacheBroadcastReq,
                    worker._handle_clear_preprocess_cache,
                ),
                (
                    ClearPreprocessCacheReqOutput,
                    worker.clear_preprocess_cache_communicator.handle_recv,
                ),
            ]
        )
        return worker

    async def start(self, *, silent=()):
        for index, worker in enumerate(self.workers):
            worker.maybe_init_router_registration()
            if index not in silent:
                self._run(worker.handle_loop())
        while len(self.router.all_worker_ipcs) < NUM_WORKERS:
            await asyncio.sleep(0.01)

    def cached(self):
        return [len(worker.mm_processor.mm_preprocess_cache) for worker in self.workers]

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for socket in self.sockets:
            socket.close(linger=0)
        self.router.socket_mapping.clear_all_sockets()


def _with_cluster(test, **kwargs):
    async def run():
        with tempfile.TemporaryDirectory() as directory:
            cluster = _Cluster(directory, **kwargs)
            try:
                await asyncio.wait_for(test(cluster), timeout=20)
            finally:
                await cluster.close()

    asyncio.run(run())


class TestPreprocessCacheBroadcast(CustomTestCase):
    def test_flush_clears_every_worker(self):
        async def test(cluster):
            await cluster.start()
            results = await asyncio.gather(
                cluster.workers[0].flush_cache(), cluster.workers[2].flush_cache()
            )
            self.assertEqual([r.success for r in results], [True, True])
            self.assertEqual(cluster.cached(), [0] * NUM_WORKERS)

        _with_cluster(test)

    def test_flush_during_a_fill_keeps_the_old_result_out(self):
        async def test(cluster):
            await cluster.start()
            cache = cluster.workers[3].mm_processor.mm_preprocess_cache
            started, finish = asyncio.Event(), asyncio.Event()

            async def compute():
                started.set()
                await finish.wait()
                return b"pre-flush"

            fill = asyncio.create_task(cache.get_or_compute("new", compute))
            await started.wait()
            self.assertTrue((await cluster.workers[0].flush_cache()).success)
            finish.set()
            await fill
            self.assertEqual(cluster.cached(), [0] * NUM_WORKERS)

        _with_cluster(test)

    def test_silent_worker_fails_the_flush_and_its_late_reply_is_ignored(self):
        async def test(cluster):
            await cluster.start(silent=(1,))
            result = await cluster.workers[0].flush_cache()
            self.assertFalse(result.success)
            self.assertIn("1 of 4 tokenizer workers did not confirm", result.message)

            # Its reply to the first flush must not confirm the second one.
            late = cluster.workers[1]
            broadcaster = cluster.router.preprocess_cache_broadcaster
            second = asyncio.create_task(cluster.workers[0].flush_cache())
            while not broadcaster._pending:
                await asyncio.sleep(0.01)
            late._dispatch_to_scheduler(
                ClearPreprocessCacheBroadcastReq(control_id="expired")
            )
            self.assertFalse((await second).success)

            cluster._run(late.handle_loop())
            self.assertTrue((await cluster.workers[0].flush_cache()).success)
            self.assertEqual(cluster.cached(), [0] * NUM_WORKERS)

        _with_cluster(test, ack_timeout_s=0.5)

    def test_dead_worker_fails_the_flush_until_it_is_replaced(self):
        async def test(cluster):
            await cluster.start()
            broadcaster = cluster.router.preprocess_cache_broadcaster
            child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=-1)
            ipc_name = cluster.workers[3].tokenizer_ipc_name
            broadcaster.register(ipc_name=ipc_name, pid=child.pid)
            child.kill()
            for reaped in (False, True):
                if reaped:
                    child.communicate()
                else:
                    os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
                with self.subTest(reaped=reaped):
                    result = await cluster.workers[0].flush_cache()
                    self.assertFalse(result.success)
                    self.assertIn("only 3 of 4", result.message)

            broadcaster.register(ipc_name=ipc_name, pid=os.getpid())
            self.assertTrue((await cluster.workers[0].flush_cache()).success)
            self.assertEqual(cluster.cached(), [0] * NUM_WORKERS)

        _with_cluster(test)


if __name__ == "__main__":
    unittest.main()
