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
from unittest.mock import MagicMock, patch

import zmq
import zmq.asyncio

from sglang.srt.managers import multi_tokenizer_mixin
from sglang.srt.managers.io_struct import (
    ClearPreprocessCacheBroadcastReq,
    ClearPreprocessCacheReqOutput,
    FlushCacheReqOutput,
    sock_send,
)
from sglang.srt.managers.multi_tokenizer_mixin import MultiTokenizerRouter
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager import (
    TokenizerManager,
    stamp_http_worker_ipc,
)
from sglang.srt.multimodal.cache.preprocess_cache import MultimodalPreprocessCache
from sglang.srt.utils import TypeBasedDispatcher
from sglang.srt.utils.network import get_zmq_socket
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

NUM_WORKERS = 4


class _Worker(TokenizerControlMixin):
    """The control plane of one tokenizer worker, with a fake scheduler flush."""

    handle_loop = TokenizerManager.handle_loop
    maybe_init_router_registration = TokenizerManager.maybe_init_router_registration

    def __init__(self, *, context, ipc_name, router_ipc):
        self.tokenizer_ipc_name = ipc_name
        self.recv_from_detokenizer = get_zmq_socket(context, zmq.PULL, ipc_name, True)
        self.send_to_scheduler = get_zmq_socket(context, zmq.PUSH, router_ipc, False)
        self.soft_watchdog = SimpleNamespace(disable=nullcontext, feed=lambda: None)
        cache = MultimodalPreprocessCache(1 << 20)
        cache.put("image", b"features", 8)
        self.mm_processor = SimpleNamespace(
            mm_preprocess_cache=cache, clear_preprocess_cache=cache.clear
        )
        self._preprocess_cache_clears = {}
        self._result_dispatcher = TypeBasedDispatcher(
            [
                (
                    ClearPreprocessCacheBroadcastReq,
                    self._handle_clear_preprocess_cache,
                ),
                (ClearPreprocessCacheReqOutput, self._handle_preprocess_cache_cleared),
            ]
        )

    def auto_create_handle_loop(self):
        pass

    def _dispatch_to_scheduler(self, obj):
        stamp_http_worker_ipc(obj, self.tokenizer_ipc_name)
        return sock_send(self.send_to_scheduler, obj)

    async def flush_cache_communicator(self, _req):
        return [FlushCacheReqOutput(success=True)]

    def close(self):
        self.recv_from_detokenizer.close(linger=0)
        self.send_to_scheduler.close(linger=0)


def _start_router(directory):
    port_args = SimpleNamespace(
        tokenizer_ipc_name=f"ipc://{directory}/from-detokenizer",
        scheduler_input_ipc_name=f"ipc://{directory}/to-scheduler",
        tokenizer_worker_ipc_name=f"ipc://{directory}/router",
        instance_id="test",
    )
    with patch.multiple(
        multi_tokenizer_mixin,
        get_observability=lambda: SimpleNamespace(enable_trace=False),
        get_parallel=MagicMock(),
        get_serving=lambda: SimpleNamespace(tokenizer_worker_num=NUM_WORKERS),
        zmq_reader_owner=lambda caller: False,
        start_disagg_service=lambda: None,
        PushedToRanks=MagicMock(),
        UnsentToRanks=MagicMock(),
    ):
        return MultiTokenizerRouter(MagicMock(), port_args)


async def _cancel_loop_tasks():
    tasks = asyncio.all_tasks() - {asyncio.current_task()}
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class _Cluster:
    """The real router and worker receive loops, over ZMQ sockets."""

    def __init__(self, directory, *, ack_timeout_s=5.0):
        self.tasks = []
        self.router = _start_router(directory)
        self.router.preprocess_cache_broadcaster._ack_timeout_s = ack_timeout_s
        context = zmq.asyncio.Context()
        self.workers = [
            _Worker(
                context=context,
                ipc_name=f"ipc://{directory}/worker{index}",
                router_ipc=f"ipc://{directory}/router",
            )
            for index in range(NUM_WORKERS)
        ]

    def _run(self, coroutine):
        self.tasks.append(asyncio.create_task(coroutine))

    async def start(self, *, silent=()):
        for index, worker in enumerate(self.workers):
            worker.maybe_init_router_registration()
            if index not in silent:
                self._run(worker.handle_loop())
        while len(self.router.preprocess_cache_broadcaster._workers) < NUM_WORKERS:
            await asyncio.sleep(0.01)

    def cached(self):
        return [len(worker.mm_processor.mm_preprocess_cache) for worker in self.workers]

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for worker in self.workers:
            worker.close()
        router = self.router
        asyncio.run_coroutine_threadsafe(_cancel_loop_tasks(), router._loop).result(5)
        router._loop.call_soon_threadsafe(router._loop.stop)
        router._thread.join(timeout=5)
        router.socket_mapping.clear_all_sockets()
        for socket in (
            router.recv_from_detokenizer,
            router.send_to_scheduler,
            router.receive_from_worker,
        ):
            socket.close(linger=0)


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

    def test_reply_to_a_cancelled_flush_does_not_confirm_the_next_one(self):
        """The late success of a cancelled flush ended the next flush early."""

        async def test(cluster):
            await cluster.start(silent=(1,))
            requester, silent = cluster.workers[0], cluster.workers[1]
            broadcaster = cluster.router.preprocess_cache_broadcaster
            cancelled = asyncio.create_task(requester.flush_cache())
            while not broadcaster._pending:
                await asyncio.sleep(0.01)
            (first,) = broadcaster._pending
            cancelled.cancel()
            await asyncio.gather(cancelled, return_exceptions=True)

            following = asyncio.create_task(requester.flush_cache())
            while len(broadcaster._pending) < 2:
                await asyncio.sleep(0.01)
            silent._dispatch_to_scheduler(
                ClearPreprocessCacheBroadcastReq(control_id=first)
            )
            while first in broadcaster._pending:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            self.assertFalse(following.done())

            cluster._run(silent.handle_loop())
            self.assertTrue((await following).success)
            self.assertEqual(cluster.cached(), [0] * NUM_WORKERS)

        _with_cluster(test)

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
