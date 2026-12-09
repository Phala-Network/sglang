"""Several prefetch IO workers transfer at once; every rank still reduces the acks in the
order the operations were taken (SGLANG_HICACHE_PREFETCH_IO_WORKERS)."""

import threading
import time
import unittest
from queue import Queue
from types import SimpleNamespace

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import (
    HiCacheController,
    PrefetchAck,
    _OrderedAcks,
)


def _controller(workers, transfer):
    cc = HiCacheController.__new__(HiCacheController)
    cc.prefetch_sync_queue = _OrderedAcks(workers)
    cc.prefetch_buffer = Queue()
    cc.storage_stop_event = threading.Event()
    cc._page_transfer = transfer
    return cc


def _ack(cc, op):
    cc.prefetch_sync_queue.put(
        PrefetchAck(rid=op.request_id, operation=op, completed_tokens=1)
    )


class TestPrefetchIoWorkers(unittest.TestCase):
    def test_acks_follow_operation_order_while_transfers_overlap(self):
        finished = []

        def transfer(op):
            time.sleep(op.delay)
            _ack(cc, op)
            finished.append(op.request_id)

        cc = _controller(3, transfer)
        for rid, delay in (("a", 0.3), ("b", 0.0), ("c", 0.1)):
            cc.prefetch_buffer.put(SimpleNamespace(request_id=rid, delay=delay))
        # The stop is already set: the worker still takes the queued operations
        # and exits only once their acks reached the sync queue.
        cc.storage_stop_event.set()
        io = threading.Thread(target=cc.prefetch_io_aux_func)
        io.start()
        io.join(timeout=10)
        self.assertFalse(io.is_alive())

        acks = [cc.prefetch_sync_queue.get_nowait() for _ in range(6)]
        self.assertTrue(cc.prefetch_sync_queue.empty())
        self.assertEqual(finished, ["b", "c", "a"])
        self.assertEqual(
            [(a.rid, bool(a.completed_req)) for a in acks],
            [
                ("a", False),
                ("a", True),
                ("b", False),
                ("b", True),
                ("c", False),
                ("c", True),
            ],
        )

    def test_failed_transfer_is_raised_after_its_acks(self):
        def transfer(op):
            _ack(cc, op)
            if op.request_id == "bad":
                raise RuntimeError("fixture")

        cc = _controller(2, transfer)
        cc.prefetch_buffer.put(SimpleNamespace(request_id="bad"))
        with self.assertRaises(RuntimeError):
            cc.prefetch_io_aux_func()
        acks = [cc.prefetch_sync_queue.get_nowait() for _ in range(2)]
        self.assertEqual([bool(a.completed_req) for a in acks], [False, True])

    def test_failure_in_the_middle_keeps_the_ack_order_of_operations_in_flight(self):
        def transfer(op):
            time.sleep(op.delay)
            _ack(cc, op)
            if op.request_id == "bad":
                raise RuntimeError("fixture")

        cc = _controller(3, transfer)
        for rid, delay in (("a", 0.3), ("bad", 0.1), ("c", 0.0)):
            cc.prefetch_buffer.put(SimpleNamespace(request_id=rid, delay=delay))
        with self.assertRaises(RuntimeError):
            cc.prefetch_io_aux_func()
        acks = [cc.prefetch_sync_queue.get_nowait() for _ in range(6)]
        self.assertTrue(cc.prefetch_sync_queue.empty())
        self.assertEqual(
            [(a.rid, bool(a.completed_req)) for a in acks],
            [
                ("a", False),
                ("a", True),
                ("bad", False),
                ("bad", True),
                ("c", False),
                ("c", True),
            ],
        )

    def test_failed_thread_init_is_raised_without_a_hang(self):
        cc = _controller(2, lambda op: _ack(cc, op))
        cc._prefetch_io_thread_init = lambda: 1 / 0
        cc.prefetch_buffer.put(SimpleNamespace(request_id="a"))
        cc.storage_stop_event.set()
        with self.assertRaises(ZeroDivisionError):
            cc.prefetch_io_aux_func()
        # A taken operation is still acked whole; an untaken one is not.
        self.assertIn(cc.prefetch_sync_queue.qsize(), (0, 2))

    def test_default_keeps_the_single_worker_queue(self):
        cc = HiCacheController.__new__(HiCacheController)
        cc.enable_storage = True
        cc.storage_stop_event = threading.Event()
        cc._start_storage_worker_threads = lambda: None
        cc._start_storage_threads()
        self.assertIs(type(cc.prefetch_sync_queue), Queue)
        with envs.SGLANG_HICACHE_PREFETCH_IO_WORKERS.override(4):
            cc._start_storage_threads()
        self.assertIsInstance(cc.prefetch_sync_queue, _OrderedAcks)
        self.assertEqual(cc.prefetch_sync_queue.workers, 4)


if __name__ == "__main__":
    unittest.main()
