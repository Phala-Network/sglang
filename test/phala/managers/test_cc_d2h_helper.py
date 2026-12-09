"""The CC D2H helper's loop stops when told to, or when its scheduler is gone."""

import multiprocessing as mp
import os
import signal
import time
import unittest

import psutil

from sglang.srt.managers import cc_d2h_helper


def _fake_scheduler(pids):
    # Starts the helper loop the way _Helper does, then waits to be killed.
    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    helper = ctx.Process(target=cc_d2h_helper._serve, args=(child, max), daemon=True)
    helper.start()
    pids.put(helper.pid)
    while True:
        time.sleep(1)


class TestCcD2hHelperLoop(unittest.TestCase):
    def test_copies_until_told_to_stop(self):
        conn, child = mp.Pipe()
        conn.send((3, 1, 64))
        conn.send((4, 2, 128))
        conn.send(None)
        calls = []
        cc_d2h_helper._serve(child, lambda *msg: calls.append(msg))
        self.assertEqual(calls, [(3, 1, 64), (4, 2, 128)])

    def test_returns_when_the_scheduler_end_closes(self):
        conn, child = mp.Pipe()
        conn.send((0, 1, 8))
        conn.close()
        calls = []
        cc_d2h_helper._serve(child, lambda *msg: calls.append(msg))
        self.assertEqual(calls, [(0, 1, 8)])

    def test_helper_process_exits_after_its_scheduler_is_killed(self):
        ctx = mp.get_context("spawn")
        pids = ctx.Queue()
        scheduler = ctx.Process(target=_fake_scheduler, args=(pids,))
        scheduler.start()
        try:
            helper = psutil.Process(pids.get(timeout=60))
            self.assertTrue(helper.is_running())
        finally:
            os.kill(scheduler.pid, signal.SIGKILL)
            scheduler.join(10)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if helper.status() == psutil.STATUS_ZOMBIE:
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(0.1)
        else:
            helper.kill()
            self.fail("the helper outlived its scheduler")


if __name__ == "__main__":
    unittest.main()
