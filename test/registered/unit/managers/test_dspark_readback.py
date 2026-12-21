"""CPU regression tests for CC readback and speculative retirement."""

import queue
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker, HostCopyDone
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.speculative.dspark_components.dspark_verify import DsparkVerifyEpilogue
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import rank_consensus_checker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDSparkReadback(CustomTestCase):
    def test_pending_copy_survives_replay_and_cancel(self):
        # Model a stream event as the dependencies present at record time.
        waits = []
        forward, side = threading.Event(), threading.Event()
        device = Mock()
        device.stream.return_value = nullcontext()
        ready = device.Event.return_value
        ready.record.side_effect = lambda: setattr(ready, "deps", tuple(waits))

        def wait_ready():
            for dep in ready.deps:
                if not dep.wait(5):
                    raise TimeoutError("producer did not complete")

        ready.synchronize.side_effect = wait_ready
        worker = AsyncD2HCopyWorker(device)
        self.addCleanup(worker.shutdown)
        scheduler = SimpleNamespace(
            forward_stream=forward,
            copy_stream=SimpleNamespace(
                wait_stream=waits.append, wait_event=waits.append
            ),
            copy_stream_ctx=nullcontext(),
            enable_async_d2h_copy=True,
            async_d2h_worker=worker,
        )
        batch = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            return_hidden_states=False,
            return_logprob=False,
            reqs=[SimpleNamespace(kv=ReqKvInfo()) for _ in range(2)],
        )
        epilogue = DsparkVerifyEpilogue(
            max_bs=3, verify_num_draft_tokens=2, device="cpu", tp_sync=Mock()
        )
        epilogue.block_accept_lens_buf = torch.tensor([1, 2, 0])
        epilogue.accept_lens_buf.copy_(epilogue.block_accept_lens_buf)
        epilogue.out_tokens_buf[:2] = torch.tensor([[7, 0], [8, 9]])
        accept = epilogue.snapshot_accept(2)
        result = GenerationBatchResult(
            next_token_ids=accept.tokens.flatten(),
            accept_lens=accept.accept_lens,
            block_accept_lens=epilogue.snapshot_block_accept_lens(2),
            side_stream_done=side,
            copy_done=Mock(),
        )
        Scheduler._copy_result_to_cpu(scheduler, result, batch)
        self.assertIsInstance(result.copy_done, HostCopyDone)
        self.assertEqual(ready.deps, (forward, side))
        forward.set()
        epilogue.accept_lens_buf.zero_()
        epilogue.out_tokens_buf.zero_()
        epilogue.block_accept_lens_buf.zero_()
        active = [False, True]  # Row zero was cancelled while the copy was pending.
        self.assertFalse(result.copy_done.query())
        side.set()
        result.copy_done.synchronize()
        self.assertEqual(result.block_accept_lens.tolist(), [1, 2])
        self.assertEqual(result.next_token_ids.tolist(), [7, 0, 8, 9])
        result.accept_lens_cpu = result.accept_lens.tolist()
        self.assertEqual(result.accept_lens_cpu, [1, 2])
        result.output_emitted = True
        SchedulerBatchResultProcessor._settle_spec_v2_verify(
            Mock(), result, batch, active, [[7], [8, 9]]
        )
        self.assertEqual([r.kv.kv_committed_len for r in batch.reqs], [0, 2])

        with envs.SGLANG_DSPARK_ENABLE_ASYNC_D2H.override(False):
            inline = GenerationBatchResult(
                next_token_ids=torch.tensor([7]), copy_done=Mock()
            )
            Scheduler._copy_result_to_cpu(scheduler, inline, batch)
            self.assertNotIsInstance(inline.copy_done, HostCopyDone)

    def test_divergence_excludes_radix_event_payload(self):
        from array import array

        from sglang.srt.mem_cache.radix_cache import RadixKey

        key = RadixKey(
            array("q", [987654321]),
            extra_key="private-adapter",
            cache_salt="private-salt",
        )
        event = f"match_prefix key={key!r}"
        with (
            patch.object(rank_consensus_checker, "_sync_groups", []),
            patch.object(torch, "equal", return_value=False),
            patch.object(rank_consensus_checker.os, "_exit", side_effect=SystemExit(1)),
            self.assertLogs(rank_consensus_checker.logger, "CRITICAL") as logs,
            self.assertRaises(SystemExit),
        ):
            rank_consensus_checker._check_for_consensus([event])
        output = "".join(logs.output)
        self.assertIn("rank divergence", output)
        for private in ("987654321", "private-adapter", "private-salt", "match_prefix"):
            self.assertIn(private, event)
            self.assertNotIn(private, output)

    def test_rank_checker_distinguishes_different_accept_lengths(self):
        events = queue.Queue()
        with patch.multiple(
            rank_consensus_checker,
            _q=events,
            _scheduler_thread=threading.current_thread(),
        ):
            for length in (1, 2):
                result = GenerationBatchResult(
                    accept_lens_cpu=[length], output_emitted=True
                )
                batch = SimpleNamespace(
                    spec_algorithm=SpeculativeAlgorithm.DSPARK, reqs=[Mock()]
                )
                SchedulerBatchResultProcessor._settle_spec_v2_verify(
                    Mock(), result, batch, [True], [[7, 8][:length]]
                )
        self.assertNotEqual(events.get_nowait(), events.get_nowait())


if __name__ == "__main__":
    unittest.main()
