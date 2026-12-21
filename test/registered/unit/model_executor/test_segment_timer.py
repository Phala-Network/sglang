import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.segment_timer import (
    SegmentTimer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

LOGGER = SegmentTimer.__module__


class FakeDevice:
    """Records events in order; they complete only when ``done`` is set."""

    def __init__(self):
        self.clock = 0
        self.created = 0
        self.done = False

    def new_event(self):
        self.created += 1
        event = SimpleNamespace(at=None)

        def record():
            self.clock += 1
            event.at = self.clock

        event.record = record
        event.query = lambda: self.done
        event.elapsed_time = lambda end: float(end.at - event.at)
        return event


@bcg.eager_on_graph
def plain_break(x, out):
    out.copy_(x)


@bcg.eager_on_graph(output_factory=lambda x: torch.empty_like(x))
def output_break(x):
    return x


def _graph():
    graph = bcg.BreakableCUDAGraph()
    capture = SimpleNamespace(
        end_current_segment=lambda: None,
        begin_next_segment=lambda: None,
        register_eager_call=graph._break_fns.append,
        retain_for_replay=lambda value: value,
    )
    x = torch.ones(2)
    with bcg.use_breakable_capture_recorder(capture):
        plain_break(x, torch.zeros(2))
        output_break(x)
        plain_break(x, torch.zeros(2))
    graph._segments = [SimpleNamespace(replay=lambda: None)] * 4
    return graph


class TestSegmentTimer(CustomTestCase):
    def _run_pass(self, timer, graph):
        timer.begin()
        device = SimpleNamespace(current_stream=lambda: None)
        with patch.object(bcg, "get_device_module", lambda: device):
            graph.replay(timer=timer)
        timer.finish(bucket_tokens=512)

    def test_pass_is_logged_by_name_only_after_the_device_finished(self):
        device = FakeDevice()
        timer = SegmentTimer(new_event=device.new_event, rank=1)
        graph = _graph()
        with self.assertNoLogs(LOGGER, level=logging.INFO):
            self._run_pass(timer, graph)
            self._run_pass(timer, graph)
        device.done = True
        with self.assertLogs(LOGGER, level=logging.INFO) as logs:
            timer.begin()
        self.assertEqual(len(logs.output), 4)
        for line in logs.output[1::2]:
            timed = json.loads(line.split("Prefill graph marks: ", 1)[1])
            self.assertEqual((timed["rank"], timed["bucket"]), (1, 512))
            # Device times run from the first mark, not from the previous one.
            self.assertEqual(
                [(name, device) for name, _, device in timed["marks"]],
                [
                    ("segment", 1.0),
                    ("plain_break", 2.0),
                    ("segment", 3.0),
                    ("output_break", 4.0),
                    ("segment", 5.0),
                    ("plain_break", 6.0),
                    ("segment", 7.0),
                ],
            )
        for line in logs.output[::2]:
            self.assertIn("bucket=512", line)
            self.assertIn("device=7.00ms", line)
            self.assertRegex(line, r"segment x4 host=\S+ device=4\.00")
            self.assertRegex(line, r"plain_break x2 host=\S+ device=2\.00")
            self.assertRegex(line, r"output_break x1 host=\S+ device=1\.00")

    def test_events_are_reused_and_stuck_passes_stay_bounded(self):
        device = FakeDevice()
        device.done = True
        timer = SegmentTimer(new_event=device.new_event, rank=1)
        graph = _graph()
        for _ in range(5):
            self._run_pass(timer, graph)
        self.assertEqual(device.created, 8)
        device.done = False
        for _ in range(200):
            self._run_pass(timer, graph)
        self.assertLess(len(timer._pending), 100)

    def test_an_aborted_pass_is_dropped(self):
        device = FakeDevice()
        device.done = True
        timer = SegmentTimer(new_event=device.new_event, rank=1)
        timer.begin()
        timer.mark("load_batch")
        with self.assertNoLogs(LOGGER, level=logging.INFO):
            timer.begin()
        self.assertEqual(len(timer._marks), 1)


if __name__ == "__main__":
    unittest.main()
