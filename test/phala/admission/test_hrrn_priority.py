"""HRRN orders by priority tier under priority scheduling, and counts replayed
output of a retracted request as uncached work."""

import unittest
from array import array
from unittest.mock import patch

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase


def _make_req(rid, num_tokens, priority=None):
    req = Req(rid, "x" * num_tokens, array("q", range(num_tokens)), SamplingParams())
    req.priority = priority
    req.num_matched_prefix_tokens = 0
    req.arrival_processed_tokens = 0
    return req


class TestHrrnPriority(CustomTestCase):
    def test_sort_by_priority_first_when_enabled(self):
        low_aged = _make_req("low", 10, priority=1)  # waited 1000 for 10: ratio 100
        high_fresh = _make_req("high", 100, priority=2)
        high_fresh.arrival_processed_tokens = 1000  # just arrived: ratio 0
        warm = _make_req("warm", 100, priority=2)
        warm.num_matched_prefix_tokens = 100  # no prefill work left

        def order(**kwargs):
            queue = [high_fresh, low_aged, warm]
            SchedulePolicy._sort_by_hrrn(queue, processed_tokens=1000, **kwargs)
            return [r.rid for r in queue]

        # Priority scheduling off: the aged low-priority request wins on ratio.
        self.assertEqual(order(temporary_deprioritized=set()), ["warm", "low", "high"])
        # Higher values first: priority 2 before 1, and the request with no
        # prefill work drains first within it.
        self.assertEqual(
            order(temporary_deprioritized=set(), priority_sign=-1),
            ["warm", "high", "low"],
        )
        # A temporarily deprioritized request stays inside its priority.
        self.assertEqual(
            order(temporary_deprioritized={"high"}, priority_sign=-1),
            ["warm", "high", "low"],
        )

    def test_calc_priority_tiers_and_direction(self):
        for enabled, low_first, expected in (
            (False, False, ["flex", "default", "priority"]),
            (True, False, ["priority", "default", "flex"]),
            (True, True, ["flex", "default", "priority"]),
        ):
            with self.subTest(enabled=enabled, low_first=low_first):
                reqs = [
                    _make_req("default", 10, priority=1),
                    _make_req("priority", 100, priority=2),
                    _make_req("flex", 1, priority=0),
                ]
                reqs[1].arrival_processed_tokens = 1000
                policy = SchedulePolicy(
                    policy="hrrn",
                    tree_cache=RadixCache.create_simulated(),
                    enable_hierarchical_cache=True,
                    enable_priority_scheduling=enabled,
                    schedule_low_priority_values_first=low_first,
                )
                with patch.object(
                    policy, "_compute_prefix_matches", return_value=set()
                ):
                    reqs = policy.calc_priority(reqs, processed_tokens=1000)
                self.assertEqual([req.rid for req in reqs], expected)

    def test_large_queue_keeps_priority_in_fcfs_fallback(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        for enabled, low_first in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, low_first=low_first):
                reqs = [_make_req(str(i), 1, priority=i % 3) for i in range(129)]
                for i, req in enumerate(reqs):
                    req.time_stats.wait_queue_entry_time = float(i)
                expected = list(reqs)
                if enabled:
                    sign = 1 if low_first else -1
                    expected.sort(
                        key=lambda req: (
                            req.priority * sign,
                            req.time_stats.wait_queue_entry_time,
                        )
                    )
                policy = SchedulePolicy(
                    policy="hrrn",
                    tree_cache=RadixCache.create_simulated(),
                    enable_hierarchical_cache=True,
                    enable_priority_scheduling=enabled,
                    schedule_low_priority_values_first=low_first,
                )
                with patch.object(policy, "_compute_prefix_matches") as prefix_matches:
                    reqs = policy.calc_priority(reqs, processed_tokens=1000)
                prefix_matches.assert_not_called()
                self.assertEqual([r.rid for r in reqs], [r.rid for r in expected])

    def test_retracted_output_counts_as_uncached(self):
        replayed = _make_req("replayed", 10)
        replayed.output_ids = list(range(90))
        replayed.num_matched_prefix_tokens = 10
        self.assertEqual(SchedulePolicy._uncached_len(replayed), 90)


if __name__ == "__main__":
    unittest.main()
