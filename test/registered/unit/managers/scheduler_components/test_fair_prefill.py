"""CPU scheduling regressions for synchronous disaggregated prefill."""

from types import SimpleNamespace

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.turn_policy import ServicePolicy, holds_other_slot
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestFairPrefill(CustomTestCase):
    def test_finished_row_does_not_lend_its_nomination(self):
        held = IndexedReqList(ListKind.FAIR_OWNER)
        active = IndexedReqList(ListKind.CHUNKED)
        launched = IndexedReqList(ListKind.PREFILL_LAUNCHED)
        first, second, third = [SimpleNamespace(owner_list=None) for _ in range(3)]
        move([first], held)
        self.assertFalse(holds_other_slot(None, held, second, second))
        self.assertTrue(holds_other_slot(None, held, second, third))
        move([second], active)
        self.assertTrue(holds_other_slot(active[0], held, None, third))
        move([second], launched)
        self.assertTrue(holds_other_slot(None, held, None, third))
        move([first], active)
        move([first], launched)
        self.assertFalse(holds_other_slot(None, held, None, third))

    def test_rotate_after_result_and_resume_after_completion(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler._fair_prefill = True
        scheduler._fair_switch_pending = False
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.fair_owner_reqs = IndexedReqList(ListKind.FAIR_OWNER)
        first, second = [
            SimpleNamespace(
                owner_list=None, extend_is_final=False, finished=lambda: False
            )
            for _ in range(2)
        ]
        move([first], scheduler.chunked_reqs)
        move([second], scheduler.fair_owner_reqs)
        scheduler._fair_switch_owner()
        self.assertIs(scheduler.chunked_req, first)
        for expected, waiting in [(second, first), (first, second), (second, first)]:
            scheduler._fair_switch_pending = True
            scheduler._fair_switch_owner()
            self.assertIs(scheduler.chunked_req, expected)
            self.assertIs(scheduler.fair_owner_reqs[0], waiting)
            self.assertEqual(len(scheduler.chunked_reqs), 1)
            self.assertEqual(len(scheduler.fair_owner_reqs), 1)
        move([second], IndexedReqList(ListKind.PREFILL_LAUNCHED))
        scheduler._fair_switch_owner()
        self.assertIs(scheduler.chunked_req, first)
        self.assertFalse(scheduler.fair_owner_reqs)

    @staticmethod
    def admit(owner, prefix, work):
        head = SimpleNamespace(origin_input_ids=range(prefix + work), output_ids=())
        return ServicePolicy.reserve(owner, head, work, 256)

    def test_long_history_uses_more_of_the_same_service_budget(self):
        early, late = SimpleNamespace(), SimpleNamespace()
        for _ in range(2):
            self.assertTrue(self.admit(early, 16384, 32768))
            self.assertTrue(self.admit(late, 655360, 32768))
        self.assertTrue(self.admit(early, 16384, 32768))
        self.assertFalse(self.admit(late, 655360, 32768))
        # Rejection must not consume the remaining budget.
        self.assertTrue(self.admit(late, 0, 8192))
        self.assertFalse(self.admit(early, 0, 8192))

    def test_partial_pages_are_charged_in_full(self):
        owner = SimpleNamespace()
        for work in (32768, 32768, 24575):
            self.assertTrue(self.admit(owner, 0, work))
        self.assertFalse(self.admit(owner, 0, 8193))
        self.assertTrue(self.admit(owner, 0, 8192))
        self.assertTrue(self.admit(SimpleNamespace(), 0, 8193))

    def test_shorter_queued_work_retains_its_page_budget(self):
        first = SimpleNamespace(
            full_untruncated_fill_ids=range(200000), prefix_len=8192
        )
        peer = SimpleNamespace(full_untruncated_fill_ids=range(16000), prefix_len=4096)
        for allowance in (4096, 4352, 6144, 8192):
            self.assertEqual(
                ServicePolicy.budget(first, peer, allowance, 4096), allowance
            )
        self.assertEqual(ServicePolicy.budget(first, None, None, 4096), 8192)
        self.assertEqual(ServicePolicy.budget(first, peer, None, 4096), 4096)
        self.assertEqual(ServicePolicy.budget(None, peer, None, 4096), 4096)
