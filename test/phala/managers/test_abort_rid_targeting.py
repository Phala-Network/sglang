"""An AbortReq aborts the request it names and that rid's `_<i>` batch children,
not every request whose rid it prefixes (POST /abort_request {"rid": "job-1"}
used to abort job-10, job-11, ...)."""

import unittest

from sglang.srt.managers.io_struct import AbortReq


class TestAbortRidTargeting(unittest.TestCase):
    def test_exact_rid_and_batch_children(self):
        self.assertTrue(AbortReq(rid="job-1").matches("job-1"))
        for i in range(3):
            self.assertTrue(AbortReq(rid="job").matches(f"job_{i}"))
        self.assertTrue(AbortReq(rid="job").matches("job_10"))

    def test_shared_prefix_is_not_a_target(self):
        for request_rid, abort_rid in [
            ("job-10", "job-1"),
            ("job-1x", "job-1"),
            ("job", "job_0"),
            ("job_10", "job_1"),
            ("job_", "job"),
            ("job_1x", "job"),
            ("job_1_2", "job"),
            ("job_١", "job"),
        ]:
            with self.subTest(request_rid=request_rid, abort_rid=abort_rid):
                self.assertFalse(AbortReq(rid=abort_rid).matches(request_rid))

    def test_empty_rid_targets_nothing(self):
        for request_rid in ("", "_0", "job"):
            self.assertFalse(AbortReq(rid="").matches(request_rid))
            self.assertFalse(AbortReq().matches(request_rid))

    def test_abort_all_targets_everything(self):
        for request_rid in ("", "job-1", "other_0"):
            self.assertTrue(AbortReq(abort_all=True).matches(request_rid))


if __name__ == "__main__":
    unittest.main()
