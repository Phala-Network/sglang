"""Under CC with the D2H helper on, the result copy runs on the scheduler thread
instead of AsyncD2HCopyWorker, which would replace the helper's copy_done."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as scheduler_mod


def _copy(helper_on: bool):
    scheduler = SimpleNamespace(
        copy_stream=MagicMock(),
        forward_stream=MagicMock(),
        copy_stream_ctx=contextlib.nullcontext(),
        enable_async_d2h_copy=True,
        async_d2h_worker=MagicMock(),
    )
    result = MagicMock(side_stream_done=None, copy_done="event")
    batch = SimpleNamespace(
        return_logprob=False,
        return_hidden_states=False,
        spec_algorithm=SimpleNamespace(is_dspark=lambda: False),
    )
    with patch.object(scheduler_mod.cc_d2h_helper, "enabled", lambda: helper_on):
        scheduler_mod.Scheduler._copy_result_to_cpu(scheduler, result, batch)
    return scheduler.async_d2h_worker.submit, result


class TestCcD2hSchedulerGate(unittest.TestCase):
    def test_helper_copies_inline(self):
        submit, result = _copy(helper_on=True)
        submit.assert_not_called()
        result.copy_to_cpu.assert_called_once_with(
            return_logprob=False, return_hidden_states=False
        )
        self.assertEqual(result.copy_done, "event")

    def test_without_the_helper_the_worker_copies(self):
        submit, result = _copy(helper_on=False)
        submit.assert_called_once()
        result.copy_to_cpu.assert_not_called()
        self.assertIs(result.copy_done, submit.return_value)


if __name__ == "__main__":
    unittest.main()
