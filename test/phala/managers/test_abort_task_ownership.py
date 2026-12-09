"""The delayed disconnect abort only aborts the rids its own request registered."""

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "registered/unit/managers")
)
from test_tokenizer_manager_rid_cleanup import _make_tokenizer_manager  # noqa: E402

from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402


def _normalized(text, *, rid, n=1):
    obj = GenerateReqInput(text=text, rid=rid, sampling_params={"n": n})
    obj.normalize_batch_and_arguments()
    obj.received_time = 0.0
    return obj


class TestAbortTaskOwnership(unittest.TestCase):
    def setUp(self):
        self.tm = _make_tokenizer_manager(self)
        self.tm.abort_request = Mock()

    def _run(self, background):
        async def drive():
            with patch("asyncio.sleep", new=AsyncMock()):
                await background()

        asyncio.run(drive())

    def test_unnormalized_request_is_a_noop(self):
        self._run(self.tm.create_abort_task(GenerateReqInput(text="hello")))
        self.tm.abort_request.assert_not_called()

    def test_aborts_its_own_states(self):
        for text, rid in (("hello", "mine"), (["a", "b"], "batch")):
            with self.subTest(rid=rid):
                self.tm.abort_request.reset_mock()
                obj = _normalized(text, rid=rid)
                self.tm._init_req_state(obj)
                self._run(self.tm.create_abort_task(obj))
                rids = [obj.rid] if obj.is_single else obj.rid
                self.assertEqual(
                    [c.args[0] for c in self.tm.abort_request.call_args_list], rids
                )

    def test_leaves_a_newer_request_with_the_same_rid_alone(self):
        for text, rid in (("hello", "reused"), (["a", "b"], "reused-batch")):
            with self.subTest(rid=rid):
                background = self.tm.create_abort_task(_normalized(text, rid=rid))
                self.tm._init_req_state(_normalized(text, rid=rid))
                self._run(background)
                self.tm.abort_request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
