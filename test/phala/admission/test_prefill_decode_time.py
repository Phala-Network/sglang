"""SGLANG_PREFILL_DECODE_TIME_RATIO: a long prefill step defers prefill for a
share of its time while requests decode."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler_components.phala_admission import PhalaAdmission

_EXTEND = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
_DECODE = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: False))


class TestPrefillDecodeTime(unittest.TestCase):
    def _run(self, steps, ratio=0.25, min_s=0.2, decoding=True):
        """steps: (batch_at, batch, check_at); returns each check's decision."""
        admission = PhalaAdmission()
        admission.decode_time_ratio = ratio
        admission.decode_time_min_s = min_s
        running = SimpleNamespace(is_empty=lambda: not decoding, is_prefill_only=False)
        decisions = []
        with patch(
            "sglang.srt.managers.scheduler_components.phala_admission.time.monotonic"
        ) as clock:
            for batch_at, batch, check_at in steps:
                if batch_at is not None:
                    clock.return_value = batch_at
                    admission.note_batch(batch)
                clock.return_value = check_at
                decisions.append(admission.defer_prefill(running))
        return decisions

    def test_long_prefill_defers_for_its_share_of_time(self):
        # A 4 s prefill step defers prefill for 1 s after it.
        self.assertEqual(
            self._run([(0.0, _EXTEND, 4.0), (None, None, 4.9), (None, None, 5.1)]),
            [True, True, False],
        )

    def test_short_prefill_or_decode_step_does_not_defer(self):
        self.assertEqual(self._run([(0.0, _EXTEND, 0.1)]), [False])
        self.assertEqual(self._run([(0.0, _DECODE, 4.0)]), [False])

    def test_nothing_decoding_does_not_defer(self):
        self.assertEqual(self._run([(0.0, _EXTEND, 4.0)], decoding=False), [False])

    def test_off_by_default(self):
        self.assertEqual(self._run([(0.0, _EXTEND, 4.0)], ratio=0.0), [False])


if __name__ == "__main__":
    unittest.main()
