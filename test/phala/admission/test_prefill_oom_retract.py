"""A prefill KV allocation miss retracts decode requests and retries (SGLANG_PREFILL_OOM_RETRACT)."""

import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler_components import phala_admission
from sglang.srt.managers.scheduler_components.phala_admission import PhalaAdmission
from sglang.srt.mem_cache import allocation


def _alloc(results, reclaim):
    storage = Mock()
    storage.take_extend.side_effect = results
    batch = SimpleNamespace(prefill_oom_reclaim=reclaim)
    lens = torch.tensor([4])
    with (
        patch.object(allocation, "_storage", return_value=storage),
        patch.object(allocation, "available_and_evictable_str", return_value=""),
    ):
        out = allocation.alloc_paged_token_slots_extend(
            tree_cache=None,
            prefix_lens=lens,
            prefix_lens_cpu=lens,
            seq_lens=lens,
            seq_lens_cpu=lens,
            last_loc=lens,
            extend_num_tokens=4,
            batch=batch,
        )
    return out, storage


class TestPrefillAllocationRetry(unittest.TestCase):
    def test_retries_after_reclaim(self):
        loc = torch.arange(4)
        reclaim = Mock(return_value=True)
        out, storage = _alloc([None, None, loc], reclaim)
        self.assertIs(out, loc)
        self.assertEqual(reclaim.call_count, 2)
        self.assertEqual(storage.take_extend.call_count, 3)

    def test_raises_when_nothing_to_reclaim(self):
        reclaim = Mock(return_value=False)
        with self.assertRaisesRegex(RuntimeError, "Prefill out of memory"):
            _alloc([None], reclaim)
        reclaim.assert_called_once()

    def test_raises_without_reclaim(self):
        with self.assertRaisesRegex(RuntimeError, "Prefill out of memory"):
            _alloc([None], None)


class _Batch:
    def __init__(self, reqs):
        self.reqs = list(reqs)
        self.batch_is_full = True
        self.tree_cache = None

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, keep_indices=None, reqs_to_exclude=()):
        if keep_indices is not None:
            self.reqs = [self.reqs[i] for i in keep_indices]
        self.reqs = [r for r in self.reqs if r not in reqs_to_exclude]

    def retract_decode(self, request_retirer):
        retracted, self.reqs = self.reqs[1:], self.reqs[:1]
        return retracted, 0.5, []


def _req():
    return SimpleNamespace(beam_group=None, origin_input_ids=[0], output_ids=[0])


def _retract_all(backed_up):
    def retract_all(*, reqs, tree_cache, request_retirer):
        if backed_up:
            return []
        for req in reqs:
            req.to_finish = SimpleNamespace(status_code=HTTPStatus.SERVICE_UNAVAILABLE)
        return list(reqs)

    return patch.object(phala_admission, "retract_all", retract_all)


def _admission():
    s = SimpleNamespace(
        _reqs_finishing_inflight=Mock(return_value=[]),
        decode_offload_manager=None,
        token_to_kv_pool_allocator=Mock(available_size=Mock(return_value=0)),
        new_token_ratio_tracker=SimpleNamespace(current=1.0),
        metrics_reporter=SimpleNamespace(enable_metrics=False),
        request_retirer=Mock(),
        _add_request_to_queue=Mock(),
    )
    admission = PhalaAdmission()
    admission.scheduler = s
    admission.oom_retract = True
    return admission, s


class TestRetractDecodesForPrefill(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(PhalaAdmission().oom_reclaim(_Batch([_req()])))

    def test_retracts_as_decode_does(self):
        admission, s = _admission()
        reqs = [_req(), _req(), _req()]
        batch = _Batch(reqs)
        self.assertTrue(admission.oom_reclaim(batch)())
        self.assertEqual(batch.reqs, reqs[:1])
        self.assertFalse(batch.batch_is_full)
        self.assertEqual(s.new_token_ratio_tracker.current, 0.5)
        self.assertEqual(
            [c.args[0] for c in s._add_request_to_queue.call_args_list], reqs[1:]
        )

    def test_last_request_is_retracted(self):
        admission, s = _admission()
        req = _req()
        batch = _Batch([req])
        with _retract_all(backed_up=True):
            self.assertTrue(admission.oom_reclaim(batch)())
        self.assertTrue(batch.is_empty())
        s._add_request_to_queue.assert_called_once_with(req, is_retracted=True)
        s.request_retirer.abort_retracted.assert_not_called()

    def test_last_request_without_backup_is_aborted(self):
        admission, s = _admission()
        req = _req()
        with _retract_all(backed_up=False):
            self.assertTrue(admission.oom_reclaim(_Batch([req]))())
        self.assertEqual(req.to_finish.status_code, HTTPStatus.SERVICE_UNAVAILABLE)
        s.request_retirer.abort_retracted.assert_called_once_with(
            req, reason=req.to_finish
        )
        s._add_request_to_queue.assert_not_called()

    def test_nothing_to_retract(self):
        admission, s = _admission()
        self.assertFalse(admission.oom_reclaim(_Batch([]))())
        beam = SimpleNamespace(beam_group=object())
        self.assertFalse(admission.oom_reclaim(_Batch([beam]))())
        s._add_request_to_queue.assert_not_called()


if __name__ == "__main__":
    unittest.main()
