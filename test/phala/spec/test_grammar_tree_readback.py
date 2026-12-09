"""`HostVerifyTree.from_device` with SGLANG_GRAMMAR_TREE_COPY_AFTER_VERIFY_LAUNCH."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.sampling import host_verify_tree
from sglang.srt.sampling.host_verify_tree import HostVerifyTree

SWITCH = envs.SGLANG_GRAMMAR_TREE_COPY_AFTER_VERIFY_LAUNCH


class TestGrammarTreeReadback(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        self.module = MagicMock()
        self.ready = self.module.Event.return_value
        self.stream = self.module.Stream.return_value
        patcher = patch.object(
            host_verify_tree.torch, "get_device_module", return_value=self.module
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(host_verify_tree._readback_streams.clear)

    def _from_device(self):
        tensors = tuple(torch.tensor([1, 2]) for _ in range(3))
        with patch.object(torch.Tensor, "device", self.device):
            tree = HostVerifyTree.from_device(*tensors)
        return tensors, tree

    @patch.object(host_verify_tree, "is_pin_memory_available", return_value=False)
    @patch.object(host_verify_tree, "async_d2h", side_effect=lambda tensor: tensor)
    def test_original_path_is_the_default(self, async_d2h, _):
        with SWITCH.override(False):
            inputs, tree = self._from_device()

        self.assertEqual(async_d2h.call_count, 3)
        self.assertIsNone(tree._deferred)
        self.module.Stream.assert_not_called()
        self.assertEqual(tree.resolve(), inputs)
        self.ready.synchronize.assert_called_once()

    @patch.object(host_verify_tree, "is_pin_memory_available", return_value=True)
    @patch.object(host_verify_tree, "async_d2h", side_effect=lambda tensor: tensor)
    def test_opt_in_keeps_the_pinned_path(self, async_d2h, _):
        with SWITCH.override(True):
            inputs, tree = self._from_device()

        self.assertEqual(async_d2h.call_count, 3)
        self.assertIsNone(tree._deferred)
        self.assertEqual(tree.resolve(), inputs)
        self.ready.synchronize.assert_called_once()

    @patch.object(host_verify_tree, "is_pin_memory_available", return_value=False)
    @patch.object(host_verify_tree, "async_d2h")
    def test_opt_in_copies_the_snapshot_after_its_event(self, async_d2h, _):
        with SWITCH.override(True):
            inputs, tree = self._from_device()

        self.ready.record.assert_called_once()
        self.stream.wait_event.assert_not_called()
        async_d2h.assert_not_called()

        results = tree.resolve()
        self.stream.wait_event.assert_called_once_with(self.ready)
        for result, expected in zip(results, inputs):
            self.assertIsNot(result, expected)
            self.assertTrue(torch.equal(result, expected))
        self.assertIsNone(tree._deferred)
        self.assertIsNone(tree._done)
        self.ready.synchronize.assert_not_called()

    def test_uncommitted_output_ids_from_a_deferred_tree(self):
        tree = HostVerifyTree(
            (
                torch.tensor([[1, -1, -1]]),
                torch.tensor([[-1, 2, -1]]),
                torch.tensor([[7, 8, 9]]),
            ),
            self.ready,
            deferred=self.device,
        )
        self.assertEqual(tree.uncommitted_output_ids([[5]]), [[5], [5, 8], [5, 9]])
        self.stream.wait_event.assert_called_once_with(self.ready)


if __name__ == "__main__":
    unittest.main()
