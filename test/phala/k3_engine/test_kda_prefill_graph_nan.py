"""Non-finite rows in the captured KDA extend (linear/kda_prefill_graph.py) stay
out of the batch's sequences: the rows past the batch, and a NaN-poisoned
sequence's rows, which FlashInfer's packed prefill also reads for the sequence
before it. Reuses the fixtures of the upstream test_kda_prefill_graph.py."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear import kda_prefill_graph
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.test.test_utils import CustomTestCase

_spec = importlib.util.spec_from_file_location(
    "_upstream_test_kda_prefill_graph",
    Path(__file__).resolve().parents[2]
    / "registered/kernels/ops/attention/test_kda_prefill_graph.py",
)
_up = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_up)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestKDAPrefillGraphNaN(CustomTestCase):
    prefill_backend = LinearAttnKernelBackend.TRITON
    setUp = _up.TestKDAPrefillGraph.setUp
    _gate = _up.TestKDAPrefillGraph._gate
    _fill = _up.TestKDAPrefillGraph._fill
    _capture = _up.TestKDAPrefillGraph._capture
    _check_replay = _up.TestKDAPrefillGraph._check_replay

    def _poison_conv(self, start, end):
        real_conv = kda_prefill_graph.causal_conv1d_fn

        def conv(x, *args, **kwargs):
            out = real_conv(x, *args, **kwargs)  # [dim, T]
            out[:, start() : end()] = float("nan")
            return out

        return patch.object(kda_prefill_graph, "causal_conv1d_fn", conv)

    def _randomize(self, lens):
        for row in range(len(lens)):
            self.conv_pool[row + 1].normal_()
            self.ssm_pool[row + 1].normal_(std=0.05)
        self.mixed.normal_()
        self.a.normal_()
        self.b.normal_()

    def test_short_extends_in_small_buckets(self):
        """A cached prefix plus a 2-31 token extend pads into a bucket of at most
        `max_seqs` tokens; the rows past the batch must not reach the sequence."""
        for num_tokens in (4, 8, 32):
            with self.subTest(num_tokens=num_tokens):
                meta, graph, out = self._capture(num_tokens=num_tokens, max_seqs=128)
                cases = ([2], [3], [num_tokens - 1], [2, 1], [3, 2], [5, 9, 2])
                for lens in (
                    lens
                    for lens in cases
                    if sum(lens) < num_tokens or lens == [num_tokens - 1]
                ):
                    self._check_replay(
                        meta,
                        graph,
                        out,
                        lens=lens,
                        prefixes=[64] * len(lens),
                        track=None,
                        seed=500 + num_tokens + sum(lens),
                    )

    def test_non_finite_rows_past_the_batch(self):
        """The conv writes only the batch's rows; the rest of its output is
        whatever the graph's memory pool last held there, NaN included. A cached
        prefix plus a short extend padded into a small bucket decoded NaN logits
        ("!!!!") and cached a NaN state."""
        stale = {}
        for num_tokens, lens in ((4, [3]), (8, [2]), (8, [3, 2]), (32, [5, 9])):
            with self.subTest(num_tokens=num_tokens, lens=lens):
                stale["from"] = sum(lens)
                with self._poison_conv(lambda: stale["from"], lambda: None):
                    meta, graph, out = self._capture(
                        num_tokens=num_tokens, max_seqs=128
                    )
                    self._randomize(lens)
                    self._fill(meta, _up._batch(lens, [64] * len(lens)))
                    graph.replay()
                    torch.cuda.synchronize()
                total = sum(lens)
                self.assertTrue(bool(torch.isfinite(out[:, :total]).all()))
                self.assertTrue(
                    bool(torch.isfinite(self.ssm_pool[1 : len(lens) + 1]).all())
                )

    def test_non_finite_sequence_stays_in_its_rows(self):
        """A NaN-poisoned request must not poison the requests packed with it."""
        rows = {}
        for graph in (True, False):
            for lens in ([5, 9, 3], [37, 100, 5], [70, 3, 64]):
                with self.subTest(graph=graph, lens=lens):
                    rows["start"], rows["end"] = lens[0], lens[0] + lens[1]
                    batch = _up._batch(lens, [64] * len(lens))
                    self._randomize(lens)
                    total = sum(lens)
                    with self._poison_conv(lambda: rows["start"], lambda: rows["end"]):
                        if graph:
                            meta, cuda_graph, out = self._capture()
                            self._fill(meta, batch)
                            cuda_graph.replay()
                        else:
                            # The eager extend's conv is not patched: poison
                            # the poisoned request's input rows instead.
                            self.mixed[rows["start"] : rows["end"]] = float("nan")
                            self.backend.init_forward_metadata(batch)
                            out = self.backend.forward_extend(
                                self.layer,
                                batch,
                                self.mixed[:total],
                                self._gate(total),
                                self.b[:, :total],
                            )
                    torch.cuda.synchronize()
                    for row in (0, 2):
                        start = sum(lens[:row])
                        end = start + lens[row]
                        self.assertTrue(
                            bool(torch.isfinite(out[:, start:end]).all()),
                            f"request {row} got the NaN request's output",
                        )
                        self.assertTrue(
                            bool(torch.isfinite(self.ssm_pool[row + 1]).all()),
                            f"request {row} got the NaN request's state",
                        )


class TestFlashInferKDAPrefillGraphNaN(TestKDAPrefillGraphNaN):
    prefill_backend = LinearAttnKernelBackend.FLASHINFER

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("needs CUDA")
        _up.TestFlashInferKDAPrefillGraph.setUpClass()


if __name__ == "__main__":
    unittest.main()
