"""cpu_private engram lookup on CUDA: the record-stride gather of staged records
equals the device-table gather bit for bit, also replayed from a CUDA graph that
reads the static buffer after it is restaged. One GPU."""

import itertools
import unittest

import torch

from sglang.test.test_utils import CustomTestCase

DEVICE = "cuda"


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestEngramPrivateGpu(CustomTestCase):
    def setUp(self):
        import sys
        from pathlib import Path

        # The CPU test's helpers, next to this file.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import test_engram_private as cpu

        self.cpu = cpu

    def _embeds(self, gen, tp_size, rank, mxfp4=False):
        from sglang.srt.layers.engram import shard_range

        cpu, cols = self.cpu, (len(self.cpu.BOUNDS[0]) - 1) // tp_size
        device, private, tables = [], [], []
        for b in cpu.BOUNDS:
            weight, scale = cpu._table(b[-1], gen, mxfp4)
            tables.append((weight, scale))
            lo, hi = shard_range(b[-1], b, rank, tp_size)
            d = cpu._device_embed(weight.to(DEVICE), scale.to(DEVICE), lo, hi - lo)
            device.append(d)
            private.append(
                cpu._private_embed(weight, scale, lo, hi - lo, rank * cols, cols)
            )
        return device, private, tables

    def _ids(self, gen, num_tokens):
        cpu, columns = self.cpu, len(self.cpu.BOUNDS[0]) - 1
        return torch.stack(
            [
                torch.stack(
                    [
                        torch.randint(b[c], b[c + 1], (num_tokens,), generator=gen)
                        for c in range(columns)
                    ],
                    dim=-1,
                )
                for b in cpu.BOUNDS
            ],
            dim=1,
        )

    def test_matches_device_table(self):
        for mxfp4, (tp_size, rank, num_tokens) in itertools.product(
            (False, True), ((1, 0, 7), (2, 1, 513), (3, 2, 4096))
        ):
            gen = torch.Generator().manual_seed(num_tokens)
            device, private, _ = self._embeds(gen, tp_size, rank, mxfp4)
            stager = self.cpu._stager(private, 8)
            ids = self._ids(gen, num_tokens)
            host = torch.empty(
                num_tokens,
                len(private),
                stager.cols,
                stager.record,
                dtype=torch.uint8,
            )
            stager.gather(stager.local_ids(ids), host)
            staged = host.to(DEVICE)
            for layer, (d, p) in enumerate(zip(device, private)):
                p.private_records = staged
                got = p.private_lookup(ids[:, layer].to(DEVICE), layer, None)
                want = d._owned_rows(ids[:, layer].to(DEVICE))
                self.assertTrue(
                    torch.equal(got, want), (mxfp4, tp_size, rank, num_tokens, layer)
                )

    def test_graph_replay_reads_the_restaged_static_buffer(self):
        gen = torch.Generator().manual_seed(5)
        device, private, _ = self._embeds(gen, 2, 0)
        stager = self.cpu._stager(private, 4)
        capacity, num_tokens = 64, 48
        static = torch.zeros(
            capacity,
            len(private),
            stager.cols,
            stager.record,
            dtype=torch.uint8,
            device=DEVICE,
        )
        for p in private:
            p.private_records = p.private_static = static
        hash_ids = torch.zeros(
            num_tokens, len(self.cpu.BOUNDS[0]) - 1, dtype=torch.int64, device=DEVICE
        )
        out = [None]

        def forward():
            out[0] = torch.stack(
                [p.private_lookup(hash_ids, i, None) for i, p in enumerate(private)]
            )

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            forward()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        for step in range(3):
            ids = self._ids(gen, num_tokens - step)  # fewer real tokens than the graph
            host = torch.empty(
                ids.shape[0],
                len(private),
                stager.cols,
                stager.record,
                dtype=torch.uint8,
            )
            stager.gather(stager.local_ids(ids), host)
            static[: ids.shape[0]].copy_(host)
            graph.replay()
            for layer, d in enumerate(device):
                want = d._owned_rows(ids[:, layer].to(DEVICE))
                self.assertTrue(
                    torch.equal(out[0][layer, : ids.shape[0]], want), (step, layer)
                )


if __name__ == "__main__":
    unittest.main()
