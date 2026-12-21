"""CPU checks for layer-first direct transfer staging."""

import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.mem_cache.pool_host import direct
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _CopyCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.copy_.default:
            self.sizes.append(args[0].nbytes)
        return func(*args, **(kwargs or {}))


def _reference(src, dst, src_ids, dst_ids, page_size):
    # CPU equivalent of transfer.cu's simultaneous +1 run copies.
    start = 0
    for end in range(1, len(src_ids) + 1):
        if (
            end < len(src_ids)
            and src_ids[end] == src_ids[end - 1] + 1
            and dst_ids[end] == dst_ids[end - 1] + 1
        ):
            continue
        for source, target in zip(src, dst):
            target.narrow(0, dst_ids[start], end - start).copy_(
                source.narrow(0, src_ids[start], end - start)
            )
        start = end


class TestDirectStaging(CustomTestCase):
    def test_single_chunk_copy_count(self):
        # The host is sorted as in CacheController.move_indices. Vary only
        # the number of discontinuities on the device side.
        host = torch.arange(128 * 16).view(128, 16)
        device = torch.empty_like(host)
        ids = torch.arange(128)
        for run in (1, 2, 4, 8, 16):
            dst = ids.view(-1, run).flip(0).flatten()
            with _CopyCounter() as copies:
                staged = direct._try_stage([host], [device], ids, dst, 1, True)
            if run == 16:
                self.assertFalse(staged)  # exactly eight runs
                continue
            self.assertEqual(copies.sizes, [host.nbytes + ids.nbytes])
            self.assertTrue(torch.equal(device[dst], host))
            restored = torch.empty_like(host)
            with _CopyCounter() as copies:
                direct._try_stage([restored], [device], ids, dst, 1, False)
            self.assertEqual(copies.sizes, [ids.nbytes, host.nbytes])
            self.assertTrue(torch.equal(restored, host))

    def test_transfers(self):
        rng = torch.Generator().manual_seed(348)
        for pool, page, shape, dtype, layers in (
            ("MLA", 64, (1, 208), torch.float8_e4m3fn, 2),
            ("DSA", 1, (64 * 132,), torch.uint8, 2),
            ("MHA", 64, (2, 16), torch.bfloat16, 4),
            ("K-only", 64, (1, 32), torch.float16, 1),
            ("page envelope", 1, (4096,), torch.uint8, 1),
            ("V4 state", 1, (17, 16), torch.float32, 2),
        ):

            def buffers():
                return [
                    torch.randint(
                        256,
                        (48 * page, *shape, dtype.itemsize),
                        dtype=torch.uint8,
                        generator=rng,
                    )
                    .view(dtype)
                    .squeeze(-1)
                    for _ in range(layers)
                ]

            def indices(run):
                pages = torch.randperm(48 // run, generator=rng)[: 24 // run]
                return (
                    pages[:, None] * run * page + torch.arange(run * page)
                ).flatten()

            for load in (True, False):
                for run in (1, 2, 24):
                    with self.subTest(pool=pool, load=load, run=run):
                        src, dst = buffers(), buffers()
                        expected = [t.clone() for t in dst]
                        src_ids, dst_ids = indices(run), indices(run)
                        _reference(src, expected, src_ids, dst_ids, page)
                        hosts, devices, h, d = (
                            (src, dst, src_ids, dst_ids)
                            if load
                            else (dst, src, dst_ids, src_ids)
                        )
                        # Five pages per chunk, including a short final chunk.
                        work = direct._Workspace(
                            torch.device("cpu"), 5 * (page * src[0][0].nbytes + 8)
                        )
                        with patch.object(
                            direct, "_workspace", return_value=work
                        ), _CopyCounter() as copies, direct.direct_transfer_plans():
                            staged = direct._try_stage(hosts, devices, h, d, page, load)
                        self.assertEqual(staged, run != 24)
                        if not staged:
                            _reference(src, dst, src_ids, dst_ids, page)
                        else:
                            self.assertEqual(
                                len(copies.sizes), layers * 5 * (1 if load else 2)
                            )
                        for actual, ref in zip(dst, expected):
                            self.assertTrue(
                                torch.equal(
                                    actual.view(torch.uint8), ref.view(torch.uint8)
                                )
                            )

    def test_strided_rows_and_arbitrary_indices(self):
        rng = torch.Generator().manual_seed(71)
        host = torch.randn(96, 1, 17, generator=rng)
        backing = torch.zeros(96, 2, 17)
        device = backing[:, :1]
        expected = backing.clone()
        with direct.direct_transfer_plans():
            for _ in range(2):
                h, d = (torch.randperm(96, generator=rng)[:64] for _ in range(2))
                _reference([host], [expected[:, :1]], h, d, 64)
                self.assertTrue(direct._try_stage([host], [device], h, d, 64, True))
                self.assertTrue(torch.equal(backing, expected))


if __name__ == "__main__":
    unittest.main()
