"""CPU coverage of private Engram startup with interleaved weights and scales."""

import mmap
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import engram_startup as startup
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEngramStartup(unittest.TestCase):
    def test_cache_budget(self):
        gib = 1 << 30
        with tempfile.TemporaryDirectory() as root:
            for i in range(2):
                with (Path(root) / f"{i}.safetensors").open("wb") as shard:
                    shard.truncate(150 * gib)
            with patch.object(startup, "host_memory_headroom_bytes") as available:
                available.return_value = 450 * gib  # fits just one TP2 rank
                self.assertTrue(startup.should_drop_cache("auto", root, 189 * gib))
                available.return_value = 499 * gib
                self.assertFalse(startup.should_drop_cache("auto", root, 189 * gib))
                available.side_effect = OSError()
                self.assertTrue(startup.should_drop_cache("auto", root, 189 * gib))
                self.assertTrue(startup.should_drop_cache("always", root, 0))
                self.assertFalse(startup.should_drop_cache("never", root, 0))
                with self.assertRaises(ValueError):
                    startup.should_drop_cache("invalid", root, 0)

    @patch.object(startup, "_CHUNK_BYTES", 8 * mmap.PAGESIZE)
    def test_parallel_prefault_tail(self):
        with mmap.mmap(-1, 19 * mmap.PAGESIZE + 1) as mm:
            mm[:] = b"x" * len(mm)
            with self.assertLogs(startup.logger, level="INFO") as logs:
                startup.prefault(mm)
            self.assertEqual(mm[:: mmap.PAGESIZE], bytes(20))
            self.assertEqual(mm[1 :: mmap.PAGESIZE], b"x" * 19)
            for field in (
                "seconds",
                "read_bytes",
                "minor_faults",
                "major_faults",
                "rss_bytes",
            ):
                self.assertIn(field + "=", logs.output[0])

    @patch.object(startup, "_CHUNK_BYTES", 1024)
    def test_interleaved_shard_bytes(self):
        for dtype in (torch.uint8, torch.float8_e4m3fn):
            weights = torch.randint(256, (2031, 128), dtype=torch.uint8)
            scales = torch.randint(256, (2031, 2), dtype=torch.uint8)
            outputs = []
            for threads in (1, 4):
                records = torch.empty((2031, 130), dtype=torch.uint8)
                with envs.SGLANG_ENGRAM_PREFAULT_THREADS.override(threads):
                    startup.copy_rows(records[:, :128].view(dtype), weights.view(dtype))
                    startup.copy_rows(
                        records[:, 128:].view(torch.float8_e8m0fnu),
                        scales.view(torch.float8_e8m0fnu),
                    )
                outputs.append(records)
            self.assertTrue(torch.equal(outputs[0], torch.cat([weights, scales], 1)))
            self.assertTrue(torch.equal(outputs[0], outputs[1]))


if __name__ == "__main__":
    unittest.main()
