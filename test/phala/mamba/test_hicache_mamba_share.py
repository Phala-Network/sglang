"""SGLANG_HICACHE_MAMBA_SHARE: the mamba host pool's fixed share of --hicache-size."""

import unittest
from types import SimpleNamespace

from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import _split_hicache_size


def _pools(*sizes):
    return tuple(
        SimpleNamespace(host_capacity_bytes=n, get_kv_size_bytes=lambda: (0, 0))
        for n in sizes
    )


class TestHiCacheMambaShare(unittest.TestCase):
    def test_unset_splits_in_proportion(self):
        pools = _pools(600, 300, 100)
        self.assertEqual(_split_hicache_size(10, pools), (6, 3, 1))
        self.assertEqual(_split_hicache_size(10, pools, None), (6, 3, 1))

    def test_fixed_share_for_the_last_pool(self):
        # The last pool gets 60%, the rest split 3:1.
        self.assertEqual(
            _split_hicache_size(100, _pools(600, 200, 200), 0.6), (30, 10, 60)
        )
        self.assertEqual(_split_hicache_size(100, _pools(600, 400), 0.25), (75, 25))

    def test_share_outside_the_open_unit_interval_is_refused(self):
        for share in (0, 1, -0.1, 1.5):
            with self.subTest(share=share):
                with self.assertRaisesRegex(ValueError, "SGLANG_HICACHE_MAMBA_SHARE"):
                    _split_hicache_size(100, _pools(600, 400), share)


if __name__ == "__main__":
    unittest.main()
