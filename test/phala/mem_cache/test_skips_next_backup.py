"""HiCacheController.skips_next_backup: a declined backup is not host pressure."""

import unittest
from unittest import mock

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.test.hicache_write_back_fixtures import (
    BATCH_TOKENS,
    SEQ_TOKENS,
    batch_seqs,
    insert_seq,
    match_seq,
    write_back_cache,
)


class _SkipsNextBackupSuite:
    tree_core_backend: str

    def test_a_declined_backup_is_not_retried_after_demoting_the_batch(self):
        cache, allocator, host_pool = write_back_cache(
            self.tree_core_backend,
            device_tokens=4 * BATCH_TOKENS,
            host_tokens=BATCH_TOKENS,
        )
        first, second = batch_seqs(0)[:2]
        insert_seq(cache, allocator, first)
        insert_seq(cache, allocator, second)
        controller = cache.cache_controller
        real_write = controller.write
        writes, declining = [], [False]

        def write(*args, **kwargs):
            writes.append(declining[0])
            if declining[0]:
                return None
            declining[0] = True  # the breaker declines every later backup
            return real_write(*args, **kwargs)

        with (
            mock.patch.object(controller, "write", side_effect=write),
            mock.patch.object(
                controller, "skips_next_backup", side_effect=lambda: declining[0]
            ),
            mock.patch.object(cache, "evict_host", wraps=cache.evict_host) as evict,
        ):
            result = cache.evict(EvictParams(num_tokens=2 * SEQ_TOKENS))

        self.assertEqual(result.num_tokens_evicted, 2 * SEQ_TOKENS)
        # One write per victim: the declined one is not retried.
        self.assertEqual(writes, [False, True])
        evict.assert_not_called()
        hits = sorted(match_seq(cache, s).host_hit_length for s in (first, second))
        self.assertEqual(hits, [0, SEQ_TOKENS])
        cache.sanity_check()


class TestSkipsNextBackupRustCore(_SkipsNextBackupSuite, unittest.TestCase):
    tree_core_backend = "rust"


class TestSkipsNextBackupPythonCore(_SkipsNextBackupSuite, unittest.TestCase):
    tree_core_backend = "python"


if __name__ == "__main__":
    unittest.main()
