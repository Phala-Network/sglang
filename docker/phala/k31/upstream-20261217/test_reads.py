from types import SimpleNamespace

from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore


def test_complete_objects_only():
    store = object.__new__(MooncakeStore)
    store.store = SimpleNamespace(
        batch_get_into=lambda *_: [7, 8, 9],
        batch_get_into_multi_buffers=lambda *_: [7, 8, 9],
    )
    read = store._get_batch_zero_copy_impl
    keys = ["a", "b", "c"]
    assert read(keys, [1, 2, 3], [8] * 3) == [-1, 8, -1]
    assert read(keys, [[1, 2]] * 3, [[3, 5]] * 3) == [-1, 8, -1]
    assert read(keys[:2], [1, 2], [8, 8]) == [-1, -1]
    assert read(keys + ["d"], [1, 2, 3, 4], [8] * 4) == [-1] * 4
