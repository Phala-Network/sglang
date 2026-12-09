"""drop_host_subtree agrees across the Python and Rust tree cores."""

from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
from sglang.srt.runtime_context import get_context
from sglang.test.tree_slots import slot_of, tree_slots_of


def _tree_core(backend):
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=1,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    if backend == "rust":
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        core = RustUnifiedTreeCore(params)
    else:
        from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
            UnifiedTreeCore,
        )

        cache = SimpleNamespace(enable_session_radix_cache=False)
        full = FullComponent(cache, params, slot_of(params, ComponentType.FULL))
        core = UnifiedTreeCore(params, {ComponentType.FULL: full})
    core.set_hicache_enabled()
    return core


def _key(token_ids):
    return RadixKey(array("q", token_ids))


def _insert(core, token_ids, indices):
    step = core.begin_insert(
        InsertParams(key=_key(token_ids), value=torch.tensor(indices))
    )
    while step.result is None:
        step = core.resume_insert()
    core.end_insert()


def _best(core, token_ids):
    return core.match_prefix(MatchPrefixParams(key=_key(token_ids))).best_match_node


def _host(core, parent, token_ids, indices):
    hashes = [f"h{i}" for i in indices]
    return core.insert_host(
        parent, _key(token_ids), torch.tensor(indices), hashes
    ).inserted_host_node


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_drop_host_subtree_leaves_the_device_prefix(backend):
    core = _tree_core(backend)
    _insert(core, [1, 2], [10, 11])
    device = _best(core, [1, 2])
    core.mark_write_through_pending([device], ack_id=device)
    core.commit_backup(device, torch.tensor([90, 91]), {})
    core.finish_write_through([device], device)
    host = _host(core, device, [3, 4], [100, 101])
    _host(core, host, [5], [102])
    sibling = _host(core, device, [6], [103])
    assert _best(core, [1, 2, 3, 4, 5]) != device
    # The device node is not host-only: declined, nothing freed.
    assert not core.drop_host_subtree(device).is_dropped

    step = core.drop_host_subtree(host)
    assert step.is_dropped
    assert not step.device_frees
    freed = sorted(t for ts in step.host_frees[ComponentType.FULL] for t in ts.tolist())
    assert freed == [100, 101, 102]
    step.host_frees.clear()
    matched = core.match_prefix(MatchPrefixParams(key=_key([1, 2, 3, 4, 5])))
    assert matched.best_match_node == device
    assert matched.device_prefix_len == 2
    assert _best(core, [1, 2, 6]) == sibling
    core.sanity_check([], [])


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_drop_host_subtree_declines_a_host_locked_span(backend):
    core = _tree_core(backend)
    host = _host(core, core.root_node_handle(), [1, 2], [100, 101])
    leaf = _host(core, host, [3], [102])
    core.inc_host_lock_ref(leaf)
    step = core.drop_host_subtree(host)
    assert not step.is_dropped
    assert not step.host_frees
    assert _best(core, [1, 2, 3]) == leaf


def _hybrid_tree_core(backend):
    """FULL + SWA + Mamba, as a hybrid model's HiCache tree."""
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage

    allocator = Mock(spec=SWATokenToKVPoolAllocator)
    allocator.device = torch.device("cpu")
    allocator.swa_req_ring = False
    allocator.hands_out_virtual_ids = False
    allocator.has_window_pool = True
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=Mock(spec=HybridReqToTokenPool),
        token_to_kv_pool_allocator=allocator,
        page_size=1,
        tree_slots=tree_slots_of(
            (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
            window=16,
            checkpoint_interval=256,
        ),
        sliding_window_size=16,
        swa_gates_prefix_match=True,
    )
    with get_context().override_server_args(
        _mamba_cache_chunk_size=256, mamba_max_states_per_path=-1
    ):
        if backend == "rust":
            from sglang.srt.mem_cache.rust_tree_core.adapter import (
                RustUnifiedTreeCore,
            )

            core = RustUnifiedTreeCore(params)
        else:
            from sglang.srt.mem_cache.unified_cache.components.full import (
                FullComponent,
            )
            from sglang.srt.mem_cache.unified_cache.components.mamba import (
                MambaComponent,
            )
            from sglang.srt.mem_cache.unified_cache.components.swa import (
                SWAComponent,
            )
            from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
                UnifiedTreeCore,
            )

            cache = SimpleNamespace(
                token_to_kv_pool_allocator=allocator,
                enable_session_radix_cache=False,
                kv_storage=lambda: StaticKVStorage(None, allocator),
            )
            components = {
                ct: cls(cache, params, slot_of(params, ct))
                for ct, cls in (
                    (ComponentType.FULL, FullComponent),
                    (ComponentType.SWA, SWAComponent),
                    (ComponentType.MAMBA, MambaComponent),
                )
            }
            core = UnifiedTreeCore(params, components)
            cache.tree_core = core
    core.set_hicache_enabled()
    core.has_swa_host_pool = True
    return core


def _host_with_aux(core, parent, token_ids, indices, swa, mamba):
    from sglang.srt.mem_cache.unified_cache.components import CacheTransferPhase

    hashes = [f"h{i}" for i in indices]
    inserted = core.insert_host(parent, _key(token_ids), torch.tensor(indices), hashes)
    for component, pool, host in (
        (ComponentType.SWA, PoolName.SWA, swa),
        (ComponentType.MAMBA, PoolName.MAMBA, mamba),
    ):
        actions = []
        core.commit_hicache_transfers(
            parent,
            CacheTransferPhase.PREFETCH,
            {component: [PoolTransfer(name=pool, host_indices=torch.tensor(host))]},
            cache_actions=actions,
            insert_result=inserted,
            pool_storage_result=PoolTransferResult(
                kv_hit_pages=len(indices), extra_pool_hit_pages={pool: len(host)}
            ),
        )
        assert actions == []
    return inserted.inserted_host_node


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_drop_host_subtree_frees_aux_host_values_and_cascades(backend):
    core = _hybrid_tree_core(backend)
    root = core.root_node_handle()
    top = _host_with_aux(core, root, [1, 2], [100, 101], [1, 2], [11])
    _host_with_aux(core, top, [3, 4], [102, 103], [3, 4], [12])
    sibling = _host_with_aux(core, root, [9], [109], [9], [19])
    core.sanity_check([], [])

    step = core.drop_host_subtree(top)
    assert step.is_dropped
    assert not step.device_frees
    freed = {
        ct: sorted(t for ts in tensors for t in ts.tolist())
        for ct, tensors in step.host_frees.items()
    }
    step.host_frees.clear()
    assert freed[ComponentType.FULL] == [100, 101, 102, 103]
    assert freed[ComponentType.SWA] == [1, 2, 3, 4]
    assert freed[ComponentType.MAMBA] == [11, 12]
    # The emptied path is gone up to the root; the sibling branch stays.
    assert _best(core, [1, 2, 3, 4]) == root
    assert _best(core, [9]) == sibling
    core.sanity_check([], [])
