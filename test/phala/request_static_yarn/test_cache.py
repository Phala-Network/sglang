"""Actual FULL/MAMBA radix cache: each YaRN profile is its own namespace, and a
same-profile continuation reuses its prefix; no model-inference claim."""

from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.request_static_yarn import (
    RequestStaticYarnConfig,
    admit_request_static_yarn,
)
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

CONFIG = RequestStaticYarnConfig.from_hf_config(
    SimpleNamespace(
        rope_parameters={
            "rope_type": "yarn",
            "factor": 4.0,
            "request_static_factors": [1, 2, 4],
            "original_max_position_embeddings": 256,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        }
    )
)


def make_req(tokens, factor, *, salt="tenant", namespace="adapter"):
    req = Req(
        rid=f"{factor}-{salt}-{namespace}-{len(tokens)}",
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(
            temperature=0, max_new_tokens=1, custom_params={"yarn_factor": factor}
        ),
        extra_key=namespace,
        cache_salt=salt,
    )
    admit_request_static_yarn(req, CONFIG, 1024)
    return req


def key(req, tokens):
    return RadixKey(
        array("q", tokens), extra_key=req.extra_key, cache_salt=req.cache_salt
    )


def matched_indices(cache, req, match):
    path = cache.tree_core.collect_full_device_indices(
        match.last_device_node, cache.root_node_handle(req.extra_key)
    )
    return path[: match.device_prefix_len]


def test_profiles_are_isolated_namespaces_and_continuations_reuse():
    # build_fixture defaults to an accelerator; CPU tensors suffice here.
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device", return_value="cpu"
    ):
        cache, allocator, pool = build_fixture(
            CacheConfig(
                components=(ComponentType.FULL, ComponentType.MAMBA),
                num_layers=4,
                full_attention_layer_ids=(3,),
                kv_size=512,
                max_num_reqs=16,
                mamba_cache_size=64,
            ),
            mamba_cache_chunk_size=4,
            tree_core_backend="python",
        )
    prefix = list(range(64))
    suffix = list(range(1000, 1064))

    inserted = {}
    for factor in (1, 2, 4):
        req = make_req(prefix, factor)
        # A prefix already inserted under another factor is a cold miss.
        miss = cache.match_prefix(MatchPrefixParams(key=key(req, prefix)))
        assert miss.device_prefix_len == 0
        acquire_rows(pool, pool.state, [req])
        indices = allocator.alloc(len(prefix))
        cache.insert(
            InsertParams(
                key=key(req, prefix),
                value=indices,
                mamba_value=req.kv.mamba_pool_idx.unsqueeze(0),
            )
        )
        inserted[factor] = indices

    for factor, indices in inserted.items():
        req = make_req(prefix + suffix, factor)
        match = cache.match_prefix(MatchPrefixParams(key=key(req, prefix + suffix)))
        assert match.device_prefix_len == len(prefix)
        assert torch.equal(matched_indices(cache, req, match), indices)

    for other in (
        make_req(prefix, 1, salt="other"),
        make_req(prefix, 1, namespace="other"),
    ):
        miss = cache.match_prefix(MatchPrefixParams(key=key(other, prefix)))
        assert miss.device_prefix_len == 0
    cache.sanity_check()
