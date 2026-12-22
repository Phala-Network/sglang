"""Resolve Kimi K3.1 Pro on simulated B300s with local base, draft and adapter paths."""

import os
import sys
from unittest.mock import patch


def check_kimi(base, draft, adapter):
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import post_capture_kv_sizing_plan
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.pool_host.common import (
        HostTensorAllocator,
        device_uses_allocator,
    )
    from sglang.srt.runtime_context import override_platform
    from sglang.srt.server_args import optimization_switches, prepare_server_args

    argv = [
        "--model-path",
        base,
        "--trust-remote-code",
        "--served-model-name",
        "moonshotai/kimi-k3.1-pro",
        "--enable-lora",
        "--lora-paths",
        "unc=" + adapter,
        "--max-loras-per-batch",
        "2",
        "--enable-hierarchical-cache",
        "--hicache-host-memory-mode",
        "cache",
        "--hicache-ratio",
        "2.0",
        "--hicache-mem-layout",
        "layer_first",
        "--hicache-io-backend",
        "direct",
        "--hicache-write-policy",
        "write_through_selective",
        "--host",
        "0.0.0.0",
        "--port",
        "30000",
        "--tp-size",
        "8",
        "--dcp-size",
        "1",
        "--context-length",
        "1048576",
        "--stream-response-default-include-usage",
        "--max-running-requests",
        "16",
        "--schedule-policy",
        "shortest-prefill-first",
        "--prefill-decode-interval",
        "4",
        "--mem-fraction-static",
        "0.90",
        "--dsa-prefill-backend",
        "flashmla_kv",
        "--dsa-decode-backend",
        "flashmla_kv",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--page-size",
        "64",
        "--mamba-full-memory-ratio",
        "0.20",
        "--mamba-ssm-dtype",
        "float32",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--chunked-prefill-size",
        "8192",
        "--max-prefill-tokens",
        "8192",
        "--cuda-graph-max-bs-decode",
        "16",
        "--cuda-graph-max-bs-prefill",
        "8192",
        "--cuda-graph-backend-prefill",
        "breakable",
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-draft-model-path",
        draft,
        "--speculative-dflash-block-size",
        "4",
        "--speculative-draft-kv-cache-dtype",
        "fp8_e4m3",
        "--speculative-draft-attention-backend",
        "cutedsl_mla",
        "--enable-linear-replayssm-spec",
        "--linear-replayssm-cache-len",
        "16",
        "--linear-attn-decode-backend",
        "triton",
        "--linear-attn-verify-backend",
        "nv_cutedsl",
        "--enable-multimodal",
        "--image-processor-backend",
        "pil",
        "--reasoning-parser",
        "kimi_k3",
        "--tool-call-parser",
        "kimi_k3",
        "--load-format",
        "safetensors",
        "--model-loader-extra-config",
        '{"enable_multithread_load":true}',
        "--enable-metrics",
        "--enable-cache-report",
        "--uvicorn-access-log-exclude-prefixes",
        "/metrics",
        "/health",
        "/ready",
        "--dist-timeout",
        "1800",
        "--watchdog-timeout",
        "3600",
    ]
    with (
        patch("torch.cuda.get_device_capability", return_value=(10, 3)),
        patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"),
        override_platform(
            is_cuda=True,
            is_hip=False,
            is_sm100=True,
            is_sm100_or_sm110=True,
            is_blackwell=True,
            device_sm=103,
            device_capability=(10, 3),
        ),
        patch(
            "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
            return_value=288 * 1024,
        ),
    ):
        args = prepare_server_args(argv)
        args.resolve_once()
        args.check_server_args()
        cfg = resolving_view(args)
        assert optimization_switches(args)["cuda_graph_max_bs_prefill"] == 8192
        assert not post_capture_kv_sizing_plan(args)
        assert not envs.SGLANG_LOG_PREFILL_GRAPH_TIMING.get()
        assert not envs.SGLANG_ENABLE_RANK_CONSENSUS_CHECKER.get()
        assert not cfg.enable_request_time_stats_logging
        assert cfg.device == "cuda" and cfg.tp_size == 8 and cfg.dcp_size == 1
        assert cfg.context_length == 1048576 and cfg.max_running_requests == 16
        assert cfg.schedule_policy == "shortest-prefill-first"
        assert cfg.shortest_prefill_aging_factor == 0
        assert cfg.prefill_decode_interval == 4
        assert cfg.mem_fraction_static == 0.90
        assert cfg.mamba_full_memory_ratio == 0.20
        graph = cfg.cuda_graph_config
        assert graph.decode.max_bs == 16
        assert graph.prefill.backend == "breakable" and graph.prefill.max_bs == 8192
        assert cfg.kv_cache_dtype == "fp8_e4m3" and cfg.mamba_ssm_dtype == "float32"
        assert cfg.mamba_radix_cache_strategy == "extra_buffer"
        assert cfg.chunked_prefill_size == cfg.max_prefill_tokens == 8192
        assert cfg.enable_lora and cfg.lora_paths[0].pinned
        assert cfg.enable_hierarchical_cache and cfg.hicache_host_memory_mode == "cache"
        assert cfg.hicache_mem_layout == "layer_first"
        assert cfg.hicache_io_backend == "direct"
        assert cfg.hicache_write_policy == "write_through_selective"
        assert cfg.hicache_ratio == 2 and cfg.page_size == 64
        assert envs.SGLANG_HICACHE_MIN_PREFIX_TOKENS.get() == 20000
        assert not device_uses_allocator("cuda:0", HostTensorAllocator())
        assert envs.SGLANG_ENABLE_MLP_SYNC_METADATA_FILL.get()
        assert not envs.SGLANG_K3_AR_FUSION.get()
        assert envs.SGLANG_RAGGED_VERIFY_MODE.get() == "static"
        assert envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.get()
        for switch, expected in (
            (envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING, False),
            (envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE, False),
            (envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD, False),
            (envs.SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH, False),
            (envs.SGLANG_OPT_ENGRAM_PRIVATE_PIPELINED_STAGING, False),
            (envs.SGLANG_OPT_H2D_INTS_BY_KERNEL, False),
            (envs.SGLANG_OPT_PREFILL_IDS_SIDE_STREAM, False),
            (envs.SGLANG_OPT_ENGRAM_HASH_IN_LOOKUP, False),
            (envs.SGLANG_OPT_DSV41_REUSE_PREFILL_COMBINED_INDICES, False),
            (envs.SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD, False),
            (envs.SGLANG_OPT_DSV41_PREFILL_GRAPH_SOURCE_PROJECTIONS, False),
            (envs.SGLANG_OPT_DSV41_PREFILL_GRAPH_ATTENTION_MAX_TOKENS, 0),
            (envs.SGLANG_DSPARK_ENABLE_PACKED_ACCEPT_SNAPSHOT, False),
            (envs.SGLANG_ENABLE_SPEC_RELAY_FUSED_GATHER, False),
            (envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD, False),
            (envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH, False),
            (envs.SGLANG_OPT_SCHEDULER_SHM_SYNC, False),
            (envs.SGLANG_OPT_DSV41_BLOCKWISE_REJECTION, False),
            (envs.SGLANG_DISABLE_DFLASH2_FUSED_SELECT, True),
            (envs.SGLANG_DISABLE_DFLASH_AUX_GRAPH, True),
            (envs.SGLANG_ENABLE_FP8_SMALL_M_W8A16, False),
        ):
            assert switch.is_set() and switch.get() == expected
        assert cfg.dsa_prefill_backend == cfg.dsa_decode_backend == "flashmla_kv"
        assert cfg.speculative_algorithm == "DFLASH"
        assert cfg.speculative_dflash_block_size == 4
        assert cfg.speculative_draft_attention_backend == "cutedsl_mla"
        assert cfg.speculative_draft_kv_cache_dtype == "fp8_e4m3"
        assert cfg.enable_linear_replayssm_spec and cfg.linear_replayssm_cache_len == 16
        assert cfg.linear_attn_decode_backend == "triton"
        assert cfg.linear_attn_verify_backend == "nv_cutedsl"
        assert cfg.enable_metrics and cfg.enable_cache_report
        assert cfg.enable_multimodal and cfg.image_processor_backend == "pil"
        assert cfg.reasoning_parser == cfg.tool_call_parser == "kimi_k3"
    print("Kimi TP8 HiCache, output adapter, DFLASH and ReplaySSM arguments passed.")


if __name__ == "__main__":
    # Apply before SGLang imports so import-time environment reads match startup.
    os.environ.update(
        SGLANG_ENABLE_DFLASH_DRAFT_KV_RING="0",
        SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE="0",
        SGLANG_OPT_DSV41_DSPARK_MID_FOLD="0",
        SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH="0",
        SGLANG_OPT_ENGRAM_PRIVATE_PIPELINED_STAGING="0",
        SGLANG_OPT_H2D_INTS_BY_KERNEL="0",
        SGLANG_OPT_PREFILL_IDS_SIDE_STREAM="0",
        SGLANG_OPT_ENGRAM_HASH_IN_LOOKUP="0",
        SGLANG_OPT_DSV41_REUSE_PREFILL_COMBINED_INDICES="0",
        SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD="0",
        SGLANG_OPT_DSV41_PREFILL_GRAPH_SOURCE_PROJECTIONS="0",
        SGLANG_OPT_DSV41_PREFILL_GRAPH_ATTENTION_MAX_TOKENS="0",
        SGLANG_DSPARK_ENABLE_PACKED_ACCEPT_SNAPSHOT="0",
        SGLANG_ENABLE_SPEC_RELAY_FUSED_GATHER="0",
        SGLANG_OPT_DSV41_DSPARK_POST_FOLD="0",
        SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH="0",
        SGLANG_OPT_SCHEDULER_SHM_SYNC="0",
        SGLANG_OPT_DSV41_BLOCKWISE_REJECTION="0",
        SGLANG_DISABLE_DFLASH2_FUSED_SELECT="1",
        SGLANG_DISABLE_DFLASH_AUX_GRAPH="1",
        SGLANG_ENABLE_FP8_SMALL_M_W8A16="0",
        SGLANG_NUMA_BIND_V2="0",
        SGLANG_AUTO_NUMA_BIND="0",
        SGLANG_K3_AR_FUSION="0",
        SGLANG_RAGGED_VERIFY_MODE="static",
        SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND="1",
        SGLANG_HICACHE_CUDA_HOST_ALLOC="1",
        SGLANG_HICACHE_MIN_PREFIX_TOKENS="20000",
        SGLANG_ENABLE_MLP_SYNC_METADATA_FILL="1",
    )
    check_kimi(*sys.argv[1:])
