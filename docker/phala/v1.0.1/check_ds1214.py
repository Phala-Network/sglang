"""Resolve the deployed Flash-1214 command offline with simulated B300 hardware."""

import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang
from sglang.srt.arg_groups.engram_config import EngramPlacement, cols_per_rank
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import post_capture_kv_sizing_plan
from sglang.srt.environ import envs
from sglang.srt.lora.backend.lora_registry import get_backend_from_name
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    _should_record_nolora_graph,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import optimization_switches, prepare_server_args
from sglang.srt.speculative.dspark_components.dspark_config import (
    checkpoint_bundles_dspark_draft,
)

assert sys.version_info[:2] == (3, 12) and sys.prefix == "/opt/sglang"
assert Path(sglang.__file__).parent == Path("/sgl-workspace/sglang/python/sglang")
assert version("sglang") == "1.0.1" and torch.__version__.split("+")[0] == "2.15.0"
assert torch.version.cuda == "13.4"
argv = [
    "--model-path",
    sys.argv[1],
    "--trust-remote-code",
    "--served-model-name",
    "deepseek/deepseek-v4.1-flash-1214",
    "--host",
    "0.0.0.0",
    "--port",
    "30000",
    "--tp-size",
    "2",
    "--ep-size",
    "2",
    "--engram-config",
    '{"placement":"cpu_private"}',
    "--model-loader-extra-config",
    '{"enable_multithread_load":true,"num_threads":12}',
    "--boundary-reduction",
    "rs+rsv",
    "--no-enable-decoder-swa-bounded-replay",
    "--mem-fraction-static",
    "0.75",
    "--context-length",
    "1048576",
    "--schedule-policy",
    "shortest-prefill-first",
    "--prefill-decode-interval",
    "4",
    "--chunked-prefill-size",
    "32768",
    "--max-prefill-tokens",
    "32768",
    "--max-running-requests",
    "64",
    "--swa-prefix-tails",
    "2048",
    "--cuda-graph-backend-decode",
    "full",
    "--cuda-graph-backend-prefill",
    "disabled",
    "--cuda-graph-max-bs-decode",
    "64",
    "--cuda-graph-bs-decode",
    "1",
    "4",
    "8",
    "16",
    "32",
    "64",
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-dspark-block-size",
    "5",
    "--tokenizer-worker-num",
    "4",
    "--enable-dynamic-batch-tokenizer",
    "--reasoning-parser",
    "auto",
    "--tool-call-parser",
    "auto",
    "--default-chat-template-kwargs",
    '{"thinking": true}',
    "--enable-strict-thinking",
    "--stream-response-default-include-usage",
    "--limit-mm-data-per-request",
    '{"image": 512}',
    "--no-allow-local-media-files",
    "--media-url-max-file-size-mb",
    "32",
    "--enable-lora",
    "--lora-backend",
    "triton",
    "--lora-paths",
    "unc=" + sys.argv[2],
    "--max-lora-rank",
    "45",
    "--max-loras-per-batch",
    "2",
    "--enable-metrics",
    "--enable-cache-report",
    "--uvicorn-access-log-exclude-prefixes",
    "/metrics",
    "/health",
    "/ready",
]
profile = sys.argv[3]
assert profile in (
    "normal-8k",
    "decode",
    "transfers",
    "prefill",
    "max",
    "max-replay",
    "fast",
    "fast-32k",
    "fast-replay",
    "all-off",
    "off-lora_v2",
    "off-async_readback",
)
optimized = profile != "all-off"
lora_v2 = optimized and profile != "off-lora_v2"
maximum = profile in ("max", "max-replay")
decode = maximum or profile == "decode"
transfers = maximum or profile == "transfers"
prefill = maximum or profile == "prefill"
ceiling = (
    32768
    if maximum or profile in ("fast", "fast-32k", "decode", "transfers", "prefill")
    else 8192
)
replay = profile in ("fast", "fast-replay", "max-replay")
if replay:
    argv[argv.index("--no-enable-decoder-swa-bounded-replay")] = (
        "--enable-decoder-swa-bounded-replay"
    )
argv.extend(["--cuda-graph-max-bs-prefill", str(ceiling)])
if optimized:
    argv[argv.index("disabled")] = "breakable"
if lora_v2:
    argv[argv.index("triton")] = "triton_v2"
with (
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
    assert optimization_switches(args)["enable_decoder_swa_bounded_replay"] is replay
    assert not post_capture_kv_sizing_plan(args)
    assert not envs.SGLANG_LOG_PREFILL_GRAPH_TIMING.get()

    model_config = model_config_of(args)
    hf = model_config.hf_config
    assert hf.model_type == "deepseek_v41" and checkpoint_bundles_dspark_draft(hf)
    assert not cfg.enable_request_time_stats_logging and not cfg.allow_local_media_files
    assert cfg.enable_strict_thinking
    assert cfg.boundary_reduction == cfg.speculative_boundary_reduction == "rs+rsv"
    assert cfg.mem_fraction_static == 0.75
    assert cfg.device == "cuda" and cfg.tp_size == cfg.ep_size == 2
    assert cfg.attention_backend == "dsv4" and cfg.dsv4_attn_backend == "flashmla"
    assert cfg.page_size == 256 and not cfg.enable_hierarchical_cache
    assert cfg.engram_config.placement == EngramPlacement.CPU_PRIVATE
    text = model_config.hf_text_config
    assert (
        cols_per_rank(
            text.engram_n_heads * (text.engram_max_ngram_size - 1), cfg.tp_size
        )
        is not None
    )
    assert (
        cfg.speculative_algorithm == "DSPARK" and cfg.speculative_dspark_block_size == 5
    )
    assert (
        cfg.schedule_policy == "shortest-prefill-first"
        and cfg.prefill_decode_interval == 4
    )
    assert cfg.chunked_prefill_size == cfg.max_prefill_tokens == 32768
    assert (
        cfg.swa_prefix_tails == 2048 and cfg.enable_decoder_swa_bounded_replay is replay
    )
    graph = cfg.cuda_graph_config
    assert graph.decode.backend == "full" and graph.decode.max_bs == 64
    assert graph.decode.bs == [1, 4, 8, 16, 32, 64]
    assert graph.prefill.backend == ("breakable" if optimized else "disabled")
    if optimized:
        assert graph.prefill.max_bs == max(graph.prefill.bs) == ceiling
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            _check_prefill_memory,
            _prefill_memory_bytes,
        )

        assert cfg.context_length == 1048576
        assert set(text.compress_ratios) == {0, 1, 2}

        def budget(ratios, rows, **kwargs):
            return _prefill_memory_bytes(
                text,
                ratios,
                rows=rows,
                requests=cfg.max_running_requests,
                context=cfg.context_length,
                page_size=cfg.page_size,
                attn_tp=cfg.tp_size,
                c4_budget=14 << 30,
                **kwargs,
            )

        assert budget(text.compress_ratios, ceiling, graph_attention_rows=1024)[
            0
        ] < budget(text.compress_ratios, ceiling)[0] + (80 << 20)
        assert (
            budget(text.compress_ratios, ceiling, graph_projections=True)[0]
            <= budget(text.compress_ratios, ceiling)[0] + ceiling * (16 << 10) + ceiling
        )
        shared, reserve = budget(
            text.compress_ratios,
            ceiling,
            graph_attention_rows=0,
            graph_projections=prefill,
        )
        assert shared > ceiling * 64 * 512 * 2 and reserve >= 2 << 30
        _check_prefill_memory("before capture", 14, shared + reserve)
        for required in (shared + reserve, reserve):
            try:
                _check_prefill_memory(
                    "qualification", (required - 1) / (1 << 30), required
                )
            except RuntimeError as exc:
                assert "--cuda-graph-max-bs-prefill" in str(exc)
            else:
                raise AssertionError("insufficient prefill headroom was accepted")
        assert budget([4], 8192)[1] == 8 << 30
        try:
            budget([4], 32768)
        except RuntimeError as exc:
            assert "C4 indexer scratch" in str(exc)
        else:
            raise AssertionError("oversized C4 scratch was accepted")
    (adapter,) = cfg.lora_paths
    assert adapter.lora_name == "unc" and adapter.lora_path == sys.argv[2]
    config = LoRAConfig(adapter.lora_path)
    assert config.r == cfg.max_lora_rank == 45 and cfg.max_device_loras == 2
    assert get_normalized_target_modules(config.target_modules, hf) == {
        "self_attn.wq_a",
        "self_attn.wkv",
        "self_attn.wq_b",
        "self_attn.wo_b",
        "down_proj",
    }
    assert not cfg.dsv41_lora_can_fuse_wqa_wkv
    assert cfg.lora_backend == ("triton_v2" if lora_v2 else "triton")
    runner = SimpleNamespace(
        lora_manager=SimpleNamespace(
            lora_backend=get_backend_from_name(cfg.lora_backend)
        )
    )
    assert _should_record_nolora_graph(runner) == lora_v2
    for switch, expected in (
        (envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE, decode),
        (envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD, decode),
        (envs.SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH, decode),
        (envs.SGLANG_OPT_ENGRAM_PRIVATE_PIPELINED_STAGING, transfers),
        (envs.SGLANG_OPT_H2D_INTS_BY_KERNEL, transfers),
        (envs.SGLANG_OPT_PREFILL_IDS_SIDE_STREAM, transfers),
        (envs.SGLANG_OPT_ENGRAM_HASH_IN_LOOKUP, transfers),
        (envs.SGLANG_OPT_DSV41_REUSE_PREFILL_COMBINED_INDICES, prefill),
        (envs.SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD, prefill),
        (envs.SGLANG_OPT_DSV41_PREFILL_GRAPH_SOURCE_PROJECTIONS, prefill),
        (envs.SGLANG_OPT_DSV41_PREFILL_GRAPH_ATTENTION_MAX_TOKENS, 0),
        (envs.SGLANG_DSPARK_ENABLE_PACKED_ACCEPT_SNAPSHOT, False),
        (envs.SGLANG_ENABLE_SPEC_RELAY_FUSED_GATHER, False),
        (envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD, False),
        (envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH, False),
        (envs.SGLANG_OPT_SCHEDULER_SHM_SYNC, False),
        (envs.SGLANG_ENABLE_FP8_SMALL_M_W8A16, optimized),
        (envs.SGLANG_ENABLE_SM103_MHC_MIX, optimized),
        (envs.SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS, optimized),
        (envs.SGLANG_OPT_ENGRAM_PRIVATE_NATIVE_STAGING, optimized),
        (envs.SGLANG_OPT_USE_EARLY_PDL_MHC_POST, optimized),
        (envs.SGLANG_ENABLE_LORA_DUAL_GRAPH, lora_v2),
        (
            envs.SGLANG_DSPARK_ENABLE_ASYNC_D2H,
            optimized and profile != "off-async_readback",
        ),
        (envs.SGLANG_ENABLE_RANK_CONSENSUS_CHECKER, True),
        (envs.SGLANG_OPT_DSV41_BLOCKWISE_REJECTION, False),
    ):
        assert switch.is_set() and switch.get() == expected
    assert envs.SGLANG_ENGRAM_DROP_PAGE_CACHE.get() == (
        "auto" if optimized else "always"
    )
    assert envs.SGLANG_ENGRAM_PREFAULT_THREADS.get() == (4 if optimized else 1)
    print(
        f"Flash-1214 TP2 EP2 {profile} resolved {cfg.lora_backend}, prefill={graph.prefill.backend}, ceiling={ceiling}, replay={replay}"
    )
