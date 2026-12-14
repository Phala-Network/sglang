# Phala fork: tests and topic manifest

`phala/next` is upstream `3d4f0658d1` (sgl-project/sglang main, 2026-12-08)
plus one merged PR per fork topic on kvinwang/sglang. The table below is the
map for the next rebase: what each topic touches, which envs it keeps, where
its tests live and which deployed model needs it (dstack-rdma-guest
`deploy/models/{dsv41,glm53,k31,qwen38}`, ccbridge = `integrations/sglang`).

## Layout

- Fork-only tests live here, one directory per topic (`test/phala/<topic>/test_*.py`),
  not under `test/registered/`; upstream test files are edited only where unavoidable.
- `conftest.py` puts `<repo>/python` and `test/phala/` on `sys.path`.
- GPU-only tests skip on CPU (`@unittest.skipUnless(torch.cuda.is_available(), ...)`).
- Fork envs are declared in `python/sglang/srt/environ.py`, each topic in a
  `# phala: <topic>` block at the end of `class Envs`.

## Topics

| Topic | PR | Main files (`python/sglang/srt/`) | Envs kept | Tests (`test/phala/`) | Models |
|---|---|---|---|---|---|
| N00 harness | #67 | `scripts/phala/{cpu_check.sh,rundir.sh,compare.py,rootcause.py}` | — | `conftest.py` | — |
| N01 ccbridge seams I (required plugins, L2 after-stream, `skips_next_backup`) | #74 | `plugins/__init__.py`, `mem_cache/l2_transfer.py`, `managers/cache_controller.py`, `mem_cache/unified_radix_cache.py` | `SGLANG_REQUIRED_PLUGINS` | `plugins/`, `mem_cache/test_skips_next_backup.py` | all (ccbridge; image sets `ccbridge,phala`) |
| N02 ccbridge seams II, refused host loads | #90 | `mem_cache/unified_radix_cache.py` (`drop_refused_host_nodes`), `unified_cache/unified_tree_core*.py`, `rust/sglang-radix-tree/src/unified_tree_core.rs`, `hybrid_cache_controller.py` | — | `mem_cache/test_{drop_host_subtree,refused_host_load_back}.py` | all (ccbridge) |
| N03 staged shutdown, N03b drain abort | #88, #98 | `managers/staged_shutdown.py`, `scheduler.run_scheduler_process`, `tokenizer_manager.{sigterm_watchdog,wait_for_schedulers_to_exit}`, `http_server.py` | `SGLANG_STAGED_SHUTDOWN{,_TIMEOUT,_STEP_TIMEOUT,_CTX_RESET}`, `SGLANG_SHUTDOWN_DRAIN_TIMEOUT`, `SGLANG_SCHEDULER_EXIT_TIMEOUT` | `managers/test_{staged_shutdown,shutdown_drain_abort}.py` | dsv41, glm53, k31 (staged); all (drain); ccbridge `teardown.py` |
| N04 HiCache async ACK sync | #92 | `mem_cache/hicache_async_ack_sync.py`, `unified_radix_cache.check_hicache_events` | `SGLANG_ENABLE_HICACHE_ASYNC_ACK_SYNC` | `mem_cache/test_hicache_async_ack_sync.py` | dsv41, glm53, k31 |
| N05 prefetch IO workers, storage batch size | #96 | `managers/cache_controller.py` (`_prefetch_io`), `mem_cache/hicache_storage.py` | `SGLANG_HICACHE_PREFETCH_IO_WORKERS`, `SGLANG_HICACHE_STORAGE_BATCH_SIZE` | `mem_cache/test_{cache_controller_prefetch_io_workers,hicache_prefix_sync,prefetch_io_failures}.py` | glm53; ccbridge reads the batch size |
| N06 Mamba host share, COW admission retry | #93 | `hybrid_cache/hybrid_pool_assembler._split_hicache_size`, `scheduler._state_slots_fit` | `SGLANG_HICACHE_MAMBA_SHARE` | `mamba/` | qwen38 (share); k31, qwen38 (Mamba) |
| N07 admission policy, HRRN tiers | #85 | `managers/scheduler_components/phala_admission.py`, `scheduler._get_new_batch_prefill_raw`, `schedule_policy.py`, `mem_cache/allocation.py` | `SGLANG_CHUNKED_PREFILL_SHORT_RESERVE{,_HOST_HIT_MARGIN}`, `SGLANG_CHUNKED_PREFILL_MID_BOOST_{CHUNK,WAIT_S,MIN_REMAIN}`, `SGLANG_ADMISSION_SKIP_NO_TOKEN_S`, `SGLANG_PREFILL_OOM_RETRACT`, `SGLANG_PREFILL_DECODE_TIME_{RATIO,MIN_S}` | `admission/` | qwen38 (envs, hrrn), glm53 (hrrn) |
| N08 pending abort vs final prefill | #86 | `scheduler.py`, `scheduler_components/batch_result_processor.py` | — | `managers/test_pending_abort_final_prefill.py` | all |
| N09a request lifecycle | #80 | `entrypoints/http_server.py`, `openai/serving_base.py`, `managers/{communicator,io_struct,tokenizer_manager}.py` | — | `entrypoints/test_{closing_streaming_response,freeze_gc_after_warmup,health_task_cleanup,initial_stream_error}.py`, `managers/test_{abort_*,control_reply_correlation}.py` | all |
| N09b chat surface (allowed_tools, reasoning controls, thinking minimums) | #89 | `openai/allowed_tools.py`, `openai/protocol.py`, `openai/serving_chat.py`, `tokenizer_manager._validate_thinking_bounds` | — | `entrypoints/test_{allowed_tools_output,reasoning_controls}.py`, `function_call/test_{allowed_tools_choice,named_tool_reference_scope,normalize_json_schema_nulls}.py`, `test_openai_usage_processor.py` | all |
| N10 grammar core (admission, singleflight, identity masks, stop tokens, uniqueItems) | #78 | `constrained/{base_grammar_backend,grammar_manager,xgrammar_backend,json_schema_validation}.py`, `sampling/grammar_mask.py` | `SGLANG_XGRAMMAR_ALLOW_UNIQUE_ITEMS` | `grammar/test_{grammar_admission,grammar_capacity_sync,grammar_inputs,identity_grammar_mask}.py` | all structured output; qwen38 (env) |
| N11 DFLASH fixes | #69 | `configs/model_config.py`, `arg_groups/speculative_hook.py`, `speculative/dflash_{info,worker}_v2.py` | — | `spec/test_dflash_{draft_config_overrides,aux_graph_workspace}.py` | k31, qwen38 |
| N12 GPU-CC performance | #83 | `managers/cc_d2h_helper.py`, `managers/utils.py`, `utils/device.py`, `sampling/host_verify_tree.py`, `distributed/device_communicators/{vocab_gather,triton_symm_mem_ag}.py` | `SGLANG_CC_D2H_HELPER{,_SLOTS,_SLOT_KB}`, `SGLANG_CC_ASYNC_SMALL_H2D`, `SGLANG_GRAMMAR_TREE_COPY_AFTER_VERIFY_LAUNCH` | `managers/test_cc_d2h_*.py`, `spec/test_grammar_tree_readback.py`, `utils/` | dsv41 (D2H), k31 (H2D), glm53 (tree copy) |
| N13 multimodal | #72 | `managers/tokenizer_manager.py`, `multimodal/{multimodal_processor_mixin,media_io,qwen_vl_media_processing}.py`, `multimodal/processors/{base_processor,qwen_vl}.py`, `utils/video_decoder.py`, `serving_chat.py` | upstream `SGLANG_FORCE_CPU_IMAGE_PREPROCESSING` (extended to every processor) | `multimodal/` | qwen38 (env), k31, dsv41 |
| N14 fastsafetensors | #68 | `model_loader/weight_utils.py` | — | `fastsafetensors/` | glm53, k31, qwen38 |
| N15 request-static YaRN, N15b off path | #94, #95 | `configs/request_static_yarn.py`, `layers/rotary_embedding/mrope.py`, `model_executor/forward_batch_info.py`, `scheduler._handle_generate_request`, `managers/req.py` | — (`request_static_factors` in `--json-model-override-args`) | `request_static_yarn/` | qwen38 |
| N16 Qwen3 protocol | #87 | `function_call/{qwen3_coder_detector,utils}.py`, `openai/qwen35_chat.py`, `parser/{reasoning_parser,reasoning_token_boundary}.py` | — | `entrypoints/test_qwen35_chat.py`, `function_call/test_qwen*.py`, `function_call/test_schema_reference_isolation.py`, `parser/test_qwen3_reasoning_token_boundary.py` | qwen38 |
| N17 GLM-5.3 protocol | #82 | `openai/glm53_reasoning.py`, `function_call/glm4_moe_detector.py`, `serving_chat.py` | — | `entrypoints/test_glm53_reasoning.py`, `function_call/test_glm_forced_tool_choice.py` | glm53 |
| N18 DSV4 Engram `cpu_private` | #73 | `layers/engram_staging.py`, `layers/engram.py`, `arg_groups/engram_config.py` | `SGLANG_ENGRAM_PRIVATE_{GATHER_THREADS,INLINE_TOKENS}` | `engram/` | dsv41 |
| N19 DSV4 LoRA | #76 | `models/deepseek_v4.py`, `lora/*`, `arg_groups/deepseek_v4_hook.py` | — | `models/test_deepseek_v4_lora_targets.py` | dsv41 |
| N20 DSV4 misc (reasoning budget, recipe tools, MTP shard glob) | #70 | `serving_chat._cap_reasoning_budget`, `parser/deepseek_recipe_renderer.py`, `models/deepseek_v4_dspark.py`, `layers/attention/deepseek_v4_backend.py` | — | `entrypoints/test_deepseek_v4_reasoning_budget.py`, `models/test_dspark_mtp_shards_glob.py`, `parser/` | dsv41 |
| N21 K3.1 image residue | #71 | `docker/k31-image/*`, `utils/k31_natives.py`, `models/kimi_k3.py` | `SGLANG_K31_ALLOW_NATIVE_FALLBACK` | `k31_image/` | k31 (serving image native stage) |
| N22 K3 engine (NaN isolation, KV page tail, KDA precompile) | #75 | `mem_cache/kv_page_tail.py`, `mem_cache/memory_pool.py`, `model_runner._maybe_zero_kv_page_tails`, `layers/attention/{trtllm_mla_backend,dsa_backend}.py`, `layers/attention/linear/*kda*` | `SGLANG_DISABLE_KV_PAGE_TAIL_ZERO` | `k3_engine/` | k31 |
| N23a K3.1 tokenizer, N23b pinned HF code | #77, #81 | `utils/patch_tokenizer.py`, `hf_transformers/{kimi_k31,processor,tokenizer}.py`, vendored `multimodal/kimi_k31_hf/*` | — | `k31_tokenizer/`, `multimodal/` | k31 |
| N24 K3 unicast AR fusion | #79 | `layers/communication/k3_ar_fusion.py`, `kernels/jit/csrc/kimi_k3/comm/*.cuh`, `models/kimi_k3._forward_fused` | `SGLANG_K3_AR_FUSION_UNICAST`, `SGLANG_K3_UNICAST_FLAT_LARGE` | `k3_unicast_ar/` | k31 |
| N25 K3 JSON-schema core | #84 | `constrained/json_schema_{dialect,intersections,resources,validation}.py` | — | `kimi_k3/json_schema/` | k31 |
| N26 K3 strict tool constraints | #91 | `constrained/json_schema_applicators.py`, `function_call/kimik3_{strict_arguments,constraint_diagnostics,structural_tag}.py` | — | `kimi_k3/structural_tag/` | k31 |
| N27 grammar ownership and budget | #97 | `constrained/{kimik3_json_schema,reasoner_grammar_backend,base_grammar_backend,grammar_manager}.py`, `scheduler_components/internal_state.py` | — | `grammar/test_grammar_budget_observability.py`, `kimi_k3/reasoner/` | k31 |
| N28 K3 serving integration (upstream K3 wire), N28b detector fallback | #99, #101 | `openai/kimi_k3_output.py`, `openai/chat_encoding_adapters._build_kimi_k3`, `function_call/kimik3_detector.py`, `parser/reasoning_parser.py`, `openai/serving_base.py` | — | `kimi_k3/serving/` (`test_kimik3_xtml_detector.py`, not `test_kimik3_detector.py`: that name clashes with upstream's in `test/registered/function_call`) | k31 |

Dropped or adopted from upstream instead (see the rebase plan, section 2): the
K3.1 Day-0 import, upstream picks, Kimi video, ready-counts lease, fixed host
budget, sparse SWA backup, pinned host alloc, Mooncake opaque backend, runtime
switches and hot reload, GGUF, debug tools, legacy docker packaging; log
privacy and the TTFT histogram moved to the consumer's `phala_sglang` plugin.

## Running

Venv: `~/.venvs/sglang-cpu-next` (torch cpu; rebase plan section 5).

    PYTHONPATH=python ~/.venvs/sglang-cpu-next/bin/python -m pytest test/phala -q

`scripts/phala/cpu_check.sh` runs each path through `scripts/phala/rundir.sh`
(`pytest -q -rfE --continue-on-collection-errors --timeout 120`, one junit per
path) and compares failing test ids with baseline junit files of the same name:

    scripts/phala/cpu_check.sh -b <baseline-junit-dir> [-b <overlay-dir>] \
        [-o <outdir>] [-p <python>] [-j <jobs>] [-c] <testpath>...

- A path missing from the repo root is tried under `test/registered/`.
- Later `-b` dirs take precedence; with no baseline every test must pass.
- `-c` sets `SGLANG_USE_CPU_ENGINE=1`.
- Exit 1 if any path has a failure not in its baseline or produced no junit.
- Logs and junit go to `<outdir>` (default `/tmp/phala-cpu-check/<sha>`);
  `scripts/phala/rootcause.py <outdir>/*.xml` groups failures by root cause.

## Next rebase

1. Baseline the new upstream target first: run `cpu_check.sh` without `-b` at
   the target over the same paths and keep the junit dir. The current baselines
   (target `3d4f0658d1`) are
   `~/src/dstack-rdma-guest.worktrees/fork-rebase-baseline/junit/{upfull,upfull2}`
   (`upfull2` overrides `upfull` for the dirs it holds). They cover every
   `test/registered/unit/<dir>` below plus `unit/test_model_overrides.py` and
   `function_call`:

       B=~/src/dstack-rdma-guest.worktrees/fork-rebase-baseline/junit
       scripts/phala/cpu_check.sh -b $B/upfull -b $B/upfull2 -j 8 \
           unit/{configs,constrained,cp,disaggregation,distributed,entrypoints} \
           unit/{function_call,kernel_plugins,layer_boundary,layers,managers,mem_cache} \
           unit/{model_executor,model_loader,models,multimodal,observability,parser} \
           unit/{plugins,sampling,server_args,spec,utils} unit/test_model_overrides.py \
           function_call test/phala

   `unit/mem_cache` reports "Not enough host memory" failures on a loaded
   machine; rerun the file alone before calling it a regression.
2. Rebase topic by topic in the order above (N00 first); `environ.py` conflicts
   stay inside the `# phala:` blocks. Before porting a topic, check whether
   upstream merged its replacement (open upstream PRs noted in the plan:
   #45795 async ACK, #53333/#53628 HRRN tier and retracted output, #46122
   uniqueItems, #44444 required plugins, #40065 fastsafetensors, #35202/#50785
   staged shutdown).
3. Key upstream seams the topics hook into (re-check each one at the new target):
   - HiCache (N01, N02, N04, N05): `UnifiedRadixCache.{check_hicache_events,init_load_back,_load_back_transfers,_execute_kv_backup,prefetch_from_storage}`,
     `HiCacheController` prefetch IO thread, `L2TransferEngine.submit_{device_to_host,host_to_device}`,
     `UnifiedTreeCore` (Python and Rust) host-subtree drop; ccbridge's pins and HOOKS
     (`integrations/sglang/ccbridge_sglang/install.py`) must be refreshed with them.
   - Scheduler (N03, N06, N07, N08, N15): `Scheduler._get_new_batch_prefill_raw`,
     `PrefillAdder.add_one_req`, `_state_slots_fit`, `_handle_generate_request`,
     `abort_request`, `run_scheduler_process` finally.
   - Tokenizer / HTTP (N03, N09a, N09b, N13, N23a): `TokenizerManager.{sigterm_watchdog,wait_for_schedulers_to_exit,_validate_token_budget,_tokenize_one_request,init_tokenizer_and_processor}`,
     `http_server` stream `gen` and `_uvicorn_shutdown_options`, `OpenAIServingBase.{handle_request,_close}`.
   - Chat serving (N09b, N13, N16, N17, N20, N28): `OpenAIServingChat.{_convert_to_internal_request,_process_messages,_apply_jinja_template,_build_chat_response,_generate_stream_content}`,
     `chat_encoding_adapters._BUILDERS["kimi_k3"]`, `ReasoningParser` output-token context.
   - Grammar (N10, N25-N27): `BaseGrammarBackend` cache/futures, `GrammarManager.get_ready_grammar_requests`,
     `sampling/grammar_mask.py`, `HostVerifyTree`, `kimik3_structural_tag.py`.
   - Model / kernels (N11, N12, N18, N19, N21, N22, N24): `ModelRunner.forward`, attention backends
     (`trtllm_mla`, `dsa`, `kda`, `deepseek_v4`), `dflash_worker_v2`, `engram_staging._stage_ids`,
     `KimiK3MoE._forward_fused` and the AR-fusion push templates, `weight_utils` fastsafetensors iterator.
