# Run `bash docker/phala/v1.0.1/qualify.sh` from a committed Linux/amd64 checkout.
# Release CI supplies the already published manifest digest as its single argument.
set -euo pipefail
recipe=docker/phala/v1.0.1
rev=$(git rev-parse 'HEAD^{commit}')
python3 "$recipe/test_image.py"
if git cat-file -e "$rev:$recipe/kimi/acceptance.json" 2>/dev/null; then
  python3 "$recipe/image.py" check-acceptance
fi
base=$(python3 "$recipe/image.py" base)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
docker image inspect "$base" >/dev/null 2>&1 || docker pull --platform linux/amd64 "$base"
if (( $# == 0 )); then
  mkdir "$tmp/context"
  python3 "$recipe/image.py" context "$tmp/context"
  docker build --platform linux/amd64 --network=none --pull=false \
    --build-arg "SOURCE_DATE_EPOCH=$(git show -s --format=%ct HEAD)" --iidfile "$tmp/iid" "$tmp/context"
  image=$(cat "$tmp/iid")
else
  [[ $# == 1 && $1 =~ ^ghcr\.io/phala-network/sglang@sha256:[a-f0-9]{64}$ ]]
  image=$1
fi
# The installed manifest includes both patched FlashInfer autotuner modules.
python3 "$recipe/image.py" verify "$image" | tee -a "$summary"
run=(docker run --rm --runtime=runc --network=none --pull=never --cpus=2 --memory=6g --pids-limit=384
     -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e RAYON_NUM_THREADS=2
     -e NVIDIA_VISIBLE_DEVICES=none -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1)
"${run[@]}" --entrypoint python "$base" -c '
from importlib.metadata import version
assert version("sglang") == "1.0.1"
print("Official vendor base installed SGLang", version("sglang"))' | tee -a "$summary"
"${run[@]}" --entrypoint python "$image" -c '
from importlib.metadata import version
assert version("flashinfer-python") == "0.7.7"
print("FlashInfer 0.7.7 with verified #10505 autotuner files")' | tee -a "$summary"
"${run[@]}" --entrypoint hf "$image" download --help >/dev/null
"${run[@]}" --entrypoint sglang "$image" serve --help >/dev/null
# Fetch only the production checkpoint metadata. The image reads it offline at
# the same paths used by the Fast compose command.
lock="$tmp/models.lock.json"
git show "$rev:$recipe/dsv41-models/models.lock.json" > "$lock"
snapshot_path() {
  jq -er --arg group "$1" '.[$group] | "/hub/models--" + (.repo_id | gsub("/"; "--")) + "/snapshots/" + .revision' "$lock"
}
snapshot=$(snapshot_path base)
adapter=$(snapshot_path unc)
for item in base/config.json unc/adapter_config.json; do
  group=${item%/*}
  file=${item#*/}
  repo=$(jq -er --arg g "$group" '.[$g].repo_id' "$lock")
  revision=$(jq -er --arg g "$group" '.[$g].revision' "$lock")
  digest=$(jq -er --arg g "$group" --arg f "$file" '.[$g].files[$f][1]' "$lock")
  mkdir -p "$tmp/$group"
  curl --fail --silent --show-error --location "https://huggingface.co/$repo/resolve/$revision/$file" -o "$tmp/$item"
  printf '%s  %s\n' "$digest" "$tmp/$item" | sha256sum --check --status
done
# CPU imports of CUDA-linked vendor extensions need the shipped user-space library.
vendor_ld_path=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$base" | sed -n 's/^LD_LIBRARY_PATH=//p')
cpu_env=(-e SGLANG_RUST_BUILD_MODE=never -e "LD_LIBRARY_PATH=/usr/local/cuda/compat${vendor_ld_path:+:$vendor_ld_path}")
git show "$rev:$recipe/check_ds1214.py" > "$tmp/check_ds1214.py"
# Capture both file descriptors of the isolated interpreter, including C++ warnings.
if ! "${run[@]}" "${cpu_env[@]}" -i --entrypoint python "$image" - >"$tmp/native.log" 2>&1 <<'PYTHON'
import importlib.util
import json
import xgrammar as xgr

marker = "private_native_f98cc5"
compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(list("abc" + marker), stop_token_ids=[2]))
for regex in ("^a$|^b$", "^a$|^b$" + marker):
    compiler.compile_regex(regex)
regex = "a(?=" + marker + ")"
try:
    compiler.compile_regex(regex)
except RuntimeError:
    pass
schema = json.dumps({"type": "string", "$ref": "https://example.invalid/" + marker})
try:
    compiler.compile_json_schema(schema)
except (ValueError, RuntimeError):
    pass
if importlib.util.find_spec("llguidance"):
    from llguidance import LLMatcher, grammar_from
    grammar_from("regex", regex)
    try:
        LLMatcher.grammar_from_json_schema(schema)
    except (ValueError, RuntimeError):
        pass
if importlib.util.find_spec("outlines_core"):
    from outlines_core.fsm.json_schema import build_regex_from_schema
    build_regex_from_schema(json.dumps({"type": "string", "pattern": regex}))
PYTHON
then
  echo "Native grammar privacy probe failed" >&2
  exit 1
fi
test ! -s "$tmp/native.log" || { echo "Unexpected native grammar diagnostics" >&2; exit 1; }
for profile in normal-8k max decode transfers prefill max-replay fast fast-32k fast-replay all-off off-lora_v2 off-async_readback; do
  switches=(--env-file "$recipe/ds-canary.env")
  case "$profile" in
    decode|transfers|prefill) switches+=(--env-file "$recipe/ds-$profile.env") ;;
    max|max-replay) switches+=(--env-file "$recipe/ds-decode.env" --env-file "$recipe/ds-transfers.env" --env-file "$recipe/ds-prefill.env") ;;
    all-off) switches=(--env-file "$recipe/ds-fallback.env") ;;
    off-lora_v2) switches+=(-e SGLANG_ENABLE_LORA_DUAL_GRAPH=0) ;;
    off-async_readback) switches+=(-e SGLANG_DSPARK_ENABLE_ASYNC_D2H=0) ;;
  esac
  "${run[@]}" "${cpu_env[@]}" \
    -e SGLANG_MAX_NEW_TOKENS_LIMIT=262144 -e SGLANG_NUMA_BIND_V2=0 -e SGLANG_AUTO_NUMA_BIND=0 -e SGLANG_JIT_DEEPGEMM_FAST_WARMUP=true \
    "${switches[@]}" -v "$tmp/base:$snapshot:ro" -v "$tmp/unc:$adapter:ro" \
    -i --entrypoint python "$image" - "$snapshot" "$adapter" "$profile" < "$tmp/check_ds1214.py" | tee -a "$summary"
done
# Mount only Git-exported tests. Runtime imports must come from the image.
unit=test/registered/unit
engram_test=test/registered/kernels/ops/embeddings/test_engram_gather.py
ds_tests=(
    models/test_deepseek_v4_rope_policy.py
    disaggregation/test_nixl_backend_basic.py::TestNixlAuxMemory
    disaggregation/test_dsa_sharded_pd_transfer.py
    disaggregation/test_kv_transfer_replica_metric.py
    managers/test_preprocess_cache_broadcast.py
    managers/test_mm_shm_error_consensus.py::TestShmPointerFailureCleanup
    managers/test_mm_shm_dispatch_cleanup.py
    multimodal/test_deepseek_v41_processor.py
    multimodal/test_preprocess_cache.py
    multimodal/test_media_artifact_processor.py::TestMediaArtifactProcessor::test_flush_during_a_snapshot_does_not_repopulate_the_cache
    multimodal/test_media_artifact_processor.py::TestMediaArtifactProcessor::test_evicted_and_flushed_features_are_unmapped
    multimodal/test_feature_identity.py::TestFeatureIdentity::test_leaf_hashes_use_a_bounded_thread_count
    multimodal/test_feature_identity.py::TestFeatureIdentity::test_large_leaves_keep_the_single_threaded_digest
    function_call/test_glm_streaming_undefined_tools.py
    function_call/test_deepseekv32_detector.py
    mem_cache/test_hybrid_cache_checkpoints_level.py
    mem_cache/test_mem_pool_host.py::TestHostPoolGroup::test_alloc_reclaims_shortfall_instead_of_full_need_size
    models/test_dsv41_non_bos_expert_guard.py
    managers/test_stop_str_speculative.py
    managers/test_finish_length_speculative.py
    sampling/test_identity_grammar_mask.py
    sampling/test_sampling_params.py::TestSamplingParamsVerify::test_unsupported_request_static_yarn
    entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_reasoning_budget_forces_thinking_end
    managers/test_tokenizer_manager_rid_cleanup.py::TestGenerateRequestCleanupOnDispatchFailure::test_invalid_thinking_budget_rejected_before_dispatch
    entrypoints/openai/test_protocol.py::TestChatCompletionRequest::test_allowed_tools_restricts_choices
    entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_hidden_reasoning_auxiliary_channels
    function_call/test_normalize_json_schema_types.py::TestNormalizeJsonSchemaTypes
    managers/test_tokenizer_manager_rid_cleanup.py::TestGenerateRequestCleanupOnDispatchFailure::test_batch_close_releases_inner_generator
    managers/test_tokenizer_manager_rid_cleanup.py::TestGenerateRequestCleanupOnDispatchFailure::test_context_check_precedes_media
    observability/test_crash_dump.py::TestTokenizerManagerCrashDump::test_cuda_coredump_only_runs_on_cuda
    observability/test_crash_dump.py::TestCrashDumpTriggers::test_watchdog_timeout_dumps_before_sigquit
    managers/test_tokenizer_manager_rid_cleanup.py::TestRequestLogPrivacy
    managers/test_deferred_output.py
    managers/test_incremental_detokenize.py
    managers/test_mm_cache_namespace.py
    managers/test_tokenizer_manager_rid_cleanup.py::TestPendingAbortReplay
    mem_cache/test_radix_cache_unit.py::TestRadixCache::test_cache_salt_isolation_is_independent_of_extra_key
    managers/scheduler_components/test_request_retirer.py::TestTakeOutWithoutRelease
    managers/scheduler_components/test_fair_prefill.py
    managers/test_load_inquirer.py
    layers/test_dsv41_candidate_blocks.py
    entrypoints/anthropic/test_serving.py::TestAnthropicServing::test_stream_upstream_error_envelope_is_forwarded
    entrypoints/anthropic/test_serving.py::TestAnthropicServing::test_stream_pre_first_chunk_value_error_emits_envelope
    entrypoints/openai/test_serving_chat.py::K3StreamSpecConformanceTestCase::test_native_tool_debug_excludes_output
    entrypoints/openai/test_serving_chat.py::K3StreamSpecConformanceTestCase::test_openai_sse_redacts_failure
    entrypoints/openai/test_serving_chat.py::ServingChatTestCase::test_streaming_abort_yields_error
    entrypoints/openai/test_serving_deepseek_recipe.py::TestNativeToolLoading::test_undefined_tool_warning_excludes_name
    managers/test_mm_shm_error_consensus.py::TestShmRequestFailureConsensus::test_multimodal_failure_excludes_rid_and_diagnostic
    distributed/test_symm_workspace_finalize_order.py
    constrained/test_grammar_log_privacy.py
    entrypoints/anthropic/test_serving.py::TestAnthropicServing::test_omitted_display_excludes_reasoning_without_disabling_generation
    multimodal/test_media_artifact_processor.py::TestMediaArtifactProcessor::test_preprocess_cache_isolated_by_salt
    entrypoints/anthropic/test_serving.py::TestAnthropicServing::test_warning_logs_exclude_tool_and_stream_content
    entrypoints/openai/test_serving_chat.py::K3StreamSpecConformanceTestCase::test_tool_debug_excludes_output
    entrypoints/openai/test_serving_responses.py::test_deepseek_responses_adapter
    entrypoints/openai/test_serving_responses.py::test_prompt_failure_redacts_cause
    entrypoints/openai/test_serving_chat.py::K3StreamSpecConformanceTestCase::test_validation_and_unmatched_metrics_exclude_request_data
    entrypoints/openai/test_serving_chat.py::K3StreamSpecConformanceTestCase::test_mid_stream_failure_ends_every_open_choice
    constrained/test_grammar_manager.py
    layers/test_engram_startup.py
    mem_cache/test_host_memory.py
    lora/test_deepseek_v41_lora_routing.py
    lora/test_triton_v2_decode_metadata_reuse.py
    lora/test_lora_manager_init_modules.py
    lora/test_mem_pool_ep_unit.py
    lora/test_lora_moe_runner_default.py
    managers/test_dspark_readback.py
    managers/test_async_d2h_copy_worker.py
    layers/test_engram_private.py
    layers/test_engram_group_shards.py
    layers/test_dsv41_prefill_request_rows.py
    layers/test_dsv41_late_layer_tail_readers.py
    model_executor/test_num_token_non_padded_localization.py
    mem_cache/test_swa_replay_retention.py
    models/test_deepseek_v4_lora_targets.py
    models/test_deepseek_v41_cp_bounded_replay.py
    lora/test_triton_decode_metadata_reuse.py
    spec/test_verify_penalty_paths.py
    managers/test_schedule_policy.py::TestHrrn
    entrypoints/test_ready.py::TestHealthProbeCleanup
    managers/test_tokenizer_manager_rid_cleanup.py::TestChatDisconnectAbort
    managers/test_tokenizer_manager_rid_cleanup.py::TestChatStreamDisconnect
    multimodal/test_base_processor_bad_input.py
    mem_cache/test_hicache_auto_size.py
    mem_cache/test_hicache_host_register.py
    managers/test_batch_result_processor_flush_prefill.py
    model_executor/runner_backend/test_breakable_output_rows.py
    model_executor/test_prefill_cuda_graph_runner_helpers.py
    observability/test_req_time_stats.py::TestSchedulerRequestDiagnostics
    server_args/test_server_args.py::TestAccessKeyRedaction
    cli/test_serve_backends.py::TestCliGuide::test_terminal_hides_seed_but_launches_with_it
    entrypoints/openai/test_protocol.py::TestChatCompletionRequest::test_openrouter_reasoning_visibility_precedence
    entrypoints/openai/test_protocol.py::TestChatCompletionRequest::test_openrouter_reasoning_toggle_preserves_explicit_false
    entrypoints/openai/test_protocol.py::TestChatCompletionRequest::test_chat_completion_json_format
    entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_hidden_reasoning_preserves_answer_and_usage
    entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_hidden_reasoning_requires_separate_reasoning
    entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_reasoning_controls_override_deployment_default
    function_call/test_deepseekv41_detector.py::TestDeepSeekV41ConstrainedDecoding
    function_call/test_deepseekv41_detector.py::TestDeepSeekV41ParameterGrammar::test_parallel_and_named_choice_limit_calls
    managers/scheduler_components/test_shm_tag_exchange.py
    model_executor/test_cuda_graph_buffer_registry.py
    spec/test_dspark_accept_tail.py
    spec/test_dspark_step_inputs_once.py
    speculative/test_dspark_engram_commit_in_graph.py
    spec/test_simulated_acc_len_ranks.py
    test_environ.py::TestEnvField::test_remaining_nv_mega_children_follow_master
    disaggregation/test_prefill_result_polling.py
    spec/test_eagle_post_verify_graphs.py::TestPostVerifyGraphs
    parser/test_deepseek_recipe_renderer.py::TestPreNormalize
    lora/test_deepseek_v4_adapter_loading.py::test_checkpoint_aliases_and_indexer_namespace
    mem_cache/test_mem_pool_host.py::TestLazyHostPoolRelease::test_reallocated_prefixes_form_one_run
    mem_cache/test_rust_tree_core_integration.py::test_cache_salt_is_supported_by_all_key_entry_points
    mem_cache/test_rust_tree_core_integration.py::test_hicache_min_prefix_keeps_kv_chain_and_filters_short_states
    mem_cache/test_hybrid_pool_assembler.py::TestMambaSwaStackMatchesOtherStacks
    layers/test_engram_checkpoint_mapping.py
    layers/test_dsv41_prefill_graph_bucket_memory.py
    layers/test_dsv41_prefill_candidate_build.py
    layers/test_dsv41_prefill_graph_attention.py
    layers/test_dsv41_prefill_combined_reuse.py
    model_executor/test_segment_timer.py
    model_executor/runner/test_decode_cuda_graph_runner.py::TestSkipPrefilledInputs
    spec/test_dspark_prefill_placement.py
    utils/test_common.py::TestIntsByKernel
)
kimi_tests=(
    function_call/test_kimik3_structural_tag.py
    entrypoints/openai/test_serving_chat.py::KimiK3ThinkingTestCase::test_kimi_k3_named_tool_choice_prompt_narrowing
    entrypoints/openai/test_serving_chat.py::KimiK3ThinkingTestCase::test_named_tool_choice_keeps_message_tools_with_thinking_on_and_off
    entrypoints/openai/test_serving_chat.py::KimiK3ThinkingTestCase::test_media_errors_are_private_before_first_chunk
    entrypoints/openai/test_serving_chat.py::KimiK3ThinkingTestCase::test_reasoning_budget_errors
    multimodal/test_kimi_image_identity.py::TestKimiImageIdentity::test_image_failure_hides_signed_url_and_cause
    multimodal/test_kimi_image_identity.py::TestKimiImageIdentity::test_resource_failure_drops_original_exception_chain
    multimodal/test_media_input_errors.py
    multimodal/test_media_artifact_processor.py::TestMediaArtifactProcessor::test_default_image_decoder_rejects_lazy_pil_failure
    mem_cache/test_hicache_direct.py
    lora/test_kimi_output.py
    utils/test_exception_trace.py
    lora/test_native_request_keys.py
    entrypoints/openai/test_serving_responses.py::test_responses_adapter_continuation
    entrypoints/openai/test_serving_responses.py::test_responses_alias_without_output_adapter
    entrypoints/openai/test_serving_responses.py::test_ollama_adapter_routes
    spec/test_dflash_config.py
    spec/test_dflash_aux_graph_runner.py
    entrypoints/openai/test_serving_chat.py::K3StreamSpecConformanceTestCase::test_excluded_reasoning_hides_overlapping_internal_ids
    layers/attention/linear/test_kda_fused_accept_rows.py
)
qwen_tests=(
    parser/test_reasoning_parser.py::TestQwen4ReasoningParser
    function_call/test_qwen4_detector.py::test_output_parses_the_same_however_it_is_chunked
    function_call/test_qwen4_detector.py::test_dropped_call_is_reported_to_serving
)
files=("${ds_tests[@]%%::*}" "${kimi_tests[@]%%::*}" "${qwen_tests[@]%%::*}" entrypoints/openai/utils.py
       mem_cache/kv/test_declared_parts.py
       mem_cache/unified_radix_cache/test_unified_radix_cache_core.py
       mem_cache/unified_radix_cache/test_decoder_replay_gate.py)
git archive "$rev" "${files[@]/#/$unit/}" "$recipe/replay_gate.py" \
  "$engram_test" "$recipe/dsv41-models/test_prepare_models.py" "$recipe/kimi" | tar -x -C "$tmp"
git show "$rev:test/manual/test_phala_qwen4.py" > "$tmp/$unit/test_phala_qwen4.py"
model=deepseek-ai/DeepSeek-V4.1-Flash-1017
tokenizer_rev=1bae0e1088993b9b82de08f59de5be5a34e42170
tokenizer="$tmp/hub/models--${model/\//--}/snapshots/$tokenizer_rev/tokenizer.json"
mkdir -p "$(dirname "$tokenizer")"
curl --fail --silent --show-error --location "https://huggingface.co/$model/resolve/$tokenizer_rev/tokenizer.json" -o "$tokenizer"
printf '%s  %s\n' c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b "$tokenizer" | sha256sum --check --status
tests=("${run[@]}" "${cpu_env[@]}" -v "$tmp/$unit:/checks:ro" -v "$tmp/hub:/fixtures/hub:ro"
       -e HF_HUB_CACHE=/fixtures/hub -w /checks --entrypoint python "$image" -m pytest -q -rs -p no:cacheprovider)
"${tests[@]}" "${qwen_tests[@]}" test_phala_qwen4.py
printf 'Qwen4 CPU parser, diagnostic privacy and LoRA dimensions passed. Adapter loading and inference require GPU validation.\n' >> "$summary"
"${tests[@]}" "${ds_tests[@]}"
printf 'Two B300s are required for live serve validation, CUDA-private Engram, DSPARK, graph capture, LoRA weight loading, and `test_v4_cuda_host_alloc_views_survive_pool_destroy`.\n' >> "$summary"
"${run[@]}" "${cpu_env[@]}" -e TRITON_INTERPRET=1 -v "$tmp/$engram_test:/checks/test_engram_gather.py:ro" \
  -w /checks --entrypoint python "$image" -m pytest -q -p no:cacheprovider \
  test_engram_gather.py::test_engram_dequant_private
# SWA fixtures allocate through the CPU platform. Keep the other suites on
# the vendor platform, where importing the encoder needs no CPU-only kernels.
"${run[@]}" "${cpu_env[@]}" -e SGLANG_USE_CPU_ENGINE=1 -v "$tmp/$unit:/checks:ro" \
  -w /checks --entrypoint python "$image" -m pytest -q -rs -p no:cacheprovider \
  mem_cache/unified_radix_cache/test_unified_radix_cache_core.py -k 'swa_branch_checkpoint_keeps or cache_salt_and_extra_key_form_independent_namespaces or DecoderReplayKeepsOwnWindow'
# The gate test finds replay_gate.py by its place in the repository.
"${run[@]}" "${cpu_env[@]}" -e SGLANG_USE_CPU_ENGINE=1 -v "$tmp/test:/repo/test:ro" \
  -v "$tmp/docker:/repo/docker:ro" -w /repo --entrypoint python "$image" \
  -m pytest -q -rs -p no:cacheprovider "$unit/mem_cache/unified_radix_cache/test_decoder_replay_gate.py"
"${run[@]}" "${cpu_env[@]}" -e TRITON_INTERPRET=1 -v "$tmp/$unit:/checks:ro" \
  -v "$tmp/$recipe/kimi:/kimi:ro" -w /checks --entrypoint python "$image" \
  -m pytest -q -rs -p no:cacheprovider "${kimi_tests[@]}" /kimi/test_accept.py
"${run[@]}" -v "$tmp/$recipe/dsv41-models/test_prepare_models.py:/opt/phala/dsv41/test_prepare_models.py:ro" \
  -w /opt/phala/dsv41 --entrypoint python "$image" -m unittest -v test_prepare_models
printf 'Installed image `%s` passed Linux CPU qualification for `%s`.\n' "$image" "$rev" | tee -a "$summary"
