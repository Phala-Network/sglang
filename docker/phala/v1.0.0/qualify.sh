# Run `bash docker/phala/v1.0.0/qualify.sh` from a committed Linux/amd64 checkout.
# Release CI supplies the already published manifest digest as its single argument.
set -euo pipefail
recipe=docker/phala/v1.0.0
rev=$(git rev-parse 'HEAD^{commit}')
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
python3 "$recipe/image.py" verify "$image" | tee -a "$summary"
run=(docker run --rm --runtime=runc --network=none --pull=never --cpus=2 --memory=6g --pids-limit=384
     -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e RAYON_NUM_THREADS=2
     -e NVIDIA_VISIBLE_DEVICES=none -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1)
"${run[@]}" --entrypoint python "$base" -c '
from importlib.metadata import version
assert version("sglang") == "1.0.0"
print("Official vendor base installed SGLang", version("sglang"))' | tee -a "$summary"
"${run[@]}" --entrypoint hf "$image" download --help >/dev/null
"${run[@]}" --entrypoint sglang "$image" serve --help >/dev/null
# Fetch only the production checkpoint metadata. The image reads it offline at
# the same paths used by the Fast compose command.
lock="$tmp/models.lock.json"
git show "$rev:$recipe/dsv41-models/models.lock.json" > "$lock"
snapshot="/root/.cache/huggingface/hub/models--$(jq -er '.base.repo_id | gsub("/"; "--")' "$lock")/snapshots/$(jq -er .base.revision "$lock")"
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
cpu_env=(-e SGLANG_USE_CPU_ENGINE=1 -e "LD_LIBRARY_PATH=/usr/local/cuda/compat${vendor_ld_path:+:$vendor_ld_path}")
"${run[@]}" "${cpu_env[@]}" -e SGLANG_HICACHE_CUDA_HOST_ALLOC=1 -v "$tmp/base:$snapshot:ro" \
  -v "$tmp/unc:/adapters/unc:ro" -i --entrypoint python "$image" - "$snapshot" <<'PY' | tee -a "$summary"
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
import sglang
from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config, validate_cuda_graph_config
from sglang.srt.arg_groups.deepseek_v4_hook import validate_deepseek_v41_features
from sglang.srt.arg_groups.engram_config import EngramConfig, EngramPlacement, cols_per_rank
from sglang.srt.arg_groups.hicache_hook import handle_hicache, handle_hicache_ratio_default
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import collect_model_override_declarations, declare_resolution, validate_declarations
from sglang.srt.environ import envs
from sglang.srt.lora.backend.lora_registry import get_backend_from_name
from sglang.srt.lora.lora_config import LoRAConfig
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import _should_record_nolora_graph
from sglang.srt.server_args import prepare_server_args
from sglang.srt.speculative.dspark_components.dspark_config import checkpoint_bundles_dspark_draft
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS, HostTensorAllocator, device_uses_allocator

assert sys.version_info[:2] == (3, 12) and sys.prefix == '/opt/sglang'
assert Path(sglang.__file__).parent == Path('/sgl-workspace/sglang/python/sglang')
assert version('sglang') == '1.0.0' and torch.__version__.split('+')[0] == '2.14.1'
assert torch.version.cuda == '13.0'
allocator = HostTensorAllocator()
assert not device_uses_allocator('cuda:0', allocator)
host = ALLOC_MEMORY_FUNCS['cuda']((8,), torch.uint8, 'cpu', False, allocator)
assert host.device.type == 'cpu' and host.numel() == 8
print('SGLANG_HICACHE_CUDA_HOST_ALLOC=1 selected PyTorch host storage for CUDA; allocated eight CPU bytes.')
argv = [
    '--model-path', sys.argv[1], '--trust-remote-code', '--served-model-name', 'deepseek/deepseek-v4.1-flash-1017',
    '--host', '0.0.0.0', '--port', '30000', '--tp-size', '2', '--ep-size', '2',
    '--engram-config', '{"placement":"cpu_private"}', '--enable-hierarchical-cache', '--hicache-host-memory-mode', 'cache',
    '--hicache-ratio', '0.25', '--hicache-mem-layout', 'page_first_direct', '--hicache-io-backend', 'direct',
    '--hicache-write-policy', 'write_through_selective', '--no-enable-decoder-swa-bounded-replay',
    '--mem-fraction-static', '0.75', '--context-length', '1048576', '--chunked-prefill-size', '8192',
    '--max-prefill-tokens', '8192', '--max-running-requests', '64', '--swa-prefix-tails', '2048',
    '--schedule-policy', 'hrrn', '--enable-priority-scheduling', '--disable-priority-preemption', '--default-priority-value', '1',
    '--cuda-graph-backend-decode', 'full', '--cuda-graph-backend-prefill', 'disabled', '--cuda-graph-max-bs-decode', '64',
    '--speculative-algorithm', 'DSPARK', '--speculative-dspark-block-size', '5', '--tokenizer-worker-num', '4',
    '--enable-dynamic-batch-tokenizer', '--enable-request-time-stats-logging', '--reasoning-parser', 'auto', '--tool-call-parser', 'auto',
    '--default-chat-template-kwargs', '{"thinking":true}', '--enable-strict-thinking', '--stream-response-default-include-usage',
    '--limit-mm-data-per-request', '{"image":512}', '--media-url-max-file-size-mb', '32', '--enable-lora', '--lora-backend', 'triton',
    '--lora-paths', 'unc=/adapters/unc', '--max-lora-rank', '45', '--max-loras-per-batch', '2', '--enable-metrics',
    '--enable-cache-report', '--uvicorn-access-log-exclude-prefixes', '/metrics', '/health', '/ready',
]
assert len({flag for flag in argv if flag.startswith('--')}) == 48
args = prepare_server_args(argv)
# Run the hardware-independent parts of serve resolution. The complete
# resolve_once() requires CUDA for cpu_private Engram and an accelerator for DSpark.
model_config = model_config_of(args)
hf = model_config.hf_config
assert hf.model_type == 'deepseek_v41' and checkpoint_bundles_dspark_draft(hf)
declarations = collect_model_override_declarations(hf.architectures[0], args, hf)
validate_declarations(args, declarations)
for source, fields in declarations:
    declare_resolution(args, source, **fields)
cfg = resolving_view(args)
assert cfg.attention_backend == 'dsv4' and cfg.page_size == 256
assert EngramConfig.from_dict(cfg.engram_config).placement == EngramPlacement.CPU_PRIVATE
text = model_config.hf_text_config
assert cols_per_rank(text.engram_n_heads * (text.engram_max_ngram_size - 1), cfg.tp_size) is not None
parse_cuda_graph_config(args)
validate_cuda_graph_config(args)
graph = cfg.cuda_graph_config
assert (graph.decode.backend, graph.decode.max_bs, graph.prefill.backend) == ('full', 64, 'disabled')
validate_deepseek_v41_features(args)
handle_hicache_ratio_default(args)
handle_hicache(args)
args.check_server_args()
assert cfg.tp_size == cfg.ep_size == 2 and cfg.speculative_dspark_block_size == 5
assert cfg.enable_priority_scheduling and cfg.schedule_policy == 'hrrn'
assert cfg.disable_priority_preemption and cfg.default_priority_value == 1
assert (cfg.hicache_ratio, cfg.hicache_io_backend, cfg.hicache_mem_layout) == (0.25, 'direct', 'page_first_direct')
adapter, = cfg.lora_paths
assert adapter.lora_name == 'unc' and LoRAConfig(adapter.lora_path).r <= cfg.max_lora_rank
assert cfg.lora_backend == 'triton'
runner = SimpleNamespace(lora_manager=SimpleNamespace(lora_backend=get_backend_from_name(cfg.lora_backend)))
with envs.SGLANG_ENABLE_LORA_DUAL_GRAPH.override(False):
    assert not _should_record_nolora_graph(runner)
with envs.SGLANG_ENABLE_LORA_DUAL_GRAPH.override(True):
    assert not _should_record_nolora_graph(runner)
print(f'Fast compose: checked all 48 options with ServerArgs.check_server_args() and locked V4.1/LoRA configs '
      f'in SGLang {version("sglang")} ({sglang.__file__}), '
      f'Python {sys.version.split()[0]} ({sys.executable}), torch {torch.__version__}, CUDA {torch.version.cuda}.')
PY
# Mount only Git-exported tests. Runtime imports must come from the image.
unit=test/registered/unit
cpu_files=(layers/test_engram_private.py layers/test_engram_history.py layers/test_engram_group_shards.py
           layers/test_dsv41_prefill_request_rows.py
           models/test_deepseek_v4_lora_targets.py models/test_deepseek_v41_cp_bounded_replay.py)
files=("${cpu_files[@]}" lora/test_triton_decode_metadata_reuse.py lora/test_triton_v2_decode_metadata_reuse.py
       mem_cache/test_hicache_host_register.py mem_cache/test_hicache_auto_size.py
       spec/test_dspark_accept_tail.py speculative/test_dspark_engram_commit_in_graph.py
       speculative/test_dspark_sampling_accept_graph.py
       mem_cache/unified_radix_cache/test_unified_radix_cache_core.py entrypoints/openai/test_protocol.py
       entrypoints/openai/test_serving_deepseek_recipe.py parser/test_deepseek_recipe_renderer.py
       function_call/test_deepseekv41_detector.py entrypoints/test_ready.py managers/test_tokenizer_manager_rid_cleanup.py
       managers/test_schedule_policy.py
       multimodal/test_base_processor_bad_input.py observability/test_req_time_stats.py server_args/test_server_args.py)
kimi_files=(lora/test_kimi_output.py lora/test_native_request_keys.py
            entrypoints/openai/test_serving_responses.py entrypoints/openai/utils.py)
git archive "$rev" "${files[@]/#/$unit/}" "${kimi_files[@]/#/$unit/}" \
  "$recipe/dsv41-models/test_prepare_models.py" "$recipe/kimi" | tar -x -C "$tmp"
model=deepseek-ai/DeepSeek-V4.1-Flash-1017
tokenizer_rev=1bae0e1088993b9b82de08f59de5be5a34e42170
tokenizer="$tmp/hub/models--${model/\//--}/snapshots/$tokenizer_rev/tokenizer.json"
mkdir -p "$(dirname "$tokenizer")"
curl --fail --silent --show-error --location "https://huggingface.co/$model/resolve/$tokenizer_rev/tokenizer.json" -o "$tokenizer"
printf '%s  %s\n' c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b "$tokenizer" | sha256sum --check --status
tests=("${run[@]}" "${cpu_env[@]}" -v "$tmp/$unit:/checks:ro" -v "$tmp/hub:/fixtures/hub:ro"
       -e HF_HUB_CACHE=/fixtures/hub -w /checks --entrypoint python "$image" -m pytest -q -rs -p no:cacheprovider)
"${tests[@]}" "${cpu_files[@]}" \
  lora/test_triton_decode_metadata_reuse.py lora/test_triton_v2_decode_metadata_reuse.py \
  speculative/test_dspark_sampling_accept_graph.py::test_verify_applies_per_request_penalties_to_every_draft_row \
  managers/test_schedule_policy.py::TestSchedulePolicyHRRN \
  entrypoints/test_ready.py::TestHealthProbeCleanup \
  managers/test_tokenizer_manager_rid_cleanup.py::TestChatDisconnectAbort \
  managers/test_tokenizer_manager_rid_cleanup.py::TestChatStreamDisconnect \
  multimodal/test_base_processor_bad_input.py \
  observability/test_req_time_stats.py::TestSchedulerRequestDiagnostics \
  server_args/test_server_args.py::TestAccessKeyRedaction \
  entrypoints/openai/test_protocol.py::TestChatCompletionRequest::test_openrouter_reasoning_visibility_precedence \
  entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_hidden_reasoning_preserves_answer_and_usage \
  entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_hidden_reasoning_requires_separate_reasoning \
  speculative/test_dspark_engram_commit_in_graph.py::test_engram_history_fused_accept_tail_matches_unfused \
  speculative/test_dspark_engram_commit_in_graph.py::test_folds_engram_commit_only_under_capture \
  entrypoints/openai/test_protocol.py::TestChatCompletionRequest::test_openrouter_reasoning_toggle_preserves_explicit_false \
  entrypoints/openai/test_protocol.py::TestChatCompletionRequest::test_chat_completion_json_format \
  entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_reasoning_controls_override_deployment_default \
  entrypoints/openai/test_serving_deepseek_recipe.py::TestHandlerRequestSemantics::test_streamed_tool_call \
  parser/test_deepseek_recipe_renderer.py::TestPreNormalize::test_tool_choice_renders_as_auto \
  function_call/test_deepseekv41_detector.py::TestDeepSeekV41ConstrainedDecoding \
  function_call/test_deepseekv41_detector.py::TestDeepSeekV41ParameterGrammar::test_parallel_and_named_choice_limit_calls \
  mem_cache/test_hicache_auto_size.py::TestHiCacheAutoSize::test_explicit_ratio_books_v4_pools_against_one_tp_rank_share \
  spec/test_dspark_accept_tail.py::TestAcceptTailParity::test_graph_accept_matches_eager_greedy
"${tests[@]}" mem_cache/test_hicache_host_register.py -k cuda_host_alloc
"${tests[@]}" mem_cache/test_hicache_host_register.py -k 'non_userptr or registration_failure'
printf 'Two B300s are required for full serve resolution, CUDA-private Engram, DSPARK, graph capture, LoRA weight loading, and `test_v4_cuda_host_alloc_views_survive_pool_destroy`.\n' >> "$summary"
"${tests[@]}" mem_cache/unified_radix_cache/test_unified_radix_cache_core.py -k 'swa_branch_checkpoint_keeps'
"${run[@]}" "${cpu_env[@]}" -e TRITON_INTERPRET=1 -v "$tmp/$unit:/checks:ro" \
  -v "$tmp/$recipe/kimi:/kimi:ro" -w /checks --entrypoint python "$image" \
  -m pytest -q -rs -p no:cacheprovider lora/test_kimi_output.py lora/test_native_request_keys.py \
  entrypoints/openai/test_serving_responses.py::test_responses_adapter_continuation \
  entrypoints/openai/test_serving_responses.py::test_responses_alias_without_output_adapter \
  entrypoints/openai/test_serving_responses.py::test_ollama_adapter_routes /kimi/test_accept.py
"${run[@]}" -v "$tmp/$recipe/dsv41-models/test_prepare_models.py:/opt/phala/dsv41/test_prepare_models.py:ro" \
  -w /opt/phala/dsv41 --entrypoint python "$image" -m unittest -v test_prepare_models
printf 'Installed image `%s` passed Linux CPU qualification for `%s`.\n' "$image" "$rev" | tee -a "$summary"
