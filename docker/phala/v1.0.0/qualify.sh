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
"${run[@]}" -e SGLANG_HICACHE_CUDA_HOST_ALLOC=1 -i --entrypoint python "$image" - <<'PY' | tee -a "$summary"
import argparse
from importlib.metadata import version
from pathlib import Path
import sys
import torch
import sglang
from sglang.srt.server_args import ServerArgs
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
parser = argparse.ArgumentParser(allow_abbrev=False)
ServerArgs.add_cli_args(parser)
args = parser.parse_args([
    '--model-path', '/models/base', '--trust-remote-code', '--served-model-name', 'deepseek/deepseek-v4.1-flash-1017',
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
])
assert args.tp_size == args.ep_size == 2
print(f'Parsed Fast serve arguments in SGLang {version("sglang")} ({sglang.__file__}), '
      f'Python {sys.version.split()[0]} ({sys.executable}), torch {torch.__version__}, CUDA {torch.version.cuda}.')
PY
# Mount only Git-exported tests. Runtime imports must come from the image.
unit=test/registered/unit
cpu_files=(layers/test_engram_private.py layers/test_engram_history.py layers/test_engram_group_shards.py
           models/test_deepseek_v4_lora_targets.py models/test_deepseek_v41_cp_bounded_replay.py)
files=("${cpu_files[@]}" mem_cache/test_hicache_host_register.py mem_cache/test_hicache_auto_size.py
       spec/test_dspark_accept_tail.py speculative/test_dspark_engram_commit_in_graph.py
       mem_cache/unified_radix_cache/test_unified_radix_cache_core.py entrypoints/openai/test_protocol.py
       entrypoints/openai/test_serving_deepseek_recipe.py parser/test_deepseek_recipe_renderer.py
       function_call/test_deepseekv41_detector.py entrypoints/test_ready.py managers/test_tokenizer_manager_rid_cleanup.py
       multimodal/test_base_processor_bad_input.py observability/test_req_time_stats.py server_args/test_server_args.py)
git archive "$rev" "${files[@]/#/$unit/}" "$recipe/dsv41-models/test_prepare_models.py" | tar -x -C "$tmp"
model=deepseek-ai/DeepSeek-V4.1-Flash-1017
tokenizer_rev=1bae0e1088993b9b82de08f59de5be5a34e42170
tokenizer="$tmp/hub/models--${model/\//--}/snapshots/$tokenizer_rev/tokenizer.json"
mkdir -p "$(dirname "$tokenizer")"
curl --fail --silent --show-error --location "https://huggingface.co/$model/resolve/$tokenizer_rev/tokenizer.json" -o "$tokenizer"
printf '%s  %s\n' c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b "$tokenizer" | sha256sum --check --status
# The vendor image ships the NVIDIA user-space driver. CPU runners have no
# host driver mount, but loading the extension still resolves libcuda.so.1.
vendor_ld_path=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$base" | sed -n 's/^LD_LIBRARY_PATH=//p')
tests=("${run[@]}" -e SGLANG_USE_CPU_ENGINE=1 -v "$tmp/$unit:/checks:ro" -v "$tmp/hub:/fixtures/hub:ro"
       -e "LD_LIBRARY_PATH=/usr/local/cuda/compat${vendor_ld_path:+:$vendor_ld_path}"
       -e HF_HUB_CACHE=/fixtures/hub -w /checks --entrypoint python "$image" -m pytest -q -rs -p no:cacheprovider)
"${tests[@]}" "${cpu_files[@]}" \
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
printf 'B300 qualification is separate: `test_v4_cuda_host_alloc_views_survive_pool_destroy` requires CUDA.\n' >> "$summary"
"${tests[@]}" mem_cache/unified_radix_cache/test_unified_radix_cache_core.py -k 'swa_branch_checkpoint_keeps'
"${run[@]}" -v "$tmp/$recipe/dsv41-models/test_prepare_models.py:/opt/phala/dsv41/test_prepare_models.py:ro" \
  -w /opt/phala/dsv41 --entrypoint python "$image" -m unittest -v test_prepare_models
printf 'Installed image `%s` passed Linux CPU qualification for `%s`.\n' "$image" "$rev" | tee -a "$summary"
