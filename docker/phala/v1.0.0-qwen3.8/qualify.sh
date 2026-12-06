# Runs inside the installed candidate image with read-only fixtures and tests.
set -euo pipefail
sglang serve --help >/dev/null
hf_help=$(hf download --help)
for flag in --revision --max-workers --local-dir; do
  [[ $hf_help == *"$flag"* ]]
done

python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import os
import sys
from types import SimpleNamespace

import sglang
import torch
from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config, validate_cuda_graph_config
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import _page_size_default, run_post_process_pass
from sglang.srt.environ import envs
from sglang.srt.lora.lora_config import LoRAConfig
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import _should_record_nolora_graph
from sglang.srt.server_args import prepare_server_args

assert sys.version_info[:2] == (3, 12) and sys.prefix == '/opt/sglang'
assert Path(sglang.__file__).parent == Path('/sgl-workspace/sglang/python/sglang')
assert version('sglang') == '1.0.0' and torch.__version__.split('+')[0] == '2.14.1'
assert torch.version.cuda == '13.0'
# The use1-4c serving command at phala-models-compose a9c77d5c, with the
# checkpoint and adapter paths pointed at the pinned metadata fixtures.
argv = [
    '--model-path', '/fixtures/model', '--served-model-name', 'qwen/qwen3.8-27b',
    '--host', '0.0.0.0', '--port', '30000', '--context-length', '1048576',
    '--json-model-override-args', '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144,"request_static_factors":[1,2,4]}}}',
    '--enable-multimodal', '--mem-fraction-static', '0.89', '--kv-cache-dtype', 'fp8_e4m3',
    '--prefill-attention-backend', 'fa3', '--decode-attention-backend', 'fa3',
    '--linear-attn-prefill-backend', 'flashinfer', '--linear-attn-decode-backend', 'triton',
    '--linear-attn-verify-backend', 'triton', '--fp8-gemm-backend', 'auto', '--sampling-backend', 'flashinfer',
    '--chunked-prefill-size', '8192', '--max-prefill-tokens', '8192',
    '--mamba-ssm-dtype', 'bfloat16', '--mamba-full-memory-ratio', '0.45',
    '--mamba-radix-cache-strategy', 'extra_buffer', '--mamba-track-interval', '128',
    '--reasoning-parser', 'qwen3', '--tool-call-parser', 'qwen3_coder', '--enable-strict-thinking',
    '--schedule-policy', 'hrrn', '--enable-priority-scheduling', '--disable-priority-preemption', '--default-priority-value', '1',
    '--enable-metrics', '--enable-cache-report', '--disable-overlap-schedule',
    '--cuda-graph-backend-decode', 'full', '--cuda-graph-max-bs-decode', '256', '--disable-prefill-cuda-graph',
    '--speculative-algorithm', 'EAGLE', '--speculative-num-steps', '3', '--speculative-eagle-topk', '1',
    '--speculative-num-draft-tokens', '4', '--speculative-attention-mode', 'prefill',
    '--enable-lora', '--lora-strict-loading', '--lora-paths', 'probe=/fixtures/adapter',
    '--max-lora-rank', '3', '--max-loras-per-batch', '2', '--max-loaded-loras', '2',
    '--mm-attention-backend', 'triton_attn', '--skip-server-warmup', '--uvicorn-access-log-exclude-prefixes',
    '/metrics', '/health', '/admin/v1/predictive-policy', '/admin/v1/predictive-profile', '/ready',
    '--max-running-requests', '48', '--lora-backend', 'triton_v2', '--constrained-json-max-whitespace-cnt', '16',
]
assert len({flag for flag in argv if flag.startswith('--')}) == 52
args = prepare_server_args(argv)
model = model_config_of(args)
assert model.model_is_mrope and model.is_multimodal and model.context_len == 1_048_576
policy = model.request_static_yarn_config
assert policy is not None and policy.factors == (1, 2, 4) and policy.select(1_000_000).factor == 4
parse_cuda_graph_config(args)
validate_cuda_graph_config(args)
run_post_process_pass(args, _page_size_default)
args.check_server_args()
cfg = resolving_view(args)
assert cfg.prefill_attention_backend == cfg.decode_attention_backend == 'fa3'
assert cfg.speculative_algorithm == 'EAGLE' and cfg.speculative_num_draft_tokens == 4
assert cfg.enable_priority_scheduling and cfg.schedule_policy == 'hrrn' and cfg.disable_priority_preemption
assert cfg.enable_strict_thinking and cfg.lora_backend == 'triton_v2'
graph = cfg.cuda_graph_config
assert (graph.decode.backend, graph.decode.max_bs, graph.prefill.backend) == ('full', 256, 'disabled')
adapter, = cfg.lora_paths
assert LoRAConfig(adapter.lora_path).r == cfg.max_lora_rank == 3
runner = SimpleNamespace(lora_manager=SimpleNamespace(lora_backend=SimpleNamespace(skip_inactive_dense_lora=True)))
os.environ.pop('SGLANG_ENABLE_LORA_DUAL_GRAPH', None)
assert not envs.SGLANG_ENABLE_LORA_DUAL_GRAPH.get() and not _should_record_nolora_graph(runner)
with envs.SGLANG_ENABLE_LORA_DUAL_GRAPH.override(True):
    assert _should_record_nolora_graph(runner)
print('Parsed all 52 use1-4c serve flags and checked the locked model, adapter, EAGLE and graph settings.')
PY

python -m pytest -q -rs --tb=short -p no:cacheprovider \
  lora/test_triton_v2_decode_metadata_reuse.py lora/test_triton_decode_metadata_reuse.py \
  configs/test_request_static_yarn_policy.py model_executor/test_request_static_yarn_torch.py \
  constrained/test_llguidance_batched_mask.py sampling/test_identity_grammar_mask.py \
  function_call/test_normalize_json_schema_types.py function_call/test_schema_reference_isolation.py \
  function_call/test_qwen3_coder_schema_coercion.py function_call/test_qwen3_coder_parallel_structural_tag.py \
  function_call/test_qwen_xml_empty_required_schema.py function_call/test_function_call_parser.py::TestQwen3CoderDetector \
  parser/test_qwen_single_assistant_cpu.py parser/test_reasoning_parser.py \
  entrypoints/openai/test_protocol.py entrypoints/test_ready.py \
  managers/test_deferred_output.py managers/test_tokenizer_manager_rid_cleanup.py \
  managers/test_schedule_policy.py::TestSchedulePolicyHRRN server_args/test_server_args.py::TestAccessKeyRedaction
