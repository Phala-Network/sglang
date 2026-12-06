# Runs inside the installed Qwen4 candidate image with read-only tests.
set -euo pipefail
sglang serve --help >/dev/null
hf download --help >/dev/null
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import sglang
import torch
from sglang.srt.server_args import prepare_server_args

assert version("sglang") == "1.0.0"
assert torch.__version__.split("+")[0] == "2.14.1"
assert torch.version.cuda == "13.0"
assert Path(sglang.__file__).parent == Path("/sgl-workspace/sglang/python/sglang")
args = prepare_server_args([
    "--model-path", "dummy",
    "--enable-lora",
    "--lora-backend", "triton_v2",
    "--max-lora-rank", "1",
    "--lora-target-modules", "o_proj", "out_proj", "ffn_out",
])
assert args.lora_backend == "triton_v2"
assert set(args.lora_target_modules) == {"o_proj", "out_proj", "ffn_out"}
print("Qwen4 LoRA CLI and installed source checks passed")
PY
python -m pytest -q -rs --tb=short -p no:cacheprovider \
  configs/test_qwen4_config.py function_call/test_qwen4_detector.py parser/test_reasoning_parser.py \
  models/test_deepseek_v4_lora_targets.py models/test_deepseek_v41_cp_bounded_replay.py \
  lora/test_triton_decode_metadata_reuse.py
