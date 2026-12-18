"""Export only reviewed runtime files from a frozen image4 descendant."""

import hashlib
import subprocess
import sys
from pathlib import Path

BASE = "308921ab7f196ce41e866b878aa6c8565a982033"
RECIPE = "docker/phala/k31/shared-lora"
FILES = {
    "python/sglang/kernels/ops/lora/dense/kimi_output.py",
    "python/sglang/srt/arg_groups/lora_hook.py",
    "python/sglang/srt/entrypoints/openai/serving_classify.py",
    "python/sglang/srt/entrypoints/openai/serving_responses.py",
    "python/sglang/srt/entrypoints/openai/serving_score.py",
    "python/sglang/srt/entrypoints/openai/serving_transcription.py",
    "python/sglang/srt/entrypoints/openai/streaming_asr.py",
    "python/sglang/srt/lora/kimi_k31.py",
    "python/sglang/srt/managers/io_struct.py",
    "python/sglang/srt/managers/scheduler.py",
    "python/sglang/srt/managers/tokenizer_control_mixin.py",
    "python/sglang/srt/managers/tokenizer_manager.py",
    "python/sglang/srt/managers/tokenizer_manager_score_mixin.py",
    "python/sglang/srt/mem_cache/events.py",
    "python/sglang/srt/model_executor/model_runner.py",
    "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py",
    "python/sglang/srt/models/kimi_k3.py",
}


def git(*args):
    return subprocess.check_output(["git", *args])


def main(output):
    revision = git("rev-parse", "HEAD").decode().strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, revision], check=True)
    changed = git("diff", "--name-only", BASE, revision).decode().splitlines()
    if {p for p in changed if not p.startswith((RECIPE + "/", "test/"))} != FILES:
        raise ValueError("Unexpected image4 delta")
    output.mkdir()
    (output / "Dockerfile").write_bytes(git("show", f"{revision}:{RECIPE}/Dockerfile"))
    data = {path: git("show", f"{revision}:{path}") for path in sorted(FILES)}
    data[".k31-source-commit"] = (revision + "\n").encode()
    with (output / "SHA256SUMS").open("w") as manifest:
        for path, content in data.items():
            dest = output / "overlay" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            print(hashlib.sha256(content).hexdigest(), path, sep="  ", file=manifest)
    print(revision)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
