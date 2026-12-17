"""Installed tests with a read-only, data-only K3.1 fixture."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

UNIT = "test/registered/unit/"
SUITES = [
    "mem_cache/test_mooncake_group_semantics.py",
    "mem_cache/test_mooncake_store_config.py",
    "parser/test_kimik3_reasoning_parser.py",
    "function_call/test_kimik3_structural_tag.py",
    "spec/test_dflash_logits.py",
    "spec/test_dflash_model_config.py",
    "entrypoints/openai/test_serving_chat.py",
    "models/test_kimi_k25.py",
    "models/test_kimi_k3_vision.py",
    "mem_cache/unified_radix_cache/test_unified_radix_cache_storage.py::TestPrefetchCommitOrdering",
]


def main():
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ["KIMI_K31_TEST_DATA"] = "/fixture"
    checks = Path("docker/phala/k31")
    pytest = [sys.executable, "-m", "pytest", "-q", "-rs", "--tb=short"]
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "libcuda.so.1").symlink_to("/usr/local/cuda/lib64/stubs/libcuda.so")
        os.environ["LD_LIBRARY_PATH"] = tmp + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["HF_MODULES_CACHE"] = str(root / "modules")
        commands = [
            [*pytest, *(UNIT + suite for suite in SUITES),
             *(p for p in checks.glob("test_*.py") if p.name != "test_native_hf.py")],
            [*pytest, checks / "test_native_hf.py"],
            [sys.executable, "/opt/phala/mooncake-k31/cpu_smoke.py", tmp],
            [sys.executable, checks / "check_fastsafetensors.py"],
            ["sglang", "serve", "--help"],
            ["hf", "download", "--help"],
        ]
        for command in commands:
            result = subprocess.run(command, timeout=900)
            failed |= result.returncode != 0
    return int(failed or not Path("/fixture/manifest.json").is_file())


if __name__ == "__main__":
    raise SystemExit(main())
