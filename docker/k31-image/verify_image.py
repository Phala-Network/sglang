"""Fail the image build when a compiled K3.1 component would silently fall back.

Runs inside the image without a GPU, so it checks artifacts rather than loading CUDA code:
- flashinfer and sgl-flash-mla are the versions SGLang pins, and the flashinfer-jit-cache
  shim and providers are flashinfer's version (FlashInfer ignores mismatched providers and
  would JIT-build the modules instead);
- the sgl-flash-mla wheel has the native-heads sparse decode in its legacy extension
  (what flash_mla_interface.supports_native_heads() probes, plus `heads_per_group`);
- the flashinfer DynBlock header patch is in place (patch_flashinfer.py), and every installed
  copy of the modules that include it was rebuilt from this header for 1024 experts
  (build_flashinfer_dynblock.py marker), so a flashinfer upgrade cannot silently undo it;
- the Rust TreeCore extension loads.
"""

import hashlib
import json
import re
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

SGLANG = Path("/sgl-workspace/sglang")
SITE = Path(sysconfig.get_paths()["purelib"])

errors = []

pyproject = (SGLANG / "python/pyproject.toml").read_text()
installed = {
    re.sub(r"[-_.]+", "-", dist.metadata["Name"] or "").lower(): dist.version
    for dist in metadata.distributions()
}
for dist in ("flashinfer-python", "sgl-flash-mla"):
    pin = re.search(rf'"{dist.replace("-", "[-_]")}(?:\[\w+\])?==([^";\s]+)', pyproject)
    print(f"{dist}: {installed.get(dist)} (SGLang pins {pin and pin.group(1)})")
    if pin is None or installed.get(dist) != pin.group(1):
        errors.append(f"{dist} {installed.get(dist)} is not the pinned version")
jit_caches = {
    name: version
    for name, version in installed.items()
    if name.startswith("flashinfer-jit-cache")
}
print(f"flashinfer jit-cache: {jit_caches}")
if "flashinfer-jit-cache" not in jit_caches:
    errors.append("flashinfer-jit-cache is not installed")
for name, version in jit_caches.items():
    if not version.startswith(f"{installed.get('flashinfer-python')}+"):
        errors.append(f"{name} {version} does not match flashinfer-python")

flash_mla = SITE / "flash_mla"
legacy = [path.read_bytes() for path in flash_mla.glob("_C_legacy.*.so")]
native_heads = (
    bool(legacy)
    and "sparse_decode_num_sm_parts" in (flash_mla / "__init__.py").read_text()
    and all(
        op in legacy[0]
        for op in (b"sparse_decode_num_sm_parts(", b"int heads_per_group")
    )
)
print(f"sgl-flash-mla native heads: {'present' if native_heads else 'missing'}")
if not native_heads:
    errors.append(
        "sgl-flash-mla lacks the native-heads legacy sparse decode (supports_native_heads())"
    )

header = (
    SITE / "flashinfer/data/include/flashinfer/trtllm/fused_moe/RoutingCustomPolicy.cuh"
)
match = re.search(r"DynBlockKernelMaxNumExperts = (\d+);", header.read_text())
print(f"flashinfer DynBlockKernelMaxNumExperts: {match and match.group(1)}")
if not match or int(match.group(1)) < 896:
    errors.append("flashinfer DynBlock routing does not cover 896 experts")
header_sha256 = hashlib.sha256(header.read_bytes()).hexdigest()
modules = [
    path
    for name in ("fused_moe_trtllm_sm100", "trtllm_gen_routing")
    for path in SITE.glob(f"flashinfer*/**/{name}.so")
]
if not modules:
    errors.append(
        "no installed fused_moe_trtllm_sm100 / trtllm_gen_routing module found"
    )
for module_path in modules:
    marker_path = module_path.parent / "k31-dynblock.json"
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    stale = (
        marker.get("header_sha256") != header_sha256
        or marker.get("DynBlockKernelMaxNumExperts") != 1024
    )
    print(
        f"{module_path.relative_to(SITE)}: {'stale' if stale else 'rebuilt for 1024 experts'}"
    )
    if stale:
        errors.append(
            f"{module_path} was not rebuilt from the patched header (build_flashinfer_dynblock.py)"
        )

tree_core = subprocess.run(
    [sys.executable, "-c", "from sglang.srt.mem_cache.rust_tree_core import extension"],
    cwd="/tmp",
    capture_output=True,
    text=True,
    timeout=600,
)
print(f"Rust TreeCore import: exit {tree_core.returncode}")
if tree_core.returncode != 0:
    errors.append(f"Rust TreeCore does not load:\n{tree_core.stderr[-2000:]}")

if errors:
    sys.exit("image verification failed:\n- " + "\n- ".join(errors))
print("image verification passed")
