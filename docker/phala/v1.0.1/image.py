"""Build Phala v1.0.1 images from a pinned base and Git blobs."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import urllib.request
from pathlib import Path

UPSTREAM = "48602b700b00aab999a28a1925c8012bec4c604a"
BASE_DIGEST = "sha256:23692ebf12789ecc8e6378349fae61e87dbf23478900699e74b899ec4eb113cc"
BASE = f"docker.io/lmsysorg/sglang@{BASE_DIGEST}"
BASE_CONFIG = "sha256:5af2363e87d8bfb4974aa964d66f9dca42aeaea3dbf991fd8b8d06239b605b03"
TAG = "sglang-v1.0.1-phala-r3"
RECIPE = "docker/phala/v1.0.1"
HELPER = f"{RECIPE}/dsv41-models"
ACCEPTANCE = f"{RECIPE}/kimi/acceptance.json"
ROOT = "/sgl-workspace/sglang"
XGRAMMAR_SOURCE = (
    "https://files.pythonhosted.org/packages/3a/2f/"
    "5bf8e8fa6619cff534932f79b0abc81a417d354bc5093252c1a6081d0a93/xgrammar-0.2.9.tar.gz"
)
XGRAMMAR_SOURCE_SHA = "87b466bca2475e29bb0323abc62c6c33cbcbcff47e5fb800a3e2099ac9620b90"
XGRAMMAR_LIB = (
    "/opt/sglang/lib/python3.12/site-packages/xgrammar/libxgrammar_bindings.so"
)
XGRAMMAR_SHA = "b8962be409934820a7e1f5244694f76ae04de0453c0183dcc5d6f5e684237eb7"
# FlashInfer #10505 (f9485007f1f3d8180f9b8eb12bb3002100443aea), production
# hunks only. The installed digests are for those hunks on the 0.7.7 wheel.
FLASHINFER_PATCH = "flashinfer-10505.patch"
FLASHINFER_PATCH_SHA = (
    "708bd9f377dee90e7a30d37d47fcd7093a7a5df7067761e3ad1dad01401b4803"
)
SITE_PACKAGES = "/opt/sglang/lib/python3.12/site-packages"
AUTOTUNER = f"{SITE_PACKAGES}/flashinfer/autotuner"
FLASHINFER_FILES = {
    f"{AUTOTUNER}/_graph_timing.py": "28c58d77eb22b36bb190c437f87ec0884c24c8fcc95cb9daa59a64fd39d71059",
    f"{AUTOTUNER}/autotuner.py": "54f52931eb7e76c9c937417c9140f3896d0916399a79cc133bec4c4a73352e1c",
}
CUDA_HEADERS = {
    "python/sglang/kernels/jit/csrc/deepseek_v4/c128_v2.cuh",
    "python/sglang/kernels/jit/csrc/deepseek_v4/c4_v2.cuh",
    "python/sglang/kernels/jit/csrc/deepseek_v4/fused_norm_rope_v2.cuh",
    "python/sglang/kernels/jit/csrc/deepseek_v4/mhc_mix_sinkhorn_sm103.cuh",
    "python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_sm103.cuh",
}
BUILD_FILES = {
    ACCEPTANCE,
    ".github/workflows/phala-source-check.yml",
    *(
        f"{RECIPE}/{p}"
        for p in (
            "image.py",
            "build_xgrammar.sh",
            FLASHINFER_PATCH,
            "README.md",
            "PATCHES.md",
            "ds-canary.env",
            "ds-decode.env",
            "ds-transfers.env",
            "ds-prefill.env",
            "ds-fallback.env",
            "test_image.py",
            "qualify.sh",
            "check_ds1214.py",
            "check_kimi.py",
            "replay_gate.py",
            "review.sh",
            "promote.py",
        )
    ),
    *(f"{RECIPE}/kimi/{p}" for p in ("README.md", "accept.py", "test_accept.py")),
    *(
        f"{HELPER}/{p}"
        for p in ("models.lock.json", "prepare_models.py", "test_prepare_models.py")
    ),
}


def git(*args):
    return subprocess.check_output(["git", *args])


def labels(revision, tag):
    return {
        "org.opencontainers.image.source": "https://github.com/Phala-Network/sglang",
        "org.opencontainers.image.revision": revision,
        "org.opencontainers.image.version": tag,
        "org.opencontainers.image.base.name": "docker.io/lmsysorg/sglang:v1.0.1",
        "org.opencontainers.image.base.digest": BASE_DIGEST,
    }


def sources(revision, tag):
    git("merge-base", "--is-ancestor", UPSTREAM, revision)
    diff = git(
        "diff",
        "--no-ext-diff",
        "--ignore-submodules=none",
        "--no-renames",
        "--raw",
        "--no-abbrev",
        "-z",
        UPSTREAM,
        revision,
    )
    fields = diff.decode().split("\0")[:-1]
    files = {}
    caches = set()
    for change, path in zip(fields[::2], fields[1::2], strict=True):
        if (
            path in BUILD_FILES
            or path.startswith(("test/", "docs/"))
            or path == "README.md"
        ):
            continue
        old_mode, mode, _, blob, status = change.removeprefix(":").split()
        if not (
            (
                path in CUDA_HEADERS
                or re.fullmatch(r"python/sglang/(?:[\w]+/)*[\w]+\.py", path)
            )
            and status in {"A", "M"}
            and mode in {"100644", "100755"}
            and old_mode in {"000000", "100644", "100755"}
        ):
            raise ValueError(
                f"Uncovered runtime/build diff {change} {path}. Extend the recipe first."
            )
        target = f"{ROOT}/{path}"
        files[target] = git("cat-file", "blob", blob)
        caches.add(target.rsplit("/", 1)[0] + "/__pycache__")
    if not files:
        raise ValueError("Empty engine overlay")
    if tag == TAG:
        for name in ("prepare_models.py", "models.lock.json"):
            files[f"/opt/phala/dsv41/{name}"] = git(
                "show", f"{revision}:{HELPER}/{name}"
            )
    caches.add(f"{AUTOTUNER}/__pycache__")
    return files, sorted(caches)


def flashinfer_manifest():
    return "".join(f"{digest}  {path}\n" for path, digest in FLASHINFER_FILES.items())


def context(revision, tag, directory, files, caches):
    for target, data in files.items():
        out = directory / "rootfs" / target.lstrip("/")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        out.chmod(0o644)
    with urllib.request.urlopen(XGRAMMAR_SOURCE, timeout=60) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != XGRAMMAR_SOURCE_SHA:
        raise ValueError("Unexpected xgrammar source archive")
    (directory / "xgrammar.tar.gz").write_bytes(archive)
    (directory / "build_xgrammar.sh").write_bytes(
        git("show", f"{revision}:{RECIPE}/build_xgrammar.sh")
    )
    patch = git("show", f"{revision}:{RECIPE}/{FLASHINFER_PATCH}")
    if hashlib.sha256(patch).hexdigest() != FLASHINFER_PATCH_SHA:
        raise ValueError("Unexpected FlashInfer #10505 patch")
    (directory / FLASHINFER_PATCH).write_bytes(patch)
    (directory / "flashinfer.sha256").write_text(flashinfer_manifest())
    dockerfile = [
        f"FROM {BASE} AS grammar",
        "COPY xgrammar.tar.gz build_xgrammar.sh /tmp/",
        "RUN bash /tmp/build_xgrammar.sh",
        f"FROM {BASE} AS autotuner",
        f"WORKDIR {SITE_PACKAGES}",
        f"COPY {FLASHINFER_PATCH} flashinfer.sha256 /tmp/",
        f"RUN git apply --whitespace=error-all /tmp/{FLASHINFER_PATCH} "
        "&& sha256sum --strict -c /tmp/flashinfer.sha256",
        f"FROM {BASE}",
        "RUN rm -rf " + " ".join(caches),
        f"COPY --from=grammar /tmp/xgrammar/python/xgrammar/libxgrammar_bindings.so {XGRAMMAR_LIB}",
        *(f"COPY --from=autotuner {path} {path}" for path in FLASHINFER_FILES),
        "COPY rootfs/ /",
    ]
    dockerfile.extend(
        f"LABEL {k}={json.dumps(v)}" for k, v in labels(revision, tag).items()
    )
    (directory / "Dockerfile").write_text("\n".join(dockerfile) + "\n")
    epoch = int(git("show", "-s", "--format=%ct", revision))
    for path in directory.rglob("*"):
        os.utime(path, (epoch, epoch))


def installed_manifest(files):
    return (
        f"{XGRAMMAR_SHA}  {XGRAMMAR_LIB}\n"
        + flashinfer_manifest()
        + "".join(
            f"{hashlib.sha256(data).hexdigest()}  {target}\n"
            for target, data in sorted(files.items())
        )
    )


def check_acceptance(revision, manifest):
    record = json.loads(git("show", f"{revision}:{ACCEPTANCE}"))
    source = record["source_commit"]
    if not re.fullmatch("[0-9a-f]{40}", source):
        raise ValueError("Invalid acceptance source commit")
    git("merge-base", "--is-ancestor", source, revision)
    tree = git("rev-parse", f"{source}^{{tree}}").decode().strip()
    changed = git(
        "diff",
        "--name-status",
        "--no-renames",
        "--ignore-submodules=none",
        source,
        revision,
        "--",
    )
    if tree != record["source_tree"] or changed != f"A\t{ACCEPTANCE}\n".encode():
        raise ValueError("Tagged tree differs from the accepted source")
    if record["manifest_sha256"] != hashlib.sha256(manifest.encode()).hexdigest():
        raise ValueError("Installed file manifest differs from the accepted manifest")
    check_qualification(TAG, record)


def check_qualification(tag, record):
    if tag == "sglang-v1.0.1-phala-r3":
        if (
            record.get("canary_approval")
            != {
                "tag": tag,
                "operator": "user",
                "approved_on": "2026-12-21",
                "gpu_qualification": "pending production canaries",
                "deepseek": "usw27 bridge",
                "kimi": "one replica",
                "rollback": "r12/r13",
            }
            or "gpu" in record
        ):
            raise ValueError("Invalid unified r3 canary approval")
        if record.get("pending_deepseek_canary") != {
            "default_profile": "normal-8k",
            "profiles": {
                "normal-8k": {"ceiling": 8192, "bounded_replay": False},
                "fast": {"ceiling": 32768, "bounded_replay": True},
                "fast-32k": {"ceiling": 32768, "bounded_replay": False},
                "fast-replay": {"ceiling": 8192, "bounded_replay": True},
            },
            "rank_consensus": True,
            "greedy_batch_sizes": [1, 16, 64],
            "required_checks": [
                "greedy logprobs with SM103 mix and early PDL independently off and on",
                "greedy logprobs with SGLANG_ENABLE_FP8_SMALL_M_W8A16 off and on",
                "identical repeated greedy outputs per batch size",
                "DSPARK acceptance length against fallback",
                "C4 and C128 compressor PDL ordering",
                "TP2 adapter loading on both ranks",
                "capture peak and free memory after capture and long-prefix bucket switches at both ceilings",
                "large then small and small then large prefills must match eager output at both ceilings",
            ],
        }:
            raise ValueError("Missing DeepSeek canary requirements")
        for suite in ("deepseek", "kimi"):
            passed = record["cpu"][suite]["passed"]
            if type(passed) is not int or passed <= 0:
                raise ValueError(f"Missing CPU evidence for {suite}")
        return
    gpu = record["gpu"]
    if not (
        gpu["operator_passed"] is True
        and gpu["boots"] >= 2
        and re.fullmatch("[0-9a-f]{64}", gpu["adapter_sha256"])
        and all(
            type(ratio) in (float, int) and math.isfinite(ratio) and ratio >= 0.95
            for ratio in (gpu["base_ratio"], gpu["adapter_ratio"])
        )
    ):
        raise ValueError("Missing or unsuccessful GPU qualification")


def verify(revision, tag, image, files, receipt=None):
    base, result = json.loads(
        subprocess.check_output(["docker", "image", "inspect", BASE, image])
    )
    # Docker's image ID is the config digest on the classic store and the
    # manifest digest on the containerd store. Both identify this vendor image.
    assert base["Id"] in (BASE_CONFIG, BASE_DIGEST)
    assert any(ref.endswith("@" + BASE_DIGEST) for ref in base["RepoDigests"])
    assert base["Config"]["Labels"]["ai.sglang.build.commit"] == UPSTREAM
    assert base["Config"]["Labels"]["ai.sglang.image.tag"] == "lmsysorg/sglang:v1.0.1"
    assert "CUDA_VERSION=13.4.1" in base["Config"]["Env"]
    expected = base["Config"]
    expected["Labels"].update(labels(revision, tag))
    assert result["Config"] == expected and (result["Os"], result["Architecture"]) == (
        "linux",
        "amd64",
    )
    layers = base["RootFS"]["Layers"]
    assert result["RootFS"]["Layers"][: len(layers)] == layers
    sums = installed_manifest(files)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--pull=never",
            "--network=none",
            "--entrypoint",
            "sha256sum",
            image,
            "--strict",
            "-c",
            "-",
        ],
        text=True,
        input=sums,
        check=True,
    )
    binding = dict(
        source_commit=revision,
        source_tree=git("rev-parse", f"{revision}^{{tree}}").decode().strip(),
        manifest_sha256=hashlib.sha256(sums.encode()).hexdigest(),
    )
    if receipt:
        with receipt.open("x") as out:
            json.dump(binding, out, indent=2)
    print(
        json.dumps(
            {
                **binding,
                "vendor_manifest": BASE_DIGEST,
                "vendor_config": BASE_CONFIG,
                "upstream_commit": UPSTREAM,
                "local_image_id": result["Id"],
                "labels": result["Config"]["Labels"],
                "verified_installed_files": sorted(
                    [*files, XGRAMMAR_LIB, *FLASHINFER_FILES]
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("base")
    commands.add_parser("context").add_argument("directory", type=Path)
    commands.add_parser("check-acceptance")
    verification = commands.add_parser("verify")
    verification.add_argument("image")
    verification.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.command == "base":
        print(BASE)
    else:
        revision = git("rev-parse", "HEAD^{commit}").decode().strip()
        tag = TAG
        files, caches = sources(revision, tag)
        if args.command == "context":
            context(revision, tag, args.directory, files, caches)
        elif args.command == "check-acceptance":
            check_acceptance(revision, installed_manifest(files))
        else:
            verify(revision, tag, args.image, files, args.receipt)
