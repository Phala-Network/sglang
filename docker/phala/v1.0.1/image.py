"""Build Phala v1.0.1 images from a pinned base and Git blobs."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

UPSTREAM = "48602b700b00aab999a28a1925c8012bec4c604a"
BASE_DIGEST = "sha256:23692ebf12789ecc8e6378349fae61e87dbf23478900699e74b899ec4eb113cc"
BASE = f"docker.io/lmsysorg/sglang@{BASE_DIGEST}"
BASE_CONFIG = "sha256:5af2363e87d8bfb4974aa964d66f9dca42aeaea3dbf991fd8b8d06239b605b03"
TAG = "sglang-v1.0.1-phala-r1"
RECIPE = "docker/phala/v1.0.1"
HELPER = f"{RECIPE}/dsv41-models"
ACCEPTANCE = f"{RECIPE}/kimi/acceptance.json"
ROOT = "/sgl-workspace/sglang"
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
            "README.md",
            "ds-canary.env",
            "ds-fallback.env",
            "test_image.py",
            "qualify.sh",
            "check_ds1214.py",
            "check_kimi.py",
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
    return files, sorted(caches)


def context(revision, tag, directory, files, caches):
    for target, data in files.items():
        out = directory / "rootfs" / target.lstrip("/")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        out.chmod(0o644)
    dockerfile = [f"FROM {BASE}", "RUN rm -rf " + " ".join(caches), "COPY rootfs/ /"]
    dockerfile.extend(
        f"LABEL {k}={json.dumps(v)}" for k, v in labels(revision, tag).items()
    )
    (directory / "Dockerfile").write_text("\n".join(dockerfile) + "\n")
    epoch = int(git("show", "-s", "--format=%ct", revision))
    for path in directory.rglob("*"):
        os.utime(path, (epoch, epoch))


def installed_manifest(files):
    return "".join(
        f"{hashlib.sha256(data).hexdigest()}  {target}\n"
        for target, data in sorted(files.items())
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
    if tag == "sglang-v1.0.1-phala-r1":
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
            raise ValueError("Invalid unified r1 canary approval")
        if record.get("pending_deepseek_canary") != {
            "prefill_ceiling": 8192,
            "rank_consensus": True,
            "greedy_batch_sizes": [1, 16, 64],
            "required_checks": [
                "greedy logprobs with SM103 mix and early PDL independently off and on",
                "identical repeated greedy outputs per batch size",
                "DSPARK acceptance length against fallback",
                "C4 and C128 compressor PDL ordering",
                "TP2 adapter loading on both ranks",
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
                "verified_installed_files": sorted(files),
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
