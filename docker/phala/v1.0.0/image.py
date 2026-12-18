"""Build Phala v1.0.0 images from a pinned base and Git blobs."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

UPSTREAM = "168f85b3a1d85935da845cef2dd7fdd777329db1"
BASE_DIGEST = "sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475"
BASE = f"docker.io/lmsysorg/sglang@{BASE_DIGEST}"
BASE_CONFIG = "sha256:e21b633654406e021e6c9af832ccd5a6b2b07ea083f2b1b1e11c3a59ccbf1b4d"
TAG = "sglang-v1.0.0-phala-r9"
QWEN_TAG = "sglang-v1.0.0-phala-qwen3.8-r1"
QWEN4_TAG = "sglang-v1.0.0-phala-qwen4-r1"
RECIPE = "docker/phala/v1.0.0"
QWEN_RECIPE = "docker/phala/v1.0.0-qwen3.8"
QWEN4_RECIPE = "docker/phala/v1.0.0-qwen4"
HELPER = f"{RECIPE}/dsv41-models"
ACCEPTANCE = f"{RECIPE}/kimi/acceptance.json"
ROOT = "/sgl-workspace/sglang"
BUILD_FILES = {
    ACCEPTANCE,
    ".github/workflows/phala-source-check.yml",
    ".github/workflows/phala-v100-qwen38-image.yml",
    ".github/workflows/phala-v100-gemma4-image.yml",
    ".github/workflows/phala-v100-qwen4-image.yml",
    *(f"{QWEN_RECIPE}/{p}" for p in ("build.sh", "qualify.sh", "README.md")),
    *(f"{QWEN4_RECIPE}/{p}" for p in ("build.sh", "qualify.sh", "README.md")),
    *(f"{RECIPE}/{p}" for p in ("image.py", "qualify.sh", "review.sh", "promote.py")),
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
        "org.opencontainers.image.base.name": "docker.io/lmsysorg/sglang:v1.0.0",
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
            re.fullmatch(r"python/sglang/(?:[\w]+/)*[\w]+\.py", path)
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
        raise ValueError("Invalid GPU source commit")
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
        raise ValueError("Tagged tree differs from the GPU-qualified source")
    if record["manifest_sha256"] != hashlib.sha256(manifest.encode()).hexdigest():
        raise ValueError("Installed file manifest differs from GPU qualification")
    gpu = record["gpu"]
    if not (
        gpu["automated_passed"] is True
        and gpu["operator_passed"] is True
        and gpu["boots"] == 4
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
    assert base["Config"]["Labels"]["ai.sglang.image.tag"] == "lmsysorg/sglang:v1.0.0"
    assert "CUDA_VERSION=13.0.3" in base["Config"]["Env"]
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
    if tag == TAG and os.getenv("GITHUB_EVENT_NAME") == "release":
        check_acceptance(revision, sums)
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
    parser.add_argument("--qwen38", action="store_true")
    parser.add_argument("--qwen4", action="store_true")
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
        if args.qwen38 and args.qwen4:
            parser.error("--qwen38 and --qwen4 are mutually exclusive")
        tag = QWEN4_TAG if args.qwen4 else QWEN_TAG if args.qwen38 else TAG
        files, caches = sources(revision, tag)
        if args.command == "context":
            context(revision, tag, args.directory, files, caches)
        elif args.command == "check-acceptance":
            check_acceptance(revision, installed_manifest(files))
        else:
            verify(revision, tag, args.image, files, args.receipt)
