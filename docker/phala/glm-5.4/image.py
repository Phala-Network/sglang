"""Build the Phala GLM-5.4 image from the pinned vendor image and Git blobs."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

# The commit whose python/ tree is the source installed in the vendor image.
BASELINE = "7dd44235c4d3f6315d781ba928da5a3259d708f9"
# A multi-arch index. Only its linux/amd64 image is used.
BASE_DIGEST = "sha256:2f70345d3d9c2f9f560342efff3cd209e90806d35e2012988adc455c333b9e75"
BASE_CONFIG = "sha256:ce605b85d3aca77930f3fc4c6c263216d86f875f674fbfc318252d14b0016ef7"
BASE = f"docker.io/lmsysorg/sglang@{BASE_DIGEST}"
TAG = "sglang-glm-5.4-phala-r1"
RECIPE = "docker/phala/glm-5.4"
WORKFLOW = ".github/workflows/phala-source-check.yml"
ROOT = "/sgl-workspace/sglang"
# The baseline commit already fixes these files, but the vendor image does not.
# They are absent from the diff, so the overlay names them.
UNSHIPPED = ("python/sglang/srt/lora/layers.py",)
XGRAMMAR_SOURCE = (
    "https://files.pythonhosted.org/packages/3a/2f/"
    "5bf8e8fa6619cff534932f79b0abc81a417d354bc5093252c1a6081d0a93/xgrammar-0.2.9.tar.gz"
)
XGRAMMAR_SOURCE_SHA = "87b466bca2475e29bb0323abc62c6c33cbcbcff47e5fb800a3e2099ac9620b90"
XGRAMMAR_LIB = (
    "/opt/sglang/lib/python3.12/site-packages/xgrammar/libxgrammar_bindings.so"
)
XGRAMMAR_SHA = "b8962be409934820a7e1f5244694f76ae04de0453c0183dcc5d6f5e684237eb7"


def git(*args):
    return subprocess.check_output(["git", *args])


def labels(revision):
    return {
        "org.opencontainers.image.source": "https://github.com/Phala-Network/sglang",
        "org.opencontainers.image.revision": revision,
        "org.opencontainers.image.version": TAG,
        "org.opencontainers.image.base.name": "docker.io/lmsysorg/sglang:glm-5.4",
        "org.opencontainers.image.base.digest": BASE_DIGEST,
    }


def overlay(revision):
    """Installed path -> content for every runtime file that differs from the vendor image."""
    git("merge-base", "--is-ancestor", BASELINE, revision)
    diff = git(
        "diff",
        "--no-ext-diff",
        "--ignore-submodules=none",
        "--no-renames",
        "--raw",
        "--no-abbrev",
        "-z",
        BASELINE,
        revision,
    )
    fields = diff.decode().split("\0")[:-1]
    paths = set(UNSHIPPED)
    for change, path in zip(fields[::2], fields[1::2], strict=True):
        if path == WORKFLOW or path.startswith(("test/", "docs/", f"{RECIPE}/")):
            continue
        old_mode, mode, _, _, status = change.removeprefix(":").split()
        if not (
            re.fullmatch(r"python/sglang/(?:\w+/)*\w+\.py", path)
            and status in {"A", "M"}
            and mode in {"100644", "100755"}
            and old_mode in {"000000", "100644", "100755"}
        ):
            raise ValueError(
                f"Uncovered runtime/build diff {change} {path}. Extend the recipe first."
            )
        paths.add(path)
    return {
        f"{ROOT}/{path}": git("cat-file", "blob", f"{revision}:{path}")
        for path in sorted(paths)
    }


def context(revision, directory, files):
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
    # Cached bytecode of a replaced module would be stale.
    caches = sorted({f"{target.rsplit('/', 1)[0]}/__pycache__" for target in files})
    dockerfile = [
        f"FROM {BASE} AS grammar",
        "COPY xgrammar.tar.gz build_xgrammar.sh /tmp/",
        "RUN bash /tmp/build_xgrammar.sh",
        f"FROM {BASE}",
        "RUN rm -rf " + " ".join(caches),
        f"COPY --from=grammar /tmp/xgrammar/python/xgrammar/libxgrammar_bindings.so {XGRAMMAR_LIB}",
        "COPY rootfs/ /",
        *(f"LABEL {k}={json.dumps(v)}" for k, v in labels(revision).items()),
    ]
    (directory / "Dockerfile").write_text("\n".join(dockerfile) + "\n")
    epoch = int(git("show", "-s", "--format=%ct", revision))
    for path in directory.rglob("*"):
        os.utime(path, (epoch, epoch))


def installed_manifest(files):
    return f"{XGRAMMAR_SHA}  {XGRAMMAR_LIB}\n" + "".join(
        f"{hashlib.sha256(data).hexdigest()}  {target}\n"
        for target, data in files.items()
    )


# Runs in the vendor image: Git blob IDs of the installed files that differ.
_BASELINE_CHECK = """
import hashlib, json, sys
differs = []
for path, blob in json.load(sys.stdin).items():
    try:
        data = open(path, "rb").read()
    except OSError:
        data = b"<missing>"
    if hashlib.sha1(b"blob %d\\0" % len(data) + data).hexdigest() != blob:
        differs.append(path)
print(json.dumps(sorted(differs)))
"""


def run(image, *args, stdin):
    return subprocess.run(
        ["docker", "run", "--rm", "-i", "--pull=never", "--network=none"]
        + ["--entrypoint", args[0], image, *args[1:]],
        input=stdin,
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def verify_baseline():
    """The overlay is a diff against BASELINE, so BASELINE must be what the image installs."""
    tree = git("ls-tree", "-r", "-z", BASELINE, "python/sglang").decode()
    blobs = {}
    for entry in tree.split("\0")[:-1]:
        meta, path = entry.split("\t")
        if path.endswith(".py"):
            blobs[f"{ROOT}/{path}"] = meta.split()[2]
    differs = json.loads(
        run(BASE, "python", "-c", _BASELINE_CHECK, stdin=json.dumps(blobs))
    )
    if differs != sorted(f"{ROOT}/{path}" for path in UNSHIPPED):
        raise ValueError(f"Vendor source differs from the baseline commit: {differs}")
    return len(blobs)


def verify(revision, image, files):
    base, result = json.loads(
        subprocess.check_output(["docker", "image", "inspect", BASE, image])
    )
    # Docker's image ID is the config digest on the classic store and the
    # pulled digest on the containerd store. Both identify this vendor image.
    assert base["Id"] in (BASE_CONFIG, BASE_DIGEST), base["Id"]
    assert any(ref.endswith("@" + BASE_DIGEST) for ref in base["RepoDigests"])
    expected = base["Config"]
    expected["Labels"].update(labels(revision))
    assert result["Config"] == expected
    assert (result["Os"], result["Architecture"]) == ("linux", "amd64")
    layers = base["RootFS"]["Layers"]
    assert result["RootFS"]["Layers"][: len(layers)] == layers
    checked = verify_baseline()
    sums = installed_manifest(files)
    run(image, "sha256sum", "--strict", "-c", "-", stdin=sums)
    print(
        json.dumps(
            {
                "source_commit": revision,
                "source_tree": git("rev-parse", f"{revision}^{{tree}}")
                .decode()
                .strip(),
                "manifest_sha256": hashlib.sha256(sums.encode()).hexdigest(),
                "vendor_digest": BASE_DIGEST,
                "vendor_files_matching_baseline": checked - len(UNSHIPPED),
                "local_image_id": result["Id"],
                "verified_installed_files": [XGRAMMAR_LIB, *files],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("base")
    commands.add_parser("context").add_argument("directory", type=Path)
    commands.add_parser("verify").add_argument("image")
    args = parser.parse_args()
    if args.command == "base":
        print(BASE)
    else:
        head = git("rev-parse", "HEAD^{commit}").decode().strip()
        installed = overlay(head)
        if args.command == "context":
            context(head, args.directory, installed)
        else:
            verify(head, args.image, installed)
