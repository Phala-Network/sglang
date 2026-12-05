"""Build the DeepSeek V4.1 native overlay from the committed Git objects.

From the repo, fetch BASE_COMMIT and run ``python <this file> layer delta.tar``
for the reproducible OCI layer. ``publish`` uses crane's registry credentials
and writes the resulting package@sha256 reference to stdout. It only pushes
by digest. ``verify`` compares locally pulled Linux images with that layer,
the pinned base layers, and the source's expected container config.

After PR #131 merges, the phala-source-check.yml workflow runs this recipe on
creation of the Git tag phala-v0.5.23-dsv41-native-1 at the merge commit.
Its job summary identifies the qualified digest for the workload's image pin.
"""

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile


PACKAGE = "ghcr.io/phala-network/sglang"
BASE_DIGEST = "sha256:4452607c9de00352c518f7d8fed31069ac159fd434aeed2925d8cbfe1b70cebb"
BASE_IMAGE = f"{PACKAGE}@{BASE_DIGEST}"
BASE_COMMIT = "1c9a64c947af8fd05cf2a813111d919e3e682146"
MODEL_DIR = "docker/phala/v0.5.23/dsv41-models"


def git(*args):
    return subprocess.check_output(["git", *args])


def labels(revision):
    return {
        "org.opencontainers.image.source": "https://github.com/Phala-Network/sglang",
        "org.opencontainers.image.revision": revision,
        "org.opencontainers.image.version": f"dsv41-tp2-native-{revision[:12]}",
        "org.opencontainers.image.base.digest": BASE_DIGEST,
        "org.phala.recipe.revision": revision,
    }


def write_layer(revision, destination):
    paths = git("diff", "--no-renames", "--name-only", "-z", BASE_COMMIT,
                revision, "--", ":(top)python/sglang").decode().split("\0")
    # Only Python sources differ from this CUDA/kernel base. A deletion or
    # native ABI change requires a corresponding change in the image recipe.
    entries = {}
    for path in filter(None, paths):
        if not path.startswith("python/sglang/") or not path.endswith(".py"):
            raise ValueError(f"expected a Python source change, got {path}")
        target = PurePosixPath("sgl-workspace/sglang", path)
        entries[target] = git("show", f"{revision}:{path}")
        # Hide the base's bytecode in this package, including checked-hash and
        # timestamp bytecode. The overlay ships sources only.
        entries[target.parent / "__pycache__" / ".wh..wh..opq"] = b""
    if not entries:
        raise ValueError("empty engine delta")
    for name in ("models.lock.json", "prepare_models.py"):
        entries[PurePosixPath("opt/phala/dsv41", name)] = git(
            "show", f"{revision}:{MODEL_DIR}/{name}"
        )
    with tarfile.open(destination, "w", format=tarfile.PAX_FORMAT) as archive:
        for path, data in sorted(entries.items()):
            header = tarfile.TarInfo(path.as_posix())
            header.mode = 0o644
            header.size = len(data)
            archive.addfile(header, io.BytesIO(data))


def verify(revision, digest, layer):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        raise ValueError("expected the registry manifest digest")
    base, image = json.loads(subprocess.check_output(
        ["docker", "image", "inspect", BASE_IMAGE, f"{PACKAGE}@{digest}"]
    ))
    with layer.open("rb") as stream:
        diff_id = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    if image["RootFS"]["Layers"] != [*base["RootFS"]["Layers"], diff_id]:
        raise ValueError("root filesystem differs from the base and source overlay")
    config = copy.deepcopy(base["Config"])
    config["Labels"].update(labels(revision))
    if image["Config"] != config or (image["Os"], image["Architecture"]) != ("linux", "amd64"):
        raise ValueError("unexpected image configuration or platform")
    print(f"Verified {PACKAGE}@{digest} against {revision}, overlay {diff_id}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("layer").add_argument("path", type=Path)
    actions.add_parser("publish")
    actions.add_parser("verify").add_argument("digest")
    args = cli.parse_args()
    revision = git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    if args.action == "layer":
        write_layer(revision, args.path)
        return
    with tempfile.TemporaryDirectory() as tmp:
        layer = Path(tmp) / "dsv41.tar"
        write_layer(revision, layer)
        if args.action == "verify":
            verify(revision, args.digest, layer)
        else:
            cmd = ["crane", "mutate", BASE_IMAGE, "--platform", "linux/amd64",
                   "--append", str(layer), "--repo", PACKAGE]
            for key, value in labels(revision).items():
                cmd += ["--label", f"{key}={value}"]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
