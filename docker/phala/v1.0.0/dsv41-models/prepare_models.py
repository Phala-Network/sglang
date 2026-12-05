"""Publish the two Git-pinned model trees on a single-writer Linux model volume."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

# Generated from `git ls-tree -r` at the two revisions in the lock after
# `git fsck --strict`. Rows are [payload bytes, SHA-256]. For LFS blobs the
# size and SHA-256 are taken from the authenticated pointer; other blobs are
# hashed directly. Pinning the entire inventory also detects deleted rows.
LOCK_SHA256 = "e3cb59693bd0b639380355c34f79c426c4ed259d87325edef8bb6e0a4c19541c"


def inventory():
    text = Path(__file__).with_name("models.lock.json").read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != LOCK_SHA256:
        raise ValueError("model inventory digest mismatch")
    return json.loads(text)


def directory(path, device):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_dev != device:
        raise ValueError(f"expected local directory: {path}")


def regular(path, device):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_dev != device or info.st_nlink != 1:
        raise ValueError(f"expected private regular file: {path}")
    return info


def contents(path, device):
    """Walk without following symlinks, accepting only local payload files and dirs."""
    directory(path, device)
    for entry in path.iterdir():
        if stat.S_ISDIR(entry.lstat().st_mode):
            directory(entry, device)
            yield entry, True
            yield from contents(entry, device)
        else:
            regular(entry, device)
            yield entry, False


def verify(path, spec, device):
    size, digest = spec
    if regular(path, device).st_size != size:
        raise ValueError(f"size mismatch: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")


def hub_download(repo_id, revision, filename, destination):
    # Import after selecting volume-local Hub and Xet caches. Cached published
    # models need no network and do not even initialize the Hub client.
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=repo_id,
        revision=revision,
        filename=filename,
        local_dir=destination,
        token=False,
    )
    return Path(path)


def check_entries(target, files, device):
    directories = {target}
    for name in files:
        if "\\" in name or any(p in ("", ".", "..") for p in name.split("/")):
            raise ValueError(f"unsafe inventory path: {name!r}")
        directories.update(target / p for p in Path(name).parents)

    for path, is_dir in contents(target, device):
        listed = (
            path in directories
            if is_dir
            else path.relative_to(target).as_posix() in files
        )
        if not listed:
            raise ValueError(f"unlisted model entry: {path}")
    return directories


def verify_published(target, model, device):
    files = model["files"]
    check_entries(target, files, device)
    for name, spec in files.items():
        path = target / name
        if not path.exists():
            raise ValueError(f"missing published model file: {path}")
        verify(path, spec, device)


def prepare_tree(target, model, scratch, device, download):
    files = model["files"]
    target.mkdir(mode=0o700, exist_ok=True)
    directories = check_entries(target, files, device)

    for name, spec in files.items():
        dest = target / name
        if dest.exists():
            verify(dest, spec, device)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            fetched = download(model["repo_id"], model["revision"], name, scratch)
            if fetched != scratch / name or fetched.resolve(strict=True) != fetched:
                raise ValueError(f"unexpected download path: {fetched}")
            verify(fetched, spec, device)
            fetched.replace(dest)
        dest.chmod(0o444)
    for path in directories:
        path.chmod(0o555)


def prepare(root, models, download=hub_download, *, verify_only=False):
    root = root.absolute()
    if root.resolve(strict=True) != root:
        raise ValueError(f"expected model volume without symlinks: {root}")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if verify_only else fcntl.LOCK_EX)
        device = os.fstat(fd).st_dev
        names = ("base", "unc")
        if verify_only:
            for name in names:
                verify_published(root / name, models[name], device)
            return

        scratch = root / ".hf-download"
        if os.path.lexists(scratch):
            # A killed transfer may leave partial Hub data. Never pass untrusted
            # download metadata from a previous boot into the Hub client.
            for _ in contents(scratch, device):
                pass
            shutil.rmtree(scratch)
        scratch.mkdir(mode=0o700)
        os.environ.update(
            HF_HOME=str(scratch / "hub-home"),
            HF_HUB_CACHE=str(scratch / "hub-cache"),
            HF_XET_CACHE=str(scratch / "xet-cache"),
            HF_ASSETS_CACHE=str(scratch / "assets-cache"),
        )
        try:
            pending = []
            for name in names:
                final = root / name
                if os.path.lexists(final):
                    verify_published(final, models[name], device)
                else:
                    target = root / (".staging-" + name)
                    prepare_tree(target, models[name], scratch / name, device, download)
                    pending.append((target, final))
            # Both trees have passed verification. A crash between the renames
            # exposes only a complete tree; the service waits for successful exit.
            for target, final in pending:
                target.rename(final)
        finally:
            shutil.rmtree(scratch)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify both published models on a read-only volume",
    )
    args = parser.parse_args()
    prepare(args.model_dir, inventory(), verify_only=args.verify_only)
