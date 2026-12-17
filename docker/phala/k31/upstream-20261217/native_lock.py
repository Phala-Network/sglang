"""Fingerprint installed Python and native dependencies, including the rail replacements."""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path


def fingerprint():
    packages = {}
    for dist in importlib.metadata.distributions():
        digest = hashlib.sha256()
        count = 0
        for item in sorted(dist.files or [], key=str):
            if ".so" not in item.suffixes and item.suffix not in {".py", ".cubin"} and item.name != "METADATA":
                continue
            path = Path(dist.locate_file(item))
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256")
            digest.update(str(item).encode() + b"\0" + checksum.digest())
            count += 1
        if count:
            packages[dist.name] = dict(version=dist.version, files=count, sha256=digest.hexdigest())
    return packages


if __name__ == "__main__":
    packages = fingerprint()
    if len(sys.argv) == 1:
        print(json.dumps(packages, sort_keys=True, indent=2))
    else:
        pins = json.loads(Path(sys.argv[1]).read_text())
        changed = sorted(name for name in pins.keys() | packages.keys()
                         if pins.get(name) != packages.get(name))
        if changed:
            raise SystemExit(f"Installed package drift: {changed}")
