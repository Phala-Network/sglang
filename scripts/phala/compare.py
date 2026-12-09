"""Compare junit results against baseline junit dirs by failing test id.

usage: compare.py <outdir> <baseline-dirs> <testpath...>
baseline-dirs is ':'-separated; for each testpath the last dir holding its junit wins.
Exits 1 if any testpath has a failure not in its baseline or produced no junit.
"""

import os
import sys
import xml.etree.ElementTree as ET


def load(path):
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    counts = [0, 0, 0, 0]
    failing = set()
    for ts in suites:
        for tc in ts.iter("testcase"):
            tags = {c.tag for c in tc}
            i = (
                1
                if "failure" in tags
                else 2
                if "error" in tags
                else 3
                if "skipped" in tags
                else 0
            )
            counts[i] += 1
            if i in (1, 2):
                failing.add(f"{tc.get('classname')}::{tc.get('name')}")
    return counts, failing


def fmt(counts):
    return "/".join(map(str, counts))


def main():
    out, bases, paths = (
        sys.argv[1],
        [b for b in sys.argv[2].split(":") if b],
        sys.argv[3:],
    )
    limit = int(os.environ.get("K", 20))
    bad = False
    print(f"{'testpath':48} {'P/F/E/S':>18} {'baseline':>18} {'new':>5} {'fixed':>5}")
    for p in paths:
        tag = p.replace("/", "_") + ".xml"
        xml = os.path.join(out, tag)
        if not os.path.exists(xml):
            print(f"{p:48} {'NO JUNIT (see ' + xml[:-4] + '.log)'}")
            bad = True
            continue
        counts, failing = load(xml)
        base = next(
            (
                os.path.join(b, tag)
                for b in reversed(bases)
                if os.path.exists(os.path.join(b, tag))
            ),
            None,
        )
        bcounts, bfailing = load(base) if base else (None, set())
        new, fixed = sorted(failing - bfailing), bfailing - failing
        print(
            f"{p:48} {fmt(counts):>18} {fmt(bcounts) if base else '-':>18} {len(new):>5} {len(fixed):>5}"
        )
        for t in new[:limit]:
            print(f"    NEW {t}")
        if len(new) > limit:
            print(f"    ... {len(new) - limit} more")
        bad |= bool(new)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
