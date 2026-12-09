# usage: rootcause.py <junit.xml...>  (env K: top causes per file, default 7)
import collections
import os
import re
import sys
import xml.etree.ElementTree as ET


def root(ch):
    t = ch.text or ""
    if "retry() exceed" in (ch.get("message") or ""):
        part = t.split("During handling of the above exception")[0]
        es = [l[1:].strip() for l in part.splitlines() if l.startswith("E ")]
        if es:
            return es[-1] if not es[-1].startswith("raise") else es[0]
    m = (ch.get("message") or t).strip().splitlines()
    return m[0] if m else ""


for x in sys.argv[1:]:
    c = collections.Counter()
    try:
        r = ET.parse(x).getroot()
    except Exception as e:
        print(x, e)
        continue
    for tc in r.iter("testcase"):
        for ch in tc:
            if ch.tag in ("failure", "error"):
                c[re.sub(r"0x[0-9a-f]+|\d+", "N", root(ch))[:120]] += 1
    print("==", x, sum(c.values()))
    for m, n in c.most_common(int(os.environ.get("K", 7))):
        print(f"  {n:5d} {m}")
