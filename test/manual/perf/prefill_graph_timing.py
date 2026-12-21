"""Per-pass budget of the breakable prefill CUDA graph on a live server.

Start the server with SGLANG_LOG_PREFILL_GRAPH_TIMING=1 and no other traffic.
Run ``send`` on the server's machine, then ``report`` on the server log:

    curl -sSfL -o prompts.mdx $PROMPT_URL
    python3 prefill_graph_timing.py send --text prompts.mdx --out requests.jsonl
    python3 prefill_graph_timing.py report --log server.log --requests requests.jsonl

Standard library only. ``send`` needs the server's machine because requests are
matched to passes by CLOCK_MONOTONIC.
"""

import argparse
import hashlib
import json
import statistics
import time
import urllib.request
from collections import defaultdict

# Public text: the SGLang argument reference at a fixed upstream commit.
PROMPT_URL = (
    "https://raw.githubusercontent.com/sgl-project/sglang/"
    "48602b700b00aab999a28a1925c8012bec4c604a/docs/docs/advanced_features/"
    "server_arguments.mdx"
)
PROMPT_SHA256 = "fab38f6be43cd3032459b0adbed52dd133287ef378a807b88f0ebfab48a7f530"

# name, prompt tokens, tokens sent first as a separate request. Fresh tokens leave
# room for a cache hit rounded down to a page and still fit the 1024 bucket.
CASES = (
    ("cold-1k", 1024, 0),
    ("cold-8k", 8192, 0),
    ("cold-32k", 32768, 0),
    ("cached-1k", 1024, 512),
    ("cached-8k", 8192, 8192 - 768),
    ("cached-32k", 32768, 32768 - 768),
)
WARMUP = 3
# Each prompt starts at its own offset, so no two share a cached prefix.
OFFSET_STEP = 37
MARKS = "Prefill graph marks: "


def post(base_url: str, path: str, body: dict) -> dict:
    request = urllib.request.Request(
        base_url + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def generate(base_url: str, input_ids: list) -> dict:
    start = time.monotonic()
    reply = post(
        base_url,
        "/generate",
        {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 1,
                "ignore_eos": True,
            },
        },
    )
    end = time.monotonic()
    return {"start": start, "end": end, "cached": reply["meta_info"]["cached_tokens"]}


def send(args) -> None:
    with open(args.text, "rb") as file:
        text = file.read()
    if hashlib.sha256(text).hexdigest() != PROMPT_SHA256:
        raise SystemExit("the prompt text differs from the pinned file")
    tokens = post(
        args.base_url,
        "/tokenize",
        {"prompt": text.decode(), "add_special_tokens": False},
    )["tokens"]
    offset = 0
    with open(args.out, "w") as out:
        # Interleaved, so a slow drift of the machine reaches every case alike.
        for repeat in range(WARMUP + args.repeats):
            for name, length, prefix in CASES:
                prompt = tokens[offset : offset + length]
                assert len(prompt) == length, "prompt text is too short"
                offset += OFFSET_STEP
                if prefix:
                    generate(args.base_url, prompt[:prefix])
                    time.sleep(args.gap)
                row = generate(args.base_url, prompt)
                row.update(case=name, length=length, warmup=repeat < WARMUP)
                out.write(json.dumps(row) + "\n")
                time.sleep(args.gap)
        # A pass is logged once a later one starts.
        for _ in range(2):
            generate(args.base_url, tokens[offset : offset + 64])
            offset += OFFSET_STEP
            time.sleep(args.gap)


def intervals(timed: dict) -> list:
    """(name, host, device, idle, device busy from, device end) per mark, in ms;
    the last two on the machine's clock.

    The device lags the host by the work queued at a mark. It is idle for the part
    of the next interval's host time that this backlog does not cover. That is
    close to exact for a segment, whose one launch ends the interval, and an upper
    bound for a break with several launches."""
    base = min(0.0, min(device - host for _, host, device in timed["marks"]))
    # A device still busy at the first mark reached it ``-base`` after the host.
    origin = timed["start"] * 1e3 - base
    rows = []
    last_host = last_device = 0.0
    for name, host, device in timed["marks"]:
        backlog = last_device - last_host - base
        idle = min(max(host - last_host - backlog, 0.0), device - last_device)
        rows.append(
            (
                name,
                host - last_host,
                device - last_device,
                idle,
                origin + last_device + idle,
                origin + device,
            )
        )
        last_host, last_device = host, device
    return rows


def rank_waits(ranks: dict) -> tuple:
    """Per rank and interval, how much later the last rank started that segment:
    the time an all-reduce in it makes this rank wait. Also the spread of segment
    ends, which should be near 0 and bounds the error of this estimate."""
    waits = {rank: [0.0] * len(rows) for rank, rows in ranks.items()}
    spreads = []
    if len(ranks) < 2 or len({len(rows) for rows in ranks.values()}) != 1:
        return waits, None
    for i, columns in enumerate(zip(*ranks.values())):
        if columns[0][0] != "segment":
            continue
        latest = max(row[4] for row in columns)
        ends = [row[5] for row in columns]
        spreads.append(max(ends) - min(ends))
        for rank, row in zip(ranks, columns):
            waits[rank][i] = min(latest - row[4], row[2])
    return waits, statistics.median(spreads)


def read_passes(path: str) -> list:
    passes = []
    with open(path, errors="replace") as file:
        for line in file:
            if MARKS in line:
                passes.append(json.loads(line.split(MARKS, 1)[1]))
    return passes


def summarize(ranks: dict, request: dict) -> dict:
    """One request's pass: totals per interval name and overall, for rank 0."""
    rows = {rank: intervals(timed) for rank, timed in ranks.items()}
    waits, spread = rank_waits(rows)
    rank = min(rows)
    names = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    by_position = []
    for row, wait in zip(rows[rank], waits[rank]):
        name, host, device, idle = row[:4]
        total = names[name]
        for i, value in enumerate((1, host, device, idle, wait)):
            total[i] += value
        by_position.append((name, host, device, idle, wait))
    timed = ranks[rank]
    end = rows[rank][-1][5] / 1e3
    return {
        "bucket": timed["bucket"],
        "names": dict(names),
        "positions": by_position,
        "outside": {
            "send to pass start": (timed["start"] - request["start"]) * 1e3,
            "pass (device end)": (end - timed["start"]) * 1e3,
            "pass end to reply": (request["end"] - end) * 1e3,
            "timer record() cost": timed["record_ms"],
            "rank spread at segment ends": spread,
        },
    }


def median(values: list) -> str:
    values = [value for value in values if value is not None]
    return f"{statistics.median(values):.2f}" if values else "n/a"


def print_case(name: str, results: list, detail: bool) -> None:
    columns = ("host", "device", "idle<=", "rank wait")
    print(f"\n{'interval':<44}{'count':>6}" + "".join(f"{c:>11}" for c in columns))
    keys = sorted(
        {key for result in results for key in result["names"]},
        key=lambda key: (
            -statistics.median(r["names"].get(key, [0] * 5)[2] for r in results)
        ),
    )
    for key in keys:
        rows = [result["names"].get(key, [0] * 5) for result in results]
        cells = "".join(f"{median([row[i] for row in rows]):>11}" for i in range(1, 5))
        print(f"{key:<44}{statistics.median(row[0] for row in rows):>6.0f}{cells}")
    for key in results[0]["outside"]:
        print(f"  {key}: {median([r['outside'][key] for r in results])} ms")
    # A launch that found the device idle did not wait for queue space.
    launches = [
        host
        for result in results
        for kind, host, _, idle, _ in result["positions"]
        if kind == "segment" and idle > 0.5 * host
    ]
    print(f"  host time per graph launch, device idle: {median(launches)} ms")
    if detail:
        for i, position in enumerate(results[0]["positions"]):
            rows = [r["positions"][i] for r in results if len(r["positions"]) > i]
            cells = "".join(f"{median([r[c] for r in rows]):>11}" for c in range(1, 5))
            print(f"  {i:>3} {position[0]:<44}{cells}")


def print_fixed_cost(passes: list) -> None:
    """Least-squares busy time against bucket size: the intercept is the device
    time a pass pays whatever its size, including the start latency of graphs."""
    points = []
    for result in passes:
        busy = sum(d - i - w for n, _, d, i, w in result["positions"] if n == "segment")
        points.append((result["bucket"], busy))
    if len({bucket for bucket, _ in points}) < 2:
        return
    fit = statistics.linear_regression(*zip(*points))
    print(
        f"\nsegment device time without idle or rank wait: {fit.intercept:.2f} ms fixed"
        f" + {fit.slope * 1024:.2f} ms per 1024 bucket tokens"
    )


def report(args) -> None:
    passes = read_passes(args.log)
    with open(args.requests) as file:
        requests = [json.loads(line) for line in file]
    cases = defaultdict(list)
    for request in requests:
        if not request["warmup"]:
            cases[request["case"]].append(request)
    fit_results = []
    for name, rows in cases.items():
        results = []
        for request in rows:
            ranks = {
                timed["rank"]: timed
                for timed in passes
                if request["start"] <= timed["start"] <= request["end"]
            }
            if ranks:
                results.append(summarize(ranks, request))
        total = median([(r["end"] - r["start"]) * 1e3 for r in rows])
        cached = sorted({row["cached"] for row in rows})
        buckets = sorted({result["bucket"] for result in results})
        print(
            f"\n== {name}: {len(rows)} requests, {total} ms to first token, cached "
            f"tokens {cached}, graph passes {len(results)}, buckets {buckets}"
        )
        if not results:
            print("no graph pass: above the graph ceiling this prompt runs eagerly")
            continue
        print_case(name, results, args.detail)
        if name.startswith("cold"):
            fit_results += results
    print_fixed_cost(fit_results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    sender = commands.add_parser("send")
    sender.add_argument("--base-url", default="http://127.0.0.1:30000")
    sender.add_argument("--text", required=True)
    sender.add_argument("--out", required=True)
    sender.add_argument("--repeats", type=int, default=20)
    sender.add_argument("--gap", type=float, default=0.3)
    sender.set_defaults(run=send)
    reporter = commands.add_parser("report")
    reporter.add_argument("--log", required=True)
    reporter.add_argument("--requests", required=True)
    reporter.add_argument("--detail", action="store_true")
    reporter.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
