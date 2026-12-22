"""Per-pass budget of the breakable prefill CUDA graph on a live server.

Start the server with SGLANG_LOG_PREFILL_GRAPH_TIMING=1 and no other traffic. Run
``send`` anywhere that reaches it, export its log, then run ``report``:

    curl -sSfL -o prompts.mdx $PROMPT_URL
    API_KEY=... python3 prefill_graph_timing.py send --base-url https://HOST \\
        --model NAME --text prompts.mdx --out requests.jsonl
    python3 prefill_graph_timing.py report --log export.txt --requests requests.jsonl

Standard library only, except ``--tokenizer`` for a host that does not route
/v1/tokenize: it needs ``tokenizers`` and the model's tokenizer.json. The log holds no request ids, so ``report`` recognizes a
request by its order and by the bucket sizes of the marker prompts sent before it.
"""

import argparse
import hashlib
import json
import os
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
# Two marker prompts precede each case: one bucket names the case, one the round.
# Both are graph buckets, so they are not padded, and shorter than any case.
CASE_MARKERS = tuple(48 + 16 * i for i in range(len(CASES)))
ROUND_MARKERS = tuple(144 + 16 * i for i in range(8))
# Each prompt starts at its own offset, so no two share a cached prefix.
OFFSET_STEP = 37
MARKS = "Prefill graph marks: "
# Ranks log the same pass this close together; requests are further apart.
SAME_PASS_SECONDS = 0.1


class Client:
    """One request at a time; every prompt is a fresh window of the text."""

    def __init__(self, args) -> None:
        self._base_url = args.base_url.rstrip("/")
        self._model = args.model
        self._gap = args.gap
        self._offset = 0
        with open(args.text, "rb") as file:
            text = file.read()
        if hashlib.sha256(text).hexdigest() != PROMPT_SHA256:
            raise SystemExit("the prompt text differs from the pinned file")
        if args.tokenizer:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(args.tokenizer)
            self._tokens = tokenizer.encode(text.decode(), add_special_tokens=False).ids
        else:
            self._tokens = self._post(
                "/v1/tokenize",
                {
                    "model": self._model,
                    "prompt": text.decode(),
                    "add_special_tokens": False,
                },
            )["tokens"]

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if os.environ.get("API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["API_KEY"]
        request = urllib.request.Request(
            self._base_url + path, data=json.dumps(body).encode(), headers=headers
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)

    def window(self, length: int) -> list:
        prompt = self._tokens[self._offset : self._offset + length]
        assert len(prompt) == length, "prompt text is too short"
        self._offset += OFFSET_STEP
        return prompt

    def generate(self, prompt: list) -> tuple:
        """Milliseconds to the reply and cached tokens, None if not reported."""
        start = time.monotonic()
        usage = self._post(
            "/v1/completions",
            {
                "model": self._model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0,
            },
        )["usage"]
        latency = (time.monotonic() - start) * 1e3
        time.sleep(self._gap)
        details = usage.get("prompt_tokens_details") or {}
        return latency, details.get("cached_tokens")


def send(args) -> None:
    client = Client(args)
    with open(args.out, "w") as out:
        # Interleaved, so a slow drift of the machine reaches every case alike.
        for number in range(WARMUP + args.repeats):
            for (name, length, prefix), marker in zip(CASES, CASE_MARKERS):
                markers = [marker, ROUND_MARKERS[number % len(ROUND_MARKERS)]]
                for size in markers:
                    client.generate(client.window(size))
                prompt = client.window(length)
                if prefix:
                    client.generate(prompt[:prefix])
                latency, cached = client.generate(prompt)
                row = {
                    "case": name,
                    "warmup": number < WARMUP,
                    "markers": markers,
                    # Least tokens each pass after the markers computes.
                    "fresh": [prefix, length - prefix] if prefix else [length],
                    "latency_ms": latency,
                    "cached": cached,
                }
                out.write(json.dumps(row) + "\n")
        # A pass is logged once a later one starts.
        for _ in range(2):
            client.generate(client.window(CASE_MARKERS[0]))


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


def logged_marks(value):
    """Every marks object in a log export: plain lines, or JSON or JSON lines of any
    shape (Loki API, logcli, Grafana, container logs), however deeply nested."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from logged_marks(item)
    elif isinstance(value, str) and MARKS in value:
        try:
            nested = json.loads(value)
        except ValueError:
            # Marks hold no quotes or empty strings of their own, so a wrapper's
            # escaping (JSON inside a text line, or CSV) can be undone blindly.
            plain = value.replace('\\"', '"').replace('""', '"')
            for part in plain.split(MARKS)[1:]:
                try:
                    yield json.JSONDecoder().raw_decode(part)[0]
                except ValueError:
                    print("skipped a truncated marks line")
        else:
            yield from logged_marks(nested)


def read_passes(path: str) -> list:
    """{rank: marks} per pass, oldest first whatever order the export has."""
    with open(path, errors="replace") as file:
        text = file.read()
    try:
        logged = list(logged_marks(json.loads(text)))
    except ValueError:
        logged = [marks for line in text.splitlines() for marks in logged_marks(line)]
    # Overlapping exports repeat lines.
    unique = {(marks["rank"], marks["start"]): marks for marks in logged}
    passes = []
    for marks in sorted(unique.values(), key=lambda marks: marks["start"]):
        if (
            not passes
            or marks["rank"] in passes[-1]
            or marks["start"] - min(m["start"] for m in passes[-1].values())
            > SAME_PASS_SECONDS
        ):
            passes.append({})
        passes[-1][marks["rank"]] = marks
    # Smaller passes are health probes.
    return [p for p in passes if bucket_of(p) >= CASE_MARKERS[0]]


def bucket_of(timed_pass: dict) -> int:
    return next(iter(timed_pass.values()))["bucket"]


def fits(bucket: int, fresh: int) -> bool:
    """Whether a pass over ``fresh`` tokens, or up to a page more after a cache hit
    rounded down, uses this bucket. Buckets are at most 512 apart."""
    return fresh <= bucket <= (1024 if fresh <= 1024 else fresh + 512)


def match_passes(passes: list, requests: list, ceiling: int) -> list:
    """The pass of each request, or None where it ran eagerly or the log does not
    show exactly its markers and passes, on every rank, up to the next marker."""
    buckets = [bucket_of(timed) for timed in passes]
    ranks = max(map(len, passes), default=0)
    # Markers repeat after 8 rounds of at least 3 passes per case; a match half
    # that far ahead belongs to a later round.
    window = len(ROUND_MARKERS) * len(CASES) * 3 // 2
    matched = []
    position = 0
    for request in requests:
        markers = request["markers"]
        found = None
        for start in range(position, min(position + window, len(buckets))):
            body = start + len(markers)
            if buckets[start:body] != markers:
                continue
            end = body
            while end < len(buckets) and buckets[end] not in CASE_MARKERS:
                end += 1
            graphed = [size for size in request["fresh"] if size <= ceiling]
            if (
                request["fresh"][-1] <= ceiling
                and end - body == len(graphed)
                and all(map(fits, buckets[body:end], graphed))
                and len(passes[end - 1]) == ranks
            ):
                found = passes[end - 1]
            position = body
            break
        matched.append(found)
    return matched


def summarize(ranks: dict) -> dict:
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
            "pass start to device end": (end - timed["start"]) * 1e3,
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
    with open(args.requests) as file:
        requests = [json.loads(line) for line in file]
    matched = match_passes(read_passes(args.log), requests, args.ceiling)
    cases = defaultdict(list)
    for request, timed_pass in zip(requests, matched):
        if not request["warmup"]:
            cases[request["case"]].append((request, timed_pass))
    fit_results = []
    for name, rows in cases.items():
        results = [summarize(timed_pass) for _, timed_pass in rows if timed_pass]
        latency = median([request["latency_ms"] for request, _ in rows])
        cached = sorted({str(request["cached"]) for request, _ in rows})
        buckets = sorted({result["bucket"] for result in results})
        print(
            f"\n== {name}: matched {len(results)} of {len(rows)} requests, cached "
            f"tokens {', '.join(cached)}, buckets {buckets}, {latency} ms to the "
            "reply including the network"
        )
        if not results:
            print("no graph pass: eager above the ceiling, or missing from the log")
            continue
        print_case(name, results, args.detail)
        if name.startswith("cold"):
            fit_results += results
    print_fixed_cost(fit_results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    sender = commands.add_parser("send")
    sender.add_argument("--base-url", required=True)
    sender.add_argument("--model", default="default")
    sender.add_argument("--text", required=True)
    sender.add_argument("--tokenizer")
    sender.add_argument("--out", required=True)
    sender.add_argument("--repeats", type=int, default=20)
    sender.add_argument("--gap", type=float, default=0.2)
    sender.set_defaults(run=send)
    reporter = commands.add_parser("report")
    reporter.add_argument("--log", required=True)
    reporter.add_argument("--requests", required=True)
    reporter.add_argument("--ceiling", type=int, default=32768)
    reporter.add_argument("--detail", action="store_true")
    reporter.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
