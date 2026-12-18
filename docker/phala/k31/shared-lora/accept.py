"""Interactive TP8 qualification. Keep request-level data in memory only."""

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def request(path, payload=None, stream=False):
    headers = {}
    if os.getenv("SGLANG_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["SGLANG_API_KEY"]
    response = requests.request(
        "GET" if payload is None else "POST",
        args.url + path,
        json=payload,
        headers=headers,
        timeout=300,
        stream=stream,
    )
    response.raise_for_status()
    return response


def counters():
    lines = request("/metrics").text.splitlines()
    return {
        mode: sum(
            float(line.split("}")[1].split()[0])
            for line in lines
            if line.startswith("sglang:cuda_graph_passes_total{")
            and f'mode="{mode}"' in line
        )
        for mode in ("decode_cuda_graph", "decode_none", "prefill_cuda_graph")
    }


def replays():
    from prometheus_client.parser import text_string_to_metric_families

    totals = {}
    for family in text_string_to_metric_families(request("/metrics").text):
        for sample in family.samples:
            if sample.name == "sglang:k31_output_replays_total":
                key = sample.labels["batch"], sample.labels["variant"]
                totals[key] = totals.get(key, 0) + sample.value
    return totals


def require_replay(before, batch, variant):
    key = batch, variant
    delta = replays().get(key, 0) - before.get(key, 0)
    print(json.dumps(dict(batch=batch, graph=variant, replays=delta)))
    require(delta > 0, "missing target replay")


def endpoint(route, endpoint):
    # Compare first-token distributions, allowing different greedy winners.
    result = []
    for prompt in prompts[:16]:
        model = args.model + (":" + args.adapter if route else "")
        body = dict(model=model, temperature=0, cache_salt=uuid4().hex)
        if route == "reference":
            body["model"] = args.reference_model
            body["request_id" if endpoint == "responses" else "rid"] = (
                args.reference_prefix + uuid4().hex
            )
        if endpoint == "completions":
            body.update(prompt=prompt, logprobs=5, max_tokens=1)
        else:
            body.update(top_logprobs=5, chat_template_kwargs={"thinking": False})
            if endpoint == "responses":
                body.update(
                    input=prompt,
                    store=False,
                    include=["message.output_text.logprobs"],
                    max_output_tokens=1,
                )
            else:
                body.update(
                    messages=[dict(role="user", content=prompt)],
                    logprobs=True,
                    max_tokens=1,
                )
        reply = request("/v1/" + endpoint, body).json()
        if endpoint == "completions":
            scores = reply["choices"][0]["logprobs"]["top_logprobs"][0]
        else:
            if endpoint == "responses":
                rows = [
                    r
                    for m in reply["output"]
                    if m["type"] == "message"
                    for c in m["content"]
                    for r in c["logprobs"]
                ]
            else:
                rows = reply["choices"][0]["logprobs"]["content"]
            scores = {r["token"]: r["logprob"] for r in rows[0]["top_logprobs"]}
        require(bool(scores), "missing endpoint scores")
        result.append({token: np.exp(lp) for token, lp in scores.items()})
    return result


def distribution_error(left, right):
    distances = [
        sum(abs(a.get(t, 0) - b.get(t, 0)) for t in a.keys() | b.keys())
        for a, b in zip(left, right, strict=True)
    ]
    return np.array([np.mean(distances), np.quantile(distances, 0.99)])


ENDPOINTS = ("completions", "chat/completions", "responses")


def routing_probes(route):
    return {name: endpoint(route, name) for name in ENDPOINTS}


def ready(label):
    input(f"Start {label} on the isolated node, then press Enter. ")
    request("/ready")


def throughput(adapter):
    model = args.model + (":" + args.adapter if adapter else "")

    def chat(prompt):
        start = time.monotonic()
        body = dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            max_tokens=256,
            chat_template_kwargs=dict(thinking=True, thinking_effort="high"),
        )
        tokens = request("/v1/chat/completions", body).json()["usage"][
            "completion_tokens"
        ]
        require(tokens > 0, "empty completion")
        return tokens, time.monotonic() - start

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(chat, prompts[:16]))
        before = counters()
        start = time.monotonic()
        results = list(pool.map(chat, prompts))
        elapsed = time.monotonic() - start
    after = counters()
    require(
        after["decode_cuda_graph"] > before["decode_cuda_graph"]
        and after["decode_none"] == before["decode_none"],
        "decode fallback or missing replay",
    )
    tokens, latency = zip(*results)
    speed = sum(tokens) / elapsed
    print(
        json.dumps(
            dict(adapter=adapter, tokens_s=speed, p95_s=np.quantile(latency, 0.95))
        )
    )
    return speed


def generate(prompt, route, salt=None, start=0, count=1):
    body = dict(
        return_logprob=True,
        logprob_start_len=start,
        cache_salt=salt or uuid4().hex,
        sampling_params=dict(max_new_tokens=count, temperature=0, ignore_eos=True),
    )
    body["text" if isinstance(prompt, str) else "input_ids"] = prompt
    if route == "reference":
        # Only the external reference service needs its own request convention.
        body["rid"] = args.reference_prefix + uuid4().hex
    elif route:
        body["lora_path"] = args.adapter
    return request("/generate", body).json()["meta_info"]


def logprobs(meta):
    return [
        (token, lp) for lp, token, *_ in meta["input_token_logprobs"] if lp is not None
    ]


def error(left, right):
    require(
        len(left) == len(right) > 0 and all(a[0] == b[0] for a, b in zip(left, right)),
        "teacher-forced token mismatch",
    )
    diff = np.array([abs(a[1] - b[1]) for a, b in zip(left, right)])
    require(np.isfinite(diff).all(), "nonfinite logprobs")
    return np.array([diff.mean(), np.quantile(diff, 0.99)])


def sample(route):
    return [logprobs(generate(p, route)) for p in prompts[:16]]


def mixed(enabled):
    # Preserve the same logical slots on stock, even though both routes run base.
    rows = {False: [], True: []}
    for width, active in [(16, 1), (7, 4), (16, 8), (16, 15)]:

        def run(i):
            selected = (i * 5 % width) < active
            return i, selected, generate(prompts[i], enabled and selected, count=9)

        with ThreadPoolExecutor(width) as pool:
            results = list(pool.map(run, range(width)))
        for i, selected, meta in results:
            output = meta["output_token_logprobs"]
            require(len(output) == 9, "short verification")
            ids = [row[1] for row in meta["input_token_logprobs"] + output]
            decoded = [(token, lp) for lp, token, *_ in output[1:]]
            forced = logprobs(generate(ids, enabled and selected))[-8:]
            rows[selected].append((i, logprobs(meta), error(decoded, forced)))
    return rows


def pooled(samples):
    return [pair for row in samples for pair in row]


def check(label, observed, noise):
    print(
        json.dumps(
            dict(case=label, mae_p99=observed.tolist(), stock_noise=noise.tolist())
        )
    )
    require((observed <= 2 * noise).all(), label + " outside matched noise")


def cancel_and_retry(route):
    body = dict(
        text=prompts[0],
        stream=True,
        sampling_params=dict(max_new_tokens=256, ignore_eos=True),
    )
    if route:
        body["lora_path"] = args.adapter
    with request("/generate", body, stream=True) as response:
        require(
            any(line.startswith(b"data: {") for line in response.iter_lines()),
            "missing stream",
        )
    return logprobs(generate(prompts[0], route))


def cache_probe(route, salt, tier):
    # Keep the final suffix uncached and vary the identity while holding the salt fixed.
    meta = generate(list(range(1000, 10216)), route, salt, start=8960)
    hits = meta.get("cached_tokens_details") or {}
    if tier == "cold":
        require(meta["cached_tokens"] == 0, "cross-identity cache hit")
    else:
        require(hits.get(tier, 0) > 0, "missing " + tier + " hit")
    print(json.dumps(dict(tier=tier, cached=meta["cached_tokens"])))
    return logprobs(meta)


def measure(enabled):
    single = {route: sample(enabled and route) for route in (False, True)}
    before = replays() if enabled else None
    groups = mixed(enabled)
    if enabled:
        require_replay(before, "mixed", "lora")
        require_replay(before, "mixed", "prefill")
    results = {}
    for route in (False, True):
        selected = enabled and route
        observations = groups[route]
        results[route] = dict(
            single=pooled(single[route]),
            mixed=pooled(row for _, row, _ in observations),
            aligned=pooled(single[route][i] for i, _, _ in observations),
            verify=np.mean([e for _, _, e in observations], axis=0),
            retry=cancel_and_retry(selected),
            first=single[route][0],
            **routing_probes(selected),
        )
    for first in (False, True):
        salt = uuid4().hex
        for route in (first, not first):
            key = salt if enabled else uuid4().hex
            cold = cache_probe(enabled and route, key, "cold")
            warm = cache_probe(enabled and route, key, "device")
            results[route]["cold", first] = cold
            results[route]["warm", first] = warm
    return results


def check_route(label, observed, expected, alternative, noise, metric=error):
    distance = metric(observed, expected)
    check(label, distance, noise)
    require(
        metric(expected, alternative)[0] > 2 * noise[0]
        and distance[0] < metric(observed, alternative)[0],
        label + " routing ambiguous",
    )


def compare(stocks, candidates, reference, off):
    base = stocks[0][False]["single"]
    repeated = [error(s[False]["single"], s[True]["single"]) for s in stocks]
    noise = np.maximum.reduce(repeated + [error(base, stocks[1][False]["single"])])
    check("off", error(off, base), noise)
    for route in (False, True):
        left, right = [s[route] for s in stocks]
        label = "adapter" if route else "base"
        for stock, candidate in zip(stocks, candidates, strict=True):
            row = candidate[route]
            expected, other = (
                (reference, stock[route]) if route else (stock[route], reference)
            )
            check_route(
                label, row["single"], expected["single"], other["single"], noise
            )
            for observed, control in [("mixed", "aligned"), ("retry", "first")]:
                matched = [error(s[observed], s[control]) for s in (left, right)]
                matched.append(error(left[observed], right[observed]))
                check(
                    f"{label} {observed}",
                    error(row[observed], row[control]),
                    np.maximum.reduce(matched),
                )
            check(
                label + " verify",
                row["verify"],
                np.maximum(left["verify"], right["verify"]),
            )
            for tier in ("cold", "warm"):
                for first in (False, True):
                    key = tier, first
                    matched = [error(s[False][key], s[True][key]) for s in stocks]
                    matched.append(error(left[key], right[key]))
                    check_route(
                        f"{label} {tier}",
                        row[key],
                        expected[key],
                        other[key],
                        np.maximum.reduce(matched),
                    )
            for name in ENDPOINTS:
                matched = [
                    distribution_error(s[False][name], s[True][name]) for s in stocks
                ]
                matched.append(distribution_error(left[name], right[name]))
                check_route(
                    f"{label} {name}",
                    row[name],
                    expected[name],
                    other[name],
                    np.maximum.reduce(matched),
                    distribution_error,
                )


def tier_checks(reference):
    # Repeat each tier on independent stock boots. Never borrow another tier's noise.
    controls = []
    for i in range(2):
        salt = uuid4().hex
        ready(f"image4 tier control #{i+1} with empty local caches")
        cold = cache_probe(False, salt, "cold")
        input("Evict GPU pages to HiCache, then press Enter. ")
        host = cache_probe(False, salt, "host")
        ready("restarted image4 with the same Mooncake store")
        storage = cache_probe(False, salt, "storage")
        controls.append(dict(cold=cold, host=host, storage=storage))
    base = controls[-1]

    def tier(route, name):
        noise = error(controls[0][name], controls[1][name])
        expected, other = (reference, base[name]) if route else (base[name], reference)
        check_route(name, cache_probe(route, salt, name), expected, other, noise)

    ready("enabled candidate with the same Mooncake store")
    tier(True, "cold")
    tier(False, "storage")
    input("Evict GPU pages to HiCache, then press Enter. ")
    tier(True, "host")
    ready("restarted enabled candidate")
    tier(True, "storage")
    ready("replacement adapter under the same name")
    cache_probe(True, salt, "cold")
    ready("image4 rollback")
    tier(False, "storage")


def main():
    require(
        len(prompts) >= 16 and all(isinstance(p, str) and p for p in prompts),
        "need at least 16 control strings",
    )
    ready("reference in lora mode")
    identity = request("/phase2/identity").json()
    require(
        identity["mode"] == "lora" and identity["adapter"] == args.sha256,
        "reference artifact mismatch",
    )
    reference = dict(single=pooled(sample("reference")), **routing_probes("reference"))
    suffix = cache_probe("reference", uuid4().hex, "cold")
    for first in (False, True):
        for tier in ("warm", "cold"):
            reference[tier, first] = suffix
    stocks, candidates, speeds = [], [], []
    for pair in range(2):
        ready(f"fresh image4 #{pair+1}")
        baseline = throughput(False)
        stocks.append(measure(False))
        ready(f"fresh enabled candidate #{pair+1}")
        try:
            request(
                "/v1/chat/completions",
                dict(
                    model=args.model + ":missing-" + uuid4().hex,
                    messages=[dict(role="user", content=prompts[0])],
                    max_tokens=1,
                ),
            )
        except requests.HTTPError as exc:
            require(
                400 <= exc.response.status_code < 500, "wrong unknown adapter status"
            )
        else:
            raise RuntimeError("unknown adapter accepted")
        order = (False, True) if not pair else (True, False)
        ratios = {}
        for route in order:
            graph_before = replays()
            ratios[route] = throughput(route) / baseline
            require_replay(
                graph_before,
                "adapter" if route else "base",
                "lora" if route else "nolora",
            )
        speeds.append(ratios)
        before = counters()
        candidates.append(measure(True))
        require(
            counters()["prefill_cuda_graph"] > before["prefill_cuda_graph"],
            "missing prefill replay",
        )
    ready("candidate without LoRA")
    compare(stocks, candidates, reference, pooled(sample(False)))
    for route in (False, True):
        ratio = statistics.median(pair[route] for pair in speeds)
        print(json.dumps(dict(adapter=route, median_ratio=ratio)))
        require(ratio >= 0.95, "throughput gate")
    tier_checks(suffix)
    print("Automated gates passed. Complete the operator checks in README.md.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--reference-model", required=True)
    parser.add_argument("--reference-prefix", required=True)
    parser.add_argument("--controls", type=Path, required=True)
    args = parser.parse_args()
    try:
        prompts = json.loads(args.controls.read_bytes())["control"]
        main()
    except (
        requests.RequestException,
        KeyError,
        ValueError,
        OSError,
        IndexError,
        TypeError,
    ) as exc:
        raise SystemExit(f"Qualification failed ({type(exc).__name__})") from None
