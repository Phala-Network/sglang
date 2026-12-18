"""Interactive TP8 qualification. Keep request-level data in memory only."""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests
from prometheus_client.parser import text_string_to_metric_families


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
    totals = Counter()
    for family in text_string_to_metric_families(request("/metrics").text):
        for sample in family.samples:
            labels = sample.labels
            if sample.name == "sglang:cuda_graph_passes_total":
                totals[labels["mode"]] += sample.value
            elif sample.name == "sglang:k31_output_replays_total":
                totals[labels["batch"], labels["variant"]] += sample.value
    return totals


def check_replays(before, after, batch):
    variants = {"base": "nolora", "mixed": "lora", "adapter": "lora"}
    deltas = Counter(after)
    deltas.subtract(before)
    for key, delta in deltas.items():
        if isinstance(key, tuple):
            composition, variant = key
            require(delta >= 0, "replay counter reset")
            if delta and variant != "prefill":
                require(variant == variants[composition], "wrong decode variant")
    expected = [variants[batch]]
    if batch == "mixed":
        expected.append("prefill")
    for variant in expected:
        delta = deltas[batch, variant]
        print(json.dumps(dict(batch=batch, graph=variant, replays=delta)))
        require(delta > 0, "missing target replay")


def first_token_scores(model, endpoint, prompt):
    body = dict(model=model, temperature=0, cache_salt=uuid4().hex)
    path = "/v1/" + endpoint
    if endpoint == "completions":
        body.update(prompt=prompt, logprobs=5, max_tokens=1)
        choice = request(path, body).json()["choices"][0]
        return choice["logprobs"]["top_logprobs"][0]

    body.update(top_logprobs=5, chat_template_kwargs={"thinking": False})
    if endpoint == "responses":
        body.update(
            input=prompt,
            store=False,
            include=["message.output_text.logprobs"],
            max_output_tokens=1,
        )
        messages = request(path, body).json()["output"]
        rows = [
            row
            for m in messages
            if m["type"] == "message"
            for c in m["content"]
            for row in c["logprobs"]
        ]
    else:
        body.update(
            messages=[dict(role="user", content=prompt)], logprobs=True, max_tokens=1
        )
        rows = request(path, body).json()["choices"][0]["logprobs"]["content"]
    return {r["token"]: r["logprob"] for r in rows[0]["top_logprobs"]}


def endpoint(route, name):
    result = []
    for prompt in prompts[:16]:
        scores = first_token_scores(model_name(route), name, prompt)
        require(bool(scores), "missing endpoint scores")
        result.append({token: np.exp(lp) for token, lp in scores.items()})
    return result


def distribution_error(left, right):
    distances = [
        sum(abs(a.get(t, 0) - b.get(t, 0)) for t in a.keys() | b.keys())
        for a, b in zip(left, right, strict=True)
    ]
    return summarize(distances)


ENDPOINTS = ("completions", "chat/completions", "responses")


def reference_id(reference):
    identity = reference["identity"]
    config, weights = reference["config_sha256"], identity["adapter"]
    require(
        identity["mode"] == "lora"
        and all(re.fullmatch("[a-f0-9]{64}", d) for d in (config, weights)),
        "invalid reference identity",
    )
    payload = f"k31-output-v1:{config}:{weights}"
    return "\0" + hashlib.sha256(payload.encode()).hexdigest()[:32]


def validate_boot(info, boots, adapter, uid):
    states = info["internal_states"]
    require(
        info["tp_size"] == 8
        and info["speculative_algorithm"] == "DFLASH"
        and info["speculative_dflash_block_size"]
        == info["speculative_num_draft_tokens"]
        == 4
        and states
        and all(s["env_vars"]["SGLANG_RAGGED_VERIFY_MODE"] == "static" for s in states)
        and info["enable_hierarchical_cache"] is False
        and bool(info["enable_lora"]) == bool(adapter),
        "unexpected server configuration",
    )
    if adapter:
        (ref,) = info["lora_paths"]
        require(
            ref["lora_name"] == adapter and ref["lora_id"] == uid, "adapter mismatch"
        )
    startup = info["startup_time"]
    require(
        startup["scheduler_e2e"] > 0 and startup not in boots, "reused or invalid boot"
    )
    boots.append(startup)


def ready(label, boots, adapter, uid):
    input(f"Start {label} on the isolated node, then press Enter. ")
    request("/ready")
    validate_boot(request("/server_info").json(), boots, adapter, uid)


def model_name(adapter):
    return f"{args.model}:{args.adapter}" if adapter else args.model


def throughput(adapter, *, enabled=False):
    model = model_name(adapter)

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
    if enabled:
        check_replays(before, after, "adapter" if adapter else "base")
    tokens, latency = zip(*results)
    speed = sum(tokens) / elapsed
    print(
        json.dumps(
            dict(adapter=adapter, tokens_s=speed, p95_s=np.quantile(latency, 0.95))
        )
    )
    return speed


def generate(prompt, route, salt=None, start=0):
    body = dict(
        return_logprob=True,
        logprob_start_len=start,
        cache_salt=salt or uuid4().hex,
        sampling_params=dict(max_new_tokens=1, temperature=0, ignore_eos=True),
    )
    body["text" if isinstance(prompt, str) else "input_ids"] = prompt
    if route:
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
    return summarize([abs(a[1] - b[1]) for a, b in zip(left, right)])


def summarize(diff):
    require(np.isfinite(diff).all(), "nonfinite logprobs")
    return np.array([np.mean(diff), np.quantile(diff, 0.99)])


def sample(route):
    return [logprobs(generate(p, route)) for p in prompts[:16]]


COMPOSITIONS = ((16, 1), (7, 4), (16, 8), (16, 15))


def check_verify(meta):
    steps = meta["spec_verify_ct"]
    require(
        steps > 0 and meta["spec_num_proposed_drafts"] == 3 * steps,
        "invalid DFLASH verify",
    )


def mixed(enabled):
    rows = {False: [], True: []}
    for width, active in COMPOSITIONS:
        selected = [(i * 5 % width) < active for i in range(width)]
        body = dict(
            text=prompts[:width],
            return_logprob=True,
            logprob_start_len=0,
            cache_salt=[uuid4().hex for _ in selected],
            sampling_params=dict(max_new_tokens=9, temperature=0, ignore_eos=True),
        )
        if enabled:
            body["lora_path"] = [args.adapter if flag else None for flag in selected]
            before = counters()
        results = request("/generate", body).json()
        if enabled:
            check_replays(before, counters(), "mixed")
        for i, (route, response) in enumerate(zip(selected, results, strict=True)):
            meta = response["meta_info"]
            check_verify(meta)
            output = meta["output_token_logprobs"]
            require(len(output) == 9, "short verification")
            ids = [row[1] for row in meta["input_token_logprobs"] + output]
            decoded = [(token, lp) for lp, token, *_ in output[1:]]
            forced = logprobs(generate(ids, enabled and route))[-8:]
            rows[route].append(
                ((width, active), i, logprobs(meta), error(decoded, forced))
            )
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
    if tier == "cold":
        require(meta["cached_tokens"] == 0, "cross-identity cache hit")
    else:
        require(meta["cached_tokens"] >= 8192, "missing long radix/KDA hit")
    print(json.dumps(dict(tier=tier, cached=meta["cached_tokens"])))
    return logprobs(meta)


def measure(enabled):
    single = {route: sample(enabled and route) for route in (False, True)}
    groups = mixed(enabled)
    results = {}
    for route in (False, True):
        selected = enabled and route
        observations = groups[route]
        results[route] = dict(
            single=pooled(single[route]),
            directed=directed_scores(selected),
            mixed=pooled(row for _, _, row, _ in observations),
            aligned=pooled(single[route][i] for _, i, _, _ in observations),
            verify={
                shape: np.mean(
                    [e for group, _, _, e in observations if group == shape], axis=0
                )
                for shape in COMPOSITIONS
            },
            retry=cancel_and_retry(selected),
            first=single[route][0],
            **{name: endpoint(selected, name) for name in ENDPOINTS},
        )
    for first in (False, True):
        salt = uuid4().hex
        for route in (first, not first):
            key = salt if enabled else uuid4().hex
            for tier in ("cold", "warm"):
                results[route][tier, first] = cache_probe(enabled and route, key, tier)
    return results


def directed_scores(route):
    scores = []
    for probe in probes:
        ids, start = probe["input_ids"], probe["start"]
        suffix = logprobs(generate(ids, route, start=start - 1))[-(len(ids) - start) :]
        require([t for t, _ in suffix] == ids[start:], "forced suffix mismatch")
        scores.append((probe["sign"], np.mean([p for _, p in suffix])))
    return scores


def compare(stocks, candidates, reference):
    # Compare each operation to its own r7 repeats and restarts. Both logical
    # slots on stock run base with the same prompts and scheduling pattern.
    keys = ["single", "directed", *ENDPOINTS]
    keys.extend((tier, first) for tier in ("cold", "warm") for first in (False, True))
    for key in keys:
        metric = distribution_error if key in ENDPOINTS else error
        repeats = [metric(s[False][key], s[True][key]) for s in stocks]
        restarts = [metric(stocks[0][r][key], stocks[1][r][key]) for r in (False, True)]
        noise = np.maximum.reduce(repeats + restarts)
        for stock, candidate in zip(stocks, candidates, strict=True):
            base, adapter = (candidate[r][key] for r in (False, True))
            check(f"base {key}", metric(base, stock[False][key]), noise)
            if key == "directed":
                strength = np.mean(
                    [
                        sign * (a - b)
                        for (sign, a), (_, b) in zip(adapter, base, strict=True)
                    ]
                )
            else:
                strength = metric(adapter, base)[0]
            print(json.dumps(dict(case=str(key), effect=strength)))
            require(strength > 2 * noise[0], f"{key} weak or reversed adapter effect")
            if key == "single" or isinstance(key, tuple):
                expected = reference["single" if key == "single" else key[0]]
                check(f"adapter reference {key}", error(adapter, expected), noise)
        check(
            f"adapter restart {key}",
            metric(candidates[0][True][key], candidates[1][True][key]),
            noise,
        )

    for route in (False, True):
        left, right = [s[route] for s in stocks]
        label = "adapter" if route else "base"
        pairs = [("mixed", "aligned"), ("retry", "first")]
        pairs.extend((("warm", first), ("cold", first)) for first in (False, True))
        for candidate in candidates:
            row = candidate[route]
            for observed, control in pairs:
                matched = [error(s[observed], s[control]) for s in (left, right)]
                matched.append(error(left[observed], right[observed]))
                check(
                    f"{label} {observed}",
                    error(row[observed], row[control]),
                    np.maximum.reduce(matched),
                )
            for shape in COMPOSITIONS:
                check(
                    f"{label} {shape} verify",
                    row["verify"][shape],
                    np.maximum(left["verify"][shape], right["verify"][shape]),
                )


def main():
    require(
        len(prompts) >= 16 and all(isinstance(p, str) and p for p in prompts),
        "need at least 16 control strings",
    )
    require(
        probes
        and all(
            p["sign"] in (-1, 1)
            and 0 < p["start"] < len(p["input_ids"])
            and all(type(t) is int and t >= 0 for t in p["input_ids"])
            for p in probes
        ),
        "invalid direction probes",
    )
    reference = json.loads(args.reference.read_bytes())
    uid = reference_id(reference)
    receipt = json.loads(args.receipt.read_bytes())
    require(
        set(receipt) == {"source_commit", "source_tree", "manifest_sha256"},
        "expected an image verification receipt",
    )
    boots, stocks, candidates, speeds = [], [], [], []
    for pair in range(2):
        ready(f"fresh stock r7 #{pair + 1}", boots, None, uid)
        baseline = throughput(False)
        stocks.append(measure(False))
        ready(f"fresh enabled candidate #{pair + 1}", boots, args.adapter, uid)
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
        speeds.append(
            {route: throughput(route, enabled=True) / baseline for route in order}
        )
        before = counters()
        candidates.append(measure(True))
        require(
            counters()["prefill_cuda_graph"] > before["prefill_cuda_graph"],
            "missing prefill replay",
        )
    compare(stocks, candidates, reference)
    summary = {"adapter_sha256": reference["identity"]["adapter"], "boots": len(boots)}
    for route in (False, True):
        ratio = np.median([pair[route] for pair in speeds])
        print(json.dumps(dict(adapter=route, median_ratio=ratio)))
        require(ratio >= 0.95, "throughput gate")
        summary["adapter_ratio" if route else "base_ratio"] = ratio
    summary["automated_passed"] = True
    summary["operator_passed"] = False
    receipt["gpu"] = summary
    with args.record.open("x") as out:
        json.dump(receipt, out, indent=2)
        out.write("\n")
    print("Automated gates passed. Complete the operator checks in README.md.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    for name in ("controls", "reference", "receipt", "record"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        controls = json.loads(args.controls.read_bytes())
        prompts, probes = controls["control"], controls["direction"]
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
