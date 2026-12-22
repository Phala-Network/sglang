"""The decoder replay gate must refuse evidence that does not prove anything.

Each case runs docker/phala/v1.0.1/replay_gate.py as an operator does, against a
small fake engine, or checks its expected cache hits on the real prefix cache.
"""

import contextlib
import importlib.util
import io
import json
import logging
import re
import runpy
import sys
import tempfile
import threading
import unittest
import zlib
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import yaml

from sglang.srt.environ import _registered_fields
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.core import UnifiedRadixCacheCoreFixtures
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture, match_prefix
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=100, stage="base-b", runner_config="1-gpu-small")

GATE = Path(__file__).parents[5] / "docker/phala/v1.0.1/replay_gate.py"
SWITCH = "enable_decoder_swa_bounded_replay"
ENVIRONMENT = {
    "SGLANG_ENABLE_LORA_DUAL_GRAPH": "1",
    "SGLANG_MAX_NEW_TOKENS_LIMIT": 262144,
    "HF_TOKEN": "private-f98cc5",
    "SGLANG_ADMIN_API_KEY": "${ADMIN_KEY:?required}",
}
EXPOSED = {
    "SGLANG_ENABLE_LORA_DUAL_GRAPH": "1",
    "SGLANG_MAX_NEW_TOKENS_LIMIT": "262144",
}
PROBLEMS = [" ".join(f"w{i}x{j}" for j in range(60)) for i in range(1319)]


def load_gate():
    spec = importlib.util.spec_from_file_location("replay_gate", GATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokens_of(text):
    return [zlib.crc32(word.encode()) % 50000 for word in text.split()]


class FakeEngine:
    """Answers deterministically, with a page cache and the real pass counters."""

    def __init__(
        self, replay, ceiling, fault=None, info=(), env=(), exposed=None, service=()
    ):
        self.replay, self.ceiling, self.fault = replay, ceiling, fault
        self.info, self.exposed = dict(info), exposed
        flag = "--enable" if replay else "--no-enable"
        command = ["--model-path", "/hub/m", f"{flag}-decoder-swa-bounded-replay"]
        command += ["--default-chat-template-kwargs", '{"thinking": true}']
        self.launch_command = " ".join(command)
        self.service = {
            "image": f"ghcr.io/x/sglang:r1@sha256:{'a' * 64}",
            "entrypoint": ["sh", "-ec", 'exec sglang serve "$$@"'],
            "command": command,
            "environment": {**ENVIRONMENT, **dict(env)},
            **dict(service),
        }
        self.cache, self.requests = {}, 0
        self.counters = dict(prefill_cuda_graph=0, prefill_none=0, prefill_compute=0)
        self.tools = {case[0]: case[1:] for case in load_gate().tool_cases()}
        self.lock = threading.Lock()

    def server_info(self):
        prefill = dict(backend="breakable", max_bs=self.ceiling)
        names = (
            "version model_path served_model_name tp_size ep_size max_prefill_tokens"
        )
        names += " max_running_requests context_length swa_prefix_tails lora_paths"
        names += (
            " mem_fraction_static lora_backend attention_backend moe_runner_backend"
        )
        names += " moe_a2a_backend boundary_reduction speculative_algorithm"
        names += " speculative_dspark_block_size"
        state = dict(
            last_gen_throughput=id(self),
            decode_cuda_graph_bs=[1, 64],
        )
        if self.exposed is not None:
            state["env_vars"] = self.exposed
        return {
            **dict.fromkeys(names.split(), "same"),
            SWITCH: self.replay,
            "launch_command": self.launch_command,
            "random_seed": id(self),
            "page_size": 256,
            "chunked_prefill_size": 32768,
            "engram_config": {"placement": "cpu_private"},
            "prefill_decode_interval": 4,
            "cuda_graph_config": {"prefill": prefill},
            "internal_states": [state],
            **self.info,
        }

    def metrics(self):
        family = {"prefill_compute": "realtime_tokens_total"}
        return "\n".join(
            f'sglang:{family.get(mode, "cuda_graph_passes_total")}{{mode="{mode}"}} {n}'
            for mode, n in self.counters.items()
        )

    def count_passes(self, tokens):
        self.counters["prefill_compute"] += tokens
        while tokens > 0:
            size = min(tokens, 32768)
            graph = size <= self.ceiling
            self.counters["prefill_cuda_graph" if graph else "prefill_none"] += 1
            tokens -= size

    def generate(self, body):
        ids, route, salt = body["input_ids"], body.get("lora_path"), body["cache_salt"]
        if not isinstance(ids[0], list):
            result, tokens = self.generate_one(body, ids, route, salt)
            self.count_passes(tokens)
            return result
        if self.fault == "swap":
            route = route[1::-1] * (len(route) // 2)
        rows = [self.generate_one(body, *row) for row in zip(ids, route, salt)]
        sizes = [tokens for _, tokens in rows]
        for size in sizes if self.fault == "split" else [sum(sizes)]:
            self.count_passes(size)
        return [result for result, _ in rows]

    def generate_one(self, body, ids, route, salt):
        self.requests += 1
        count, start = (
            body["sampling_params"]["max_new_tokens"],
            body.get("logprob_start_len"),
        )
        limit = len(ids) - (128 if self.replay else 1)
        if start is not None:
            limit = 0 if self.replay else min(limit, start)
        cached = self.cache.setdefault((salt, route), [])
        tips = [(len(seen) // 256 * 256, seen) for seen in cached]
        hit = max((n for n, s in tips if n <= limit and s[:n] == ids[:n]), default=0)
        seed = zlib.crc32(json.dumps([route, ids]).encode())
        chosen = [(seed + 7 * i) % 5000 for i in range(count)]
        noise = 0.01 * (self.requests % 2)
        cached.append(ids + chosen[:-1])
        meta = dict(
            prompt_tokens=len(ids),
            cached_tokens=hit + 256 if hit and self.fault == "extra hit" else hit,
            output_token_logprobs=[[-0.1 - noise, t, None] for t in chosen],
            output_top_logprobs=[
                [[-0.1 - noise, t, None], [-9.0, t + 5000, None]] for t in chosen
            ],
        )
        if start is not None:
            rows = [[-1.0 - noise, t, None] for t in ids[start:]]
            rows[0][0] = None
            if self.fault == "one bad row" and self.requests % 2:
                rows[40][0] = -51.0
            if self.fault == "null row":
                rows[40][0] = None
            if self.fault == "short rows":
                rows.pop()
            meta["input_token_logprobs"] = rows
        return dict(meta_info=meta), len(ids) - hit

    def tokenize(self, body):
        text = body.get("prompt") or body["messages"][0]["content"]
        return {"tokens": tokens_of(text)}

    def chat(self, body):
        text = body["messages"][0]["content"]
        message, finish = dict(content=f"Answer {zlib.crc32(text.encode())}"), "stop"
        asked = re.search(r"What is the access code for (\w+)\?", text)
        if asked:
            code = re.search(rf"access code for {asked[1]} is (\d+)", text)
            message["content"] = code[1] if code else "none"
        if "tools" in body:
            name, arguments = self.tools[text.split("\n\n")[0]]
            call = dict(function=dict(name=name, arguments=json.dumps(arguments)))
            message["tool_calls"], finish = [call], "tool_calls"
        return {"choices": [dict(message=message, finish_reason=finish)]}

    def handler(engine):
        class Handler(BaseHTTPRequestHandler):
            def reply(self, content):
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                if self.path == "/metrics":
                    return self.reply(engine.metrics().encode())
                self.reply(json.dumps(engine.server_info()).encode())

            def do_POST(self):
                size = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(size))
                routes = {
                    "/generate": engine.generate,
                    "/tokenize": engine.tokenize,
                    "/v1/chat/completions": engine.chat,
                }
                with engine.lock:
                    answer = routes[self.path](body)
                self.reply(json.dumps(answer).encode())

            def log_message(self, *_):
                pass

        return Handler


class Server(ThreadingHTTPServer):
    # The gate opens 32 connections at once; the default backlog of 5 resets some.
    request_queue_size = 128


def fake_sgl_eval():
    """sgl-eval is not in the image; every answer is scored correct."""

    def main(argv):
        out = Path(argv[argv.index("--out-dir") + 1], "sgl_eval_gsm8k_0")
        out.mkdir()
        rows = [
            dict(id=i, symbolic_correct=True, finish_reason="stop")
            for i in range(len(PROBLEMS))
        ]
        (out / "output-rs0.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return 0

    examples = [SimpleNamespace(inputs={"problem": p}) for p in PROBLEMS]
    modules = {
        name: ModuleType(name)
        for name in (
            "sgl_eval",
            "sgl_eval.cli",
            "sgl_eval.evals",
            "sgl_eval.evals._loader",
        )
    }
    modules["sgl_eval.cli"].main = main
    modules["sgl_eval.evals._loader"].load_via_prepare = lambda *_: lambda _: examples
    return modules


def run_gate(*argv):
    """Exit message (None on success) and standard output of the gate."""
    out = io.StringIO()
    try:
        with (
            patch.object(sys, "argv", [str(GATE), *map(str, argv)]),
            patch.dict(sys.modules, fake_sgl_eval()),
            contextlib.redirect_stdout(out),
        ):
            runpy.run_path(str(GATE), run_name="__main__")
    except SystemExit as exc:
        return exc.code, out.getvalue()
    finally:
        logging.disable(logging.NOTSET)
    return None, out.getvalue()


class TestReplayGateRefusals(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.off = cls.record(FakeEngine(False, 32768))
        cls.on = cls.record(FakeEngine(True, 32768))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def collect(cls, engine):
        server = Server(("127.0.0.1", 0), engine.handler())
        threading.Thread(target=server.serve_forever, daemon=True).start()
        out = Path(tempfile.mkdtemp(dir=cls.directory.name), "run.json")
        compose = out.with_name("compose.yaml")
        services = {"proxy": {"image": "proxy"}, "engine": engine.service}
        compose.write_text(yaml.safe_dump({"services": services}))
        url = f"http://127.0.0.1:{server.server_port}"
        argv = ["collect", "--url", url, "--model", "m", "--ceiling", engine.ceiling]
        argv += ["--replay", "on" if engine.replay else "off", "--out", out]
        try:
            return *run_gate(*argv, "--compose", compose), out
        finally:
            server.shutdown()
            server.server_close()

    @classmethod
    def record(cls, engine):
        error, _, out = cls.collect(engine)
        assert error is None, error
        return out

    def assert_refused(self, engine, reason):
        """Collect must fail, or compare with the run in its place, for a reason."""
        error, lines, out = self.collect(engine)
        if error is None:
            runs = (self.off, self.off, out) if engine.replay else (out, out, self.on)
            error, lines = run_gate("compare", *runs)
        self.assertIsNotNone(error)
        self.assertIn(reason, f"{lines}\n{error}")

    def test_complete_equal_runs_pass(self):
        self.assertIsNone(run_gate("compare", self.off, self.off, self.on)[0])
        # Above an 8192 ceiling the large mixed batches run eagerly.
        off = self.record(FakeEngine(False, 8192))
        on = self.record(FakeEngine(True, 8192))
        self.assertIsNone(run_gate("compare", off, off, on)[0])

    def test_one_wrong_or_missing_prompt_logprob_fails(self):
        """A 50-nat error on one of 261 tokens averages to 0.2 nats."""
        for fault, reason in (
            ("one bad row", "FAIL  base prompt error"),
            ("null row", "incomplete prompt logprobs"),
            ("short rows", "incomplete prompt logprobs"),
        ):
            with self.subTest(fault):
                self.assert_refused(FakeEngine(True, 32768, fault), reason)

    def test_mixed_rows_must_share_one_prefill_pass(self):
        """Rows served one by one cannot show how a mixed batch gathers its slots."""
        for fault, reason in (
            ("split", "did not run as one prefill pass"),
            ("swap", "FAIL  large mixed swaps"),
        ):
            with self.subTest(fault):
                self.assert_refused(FakeEngine(True, 32768, fault), reason)

    def test_absent_cases_fail_even_when_absent_everywhere(self):
        for size in (0, 1):
            runs = []
            for path in (self.off, self.off, self.on):
                run = json.loads(path.read_text())
                kept = list(run["reuse"])[: -1 if size else 0]
                if isinstance(run["reuse"], dict):
                    kept = {name: run["reuse"][name] for name in kept}
                runs.append(Path(tempfile.mkdtemp(dir=self.directory.name), "run.json"))
                runs[-1].write_text(json.dumps(run | {"reuse": kept}))
            with self.subTest("one missing" if size else "none recorded"):
                self.assertIn(
                    "missing required cases", run_gate("compare", *runs)[0] or ""
                )

    def test_longer_hits_than_expected_fail_with_replay_off(self):
        self.assert_refused(
            FakeEngine(False, 32768, "extra hit"),
            "FAIL  reuse with replay off: base, cached 512",
        )

    def test_every_other_execution_setting_must_match(self):
        for name, change in (
            ("engram_config", dict(info={"engram_config": {"placement": "other"}})),
            ("prefill_decode_interval", dict(info={"prefill_decode_interval": 1})),
            ("added_later", dict(info={"added_later": 1})),
            ("compose env SGLANG_X", dict(env={"SGLANG_X": "0"})),
            ("compose image", dict(service={"image": f"x@sha256:{'b' * 64}"})),
            ("compose entrypoint", dict(service={"entrypoint": ["sh", "-c", "x"]})),
        ):
            with self.subTest(name):
                self.assert_refused(
                    FakeEngine(True, 32768, **change), f"FAIL  setting differs: {name}"
                )

    def test_compose_must_fix_the_environment_of_the_running_server(self):
        other = ["--model-path", "/hub/other"]
        name = "SGLANG_ENABLE_LORA_DUAL_GRAPH"
        cannot = "FAIL  compose variable cannot be compared: "
        differs = "FAIL  the server's value differs from the compose file: "
        for reason, change in (
            ("launch command", dict(service={"command": other})),
            ("no digest", dict(service={"image": "x/sglang:r1"})),
            ("another file", dict(service={"env_file": "x.env"})),
            ("outside ENV_PREFIXES", dict(env={"UNLISTED": "1"})),
            (cannot + "SGLANG_X", dict(env={"SGLANG_X": "${X:-1}"})),
            (cannot + "SGLANG_X", dict(env={"SGLANG_X": "$X"})),
            (cannot + "SGLANG_X", dict(env={"SGLANG_X": None})),
            (cannot + "SGLANG_X", dict(env={"SGLANG_X": "https://u:p@host"})),
            (cannot + "HF_X", dict(service={"environment": ["HF_X"]})),
            (differs + name, dict(exposed=EXPOSED | {name: "0"})),
            (differs + "SGLANG_X", dict(env={"SGLANG_X": "1"}, exposed=EXPOSED)),
        ):
            with self.subTest(reason, change=change):
                self.assert_refused(FakeEngine(True, 32768, **change), reason)

    def test_exposed_environment_may_agree_with_the_compose_file(self):
        self.record(FakeEngine(True, 32768, exposed=EXPOSED))

    def test_secret_values_stay_out_of_records_and_output(self):
        """The runs above carry a token value and a deploy-time placeholder."""
        output = run_gate("compare", self.off, self.off, self.on)[1]
        for text in (output, self.off.read_text(), self.on.read_text()):
            self.assertNotIn("private-f98cc5", text)
            self.assertNotIn("ADMIN_KEY:", text)
        for name in ("HF_TOKEN", "SGLANG_ADMIN_API_KEY"):
            self.assertIn(
                f"info  value withheld, not compared: compose env {name}", output
            )

    def test_only_secret_engine_variables_are_withheld(self):
        """A switch whose name looks like a secret would never be compared."""
        withheld = load_gate().SECRET_NAME.search
        fields = list(_registered_fields())
        self.assertEqual(
            {field.name for field in fields if withheld(field.name)},
            {field.name for field in fields if field.secret},
        )


class TestReplayGateExpectedHits(UnifiedRadixCacheCoreFixtures, CustomTestCase):
    cfg = CacheConfig(
        page_size=256,
        components=(ComponentType.FULL, ComponentType.SWA),
        sliding_window_size=128,
        kv_size=8192,
        max_context_len=4096,
    )

    def fill(self, cache, allocator, pool, ids, prompt_len):
        """Prefill and finish one request, retiring its window once per token."""
        req, _ = self._make_inflight_req(cache, allocator, pool, ids, allocated=True)
        req.extend_end = req.kv.kv_committed_len = prompt_len
        checkpoint_kv_cache(req, cache)
        for end in range(prompt_len, len(ids) + 1):
            retire_window(req, end, cache)
        req.extend_end = req.kv.kv_committed_len = len(ids)
        req.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(req, cache, checkpoint=True)

    def test_expected_hits_come_from_the_prefix_cache(self):
        gate = load_gate()
        text, other = list(range(2000)), list(range(5000, 9000))
        # A small chunk stands in for 32768; both exceed every shared prefix.
        cases = gate.boundary_cases(text, other, 2048)
        turn = text[:700] + other[1000:1299]
        cases["second turn"] = [turn], turn + other[:139]
        self.assertEqual(cases.keys(), gate.HITS.keys())
        for replay in (False, True):
            cfg = replace(self.cfg, decoder_swa_bounded_replay=replay)
            for name, (fills, probe) in cases.items():
                with self.subTest(name, replay=replay):
                    cache, allocator, pool = build_fixture(cfg)
                    for ids in fills:
                        prompt = 700 if name == "second turn" else len(ids)
                        self.fill(cache, allocator, pool, ids, prompt)
                    # The two limits every request's key gets before matching.
                    tail = cache.window_reprefill_tail_tokens()
                    limit = min(len(probe) - 1, len(probe) - tail)
                    if name == "prompt logprobs":
                        limit = 0 if replay else gate.PROMPT_START
                    hit = match_prefix(cache, probe[:limit]).device_prefix_len
                    self.assertEqual(hit, gate.HITS[name][replay])


if __name__ == "__main__":
    unittest.main()
