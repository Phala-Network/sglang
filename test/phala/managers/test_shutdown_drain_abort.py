"""Past SGLANG_SHUTDOWN_DRAIN_TIMEOUT the requests still running are aborted, so
the HTTP servers exit and the schedulers get their ShutdownReq in bounded time."""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fastapi
import uvicorn

from sglang.srt.entrypoints import http_server
from sglang.srt.environ import envs
from sglang.srt.managers import tokenizer_manager as tm_module
from sglang.srt.managers.io_struct import GenerateReqInput, ShutdownReq
from sglang.srt.managers.pending_abort_table import PendingAbortTable
from sglang.srt.managers.tokenizer_manager import (
    ReqState,
    ServerStatus,
    TokenizerManager,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context

_TEST_DIR = Path(__file__).resolve().parent

# A tokenizer worker: a stand-in TokenizerManager wired as lifespan and
# auto_create_handle_loop wire the real one, and a request that streams until
# it is finished.
_WORKER_APP = textwrap.dedent(
    """
    import asyncio
    import json
    import signal
    import sys
    from unittest.mock import Mock

    sys.path.insert(0, {test_dir!r})
    from test_shutdown_drain_abort import _req_state, _stand_in_tm

    from sglang.srt.entrypoints import http_server
    from sglang.srt.managers import tokenizer_manager as tm_module


    async def stream(tm, rid, send):
        state = _req_state(rid, stream=True, dispatched=True)
        tm.rid_to_state[rid] = state
        await send({{"type": "http.response.start", "status": 200, "headers": []}})
        await send({{"type": "http.response.body", "body": b"started\\n", "more_body": True}})
        async for out in tm._stream_one_response(state.obj, state):
            line = json.dumps(out["meta_info"]["finish_reason"], default=int)
            await send({{"type": "http.response.body", "body": line.encode() + b"\\n", "more_body": True}})
        await send({{"type": "http.response.body", "body": b""}})


    tm = None


    async def app(scope, receive, send):
        global tm
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    tm = _stand_in_tm(Mock())
                    tm.tokenizer_ipc_name = "worker"
                    http_server._set_uvicorn_worker_stop_hook(tm)
                    loop = asyncio.get_running_loop()
                    handler = tm_module.SignalHandler(tm)
                    loop.add_signal_handler(signal.SIGTERM, handler.sigterm_handler)
                    tm.asyncio_tasks.add(
                        loop.create_task(
                            tm_module.print_exception_wrapper(tm.sigterm_watchdog)
                        )
                    )
                    await send({{"type": "lifespan.startup.complete"}})
                else:
                    await send({{"type": "lifespan.shutdown.complete"}})
                    return
        await stream(tm, scope["path"].strip("/"), send)
    """
)

_LAUNCHER = textwrap.dedent(
    """
    import sys
    import time
    from unittest.mock import patch

    if __name__ == "__main__":
        from sglang.srt.entrypoints import http_server

        class Router:
            def dispatch_to_scheduler(self, obj):
                print(f"DISPATCH {{type(obj).__name__}} {{time.monotonic()}}", flush=True)

        http_server._run_uvicorn_workers(
            "drain_app:app",
            host="127.0.0.1",
            port=int(sys.argv[1]),
            workers=2,
            timeout_worker_healthcheck=60,
            log_level="warning",
            **http_server._uvicorn_shutdown_options(),
        )
        with (
            patch.object(http_server, "wait_for_schedulers_to_exit"),
            patch.object(http_server, "kill_process_tree"),
        ):
            http_server._shutdown_schedulers_after_http_workers(
                router=Router(), subprocess_watchdog=None
            )
    """
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stand_in_tm(case):
    """A TokenizerManager without __init__: just what the shutdown path reads."""
    override = get_context().override_server_args(speculative_algorithm=None)
    override.install()
    case.addCleanup(override.restore)
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.server_args = Mock(weight_version="1")
    tm._config_updates = []
    tm.rid_to_state = {}
    tm.pending_aborts = PendingAbortTable()
    tm.encoder_dispatch_ready = {}
    tm.enable_metrics = False
    tm.enable_lora = False
    tm.incremental_streaming_output = False
    tm.skip_tokenizer_init = False
    tm._dispatch_to_scheduler = Mock()
    tm.request_logger = Mock()
    tm.request_metrics_exporter_manager = Mock(
        exporter_enabled=Mock(return_value=False)
    )
    tm._subprocess_watchdog = None
    tm.tokenizer_ipc_name = None
    tm.server_status = ServerStatus.Up
    tm.asyncio_tasks = set()
    tm.gracefully_exit = False
    return tm


def _req_state(rid, *, stream=False, dispatched=False):
    obj = Mock(
        spec=GenerateReqInput,
        rid=rid,
        stream=stream,
        return_logprob=False,
        return_routed_experts=False,
        return_sampling_mask=False,
        lora_path=None,
    )
    return ReqState(
        out_list=[],
        finished=False,
        event=asyncio.Event(),
        obj=obj,
        time_stats=APIServerReqTimeStats(),
        dispatched=dispatched,
    )


class TestAbortAtDrainDeadline(unittest.TestCase):
    def setUp(self):
        override = envs.SGLANG_SHUTDOWN_DRAIN_TIMEOUT.override(0)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)

    def test_stream_is_answered_503_and_the_server_exits(self):
        tm = _stand_in_tm(self)
        state = _req_state("running", stream=True, dispatched=True)
        tm.rid_to_state["running"] = state
        queued = _req_state("queued")
        tm.rid_to_state["queued"] = queued

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            async for out in tm._stream_one_response(state.obj, state):
                reason = out["meta_info"]["finish_reason"]
                body = f"{reason['type']} {int(reason['status_code'])}\n"
                await send(
                    {
                        "type": "http.response.body",
                        "body": body.encode(),
                        "more_body": True,
                    }
                )
            await send({"type": "http.response.body", "body": b""})

        port = _free_port()
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                lifespan="off",
                log_level="warning",
                **http_server._uvicorn_shutdown_options(),
            )
        )
        tm.set_server_stop_hook(lambda: setattr(server, "should_exit", True))

        async def drive():
            serving = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.01)
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            await writer.drain()
            await reader.readuntil(b"\r\n\r\n")

            tm.gracefully_exit = True
            started = time.monotonic()
            await asyncio.wait_for(tm.sigterm_watchdog(), timeout=10)
            await asyncio.wait_for(serving, timeout=10)
            elapsed = time.monotonic() - started
            body = await reader.read()
            writer.close()
            return body, elapsed

        with (
            patch.object(tm_module, "wait_for_schedulers_to_exit") as wait,
            patch.object(tm_module, "kill_process_tree"),
        ):
            body, elapsed = asyncio.run(drive())

        self.assertIn(b"abort 503", body)
        self.assertLess(elapsed, tm_module._SHUTDOWN_ABORT_FLUSH_SECS + 3)
        self.assertEqual(tm.rid_to_state, {"queued": queued})
        # Not dispatched: kept, so it is skipped and finished by its waiter.
        self.assertTrue(queued.abort_sent)
        self.assertIs(queued.abort_reason, tm_module._SHUTDOWN_ABORT_REASON)
        sent = [c.args[0] for c in tm._dispatch_to_scheduler.call_args_list]
        self.assertEqual(
            [(type(o).__name__, o.rid) for o in sent[:2]],
            [("AbortReq", "running"), ("AbortReq", "queued")],
        )
        self.assertIsInstance(sent[-1], ShutdownReq)
        wait.assert_called_once()

    def test_undispatched_and_new_requests_get_503(self):
        tm = _stand_in_tm(self)
        tm.auto_create_handle_loop = Mock()
        queued = _req_state("queued")
        tm.rid_to_state["queued"] = queued
        tm._abort_requests_for_shutdown()
        self.assertTrue(tm._skip_dispatch_if_aborted("queued"))

        async def wait_queued():
            async for _ in tm._wait_one_response(queued.obj, state=queued):
                pass

        async def new_request():
            async for _ in tm.generate_request(Mock(spec=GenerateReqInput)):
                pass

        for run in (wait_queued, new_request):
            with self.subTest(run.__name__):
                with self.assertRaises(fastapi.HTTPException) as cm:
                    asyncio.run(run())
                self.assertEqual(cm.exception.status_code, 503)
        self.assertEqual(tm.rid_to_state, {})

    def test_unbounded_drain_keeps_upstream_behavior(self):
        with envs.SGLANG_SHUTDOWN_DRAIN_TIMEOUT.override(-1):
            self.assertEqual(http_server._uvicorn_shutdown_options(), {})
        self.assertEqual(
            http_server._uvicorn_shutdown_options(),
            {"timeout_graceful_shutdown": http_server._UVICORN_GRACEFUL_SHUTDOWN_SECS},
        )


class TestMultiWorkerShutdownBound(unittest.TestCase):
    def test_launcher_sends_shutdown_req_within_the_bound(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            Path(tmp_dir, "drain_app.py").write_text(
                _WORKER_APP.format(test_dir=str(_TEST_DIR))
            )
            Path(tmp_dir, "launcher.py").write_text(_LAUNCHER.format())
            port = _free_port()
            env = dict(
                os.environ,
                SGLANG_SHUTDOWN_DRAIN_TIMEOUT="0",
                PYTHONPATH=os.pathsep.join(
                    [tmp_dir, str(Path(http_server.__file__).parents[3])]
                ),
            )
            proc = subprocess.Popen(
                [sys.executable, "launcher.py", str(port)],
                cwd=tmp_dir,
                env=env,
                stdout=subprocess.PIPE,
                start_new_session=True,
            )
            try:
                client = self._open_stream(proc, port)
                sigterm_at = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                out, _ = proc.communicate(timeout=60)
                body = client.recv(1 << 16)
                while chunk := client.recv(1 << 16):
                    body += chunk
                client.close()
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()

        self.assertEqual(proc.returncode, 0)
        self.assertIn(b'"status_code": 503', body)
        dispatched = [line.split() for line in out.decode().splitlines()]
        dispatched = [d for d in dispatched if d[:1] == ["DISPATCH"]]
        self.assertEqual([d[1] for d in dispatched], ["ShutdownReq"])
        # Watchdog poll (5) + drain (0) + flush + uvicorn's graceful bound,
        # plus process start-up slack on a loaded runner.
        bound = (
            5
            + tm_module._SHUTDOWN_ABORT_FLUSH_SECS
            + http_server._UVICORN_GRACEFUL_SHUTDOWN_SECS
            + 5
        )
        self.assertLess(float(dispatched[0][2]) - sigterm_at, bound)

    def _open_stream(self, proc, port):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                client = socket.create_connection(("127.0.0.1", port), timeout=2)
            except OSError:
                time.sleep(0.5)
                continue
            client.settimeout(60)
            client.sendall(b"GET /req HTTP/1.1\r\nHost: x\r\n\r\n")
            head = b""
            while b"started\n" not in head:
                chunk = client.recv(1 << 16)
                if not chunk:
                    self.fail(f"the stream closed before it started: {head!r}")
                head += chunk
            return client
        self.fail("the uvicorn workers did not start")


if __name__ == "__main__":
    unittest.main()
