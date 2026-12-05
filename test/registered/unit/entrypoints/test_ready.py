import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.entrypoints import http_server
from sglang.srt.managers.tokenizer_manager import ServerStatus, TokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _call_endpoint(
    handler,
    *,
    is_pause: bool = False,
    gracefully_exit: bool = False,
    server_status: ServerStatus = ServerStatus.Up,
):
    tokenizer_manager = TokenizerManager.__new__(TokenizerManager)
    tokenizer_manager.is_pause = is_pause
    tokenizer_manager.gracefully_exit = gracefully_exit
    tokenizer_manager.server_status = server_status

    prior_state = http_server.get_global_state()
    http_server.set_global_state(SimpleNamespace(tokenizer_manager=tokenizer_manager))
    try:
        return asyncio.run(handler())
    finally:
        http_server._global_state = prior_state


class TestReadyEndpoint(CustomTestCase):
    def call_ready(self, **state):
        return _call_endpoint(http_server.ready, **state)

    def test_ready_while_accepting_requests(self):
        self.assertEqual(self.call_ready().status_code, 200)

    def test_not_ready_while_paused(self):
        self.assertEqual(self.call_ready(is_pause=True).status_code, 503)

    def test_not_ready_while_starting(self):
        self.assertEqual(
            self.call_ready(server_status=ServerStatus.Starting).status_code, 503
        )

    def test_not_ready_while_unhealthy(self):
        self.assertEqual(
            self.call_ready(server_status=ServerStatus.UnHealthy).status_code, 503
        )

    def test_not_ready_while_gracefully_exiting(self):
        self.assertEqual(self.call_ready(gracefully_exit=True).status_code, 503)


class TestHealthProbeCleanup(unittest.IsolatedAsyncioTestCase):
    async def run_probe(
        self, *, heartbeat=False, completed=False, error=None, cancel=False
    ):
        manager = SimpleNamespace(
            gracefully_exit=False,
            server_status=ServerStatus.Up,
            is_generation=True,
            last_receive_tstamp=0.0,
            rid_to_state={"other": object()},
        )
        now = 100.0
        closed = asyncio.Event()
        probe_rid = None

        async def generate(obj, request):
            nonlocal probe_rid
            probe_rid = obj.rid
            manager.rid_to_state[probe_rid] = obj
            try:
                if error:
                    raise error
                if completed:
                    del manager.rid_to_state[probe_rid]
                    yield {}
                else:
                    await asyncio.Event().wait()
            finally:
                closed.set()

        async def tick(_):
            nonlocal now
            await asyncio.sleep(0)
            now += 1
            if heartbeat:
                manager.last_receive_tstamp = now
            if cancel:
                raise asyncio.CancelledError

        manager.generate_request = generate
        manager.abort_request = Mock(
            side_effect=lambda rid: self.assertIn(rid, manager.rid_to_state)
        )
        clock = Mock(wraps=time)
        clock.time.side_effect = lambda: now
        event_loop = Mock(wraps=asyncio)
        event_loop.sleep = tick
        request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
        with (
            patch.object(
                http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager)
            ),
            patch.object(
                http_server,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch.object(http_server, "HEALTH_CHECK_TIMEOUT", 1),
            patch.object(http_server, "asyncio", event_loop),
            patch.object(http_server, "time", clock),
        ):
            try:
                result = await http_server.health_generate(request)
                return result.status_code, manager.server_status
            finally:
                self.assertTrue(closed.is_set())
                self.assertEqual(set(manager.rid_to_state), {"other"})
                if completed:
                    manager.abort_request.assert_not_called()
                else:
                    manager.abort_request.assert_called_once_with(probe_rid)

    async def test_heartbeat_aborts_and_joins_pending_probe(self):
        self.assertEqual(await self.run_probe(heartbeat=True), (200, ServerStatus.Up))

    async def test_completed_probe_closed_without_cross_worker_abort(self):
        result = await self.run_probe(heartbeat=True, completed=True)
        self.assertEqual(result, (200, ServerStatus.Up))

    async def test_timeout_cleans_up_and_marks_unhealthy(self):
        self.assertEqual(await self.run_probe(), (503, ServerStatus.UnHealthy))

    async def test_handler_cancellation_joins_child(self):
        with self.assertRaises(asyncio.CancelledError):
            await self.run_probe(cancel=True)

    async def test_disconnected_probe_does_not_count_as_heartbeat(self):
        result = await self.run_probe(
            error=http_server.RequestDisconnected("probe closed")
        )
        self.assertEqual(result, (503, ServerStatus.UnHealthy))

    async def test_engine_error_surfaces_even_with_heartbeat(self):
        with self.assertRaisesRegex(ValueError, "engine failed"):
            await self.run_probe(heartbeat=True, error=ValueError("engine failed"))


class TestSageMakerPingEndpoint(CustomTestCase):
    def call_ping(self, **state):
        return _call_endpoint(http_server.sagemaker_health, **state)

    def test_ping_ok_with_empty_body_when_up(self):
        # SageMaker's container contract: HTTP 200 with an empty body.
        response = self.call_ping()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.body, b"")

    def test_ping_ok_while_paused(self):
        # Unlike /ready, pausing must not fail the health check and get the instance replaced.
        self.assertEqual(self.call_ping(is_pause=True).status_code, 200)

    def test_ping_unavailable_while_starting(self):
        """/ping must not report healthy before warmup finishes."""
        self.assertEqual(
            self.call_ping(server_status=ServerStatus.Starting).status_code, 503
        )

    def test_ping_unavailable_while_unhealthy(self):
        self.assertEqual(
            self.call_ping(server_status=ServerStatus.UnHealthy).status_code, 503
        )

    def test_ping_unavailable_while_gracefully_exiting(self):
        self.assertEqual(self.call_ping(gracefully_exit=True).status_code, 503)


if __name__ == "__main__":
    unittest.main(verbosity=2)
