"""The post-warmup freeze_gc waits for the HTTP listener."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests

from sglang.srt.entrypoints import http_server
from sglang.srt.runtime_context import get_context


class TestFreezeGcAfterWarmup(unittest.TestCase):
    def _run(self, outcomes):
        override = get_context().override_server_args(api_key="k", admin_api_key=None)
        override.install()
        self.addCleanup(override.restore)

        class Ok:
            def raise_for_status(self):
                pass

        class Unauthorized:
            def raise_for_status(self):
                raise requests.exceptions.HTTPError("401")

        responses = {"ok": Ok(), "401": Unauthorized()}

        def post(url, headers, **kwargs):
            self.assertEqual(headers["Authorization"], "Bearer k")
            outcome = outcomes.pop(0)
            if outcome == "refused":
                raise requests.exceptions.ConnectionError()
            if outcome == "tls":
                raise requests.exceptions.SSLError()
            return responses[outcome]

        server_args = SimpleNamespace(url=lambda: "http://127.0.0.1:30000")
        with (
            patch.object(http_server.requests, "post", side_effect=post) as mock_post,
            patch.object(http_server.time, "sleep"),
            patch.object(http_server, "ssl_verify_of", return_value=True),
            patch.object(http_server.logger, "warning") as warning,
        ):
            http_server._freeze_gc_after_server_warmup(server_args)
        if warning.called:
            self.assertIsInstance(
                warning.call_args.kwargs["exc_info"], requests.RequestException
            )
        return mock_post.call_count, warning.call_count

    def test_waits_for_the_listener_after_skipped_warmup(self):
        self.assertEqual(self._run(["refused", "refused", "ok"]), (3, 0))

    def test_gives_up_at_once_on_an_http_error(self):
        self.assertEqual(self._run(["401"]), (1, 1))

    def test_gives_up_at_once_on_a_tls_error(self):
        self.assertEqual(self._run(["tls"]), (1, 1))

    def test_gives_up_when_the_listener_never_comes(self):
        self.assertEqual(self._run(["refused"] * 120), (120, 1))


if __name__ == "__main__":
    unittest.main()
