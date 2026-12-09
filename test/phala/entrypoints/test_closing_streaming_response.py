"""SSE responses close their generators, and the generation behind them,
however streaming ends."""

import asyncio
import unittest
from unittest.mock import Mock

from sglang.srt.entrypoints.openai.protocol import CompletionRequest, ResponsesRequest
from sglang.srt.entrypoints.openai.serving_base import ClosingStreamingResponse
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.entrypoints.openai.serving_responses import (
    OpenAIServingResponses,
    _closing_events,
)

SCOPE_2_4 = {"type": "http", "asgi": {"spec_version": "2.4"}}


async def _never():
    await asyncio.Event().wait()


async def _fail_body(message):
    if message["type"] == "http.response.body":
        raise OSError("socket closed")


class TestClosingStreamingResponse(unittest.IsolatedAsyncioTestCase):
    async def test_send_failure_closes_events_then_generation(self):
        closed = []

        async def generation():
            try:
                yield "token"
            finally:
                await asyncio.sleep(0)
                closed.append("generation")

        source = generation()

        async def events():
            try:
                async for token in source:
                    yield token
            finally:
                await asyncio.sleep(0)
                closed.append("events")

        response = ClosingStreamingResponse(events(), generation=source)
        with self.assertRaises(Exception):
            await response(SCOPE_2_4, _never, _fail_body)
        self.assertEqual(closed, ["events", "generation"])

    async def test_disconnect_below_asgi_2_4_closes_events(self):
        closed = asyncio.Event()
        sending = asyncio.Event()

        async def events():
            try:
                yield "first"
            finally:
                await asyncio.sleep(0)
                closed.set()

        async def receive():
            await sending.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                sending.set()
                await asyncio.Event().wait()

        response = ClosingStreamingResponse(events())
        await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        self.assertTrue(closed.is_set())

    async def test_cancel_during_send_closes_events(self):
        closed = asyncio.Event()
        sending = asyncio.Event()

        async def events():
            try:
                yield "first"
            finally:
                await asyncio.sleep(0)
                closed.set()

        async def send(message):
            if message["type"] == "http.response.body":
                sending.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(
            ClosingStreamingResponse(events())(SCOPE_2_4, _never, send)
        )
        await sending.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())


class TestEndpointsCloseGeneration(unittest.IsolatedAsyncioTestCase):
    async def test_completions_send_failure_closes_the_stream(self):
        closed = asyncio.Event()

        async def stream(*_):
            try:
                yield "data: first\n\n"
                yield "data: second\n\n"
            finally:
                closed.set()

        serving = object.__new__(OpenAIServingCompletion)
        serving.tokenizer_manager = Mock()
        serving._generate_completion_stream = stream
        response = await serving._handle_streaming_request(
            Mock(), CompletionRequest(model="m", prompt="hi", stream=True), None
        )
        self.assertIsInstance(response, ClosingStreamingResponse)
        with self.assertRaises(Exception):
            await response(SCOPE_2_4, _never, _fail_body)
        self.assertTrue(closed.is_set())

    async def test_completions_header_failure_closes_the_started_stream(self):
        """The first chunk was read, but the body iterator never starts."""
        closed = asyncio.Event()

        async def stream(*_):
            try:
                yield "data: first\n\n"
                yield "data: second\n\n"
            finally:
                closed.set()

        async def send(_):
            raise OSError("header send failed")

        serving = object.__new__(OpenAIServingCompletion)
        serving.tokenizer_manager = Mock()
        serving._generate_completion_stream = stream
        response = await serving._handle_streaming_request(
            Mock(), CompletionRequest(model="m", prompt="hi", stream=True), None
        )
        with self.assertRaises(Exception):
            await response(SCOPE_2_4, _never, send)
        self.assertTrue(closed.is_set())

    async def test_responses_send_failure_closes_generation(self):
        serving = object.__new__(OpenAIServingResponses)
        serving.tool_call_parser = None
        request = ResponsesRequest(model="m", input="hello", stream=True, store=False)
        generation_closed = asyncio.Event()

        async def generation():
            try:
                yield "engine fixture"
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                generation_closed.set()

        source = generation()
        # Prime it, so its finally runs even though response.created is the
        # only event sent before the failure.
        await source.__anext__()
        events = serving.responses_stream_generator_non_harmony(
            request, None, source, "m", None, None, require_reasoning=False
        )
        sent = []

        async def send(message):
            if message["type"] == "http.response.body":
                sent.append(message["body"])
                raise OSError("socket closed after response.created")

        with self.assertRaises(Exception):
            await ClosingStreamingResponse(_closing_events(events, source))(
                SCOPE_2_4, _never, send
            )
        self.assertIn(b"event: response.created\n", sent[0])
        self.assertIsNone(events.ag_frame)
        self.assertTrue(generation_closed.is_set())


if __name__ == "__main__":
    unittest.main()
