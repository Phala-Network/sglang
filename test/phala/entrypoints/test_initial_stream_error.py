"""An SSE stream whose first event is an error answers with its HTTP status."""

import asyncio
import json
import unittest
from unittest.mock import Mock

from sglang.srt.entrypoints.openai.protocol import CompletionRequest
from sglang.srt.entrypoints.openai.serving_base import ClosingStreamingResponse
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion


def _error_event(**error):
    return f"data: {json.dumps({'error': error})}\n\n"


class TestInitialStreamError(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.serving = object.__new__(OpenAIServingCompletion)
        self.serving.tokenizer_manager = Mock()
        self.closed = []

    async def _respond(self, *chunks):
        async def stream(*_):
            try:
                for chunk in chunks:
                    yield chunk
                await asyncio.Event().wait()
            finally:
                self.closed.append(True)

        self.serving._generate_completion_stream = stream
        return await self.serving._handle_streaming_request(
            Mock(), CompletionRequest(model="m", prompt="hi", stream=True), None
        )

    async def test_initial_error_keeps_its_status(self):
        for status in (400, 422, 429, 500, 503):
            with self.subTest(status=status):
                self.closed.clear()
                response = await self._respond(
                    _error_event(
                        message="bad schema", type="SchemaError", param="s", code=status
                    )
                )
                self.assertEqual(response.status_code, status)
                body = json.loads(response.body)
                self.assertEqual(
                    (body["message"], body["type"], body["param"]),
                    ("bad schema", "SchemaError", "s"),
                )
                self.assertEqual(self.closed, [True])
        self.serving.tokenizer_manager.create_abort_task.assert_not_called()

    async def test_missing_code_is_400(self):
        response = await self._respond('data: {"error": {}}\n\n')
        self.assertEqual(response.status_code, 400)

    async def test_other_first_events_stream(self):
        for chunk in (
            "data: [DONE]\n\n",
            "data: []\n\n",
            'data: {"choices": []}\n\n',
            'data: {"error": "text"}\n\n',
            _error_event(code=200),
            _error_event(code="500"),
            _error_event(code=True),
            _error_event(code=600),
            b"data: bytes\n\n",
        ):
            with self.subTest(chunk=chunk):
                response = await self._respond(chunk)
                self.assertIsInstance(response, ClosingStreamingResponse)
                self.assertEqual(await response.body_iterator.__anext__(), chunk)
                await response.body_iterator.aclose()

    async def test_later_error_stays_in_the_stream(self):
        role = 'data: {"choices": []}\n\n'
        error = _error_event(message="late", code=500)
        response = await self._respond(role, error)
        self.assertIsInstance(response, ClosingStreamingResponse)
        self.assertEqual(
            [await response.body_iterator.__anext__() for _ in range(2)],
            [role, error],
        )
        await response.body_iterator.aclose()


if __name__ == "__main__":
    unittest.main()


class TestInitialStreamErrorChat(unittest.IsolatedAsyncioTestCase):
    """The same through the real chat stream: an abort with a status as the
    first engine output (e.g. a grammar that fails to compile)."""

    async def test_first_output_abort_keeps_its_status(self):
        from http import HTTPStatus

        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        closed = []

        async def generate_request(*_):
            try:
                yield {
                    "text": "",
                    "output_ids": [],
                    "meta_info": {
                        "id": "rid",
                        "prompt_tokens": 1,
                        "completion_tokens": 0,
                        "cached_tokens": 0,
                        "finish_reason": {
                            "type": "abort",
                            "status_code": HTTPStatus.BAD_REQUEST,
                            "message": "invalid grammar",
                        },
                    },
                }
                await asyncio.Event().wait()
            finally:
                closed.append(True)

        tm = Mock()
        tm.generate_request = generate_request
        tm.model_config = Mock(is_multimodal=False)
        tm.model_config.get_default_sampling_params.return_value = {}
        tm.model_config.hf_config = Mock(architectures=["LlamaForCausalLM"])
        tm.model_config.hf_config.to_dict.return_value = {}
        tm.tokenizer = Mock(chat_template=None)
        tm.served_model_name = "m"
        serving = OpenAIServingChat(tm, Mock())
        request = ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=True
        )
        response = await serving._handle_streaming_request(Mock(), request, None)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(response.body)["message"], "invalid grammar")
        self.assertEqual(closed, [True])
        tm.create_abort_task.assert_not_called()
