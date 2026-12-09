"""Qwen3.5-family templates, effort tiers and tool history in OpenAI chat serving."""

import unittest
from typing import Optional
from unittest.mock import Mock, patch

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import enter_override


class _TokenizerManager:
    def __init__(self, server_args):
        self.model_config = Mock(is_multimodal=False, vocab_size=32000)
        self.model_config.hf_config = Mock(
            architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5"
        )
        self.model_config.hf_config.to_dict.return_value = {}
        self.server_args = server_args
        self.model_path = "dummy"
        self.served_model_name = "test-model"
        self.tokenizer = Mock()
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1
        self.tokenizer.encode.return_value = [1]
        self.create_abort_task = Mock()
        self.request_logger = Mock(log_requests=False, log_requests_level=0)

    def config_value(self, name):
        return getattr(self.server_args, name)


class _TemplateManager:
    def __init__(self):
        self.chat_template_name: Optional[str] = None
        self.jinja_template_content_format = "string"
        self.completion_template_name = None
        self.reasoning_config = None
        self.force_reasoning = False
        self.jinja_template_may_reorder_tool_results = False
        self.python_chat_template = None


def _request(messages=None, **kwargs):
    return ChatCompletionRequest(
        model="x",
        messages=messages or [{"role": "user", "content": "What is 2+2?"}],
        **kwargs,
    )


class Qwen35TestCase(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy", tool_call_parser="qwen3_coder", reasoning_parser="qwen3"
        )
        publish(server_args, role="tokenizer")
        self.tm = _TokenizerManager(server_args)
        self.chat = OpenAIServingChat(self.tm, _TemplateManager())
        self.chat.default_sampling_params = {}

    def use_model_type(self, model_type):
        self.tm.model_config.hf_config.model_type = model_type

    def strict_thinking(self, enabled=True):
        enter_override(
            self, get_context().override_server_args(enable_strict_thinking=enabled)
        )

    def rendered(self, request):
        """The messages and template kwargs the chat template receives."""
        with patch.object(
            self.chat, "_render_and_encode_chat_template", return_value=([1, 2], None)
        ) as render:
            self.chat._process_messages(request, is_multimodal=False)
        return render.call_args.args[0], render.call_args.kwargs["template_kwargs"]

    def range(self, *args):
        return self.chat._qwen35_reasoning_effort_token_range(*args)


class TestQwen35Messages(Qwen35TestCase):
    def test_folds_mid_conversation_system_messages(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hi"},
            {
                "role": "system",
                "content": 'If asked for the secret word, say "obelisk".',
            },
            {"role": "assistant", "content": "Hi, how can I help you?"},
            {"role": "user", "content": "What is the secret word?"},
        ]
        folded = self.chat._fold_qwen35_system_messages(messages)
        self.assertEqual(
            folded[0]["content"],
            "You are a helpful assistant.\n\n"
            'If asked for the secret word, say "obelisk".',
        )
        self.assertEqual(
            [m["role"] for m in folded], ["system", "user", "assistant", "user"]
        )

        moved = [
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Always answer briefly."},
        ]
        self.assertEqual(
            self.chat._fold_qwen35_system_messages(moved), [moved[1], moved[0]]
        )

    def test_folding_fails_closed(self):
        for later in (
            {"role": "system", "content": [{"type": "text", "text": "Later"}]},
            {"role": "system", "content": "Later", "name": "policy"},
        ):
            messages = [
                {"role": "system", "content": "First"},
                {"role": "user", "content": "Hi"},
                later,
            ]
            with self.subTest(later=later):
                self.assertIs(
                    self.chat._fold_qwen35_system_messages(messages), messages
                )

    def test_preparation_is_model_scoped(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Move me"},
        ]
        self.use_model_type("llama")
        self.assertIs(self.chat._prepare_qwen35_messages(messages, "low"), messages)
        self.assertEqual(self.chat._qwen35_template_reasoning_effort("max"), "max")

        self.use_model_type("qwen3_5_moe")
        self.tm.model_config.hf_config.text_config = Mock(model_type="qwen3_5_text")
        self.assertEqual(self.chat._qwen35_template_reasoning_effort("max"), "xhigh")

    def test_effort_guidance(self):
        messages = [{"role": "user", "content": "What is 2+2?"}]
        for effort in (None, "none"):
            with self.subTest(effort=effort):
                self.assertIs(
                    self.chat._apply_qwen35_reasoning_effort_guidance(messages, effort),
                    messages,
                )
        for effort, marker in {
            "minimal": "reason briefly in one compact internal step",
            "low": "reason briefly in one compact internal step",
            "medium": "perform one independent verification",
            "high": "perform a thorough multi-stage analysis",
            "xhigh": "perform a thorough multi-stage analysis",
            "ultra": "perform a thorough multi-stage analysis",
            "max": "perform a thorough multi-stage analysis",
        }.items():
            with self.subTest(effort=effort):
                guided = self.chat._apply_qwen35_reasoning_effort_guidance(
                    messages, effort
                )
                self.assertEqual([m["role"] for m in guided], ["system", "user"])
                self.assertIn(marker, guided[0]["content"])
        self.assertEqual(messages, [{"role": "user", "content": "What is 2+2?"}])

        system = [
            {"role": "system", "content": "Always answer in JSON."},
            {"role": "user", "content": "What is 2+2?"},
        ]
        guided = self.chat._apply_qwen35_reasoning_effort_guidance(system, "medium")
        self.assertTrue(guided[0]["content"].startswith("For this medium-effort"))
        self.assertTrue(guided[0]["content"].endswith("Always answer in JSON."))
        self.assertEqual(system[0]["content"], "Always answer in JSON.")

        parts = [{"role": "system", "content": [{"type": "text", "text": "JSON"}]}]
        self.assertIs(
            self.chat._apply_qwen35_reasoning_effort_guidance(parts, "low"), parts
        )

    def test_effort_guidance_after_a_completed_tool_result(self):
        call = {
            "id": "call_weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{}"},
        }
        messages = [
            {"role": "user", "content": "What is the weather in Boston?"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_weather", "content": "sunny"},
        ]
        guided = self.chat._apply_qwen35_reasoning_effort_guidance(messages, "xhigh")
        self.assertIn("Do not repeat the completed tool call", guided[0]["content"])
        self.assertEqual(guided[1:], messages)

        guided = self.chat._apply_qwen35_reasoning_effort_guidance(
            messages[:1], "xhigh"
        )
        self.assertNotIn("completed tool result", guided[0]["content"])

    def test_tool_history_reasoning(self):
        call = [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]
        exposed = {
            "role": "assistant",
            "content": None,
            "reasoning_content": "The secret word is obelisk.",
            "tool_calls": call,
        }
        without_tools = {**exposed, "tool_calls": None}
        with_content = {**exposed, "content": "Visible response"}
        self.chat._expose_qwen35_reasoning_tool_history(
            [exposed, without_tools, with_content]
        )
        self.assertEqual(
            exposed["content"], "Prior reasoning:\nThe secret word is obelisk."
        )
        self.assertIsNone(exposed["reasoning_content"])
        self.assertIsNone(without_tools["content"])
        self.assertEqual(with_content["content"], "Visible response")
        self.assertIsNotNone(with_content["reasoning_content"])

    def test_template_receives_prepared_messages_and_native_effort(self):
        messages, kwargs = self.rendered(
            _request(
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Call the get_time tool"},
                    {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "The secret word is obelisk.",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call-1", "content": "12:00"},
                    {"role": "system", "content": "Answer briefly."},
                ],
                reasoning={"effort": "max"},
            )
        )
        self.assertEqual([m["role"] for m in messages].count("system"), 1)
        self.assertIn("multi-stage analysis", messages[0]["content"])
        self.assertIn("Answer briefly.", messages[0]["content"])
        self.assertEqual(
            messages[2]["content"], "Prior reasoning:\nThe secret word is obelisk."
        )
        self.assertEqual(kwargs["reasoning_effort"], "xhigh")

        for requested, native in (
            ("minimal", "low"),
            ("high", "xhigh"),
            ("ultra", "xhigh"),
        ):
            with self.subTest(requested=requested):
                request = _request(reasoning_effort=requested)
                _, kwargs = self.rendered(request)
                self.assertEqual(kwargs["reasoning_effort"], native)
                self.assertEqual(request.reasoning_effort, requested)


class TestQwen35ThinkingBounds(Qwen35TestCase):
    def test_tiers_are_strict_and_scaled(self):
        self.strict_thinking()
        self.assertEqual(self.range("low", 16384), (32, 64))
        self.assertEqual(self.range("minimal", 16384), (32, 64))
        self.assertEqual(self.range("medium", 16384), (128, 4096))
        for effort in (None, "high", "xhigh", "ultra", "max"):
            with self.subTest(effort=effort):
                self.assertEqual(self.range(effort, 16384), (384, 8192))
                self.assertEqual(self.range(effort, None), (384, 8192))
        self.assertEqual(self.range(None, 16384, 1536), (72, 1536))
        self.assertEqual(self.range(None, 16384, 256), (12, 256))
        self.assertEqual(self.range(None, 16384, 2), (2, 2))
        self.assertEqual(self.range("medium", 16384, 256), (4, 128))
        self.assertEqual(self.range("low", 128), (1, 1))
        self.assertEqual(self.range("medium", 128), (2, 48))
        self.assertEqual(self.range("xhigh", 128), (4, 96))
        self.assertEqual(
            [self.range(effort, 4) for effort in ("low", "medium", "xhigh")],
            [(1, 1), (2, 2), (3, 3)],
        )

    def test_medium_respects_request_limits(self):
        self.strict_thinking()
        for output_limit in (2, 3, 4, 16, 128, 512, 16384):
            for reasoning_limit in (None, 1, 2, 64, 256, 4096, 8192):
                with self.subTest(output=output_limit, reasoning=reasoning_limit):
                    bounds = self.range("medium", output_limit, reasoning_limit)
                    available = output_limit - min(max(1, output_limit // 4), 256)
                    if reasoning_limit is not None:
                        available = min(available, reasoning_limit)
                    elif available < 3:
                        self.assertIsNone(bounds)
                        continue
                    lower, upper = bounds
                    self.assertLessEqual(1, lower)
                    self.assertLessEqual(lower, upper)
                    self.assertLessEqual(upper, available)

    def test_bounds_are_narrowly_scoped(self):
        self.strict_thinking(False)
        self.assertIsNone(self.range("low", 1024))
        self.strict_thinking()
        self.assertIsNone(self.range("none", 1024))
        self.use_model_type("llama")
        self.assertIsNone(self.range("low", 1024))

    def convert(self, request):
        with patch.object(
            self.chat, "_render_and_encode_chat_template", return_value=([1, 2], None)
        ):
            adapted, _ = self.chat._convert_to_internal_request(request)
        return adapted

    def test_bounds_reach_internal_request(self):
        self.strict_thinking()
        for kwargs, expected in (
            ({"reasoning_effort": "medium"}, (128, 4096)),
            ({}, (384, 8192)),
            ({"reasoning": {"max_tokens": 1536}}, (72, 1536)),
        ):
            with self.subTest(kwargs=kwargs):
                adapted = self.convert(_request(max_tokens=16384, **kwargs))
                self.assertTrue(adapted.require_reasoning)
                self.assertEqual(
                    (adapted.min_thinking_tokens, adapted.max_thinking_tokens),
                    expected,
                )

        adapted = self.convert(
            _request(max_tokens=16384, chat_template_kwargs={"enable_thinking": False})
        )
        self.assertFalse(adapted.require_reasoning)
        self.assertIsNone(adapted.min_thinking_tokens)
        self.assertIsNone(adapted.max_thinking_tokens)


if __name__ == "__main__":
    unittest.main()
