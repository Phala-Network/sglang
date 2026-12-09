import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from pydantic import ValidationError

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import enter_override


def _request(**reasoning):
    return ChatCompletionRequest(
        model="x", messages=[{"role": "user", "content": "Hi"}], reasoning=reasoning
    )


class TestReasoningMaxTokens(unittest.TestCase):
    def test_parsed_from_reasoning_max_tokens(self):
        self.assertEqual(_request(max_tokens=300).reasoning_max_tokens, 300)
        self.assertIsNone(_request(effort="high").reasoning_max_tokens)
        self.assertNotIn("reasoning_max_tokens", _request(max_tokens=300).model_dump())
        for bad in (0, True, "300", 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                _request(max_tokens=bad)


class TestDeepSeekV4MaxThinkingTokens(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.chat = object.__new__(OpenAIServingChat)
        tokenizer = Mock()
        tokenizer.encode.return_value = [82]
        self.chat.tokenizer_manager = SimpleNamespace(tokenizer=tokenizer)

    def test_budget_only_from_reasoning_max_tokens(self):
        enter_override(
            self, get_context().override_server_args(enable_strict_thinking=True)
        )
        bound = self.chat._deepseek_v4_max_thinking_tokens
        for spec in ("dsv4", "dsv41"):
            self.chat.chat_encoding_spec = spec
            with self.subTest(spec=spec):
                self.assertEqual(bound(20000, 200), 200)
                self.assertEqual(bound(8000, 8000), 8000 - 1024 - 1)
                self.assertEqual(bound(None, 200), 200)
                self.assertIsNone(bound(20000, None))
        self.chat.chat_encoding_spec = "kimi_k3"
        self.assertIsNone(bound(20000, 200))

    def test_requires_strict_thinking(self):
        self.chat.chat_encoding_spec = "dsv41"
        self.assertIsNone(self.chat._deepseek_v4_max_thinking_tokens(20000, 200))


class TestMaxThinkingTokensWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from huggingface_hub import hf_hub_download
        from transformers import PreTrainedTokenizerFast

        try:
            path = hf_hub_download(
                "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "tokenizer.json",
                revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            )
        except Exception as error:  # noqa: BLE001
            raise unittest.SkipTest(f"the tokenizer is not available: {error}")
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_file=path)

    def _max_thinking_tokens(self, enable_strict_thinking):
        reset_context()
        self.addCleanup(reset_context)
        args = ServerArgs(
            model_path="dummy",
            reasoning_parser="deepseek-v41",
            tool_call_parser="deepseekv41",
            enable_strict_thinking=enable_strict_thinking,
        )
        publish(args, role="tokenizer")
        manager = SimpleNamespace(
            model_path="dummy",
            served_model_name="dummy",
            server_args=args,
            tokenizer=self.tokenizer,
            model_config=SimpleNamespace(
                is_multimodal=False,
                vocab_size=len(self.tokenizer),
                context_len=131072,
                hf_config=SimpleNamespace(
                    model_type="deepseek_v41",
                    architectures=["DeepseekV41ForCausalLM"],
                    to_dict=lambda: {},
                ),
                get_default_sampling_params=lambda: {},
            ),
            config_value=lambda name: getattr(args, name),
            lora_registry=None,
        )
        template_manager = SimpleNamespace(
            chat_template_name=None,
            jinja_template_content_format=None,
            reasoning_config=None,
            force_reasoning=False,
            python_chat_template=None,
            jinja_template_may_reorder_tool_results=False,
        )
        chat = OpenAIServingChat(manager, template_manager)
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "Hi"}],
            reasoning={"enabled": True, "max_tokens": 300},
            max_tokens=20000,
        )
        adapted, _ = chat._convert_to_internal_request(request)
        return adapted.max_thinking_tokens

    def test_reasoning_max_tokens_reaches_generate_request(self):
        self.assertEqual(self._max_thinking_tokens(True), 300)
        self.assertIsNone(self._max_thinking_tokens(False))


if __name__ == "__main__":
    unittest.main()
