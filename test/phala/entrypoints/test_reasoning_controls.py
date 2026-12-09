"""Reasoning visibility controls and request thinking bounds (5cc506b978)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from pydantic import ValidationError

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.constrained.grammar_manager import GrammarManager  # noqa: E402
from sglang.srt.constrained.reasoner_grammar_backend import (  # noqa: E402
    ReasonerGrammarObject,
)
from sglang.srt.constrained.torch_ops.token_filter_torch_ops import (  # noqa: E402
    set_token_filter_torch,
)
from sglang.srt.entrypoints.openai.chat_encoding_adapters import (  # noqa: E402
    token_output_sse_chunks,
)
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest  # noqa: E402
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    TokenizerManager,
    _validate_thinking_bounds,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats  # noqa: E402
from sglang.srt.runtime_context import get_context, publish, reset_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402


def request(**kwargs):
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "Think."}], **kwargs
    )


def toggle(req):
    kwargs = req.chat_template_kwargs or {}
    return kwargs.get("thinking"), kwargs.get("enable_thinking")


def allowed(mask, token_ids):
    return [t for t in token_ids if int(mask[0, t // 32]) >> (t % 32) & 1]


class TestReasoningVisibility(unittest.TestCase):
    def test_include_reasoning(self):
        included = request(include_reasoning=True)
        self.assertFalse(included.reasoning_exclude)
        self.assertEqual(toggle(included), (True, True))
        excluded = request(include_reasoning=False)
        self.assertTrue(excluded.reasoning_exclude)
        self.assertIsNone(excluded.chat_template_kwargs)

    def test_nested_exclude_outranks_include_reasoning(self):
        req = request(include_reasoning=True, reasoning={"exclude": True})
        self.assertTrue(req.reasoning_exclude)
        self.assertEqual(toggle(req), (True, True))
        req = request(
            include_reasoning=False, reasoning={"effort": "high", "exclude": False}
        )
        self.assertFalse(req.reasoning_exclude)
        self.assertEqual(toggle(req), (True, True))

    def test_enabled_false_disables_thinking(self):
        for key in ("enabled", "enable"):
            for value in (False, 0, "false"):
                with self.subTest(key=key, value=value):
                    req = request(include_reasoning=True, reasoning={key: value})
                    self.assertEqual(toggle(req), (False, False))
        req = request(reasoning={"enabled": False, "effort": "low"})
        self.assertEqual(toggle(req), (True, True))

    def test_controls_require_booleans(self):
        for value in (1, 0, "true", {}, []):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValidationError, "include_reasoning"):
                    request(include_reasoning=value)
                with self.assertRaisesRegex(ValidationError, "reasoning.exclude"):
                    request(reasoning={"exclude": value})

    def test_excluded_reasoning_is_not_returned(self):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(model_path="dummy", reasoning_parser="qwen3")
        publish(server_args, role="tokenizer")
        tokenizer_manager = Mock(server_args=server_args, model_path="dummy")
        tokenizer_manager.model_config = Mock(is_multimodal=False, vocab_size=32000)
        tokenizer_manager.model_config.hf_config = Mock(
            architectures=["Qwen3ForCausalLM"], model_type="qwen3"
        )
        tokenizer_manager.model_config.hf_config.to_dict.return_value = {}
        tokenizer_manager.tokenizer.chat_template = None
        tokenizer_manager.config_value = lambda name: getattr(server_args, name)
        template_manager = SimpleNamespace(
            chat_template_name=None,
            completion_template_name=None,
            reasoning_config=None,
            force_reasoning=False,
            jinja_template_content_format="string",
            jinja_template_may_reorder_tool_results=False,
            python_chat_template=None,
        )
        chat = OpenAIServingChat(tokenizer_manager, template_manager)
        ret = {
            "text": "<think>private</think>Visible",
            "index": 0,
            "meta_info": {
                "id": "chatcmpl-x",
                "prompt_tokens": 5,
                "completion_tokens": 6,
                "reasoning_tokens": 3,
                "cached_tokens": 0,
                "weight_version": "default",
                "finish_reason": {"type": "stop", "matched": None},
                "output_token_logprobs": [(-0.1, 7, "x")] * 6,
                "output_top_logprobs": [None] * 6,
            },
        }
        for exclude in (False, True):
            with self.subTest(exclude=exclude):
                req = request(
                    reasoning={"enabled": True, "exclude": exclude}, logprobs=True
                )
                response = chat._build_chat_response(req, [dict(ret)], 0)
                message = response.choices[0].message
                self.assertEqual(message.content, "Visible")
                self.assertEqual(
                    message.reasoning_content, None if exclude else "private"
                )
                self.assertEqual(response.usage.reasoning_tokens, 3)
                # Only the answer's logprobs remain once reasoning is hidden.
                self.assertEqual(
                    len(response.choices[0].logprobs.content), 3 if exclude else 6
                )

    def test_adapter_stream_hides_reasoning_and_its_logprobs(self):
        for exclude in (False, True):
            with self.subTest(exclude=exclude):
                chunks = token_output_sse_chunks(
                    chunk_id="c",
                    created=0,
                    model="m",
                    index=0,
                    usage=None,
                    logprobs={"content": []},
                    reasoning="private",
                    content="",
                    tool_calls=[],
                    request=request(reasoning={"exclude": exclude}),
                )
                self.assertEqual(
                    ("private" in "".join(chunks), bool(chunks)),
                    (not exclude, not exclude),
                )


class TestThinkingBounds(unittest.TestCase):
    def strict(self, **kwargs):
        obj = ReasonerGrammarObject(
            grammar=None,
            enable_token_filter=True,
            token_filter_fn=set_token_filter_torch,
            **kwargs,
        )
        obj.maybe_init_reasoning(True)
        return obj

    def mask(self, obj):
        mask = torch.zeros((1, 2), dtype=torch.int32)
        obj.fill_vocab_mask(mask, 0)
        return mask

    def test_minimum_blocks_think_end_until_reached(self):
        obj = self.strict(
            think_end_ids=[7],
            think_excluded_token_ids=[3, 5],
            min_think_tokens=2,
            max_think_tokens=4,
        )
        self.assertEqual(allowed(self.mask(obj), [3, 5, 7, 10]), [10])
        obj.accept_token(10)
        obj.accept_token(11)
        self.assertEqual(allowed(self.mask(obj), [3, 5, 7, 10]), [7, 10])
        self.assertEqual(obj.copy().min_think_tokens, 2)

    def test_minimum_tracks_partial_multi_token_end(self):
        obj = self.strict(think_end_ids=[7, 8], min_think_tokens=2, max_think_tokens=4)
        obj.accept_token(7)
        self.assertEqual(allowed(self.mask(obj), [7, 8, 10]), [7, 10])

    def test_manager_applies_request_bounds(self):
        manager = object.__new__(GrammarManager)
        manager.scheduler = SimpleNamespace(model_config=SimpleNamespace())
        req = SimpleNamespace(
            grammar=ReasonerGrammarObject(grammar=None, think_end_ids=[7]),
            sampling_params=SimpleNamespace(
                custom_params={"min_thinking_budget": 2, "thinking_budget": 5}
            ),
        )
        self.assertEqual(manager._get_request_thinking_bounds(req), (2, 5))
        manager._apply_request_reasoning_config(req)
        self.assertEqual(
            (req.grammar.min_think_tokens, req.grammar.max_think_tokens), (2, 5)
        )

    def test_generate_input_carries_bounds_per_sample(self):
        obj = GenerateReqInput(
            text="hi",
            rid="r",
            sampling_params={"n": 2},
            min_thinking_tokens=64,
            max_thinking_tokens=128,
        )
        obj.normalize_batch_and_arguments()
        self.assertEqual([obj[i].min_thinking_tokens for i in range(2)], [64, 64])

    def test_tokenizer_validates_bounds(self):
        def bounds(low, high):
            return GenerateReqInput(
                text="hi", min_thinking_tokens=low, max_thinking_tokens=high
            )

        with get_context().override_server_args(enable_strict_thinking=False):
            with self.assertRaisesRegex(ValueError, "--enable-strict-thinking"):
                _validate_thinking_bounds(bounds(1, None))
        with get_context().override_server_args(enable_strict_thinking=True):
            for low, high in ((-1, None), (None, -1)):
                with self.assertRaisesRegex(ValueError, "non-negative"):
                    _validate_thinking_bounds(bounds(low, high))
            with self.assertRaisesRegex(ValueError, "must not exceed"):
                _validate_thinking_bounds(bounds(5, 4))
            _validate_thinking_bounds(bounds(4, 4))

    def test_tokenizer_merges_bounds_into_custom_params(self):
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.model_config = SimpleNamespace(
            joint_head_config=None, pointer_head=None, token_id_vocab_size=32
        )
        manager.preferred_sampling_params = None
        manager.sampling_params_class = SamplingParams
        manager.tokenizer = None
        manager.fake_bootstrap_room_counter = 0
        manager.is_generation = True
        override = get_context().override_server_args(enable_strict_thinking=True)
        override.install()
        self.addCleanup(override.restore)
        for low, high, merged in (
            (2, 8, {"a": 1, "min_thinking_budget": 2, "thinking_budget": 8}),
            (2, None, {"a": 1, "min_thinking_budget": 2}),
        ):
            with self.subTest(low=low, high=high):
                req = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params={"custom_params": {"a": 1}},
                    min_thinking_tokens=low,
                    max_thinking_tokens=high,
                )
                req.normalize_batch_and_arguments()
                manager.rid_to_state = {
                    req.rid: SimpleNamespace(time_stats=APIServerReqTimeStats())
                }
                tokenized = manager._create_tokenized_object(req, "", req.input_ids)
                self.assertEqual(tokenized.sampling_params.custom_params, merged)


if __name__ == "__main__":
    unittest.main()
