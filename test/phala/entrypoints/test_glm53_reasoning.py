"""GLM-5.3 reasoning-off and bounded thinking in OpenAI chat serving."""

import json
import re
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.parser.template_detection import ReasoningToggleConfig
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import enter_override


class _TokenizerManager:
    def __init__(self, server_args):
        self.model_config = Mock(is_multimodal=False, vocab_size=32000)
        self.model_config.hf_config = Mock(
            architectures=["GlmMoeDsaForCausalLM"], model_type="glm_moe_dsa"
        )
        self.model_config.hf_config.to_dict.return_value = {}
        self.server_args = server_args
        self.model_path = "dummy"
        self.served_model_name = "test-model"
        self.tokenizer = Mock()
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1
        self.tokenizer.encode.side_effect = lambda text, **_: {
            "<|assistant|><think>": [80, 81],
            "</think>": [82],
            "<think>": [81],
            "<|assistant|>": [80],
            "<|user|>": [83],
            "<|system|>": [84],
            "<|observation|>": [85],
        }.get(text, [90])
        self.create_abort_task = Mock()
        self.request_logger = Mock(log_requests=False, log_requests_level=0)

    def config_value(self, name):
        return getattr(self.server_args, name)


class _TemplateManager:
    def __init__(self):
        self.chat_template_name: Optional[str] = None
        self.jinja_template_content_format = "string"
        self.completion_template_name = None
        self.reasoning_config = ReasoningToggleConfig(special_case="always")
        self.force_reasoning = True
        self.jinja_template_may_reorder_tool_results = False
        self.python_chat_template = None


def _item(text):
    return {
        "text": text,
        "index": 0,
        "meta_info": {
            "id": "chatcmpl-glm53",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "weight_version": "default",
            "finish_reason": {"type": "stop", "matched": None},
        },
    }


class Glm53TestCase(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy", tool_call_parser="glm47", reasoning_parser="glm45"
        )
        publish(server_args, role="tokenizer")
        self.tm = _TokenizerManager(server_args)
        self.chat = OpenAIServingChat(self.tm, _TemplateManager())
        self.chat.default_sampling_params = {}

    def strict_thinking(self):
        enter_override(
            self, get_context().override_server_args(enable_strict_thinking=True)
        )

    def render(self, ids, decoded=None):
        return patch.object(
            self.chat,
            "_render_and_encode_chat_template",
            return_value=(list(ids), decoded),
        )

    def convert(self, request, ids=(10, 80, 81)):
        with self.render(ids):
            return self.chat._convert_to_internal_request(request)


class TestGlm53ReasoningOff(Glm53TestCase):
    def test_none_wins_over_conflicting_template_effort_and_toggles(self):
        request = ChatCompletionRequest(
            model="z-ai/glm-5.3",
            messages=[{"role": "user", "content": "Think step by step."}],
            reasoning_effort="none",
            chat_template_kwargs={
                "reasoning_effort": "high",
                "enable_thinking": True,
                "thinking": True,
            },
            max_tokens=2000,
        )
        adapted, normalized = self.convert(request)
        self.assertEqual(normalized.reasoning_effort, "none")
        self.assertFalse(adapted.require_reasoning)
        self.assertEqual(adapted.input_ids, [10, 80, 81, 82])
        self.assertIsNone(adapted.max_thinking_tokens)
        self.assertFalse(self.chat._should_force_reasoning(normalized))

    def test_disabled_aliases(self):
        for control, enabled in (
            ({"reasoning_effort": "none"}, False),
            ({"reasoning": {"effort": "none"}}, False),
            ({"chat_template_kwargs": {"enable_thinking": False}}, False),
            ({"chat_template_kwargs": {"thinking": False}}, False),
            ({}, True),
            ({"reasoning": {"enabled": False}}, False),
            ({"reasoning": {"enable": False}}, False),
            ({"reasoning": {"exclude": True}}, True),
            ({"include_reasoning": False}, True),
        ):
            with self.subTest(control=control):
                request = ChatCompletionRequest(
                    model="x", messages=[{"role": "user", "content": "hi"}], **control
                )
                self.assertEqual(
                    self.chat._get_reasoning_from_request(request), enabled
                )
                self.assertEqual(self.chat._should_force_reasoning(request), enabled)

    def test_closes_only_final_generation_token_suffix(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[
                {"role": "user", "content": "Think step by step."},
                {
                    "role": "assistant",
                    "content": "<think>old</think>done",
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "a",
                    "content": "literal <|assistant|><think>",
                },
            ],
            reasoning_effort="none",
        )
        messages_before = [m.model_dump() for m in request.messages]
        for source_ids, expected_ids in (
            ([80, 81, 7, 80, 81], [80, 81, 7, 80, 81, 82]),
            ([80, 81, 7], [80, 81, 7]),
            ([80, 81, 82], [80, 81, 82]),
            ([80], [80]),
            ([81], [81]),
            ([], []),
        ):
            with self.subTest(source_ids=source_ids), self.render(source_ids, "c"):
                processed = self.chat._apply_jinja_template(request, None, False)
                self.assertEqual(processed.prompt_ids, expected_ids)
                self.assertEqual(
                    [m.model_dump() for m in request.messages], messages_before
                )

    def test_multimodal_cached_decode_reflects_closed_prefill(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="none",
        )
        self.tm.tokenizer.decode.side_effect = lambda ids: str(ids)
        with self.render([10, 80, 81], "stale"):
            result = self.chat._apply_jinja_template(request, None, True)
        self.assertEqual(result.prompt, "[10, 80, 81, 82]")

    def test_closes_raw_input_ids_without_mutation(self):
        for source_ids, expected_ids in (
            ([10, 80, 81], [10, 80, 81, 82]),
            ([80, 81, 82, 90], [80, 81, 82, 90]),
            ([80, 81, 90, 83, 90], [80, 81, 90, 83, 90]),
            ([83, 81, 90], [83, 81, 90]),
            ([85, 81, 90], [85, 81, 90]),
        ):
            with self.subTest(source_ids=source_ids):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[],
                    input_ids=source_ids,
                    reasoning_effort="none",
                )
                original = list(request.input_ids)
                adapted, _ = self.chat._convert_to_internal_request(request)
                self.assertFalse(adapted.require_reasoning)
                self.assertEqual(adapted.input_ids, expected_ids)
                self.assertEqual(request.input_ids, original)
        for source_ids in ([80, 81, 90], [80, 81, 82, 81, 90]):
            with self.subTest(open_think_ids=source_ids):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[],
                    input_ids=source_ids,
                    reasoning_effort="none",
                )
                with self.assertRaisesRegex(ValueError, "unclosed <think>"):
                    self.chat._convert_to_internal_request(request)
                self.assertEqual(request.input_ids, source_ids)

    def test_rejects_open_think_continuation(self):
        for prefix in ("<think>unfinished", "<think>old</think><think>unfinished"):
            with self.subTest(prefix=prefix):
                request = ChatCompletionRequest(
                    model="x",
                    reasoning_effort="none",
                    continue_final_message=True,
                    messages=[{"role": "assistant", "content": prefix}],
                )
                with self.assertRaisesRegex(ValueError, "unclosed <think>"):
                    self.convert(request)
        for prefix in ("Answer: ", "<think>done</think>Answer: "):
            with self.subTest(prefix=prefix):
                request = ChatCompletionRequest(
                    model="x",
                    reasoning_effort="none",
                    continue_final_message=True,
                    messages=[{"role": "assistant", "content": prefix}],
                )
                adapted, _ = self.convert(request)
                self.assertFalse(adapted.require_reasoning)
                self.assertEqual(adapted.input_ids, [10, 80, 81, 82, 90])

    def test_enabled_and_other_model_prompts_are_unchanged(self):
        for model_type, parser, effort in (
            ("glm_moe_dsa", "glm45", None),
            ("glm_moe_dsa", "glm45", "low"),
            ("glm_moe_dsa", "glm45", "high"),
            ("glm_moe_dsa", "glm45", "max"),
            ("glm4_moe", "glm45", "none"),
            ("llama", "deepseek-r1", "none"),
        ):
            with self.subTest(model_type=model_type, parser=parser, effort=effort):
                self.tm.model_config.hf_config.model_type = model_type
                self.chat.reasoning_parser = parser
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    reasoning_effort=effort,
                )
                with self.render([10, 80, 81]) as render:
                    processed = self.chat._apply_jinja_template(request, None, False)
                self.assertEqual(processed.prompt_ids, [10, 80, 81])
                if effort is not None:
                    self.assertEqual(
                        render.call_args.kwargs["template_kwargs"]["reasoning_effort"],
                        effort,
                    )
                self.assertTrue(self.chat._should_force_reasoning(request))

    def test_detection_tolerates_missing_or_none_model_type(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="none",
        )
        for config in (None, SimpleNamespace(), SimpleNamespace(model_type=None)):
            with self.subTest(config=config):
                self.tm.model_config.hf_config = config
                self.assertFalse(self.chat._uses_glm53_chat_template())
                self.assertTrue(self.chat._get_reasoning_from_request(request))
                self.assertTrue(self.chat._should_force_reasoning(request))

    def test_stream_and_nonstream_output(self):
        for effort, text, reasoning, content in (
            ("none", "703", "", "703"),
            ("none", '{"city":"Osaka"}', "", '{"city":"Osaka"}'),
            ("high", "calculate</think>703", "calculate", "703"),
        ):
            with self.subTest(effort=effort, text=text):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    reasoning_effort=effort,
                )
                item = _item(text)
                message = (
                    self.chat._build_chat_response(request, [item], created=0)
                    .choices[0]
                    .message
                )
                self.assertEqual(message.content, content)
                self.assertEqual(message.reasoning_content or "", reasoning)
                for split in range(len(text) + 1):
                    parsers, r_parts, c_parts = {}, [], []
                    for delta, finish in ((text[:split], None), (text[split:], "stop")):
                        r, c = self.chat._process_reasoning_stream(
                            0, delta, parsers, item, request, finish
                        )
                        r_parts.append(r or "")
                        c_parts.append(c)
                    self.assertEqual("".join(c_parts), content)
                    self.assertEqual("".join(r_parts), reasoning)


class TestGlm53ThinkingBudget(Glm53TestCase):
    def test_default_explicit_and_native_effort(self):
        self.strict_thinking()
        bound = self.chat._glm53_max_thinking_tokens
        self.assertEqual(bound(None, 2000), 1024)
        for effort in ("low", "high", "max"):
            with self.subTest(effort=effort):
                self.assertIsNone(bound(effort, 20000))
                self.assertEqual(bound(effort, 20000, 1536), 1536)
        self.assertEqual(bound(None, 20000, 2048), 2048)
        self.assertEqual(bound(None, 128, 2048), 95)
        self.assertEqual(bound(None, 2), 0)
        self.assertEqual(bound(None, None), 1024)
        self.assertIsNone(bound("none", 2000, 1536))
        with get_context().override_server_args(enable_strict_thinking=False):
            self.assertIsNone(bound(None, 2000))
        self.tm.model_config.hf_config.model_type = "qwen3_5"
        self.assertIsNone(bound(None, 2000))

    def test_budget_reaches_internal_request(self):
        self.strict_thinking()
        for controls, expected in (
            ({}, 1024),
            ({"reasoning": {"max_tokens": 1536}}, 1499),
            ({"reasoning_effort": "low"}, None),
        ):
            with self.subTest(controls=controls):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=2000,
                    **controls,
                )
                adapted, _ = self.convert(request)
                self.assertTrue(adapted.require_reasoning)
                self.assertEqual(adapted.max_thinking_tokens, expected)

    def test_tool_constraint_uses_effective_reasoning_mode(self):
        tool = {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for strict, effort, expected in (
            (False, "none", False),
            (False, "high", True),
            (True, None, False),
            (True, "high", True),
        ):
            with self.subTest(strict=strict, effort=effort):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "call f"}],
                    tools=[tool],
                    tool_choice="required",
                    reasoning_effort=effort,
                    chat_template_kwargs={"enable_thinking": True},
                )
                with (
                    get_context().override_server_args(enable_strict_thinking=strict),
                    self.render([10, 80, 81]),
                ):
                    result = self.chat._process_messages(request, False)
                self.assertEqual(result.require_reasoning, effort != "none")
                constraint_type, ebnf = result.tool_call_constraint
                self.assertEqual(constraint_type, "full_assistant_ebnf")
                self.assertEqual('thinking_block ::= ""' not in ebnf, expected)

    def test_budget_preserves_response_format_precedence(self):
        self.strict_thinking()
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "f"}}],
            tool_choice="required",
            response_format={"type": "json_object"},
        )
        adapted, _ = self.convert(request)
        self.assertEqual(
            json.loads(adapted.sampling_params["json_schema"]), {"type": "object"}
        )
        self.assertIsNone(adapted.sampling_params.get("ebnf"))
        self.assertNotIn("ebnf_full_assistant", adapted.sampling_params)

    def test_budget_forces_reasoning_terminator_in_actual_grammar(self):
        from xgrammar import TokenizerInfo

        from sglang.srt.constrained.grammar_manager import GrammarManager
        from sglang.srt.constrained.reasoner_grammar_backend import (
            ReasonerGrammarBackend,
            ReasonerGrammarObject,
        )
        from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.parser.reasoning_parser import ReasoningParser
        from sglang.srt.sampling.sampling_params import SamplingParams

        self.strict_thinking()
        special = (
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "<|assistant|>",
            "<eop>",
            "<|user|>",
            "<|endoftext|>",
        )
        vocab = [chr(i) for i in range(128)] + list(special)
        ids = {token: 128 + i for i, token in enumerate(special)}
        split_special = re.compile("(" + "|".join(map(re.escape, special)) + ")")

        def encode(text, **_):
            return [
                token_id
                for part in split_special.split(text)
                if part
                for token_id in ([ids[part]] if part in ids else list(part.encode()))
            ]

        info = TokenizerInfo(vocab, stop_token_ids=[ids["<eop>"]])
        tokenizer = SimpleNamespace(
            encode=encode, init_xgrammar=lambda: (info, None), bos_token_id=None
        )
        self.tm.tokenizer = tokenizer
        backend = XGrammarGrammarBackend(tokenizer, len(vocab))
        self.addCleanup(backend.executor.shutdown)
        reasoner = ReasonerGrammarBackend(
            backend, ReasoningParser("glm45"), tokenizer, enable_strict_thinking=True
        )
        self.addCleanup(reasoner.executor.shutdown)
        manager = GrammarManager.__new__(GrammarManager)
        manager.scheduler = SimpleNamespace(
            model_config=SimpleNamespace(request_selectable_think_end_id_sequences=None)
        )
        manager.grammar_backend = reasoner
        manager._enable_strict_thinking = True
        manager.grammar_queue = []
        tool = {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        cases = (
            ({}, False, "auto", 1024),
            ({}, True, "auto", 1024),
            ({}, True, "required", 1024),
            ({"reasoning": {"effort": "low", "max_tokens": 2}}, True, "required", 2),
            ({"reasoning": {"effort": "high", "max_tokens": 3}}, True, "required", 3),
            ({"reasoning": {"effort": "max", "max_tokens": 4}}, True, "required", 4),
            ({"reasoning_effort": "none"}, True, "required", None),
            ({"reasoning_effort": "high"}, True, "required", None),
        )
        for controls, with_tools, choice, expected_budget in cases:
            with self.subTest(controls=controls, tools=with_tools, choice=choice):
                request = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=2000,
                    tools=[tool] if with_tools else None,
                    tool_choice=choice,
                    **controls,
                )
                adapted, _ = self.convert(request, encode("<|assistant|><think>"))
                token_manager = SimpleNamespace(
                    preferred_sampling_params={},
                    sampling_params_class=SamplingParams,
                    tokenized_generate_req_type=TokenizedGenerateReqInput,
                    fake_bootstrap_room_counter=0,
                    tokenizer=tokenizer,
                    model_config=SimpleNamespace(
                        vocab_size=len(vocab), token_id_vocab_size=len(vocab)
                    ),
                    rid_to_state={adapted.rid: SimpleNamespace(time_stats=Mock())},
                )
                tokenized = TokenizerManager._create_tokenized_object(
                    token_manager, adapted, "", adapted.input_ids
                )
                scheduled = Req(
                    rid="glm53-cpu",
                    origin_input_text="",
                    origin_input_ids=tokenized.input_ids,
                    sampling_params=tokenized.sampling_params,
                    require_reasoning=tokenized.require_reasoning,
                    vocab_size=len(vocab),
                    eos_token_ids={ids["<eop>"]},
                )
                if scheduled.sampling_params.ebnf is not None:
                    _, max_budget = manager._get_request_thinking_bounds(scheduled)
                    key = reasoner.get_request_grammar_key(
                        (
                            (
                                "full_assistant_ebnf"
                                if scheduled.sampling_params.ebnf_full_assistant
                                else "ebnf"
                            ),
                            scheduled.sampling_params.ebnf,
                        ),
                        input_ids=scheduled.origin_input_ids,
                        thinking_budget=max_budget,
                    )
                    reasoner.set_cache(
                        key,
                        reasoner._init_value_dispatch(key, scheduled.require_reasoning),
                    )
                self.assertFalse(manager.process_req_with_grammar(scheduled))
                grammar = scheduled.grammar
                self.assertEqual(
                    isinstance(grammar, ReasonerGrammarObject),
                    expected_budget is not None,
                )

                def allowed():
                    mask = grammar.allocate_vocab_mask(len(vocab), 1, "cpu")
                    grammar.fill_vocab_mask(mask, 0)
                    return [
                        i
                        for i in range(len(vocab))
                        if int(mask[0, i // 32]) & (1 << (i % 32))
                    ]

                if expected_budget is not None:
                    self.assertEqual(grammar.max_think_tokens, expected_budget)
                    for _ in range(expected_budget):
                        self.assertIn(ord("x"), allowed())
                        grammar.accept_token(ord("x"))
                    self.assertEqual(allowed(), [ids["</think>"]])
                    grammar.accept_token(ids["</think>"])
                elif tokenized.require_reasoning:
                    for token_id in encode("x</think>"):
                        self.assertIn(token_id, allowed())
                        grammar.accept_token(token_id)
                else:
                    self.assertEqual(adapted.input_ids[-1], ids["</think>"])
                if choice == "required":
                    self.assertNotIn(ids["<eop>"], allowed())
                output = "<tool_call>f</tool_call>" if with_tools else "OK"
                for token_id in encode(output):
                    self.assertIn(token_id, allowed())
                    grammar.accept_token(token_id)
                self.assertIn(ids["<eop>"], allowed())


if __name__ == "__main__":
    unittest.main()
