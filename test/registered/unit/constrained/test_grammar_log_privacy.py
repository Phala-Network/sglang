import json
from array import array
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.constrained import llguidance_backend as guidance
from sglang.srt.constrained import xgrammar_backend as xgrammar
from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.hunyuan_detector import _resolve_ref_type
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.srt.function_call.zyphra_xml_detector import ZyphraXmlDetector
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SENTINEL = "private-grammar-sentinel"
PAYLOAD = json.dumps({"description": SENTINEL})


def assert_redacted(caplog, result):
    assert isinstance(result, InvalidGrammarObject)
    assert len(caplog.records) == 1
    assert "Invalid" in caplog.text
    assert SENTINEL not in caplog.text
    assert SENTINEL not in repr(caplog.records[0].args)


@pytest.mark.parametrize("kind", ["json", "regex", "structural_tag", "ebnf", "lark"])
def test_xgrammar_failure(caplog, kind):
    tokenizer = Mock()
    tokenizer.init_xgrammar.return_value = (Mock(vocab_size=32), None)
    with patch.object(xgrammar, "GrammarCompiler") as factory:
        backend = xgrammar.XGrammarGrammarBackend(tokenizer, vocab_size=32)
    compiler = factory.return_value
    for method in ("json_schema", "regex", "structural_tag", "grammar", "lark"):
        getattr(compiler, "compile_" + method).side_effect = RuntimeError(SENTINEL)
    with patch.object(xgrammar, "_XGRAMMAR_SUPPORTS_LARK", kind == "lark"):
        dispatch = "ebnf" if kind == "lark" else kind
        payload = (
            json.dumps({"format": SENTINEL}) if kind == "structural_tag" else PAYLOAD
        )
        result = getattr(backend, "dispatch_" + dispatch)(payload)
    assert compiler.compile_lark.called == (kind == "lark")
    assert_redacted(caplog, result)


@pytest.mark.parametrize("kind", ["json", "ebnf", "structural_tag", "serialized"])
def test_llguidance_failure(caplog, kind):
    with patch.object(guidance, "_create_llguidance_tokenizer"):
        backend = guidance.GuidanceBackend(Mock())
    error = ValueError(SENTINEL)
    with (
        patch.object(guidance, "LLMatcher") as matcher,
        patch.object(guidance, "grammar_from", side_effect=error),
        patch.object(guidance, "GuidanceGrammar", side_effect=error),
    ):
        matcher.grammar_from_json_schema.side_effect = error
        if kind == "serialized":
            result = backend._from_serialized(PAYLOAD)
        else:
            result = getattr(backend, "dispatch_" + kind)(PAYLOAD)
    assert_redacted(caplog, result)


def test_invalid_tool_argument(caplog):
    value = Qwen3CoderDetector()._convert_param_value(
        SENTINEL, SENTINEL, {SENTINEL: {"type": "integer"}}, SENTINEL
    )
    assert value == SENTINEL
    assert "integer" in caplog.text
    assert SENTINEL not in caplog.text


def test_undeclared_zyphra_tool_name(caplog):
    text = f"<zyphra_tool_call><function={SENTINEL}></function></zyphra_tool_call>"
    tools = [Tool(type="function", function={"name": "declared"})]
    with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
        result = ZyphraXmlDetector().detect_and_parse(text, tools)
    assert not result.calls
    assert "Dropping undeclared or invalid tool call" in caplog.text
    assert SENTINEL not in caplog.text
    assert SENTINEL not in repr(caplog.records[-1].args)


@pytest.mark.parametrize("prefill", [True, False])
def test_token_rejection_hides_schema_token_history_and_rid(caplog, prefill):
    matcher = Mock()
    matcher.is_terminated.return_value = False
    matcher.accept_token.side_effect = [True, False]
    grammar = xgrammar.XGrammarGrammar(matcher, 100000, None, None, SENTINEL)
    grammar.accept_token(78901)
    params = SamplingParams(max_new_tokens=8)
    params.normalize(None)
    with published_topology():
        req = Req("private-rid", "private-prompt", array("q", [12345]), params)
        req.grammar = grammar
        if prefill:
            SchedulerBatchResultProcessor._apply_prefill_grammar(
                None, req=req, next_token_id=78902, advance=True
            )
        else:
            assert SchedulerBatchResultProcessor._accept_grammar_tokens(
                None, req, [78902]
            ) == ([], True)
        assert req.to_finish.status_code == 500
        assert "Grammar accept_token failed" in caplog.text
        output = caplog.text + repr(grammar) + repr(req.to_finish.to_json())
        req.set_finish_with_abort("private-compiler-diagnostic")
        assert "private-compiler-diagnostic" not in caplog.text
        for private in (SENTINEL, "private-rid", "private-prompt", "78901", "78902"):
            assert private not in output + caplog.text


def test_handoff_token_rejection_hides_token_and_rid():
    grammar = Mock()
    grammar.accept_token.side_effect = ValueError(SENTINEL)
    params = SamplingParams(max_new_tokens=8)
    params.normalize(None)
    with published_topology():
        req = Req("private-rid", "private-prompt", array("q", [12345]), params)
        req.grammar = grammar
        SchedulerBatchResultProcessor.commit_handoff_token(Mock(), req, 78902)
        error = req.to_finish.to_json()
    assert error["message"] == "Grammar accept_token failed"
    assert error["err_type"] == "InternalServerError"


def test_unresolved_hunyuan_ref(caplog):
    for ref in ("#/$defs/" + SENTINEL, "https://example.invalid/" + SENTINEL):
        assert _resolve_ref_type({"$ref": ref}, {}) == {}
    assert _resolve_ref_type({"$ref": SENTINEL}, {}, frozenset({SENTINEL})) == {}
    assert len(caplog.records) == 3
    assert SENTINEL not in caplog.text


def test_slow_mask_warning_excludes_grammar(caplog):
    from sglang.srt.sampling import grammar_mask

    class PrivateGrammar(xgrammar.XGrammarGrammar):
        def __repr__(self):
            return SENTINEL

    matcher = Mock()
    matcher.is_terminated.return_value = True
    grammar = PrivateGrammar(matcher, 32, None, None, SENTINEL)
    end = torch.tensor([[-1]])
    with patch.object(grammar_mask, "TREE_TRAVERSE_TIME_THRESHOLD", -1):
        grammar_mask._generate_token_bitmask(
            [grammar], end, end, torch.tensor([[7]]), 32
        )
    assert "Bit mask generation took" in caplog.text
    assert SENTINEL not in caplog.text
