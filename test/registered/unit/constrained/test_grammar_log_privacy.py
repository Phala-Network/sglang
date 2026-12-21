import json
from unittest.mock import Mock, patch

import pytest

from sglang.srt.constrained import llguidance_backend as guidance
from sglang.srt.constrained import xgrammar_backend as xgrammar
from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.srt.function_call.zyphra_xml_detector import ZyphraXmlDetector
from sglang.test.ci.ci_register import register_cpu_ci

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
    backend = object.__new__(xgrammar.XGrammarGrammarBackend)
    backend.any_whitespace = True
    backend.max_whitespace_cnt = None
    compiler = backend.grammar_compiler = Mock()
    for method in ("json_schema", "regex", "structural_tag", "grammar", "lark"):
        getattr(compiler, "compile_" + method).side_effect = RuntimeError(SENTINEL)
    with patch.object(xgrammar, "_XGRAMMAR_SUPPORTS_LARK", kind == "lark"):
        dispatch = "ebnf" if kind == "lark" else kind
        payload = json.dumps({"format": SENTINEL}) if kind == "structural_tag" else PAYLOAD
        result = getattr(backend, "dispatch_" + dispatch)(payload)
    assert compiler.compile_lark.called == (kind == "lark")
    assert_redacted(caplog, result)


@pytest.mark.parametrize("kind", ["json", "ebnf", "structural_tag", "serialized"])
def test_llguidance_failure(caplog, kind):
    backend = object.__new__(guidance.GuidanceBackend)
    backend.any_whitespace = True
    backend.whitespace_pattern = None
    backend.llguidance_tokenizer = None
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
