"""A K3 tool grammar (required, named or strict auto) with reasoning covers
the reasoning; past the reasoning end it is no looser than N26's grammar."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from k3_grammar import EOS, TOKENIZER, accepts, allowed, compile_tag, mask
from k3_serving import make_chat

from sglang.srt.constrained.base_grammar_backend import create_grammar_backend
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    Function,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.kimik3_format import (
    CALL_CLOSE,
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.function_call.kimik3_structural_tag import get_kimik3_structural_tag
from sglang.srt.function_call.utils import strip_structural_tag_excludes
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import get_request_reasoning_in_grammar
from sglang.srt.server_args import ServerArgs

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name=name,
            strict=True,
            parameters={
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
                "additionalProperties": False,
            },
        ),
    )
    for name in ("fixture", "other")
]
NAMED = ToolChoice(type="function", function=ToolChoiceFuncName(name="fixture"))


def _call(name="fixture", value="1", kind="number"):
    return (
        f'<|open|>call tool="{name}" index="1"<|sep|>'
        f'<|open|>argument key="x" type="{kind}"<|sep|>{value}'
        f"<|close|>argument<|sep|>{CALL_CLOSE}"
    )


def _alias(marker):
    """The marker with its name spelled in single bytes."""
    control, name = marker.split("|>", 1)[0] + "|>", marker.split("|>", 1)[1]
    name = name.removesuffix("<|sep|>")
    return TOKENIZER.encode(control) + list(name.encode()) + TOKENIZER.encode("<|sep|>")


def _grammar(choice="required", parallel=True):
    tag = get_kimik3_structural_tag(
        TOOLS, choice, parallel_tool_calls=parallel, covers_reasoning=True
    )
    return compile_tag(tag, reasoning_in_grammar=True)


def _after(choice, *prefix, parallel=True):
    """A fresh grammar that accepted ``prefix``; XGrammar copies restart."""
    grammar = _grammar(choice, parallel)
    for value in prefix:
        assert accepts(grammar, value)
    return grammar


@pytest.mark.parametrize("choice", ["required", NAMED, "auto"])
def test_turn_cannot_end_inside_the_reasoning(choice):
    grammar = _after(choice, "reason")
    for eos in EOS:
        assert not allowed(grammar, eos)
    for marker in (TOOLS_CLOSE, MESSAGE_CLOSE):
        assert not accepts(_after(choice, "reason"), marker)
        assert not accepts(_after(choice, "reason"), _alias(marker))
    assert accepts(grammar, THINK_CLOSE + TOOLS_OPEN + _call() + TOOLS_CLOSE)
    assert all(allowed(grammar, eos) for eos in EOS)


@pytest.mark.parametrize("choice", [NAMED, "auto"])
@pytest.mark.parametrize("spelled", [False, True])
@pytest.mark.parametrize("marker", [THINK_CLOSE, TOOLS_OPEN, RESPONSE_OPEN])
def test_any_spelling_of_the_reasoning_end_reaches_the_call_grammar(
    choice, marker, spelled
):
    prefix = ["reason", _alias(marker) if spelled else marker]
    if marker == RESPONSE_OPEN:
        prefix.append("answer" + RESPONSE_CLOSE)
    if marker != TOOLS_OPEN:
        prefix.append(TOOLS_OPEN)
    wrong = [_call(value='"1"', kind="string")]
    if choice is NAMED:
        wrong.append(_call("other"))
    for call in wrong:
        assert not accepts(_after(choice, *prefix), call)
    grammar = _after(choice, *prefix, _call() + TOOLS_CLOSE + MESSAGE_CLOSE)
    assert allowed(grammar, TOKENIZER.model_eos)


@pytest.mark.parametrize("end", [THINK_CLOSE, RESPONSE_OPEN])
def test_strict_auto_may_answer_without_a_call(end):
    answer = "answer" + RESPONSE_CLOSE + MESSAGE_CLOSE
    if end == THINK_CLOSE:
        answer = RESPONSE_OPEN + answer
    grammar = _after("auto", "reason", end, answer)
    assert all(allowed(grammar, eos) for eos in EOS)


@pytest.mark.parametrize("choice", ["required", NAMED])
@pytest.mark.parametrize("rest", [RESPONSE_OPEN, TOOLS_OPEN])
def test_an_opened_response_closes_before_the_tools(choice, rest):
    assert not accepts(_after(choice, "reason", RESPONSE_OPEN, "a"), rest)
    assert accepts(
        _after(choice, "reason", RESPONSE_OPEN, "a"),
        RESPONSE_CLOSE + TOOLS_OPEN + _call() + TOOLS_CLOSE,
    )


def test_single_call_policy_holds_after_a_direct_jump():
    grammar = _after("auto", "reason", TOOLS_OPEN + _call(), parallel=False)
    assert not accepts(grammar, _call())


def _n26(choice, parallel):
    """N26's grammar, which the scheduler applies after the reasoning end."""
    parser = FunctionCallParser(TOOLS, "kimi_k3")
    tag = parser.get_structure_constraint(choice, parallel_tool_calls=parallel)[1]
    strip_structural_tag_excludes(tag, (THINK_OPEN, THINK_CLOSE))
    return compile_tag(tag)


@pytest.mark.parametrize("choice", ["required", NAMED, "auto"])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    "rest",
    [
        TOOLS_OPEN + _call() + _call() + TOOLS_CLOSE + MESSAGE_CLOSE,
        RESPONSE_OPEN + "a" + RESPONSE_CLOSE + TOOLS_OPEN + _call() + TOOLS_CLOSE,
        RESPONSE_OPEN + "a" + RESPONSE_CLOSE + MESSAGE_CLOSE,
        "a" + TOOLS_OPEN + _call() + TOOLS_CLOSE + "b" + TOOLS_OPEN + _call(),
        TOOLS_OPEN + _call("other") + _call(value='"x"', kind="string"),
    ],
)
def test_after_the_reasoning_no_looser_than_the_deferred_grammar(
    choice, parallel, rest
):
    """Token by token past the think close, the covering grammar allows a
    subset of what N26's grammar allows."""
    covering = _after(choice, "reason", THINK_CLOSE, parallel=parallel)
    deferred = _n26(choice, parallel)
    for token in TOKENIZER.encode(rest):
        assert mask(covering) <= mask(deferred)
        if not (allowed(covering, token) and allowed(deferred, token)):
            break
        covering.accept_token(token)
        deferred.accept_token(token)
    else:
        assert mask(covering) <= mask(deferred)


def _sampling_params(chat, tool_choice, thinking, *, strict=True, **body):
    tools = [tool.model_dump() for tool in TOOLS]
    for tool in tools:
        tool["function"]["strict"] = strict
    request = ChatCompletionRequest(
        model="synthetic",
        messages=[{"role": "user", "content": "synthetic"}],
        tools=tools,
        tool_choice=tool_choice,
        **body,
    )
    with patch.object(chat, "_get_reasoning_from_request", return_value=thinking):
        internal, _ = chat._convert_to_internal_request(request)
    return internal.sampling_params


@pytest.mark.parametrize("choice", ["required", NAMED, "auto"])
def test_tool_grammar_with_reasoning_covers_it(chat, choice):
    params = _sampling_params(
        chat, choice.model_dump() if choice is NAMED else choice, True
    )
    assert get_request_reasoning_in_grammar(params.get("custom_params"))
    assert json.loads(params["structural_tag"])["format"]["type"] == "or"
    # The grammar ends the turn; a stop would cut a string argument.
    assert not {TOOLS_CLOSE, MESSAGE_CLOSE} & set(params.get("stop") or [])


@pytest.mark.parametrize("choice", ["required", NAMED, "auto"])
def test_without_thinking_the_grammar_still_owns_the_turn_end(chat, choice):
    params = _sampling_params(
        chat, choice.model_dump() if choice is NAMED else choice, False
    )
    assert not get_request_reasoning_in_grammar(params.get("custom_params"))
    assert not {TOOLS_CLOSE, MESSAGE_CLOSE} & set(params.get("stop") or [])


def test_loose_auto_keeps_its_stops(chat):
    params = _sampling_params(chat, "auto", True, strict=False)
    assert TOOLS_CLOSE in params["stop"]


def test_requested_stops_are_kept(chat):
    params = _sampling_params(chat, "required", True, stop=[TOOLS_CLOSE, "x"])
    assert {TOOLS_CLOSE, "x"} <= set(params["stop"])


@pytest.mark.parametrize(
    "choice, thinking, strict",
    [("required", False, True), ("none", True, True), ("auto", True, False)],
)
def test_other_requests_keep_the_deferred_grammar(chat, choice, thinking, strict):
    params = _sampling_params(chat, choice, thinking, strict=strict)
    assert not get_request_reasoning_in_grammar(params.get("custom_params"))


def test_without_a_reasoning_parser_the_tag_already_covers_reasoning():
    chat = make_chat(reasoning_parser=None)
    params = _sampling_params(chat, "required", True)
    assert not get_request_reasoning_in_grammar(params.get("custom_params"))


def test_k31_tokenizer_eos_cannot_end_the_reasoning():
    """With the real K3.1 tokenizer: its config names only <|end_of_msg|>, but
    the Req also stops on the tokenizer's [EOS]; the grammar must mask both."""
    path = os.environ.get("KIMIK3_TOKENIZER_DIR")
    if not path:
        pytest.skip("Set KIMIK3_TOKENIZER_DIR to a Kimi-K3.1 checkpoint")
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(path, trust_remote_code=True)
    config = json.loads((Path(path) / "config.json").read_text())
    reset_context()
    server_args = ServerArgs(model_path="dummy", grammar_backend="xgrammar")
    publish(server_args, role="scheduler")
    try:
        backend = create_grammar_backend(
            server_args, tokenizer, len(tokenizer), {config["eos_token_id"]}
        )
    finally:
        reset_context()
    tag = get_kimik3_structural_tag(TOOLS, "required", covers_reasoning=True)
    grammar = backend._init_value_dispatch(
        ("structural_tag", tag.model_dump_json(by_alias=True)), True
    )
    stops = {config["eos_token_id"], tokenizer.eos_token_id}
    assert len(stops) == 2

    def mask():
        value = grammar.allocate_vocab_mask(len(tokenizer), 1, "cpu")
        value.fill_(-1)
        grammar.fill_vocab_mask(value, 0)
        return {t for t in stops if int(value[0, t // 32]) >> (t % 32) & 1}

    def feed(text):
        for token in tokenizer.encode(text, add_special_tokens=False):
            assert grammar.accept_token(token) is not False

    feed("reason")
    assert mask() == set()
    feed(THINK_CLOSE + TOOLS_OPEN + _call() + TOOLS_CLOSE)
    assert mask() == stops
