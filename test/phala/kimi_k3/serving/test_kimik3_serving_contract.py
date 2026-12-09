"""K3 JSON answers, constraint preflight, error status, stream outcomes,
progress comments and rejection logs, through the real chat handler."""

import asyncio
import json
import logging
from http import HTTPStatus
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException
from k3_serving import (
    Generation,
    argument,
    call,
    events,
    finishes,
    item,
    make_chat,
    result,
    run,
    section,
    streamed_calls,
)

from sglang.srt.entrypoints.openai import kimi_k3_output
from sglang.srt.entrypoints.openai.protocol import ResponsesRequest
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.runtime_context import reset_context

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}}
TOOLS = [{"type": "function", "function": {"name": "fixture", "parameters": SCHEMA}}]
JSON_FORMATS = [
    {"type": "json_object"},
    {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
]


def answer(text):
    return (
        "reason" + THINK_CLOSE + RESPONSE_OPEN + text + RESPONSE_CLOSE + MESSAGE_CLOSE
    )


def choice(response, wire):
    """(content, called function names) of the only choice."""
    if wire is None:
        message = result(response)[1]["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        return message["content"], [c["function"]["name"] for c in calls]
    content = "".join(
        c["delta"].get("content") or ""
        for event in events(wire)
        for c in event.get("choices", [])
    )
    return content, [c["name"] for c in streamed_calls(wire).values()]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("response_format", JSON_FORMATS)
def test_constrained_json_is_not_reparsed_as_tools(chat, stream, response_format):
    body = json.dumps({"text": TOOLS_OPEN + call(argument("x", "number", 1))})
    response, wire, _ = run(
        chat,
        [item(answer(body))],
        stream=stream,
        tools=TOOLS,
        response_format=response_format,
    )
    content, calls = choice(response, wire)
    assert (json.loads(content), calls) == (json.loads(body), [])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "thinking_off",
    [{"reasoning_effort": "none"}, {"chat_template_kwargs": {"thinking": False}}],
)
def test_thinking_off_json_is_content_without_a_response_close(
    chat, stream, thinking_off
):
    # A template that always forces reasoning must not turn the answer into it.
    chat.template_manager.force_reasoning = True
    body = json.dumps({"text": TOOLS_OPEN + THINK_CLOSE})
    response, wire, _ = run(
        chat,
        [item(body + MESSAGE_CLOSE)],
        stream=stream,
        response_format={"type": "json_object"},
        **thinking_off,
    )
    content, calls = choice(response, wire)
    assert (json.loads(content), calls) == (json.loads(body), [])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "response_format",
    [
        None,
        {"type": "text"},
        {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": SCHEMA, "strict": False},
        },
    ],
)
def test_unconstrained_answers_keep_the_tool_parser(chat, stream, response_format):
    text = "reason" + THINK_CLOSE + section(call(argument("x", "number", 1)))
    response, wire, _ = run(
        chat,
        [item(text)],
        stream=stream,
        tools=TOOLS,
        response_format=response_format,
    )
    assert choice(response, wire)[1] == ["fixture"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "schema, message",
    [
        (
            {"not": {}},
            "Unsupported JSON schema constraint (unsupported_schema_constraint).",
        ),
        ({"type": "nope"}, "Invalid JSON schema constraint."),
    ],
)
def test_unenforceable_schema_is_refused_before_generation(
    chat, stream, schema, message
):
    response, _, generation = run(
        chat,
        [item(answer("{}"))],
        stream=stream,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": schema},
        },
    )
    status, body = result(response)
    assert (status, body["error"]["message"]) == (400, message)
    assert generation.generated == 0


@pytest.mark.parametrize("stream", [False, True])
def test_typed_abort_keeps_its_status_and_type(chat, stream):
    if stream:
        items = [
            item(
                "",
                finish="abort",
                status_code=HTTPStatus.TOO_MANY_REQUESTS,
                err_type="RateLimitError",
                message="busy",
            )
        ]
    else:
        error = HTTPException(status_code=429, detail="busy")
        error.error_type = "RateLimitError"
        items = [error]
    response, _, _ = run(chat, items, stream=stream)
    status, body = result(response)
    assert (status, body["error"]["type"]) == (429, "RateLimitError")


def test_choice_without_a_finish_reason_ends_interrupted(chat):
    _, wire, _ = run(chat, [item(answer("hi"), finish=None)], stream=True)
    assert finishes(wire) == [(0, "server_interrupted")]


def test_late_abort_ends_interrupted_without_success(chat):
    items = [
        item("reason" + THINK_CLOSE + RESPONSE_OPEN + "hi", finish=None),
        item(
            "",
            finish="abort",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            message="lost",
        ),
    ]
    _, wire, _ = run(chat, items, stream=True)
    assert finishes(wire) == [(0, "server_interrupted")]


def _progress_run(chat, tools, tick):
    """A typed argument is buffered while generation advances, ``tick``
    seconds per engine output."""
    text = "reason" + THINK_CLOSE + section(call(argument("x", "number", 12345)))
    cut = text.index("12345") + 1
    items = [
        item(text[: cut + i], finish=None, completion_tokens=10 + i) for i in range(4)
    ]
    items.append(item(text, completion_tokens=20))
    clock = iter(range(0, 1000, tick))
    with patch.object(kimi_k3_output, "monotonic", lambda: next(clock)):
        return run(chat, items, stream=True, tools=tools)[1]


def test_buffered_generation_sends_progress_comments(chat):
    wire = _progress_run(chat, TOOLS, tick=20)
    assert ": keep-alive" in wire
    assert finishes(wire) == [(0, "tool_calls")]


def test_progress_needs_tools_and_a_silent_interval(chat):
    assert ": keep-alive" not in _progress_run(chat, None, tick=20)
    assert ": keep-alive" not in _progress_run(chat, TOOLS, tick=1)


@pytest.mark.parametrize("stream", [False, True])
def test_rejection_log_names_the_source_without_request_data(chat, stream, caplog):
    strict = [{**TOOLS[0], "function": {**TOOLS[0]["function"], "strict": True}}]
    bad = "reason" + THINK_CLOSE + section(call(argument("x", "string", "SECRET")))
    with caplog.at_level(logging.INFO):
        run(chat, [item(bad)], stream=stream, tools=strict, tool_choice="required")
    records = [r for r in caplog.records if r.msg.startswith("Request rejected")]
    if stream:
        # A started stream ends the choice interrupted; nothing is rejected.
        assert records == []
        return
    (record,) = records
    assert record.args[:2] == (500, "serving_chat")
    assert "SECRET" not in record.getMessage()


@pytest.mark.parametrize(
    "tool_choice, strict, refused",
    [
        ("required", False, True),
        ({"type": "function", "name": "fixture"}, False, True),
        ("auto", True, True),
        ("auto", False, False),
        ("none", True, False),
    ],
)
@pytest.mark.parametrize("kind", ["function", "custom"])
def test_responses_refuses_forced_or_strict_tools(kind, tool_choice, strict, refused):
    responses = make_chat(cls=OpenAIServingResponses)
    try:
        generation = Generation([item(answer("hi"))])
        responses.tokenizer_manager.generate_request = generation
        responses.tokenizer_manager.lora_registry = None
        request = ResponsesRequest(
            model="synthetic",
            input="synthetic",
            tools=[
                {**TOOLS[0]["function"], "type": "function", "strict": strict}
                if kind == "function"
                else {"type": "custom", "name": "fixture", "strict": strict}
            ],
            tool_choice=(
                {**tool_choice, "type": kind}
                if isinstance(tool_choice, dict)
                else tool_choice
            ),
        )
        response = asyncio.run(responses.create_responses(request, Mock(headers={})))
    finally:
        reset_context()
    body = getattr(response, "body", b"")
    rejected = b"/v1/chat/completions" in body
    assert rejected is refused
    if refused:
        assert response.status_code == 400
        assert generation.generated == 0


def test_internal_error_body_is_fixed(chat):
    response, _, _ = run(chat, [RuntimeError("SECRET")], stream=False)
    status, body = result(response)
    assert (status, body["error"]["message"]) == (500, "Internal server error.")
