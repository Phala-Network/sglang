"""Phala's Kimi-K3 output contract, on upstream's K3 adapter and wire.

- A tool call under a strict tool must match the tool's original schema before
  it is final: the grammar compiles a lowered schema, and a call it lets
  through still has to be checked.
- A required or named tool choice that stops without a complete call fails.
- Under a JSON constraint the answer is JSON: protocol markers inside its
  strings are data, and no tool parser reads it.
- A selected JSON schema the grammar backend cannot enforce is refused before
  the request reaches the scheduler.
- A K3 tool grammar (required, named or strict auto) with reasoning covers
  the reasoning too: a forced turn cannot end before its call, and a call
  past any spelling of the reasoning end is constrained.
- A stream keeps its transport alive while generation advances without
  output (a typed tool argument is buffered until it is complete).

A failed check is a 500 before output; once a stream has started, the K3 wire
ends the choice with ``server_interrupted``.
"""

from __future__ import annotations

import json
from time import monotonic
from typing import Any, Callable, Optional

from fastapi import HTTPException
from jsonschema import Draft202012Validator, SchemaError
from referencing import Registry

from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    validate_xgrammar_json_schema,
)
from sglang.srt.entrypoints.openai.kimi_k3_wire import (
    KimiK3ChatWire,
    KimiK3WireResponse,
    _wants_internal_content,
)
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    MessageProcessingResult,
    Tool,
    ToolCall,
    ToolChoice,
    convert_json_schema_to_str,
)
from sglang.srt.entrypoints.openai.serving_kimi_k3 import KimiK3ChatEncodingAdapter
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.kimik3_format import MESSAGE_CLOSE, TOOLS_CLOSE
from sglang.srt.function_call.kimik3_structural_tag import get_kimik3_structural_tag
from sglang.srt.sampling.sampling_params import set_request_reasoning_in_grammar

INVALID_TOOL_OUTPUT = "Kimi K3 generated tool output is invalid."
# Seconds without output, while generation advances, before an SSE comment.
STREAM_PROGRESS_INTERVAL = 15.0
_STREAM_PROGRESS_COMMENT = ": keep-alive\n\n"


class KimiK3OutputError(Exception):
    def __init__(self, choice_index: Optional[int] = None):
        super().__init__(INVALID_TOOL_OUTPUT)
        self.choice_index = choice_index


def _reject_constant(_: str):
    raise ValueError("Non-finite constants are not JSON")


def _forces_tool_call(tool_choice: Any) -> bool:
    return tool_choice == "required" or isinstance(tool_choice, ToolChoice)


def check_tool_call(name: Optional[str], arguments: str, tools: list[Tool]) -> None:
    """Raise unless a complete call satisfies its strict tool's schema."""
    force_strict = envs.SGLANG_TOOL_STRICT_LEVEL.get() >= ToolStrictLevel.PARAMETER
    if not force_strict and not any(tool.function.strict for tool in tools):
        return
    matches = [tool for tool in tools if tool.function.name == name]
    if len(matches) != 1:
        raise KimiK3OutputError()
    function = matches[0].function
    if not function.strict and not force_strict:
        return
    # K3's native strict format reads omitted parameters as no arguments.
    schema = (
        {"type": "object", "maxProperties": 0}
        if function.parameters is None
        else function.parameters
    )
    try:
        value = json.loads(arguments, parse_constant=_reject_constant)
        # An empty registry resolves local references and retrieves nothing.
        validator = Draft202012Validator(schema, registry=Registry())
        valid = isinstance(value, dict) and validator.is_valid(value)
    except Exception:
        # Schema, instance and reference errors can quote the arguments.
        valid = False
    if not valid:
        raise KimiK3OutputError()


def check_json_schema_constraint(sampling_params: dict[str, Any]) -> None:
    """Refuse a selected JSON schema XGrammar cannot enforce, as a 400."""
    raw = sampling_params.get("json_schema")
    if raw is None:
        return
    try:
        schema = json.loads(raw) if isinstance(raw, str) else raw
        Draft202012Validator.check_schema(schema)
        validate_xgrammar_json_schema(schema)
    except UnsupportedJSONSchemaFeature as e:
        raise ValueError(
            f"Unsupported JSON schema constraint ({e.reason_code})."
        ) from None
    except (SchemaError, json.JSONDecodeError, RecursionError):
        raise ValueError("Invalid JSON schema constraint.") from None


def responses_refusal(request: Any) -> Optional[str]:
    """Why /v1/responses refuses a K3 request that needs the output contract,
    which only chat completions carry: a forced or strict tool call."""
    # K3 serves custom tools as function tools.
    tools = [t for t in request.tools or [] if t.type in ("function", "custom")]
    choice = request.effective_tool_choice()
    forced = choice == "required" or isinstance(choice, dict)
    strict = any(tool.strict for tool in tools) or (
        envs.SGLANG_TOOL_STRICT_LEVEL.get() >= ToolStrictLevel.FUNCTION
    )
    if tools and choice != "none" and (forced or strict):
        return (
            "Forced or strict tool calls on this model are supported by "
            "/v1/chat/completions only."
        )
    return None


class PhalaKimiK3WireResponse(KimiK3WireResponse):
    # A choice the engine left without a finish reason ends interrupted.
    closes_unfinished_choices = True

    def __init__(
        self,
        *,
        created: int,
        tokenizer: Any,
        checks_tools: bool,
        reports_progress: bool,
    ):
        super().__init__(created=created, tokenizer=tokenizer)
        self._checks_tools = checks_tools
        self._reports_progress = reports_progress
        self._checked_calls: dict[int, int] = {}
        self._completion_tokens: dict[int, int] = {}
        self._last_output = monotonic()

    def check_abort(
        self, finish_reason: dict[str, Any], *, stream_started: bool
    ) -> None:
        try:
            super().check_abort(finish_reason, stream_started=stream_started)
        except HTTPException as e:
            # Keep the scheduler's error type (e.g. a grammar's) on the status.
            if finish_reason.get("err_type"):
                e.error_type = finish_reason["err_type"]
            raise

    def check_tool_calls(
        self,
        request: ChatCompletionRequest,
        tool_calls: Optional[list[ToolCall]],
        finish_reason: Optional[dict[str, Any]],
        tools: list[Tool],
    ) -> Optional[str]:
        """The error message of a non-streamed choice that fails the contract."""
        if not self._checks_tools:
            return None
        try:
            for call in tool_calls or []:
                check_tool_call(call.function.name, call.function.arguments, tools)
        except KimiK3OutputError as e:
            return str(e)
        if (
            not tool_calls
            and finish_reason is not None
            and finish_reason["type"] == "stop"
            and _forces_tool_call(request.tool_choice)
        ):
            return INVALID_TOOL_OUTPUT
        return None

    def check_stream_tool_calls(
        self, index: int, parser: Any, tools: list[Tool]
    ) -> None:
        """Check the calls choice ``index`` completed, before they go out."""
        if not self._checks_tools:
            return
        detector = getattr(parser, "detector", parser)
        calls = getattr(detector, "prev_tool_call_arr", [])
        incomplete = getattr(detector, "incomplete_tool_call_indices", set())
        # K3 calls complete in order, so the checked ones are a prefix.
        complete = len(calls) - (len(calls) - 1 in incomplete)
        for call_index in range(self._checked_calls.get(index, 0), complete):
            try:
                check_tool_call(
                    calls[call_index].get("name"),
                    detector.streamed_args_for_tool[call_index],
                    tools,
                )
            except KimiK3OutputError:
                raise KimiK3OutputError(index) from None
            self._checked_calls[index] = call_index + 1

    def check_stream_finish(
        self,
        request: ChatCompletionRequest,
        index: int,
        finish_reason_type: Optional[str],
    ) -> None:
        if (
            self._checks_tools
            and finish_reason_type == "stop"
            and not self._checked_calls.get(index)
            and _forces_tool_call(request.tool_choice)
        ):
            raise KimiK3OutputError(index)

    def stream_progress(
        self, index: int, completion_tokens: int, *, sent: bool, finished: bool
    ) -> Optional[str]:
        """An SSE comment when generation advanced without output for a while;
        a stalled generator gets none, and a comment carries no model output."""
        now = monotonic()
        advanced = completion_tokens > self._completion_tokens.get(index, 0)
        self._completion_tokens[index] = completion_tokens
        if sent:
            self._last_output = now
            return None
        if (
            not self._reports_progress
            or finished
            or not advanced
            or now - self._last_output < STREAM_PROGRESS_INTERVAL
        ):
            return None
        self._last_output = now
        return _STREAM_PROGRESS_COMMENT


class PhalaKimiK3ChatWire(KimiK3ChatWire):
    def __init__(
        self,
        *,
        tokenizer: Any,
        checks_tools: bool,
        effective_tools: Callable[[ChatCompletionRequest], list[Tool]],
    ):
        super().__init__(tokenizer=tokenizer)
        self._checks_tools = checks_tools
        self._effective_tools = effective_tools

    def new_response(
        self, request: ChatCompletionRequest, *, created: int
    ) -> PhalaKimiK3WireResponse:
        return PhalaKimiK3WireResponse(
            created=created,
            tokenizer=self._tokenizer if _wants_internal_content(request) else None,
            checks_tools=self._checks_tools,
            reports_progress=bool(self._effective_tools(request)),
        )


class PhalaKimiK3ChatEncodingAdapter(KimiK3ChatEncodingAdapter):
    def __init__(
        self,
        *,
        tool_call_parser: Optional[str],
        reasoning_parser: Optional[str],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._reasoning_parser = reasoning_parser
        self.wire = PhalaKimiK3ChatWire(
            tokenizer=self._tokenizer,
            checks_tools=tool_call_parser == "kimi_k3",
            effective_tools=self._hooks.effective_tools,
        )

    def _governs_calls(
        self,
        request: ChatCompletionRequest,
        sampling_params: dict[str, Any],
        processed: MessageProcessingResult,
        parser: FunctionCallParser,
    ) -> bool:
        """Whether a forced or strict K3 tool grammar governs the request's
        calls (required, named or strict auto)."""
        constraint = processed.tool_call_constraint
        return (
            (
                _forces_tool_call(request.tool_choice)
                or request.tool_choice == "auto"
                and (
                    any(tool.function.strict for tool in parser.tools)
                    or parser.tool_strict_level >= ToolStrictLevel.FUNCTION
                )
            )
            and constraint is not None
            and constraint[0] == "structural_tag"
            # Not overridden by the request's own output constraint.
            and sampling_params.get("structural_tag")
            == convert_json_schema_to_str(constraint[1].model_dump(by_alias=True))
        )

    def prepare_sampling_params(
        self,
        request: ChatCompletionRequest,
        sampling_params: dict[str, Any],
        processed: MessageProcessingResult,
    ) -> None:
        """Called once the request's constraint is selected."""
        check_json_schema_constraint(sampling_params)
        parser = FunctionCallParser(self._hooks.effective_tools(request), "kimi_k3")
        if self._governs_calls(request, sampling_params, processed, parser):
            # The grammar ends the turn; these stops would cut string
            # arguments that contain them.
            requested = (
                request.stop if isinstance(request.stop, list) else [request.stop]
            )
            sampling_params["stop"] = [
                stop
                for stop in sampling_params.get("stop") or []
                if stop not in (TOOLS_CLOSE, MESSAGE_CLOSE) or stop in requested
            ]
            if self._reasoning_parser is not None and processed.require_reasoning:
                # The tag otherwise waits for the reasoning end, so the turn
                # could end inside the reasoning, or reach the call past a
                # marker the model spelled with other tokens. Cover it too.
                tag = get_kimik3_structural_tag(
                    parser.structural_tag_tools(),
                    request.tool_choice,
                    parallel_tool_calls=request.parallel_tool_calls,
                    covers_reasoning=True,
                )
                sampling_params["structural_tag"] = convert_json_schema_to_str(
                    tag.model_dump(by_alias=True)
                )
                set_request_reasoning_in_grammar(sampling_params, True)
        # K3 tool constraints are structural tags, so a selected JSON schema
        # is the response format's: the answer is JSON, not tool calls.
        json_answer = (
            sampling_params.get("json_schema") is not None
            and request.response_format is not None
            and request.response_format.type in ("json_object", "json_schema")
        )
        request._response_parser_json_response_format = json_answer
        # The request's own thinking, not a template's always-on reasoning: a
        # thinking-off JSON answer may end without closing its response.
        request._kimi_k3_json_thinking = (
            processed.require_reasoning if json_answer else None
        )
