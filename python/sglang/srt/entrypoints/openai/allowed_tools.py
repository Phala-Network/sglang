"""Response-side enforcement of an allowed_tools tool choice.

The request side is in ``ChatCompletionRequest._restrict_to_allowed_tools``:
prompts and grammars see only the allowed tools. Output parsing still
recognizes every declared tool, so a call outside the subset fails the
response instead of passing as text.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, Tool
    from sglang.srt.function_call.core_types import ToolCallItem

logger = logging.getLogger(__name__)

OUTPUT_ERROR = "Model generated a tool call outside allowed_tools."
_RENAME_ERROR = "Model changed a tool call name within allowed_tools output."


class AllowedToolsOutputError(ValueError):
    """Model output violated an explicit allowed_tools request."""


def output_tools(request: ChatCompletionRequest, tools: list[Tool]) -> list[Tool]:
    """The tools output parsing recognizes."""
    if request._allowed_tool_names is None:
        return tools
    return request._declared_tools


def disallowed_call(request: ChatCompletionRequest, tool_calls) -> bool:
    names = request._allowed_tool_names
    return names is not None and any(
        call.function.name not in names for call in tool_calls or ()
    )


def admit_stream_segments(
    request: ChatCompletionRequest,
    parser: Any,
    segments: list[tuple[str, list[ToolCallItem]]],
    has_tool_calls: dict[int, bool],
    index: int,
) -> list[tuple[str, list[ToolCallItem]]]:
    """Drop argument deltas of a call that has no valid name yet, and raise
    before anything of a chunk is sent if it names a tool outside the subset."""
    names = request._allowed_tool_names
    admitted_names = None
    if names is not None:
        for _, calls in segments:
            if any(call.name and call.name not in names for call in calls):
                raise AllowedToolsOutputError(OUTPUT_ERROR)
        # A parser serves one choice; it keeps the names it admitted per call.
        admitted_names = getattr(parser, "_allowed_tool_output_names", None)
        if admitted_names is None:
            admitted_names = parser._allowed_tool_output_names = {}
    result = []
    for text, calls in segments:
        kept = []
        for call in calls:
            if call.name:
                if admitted_names is not None:
                    admitted = admitted_names.setdefault(call.tool_index, call.name)
                    if admitted != call.name:
                        raise AllowedToolsOutputError(_RENAME_ERROR)
                has_tool_calls[index] = True
            elif admitted_names is not None:
                # Another call of this choice does not admit this one's arguments.
                if call.tool_index not in admitted_names:
                    continue
            elif not has_tool_calls.get(index, False):
                logger.warning(
                    "Dropping orphan tool-call delta before a valid function name "
                    "(choice=%d, tool_index=%s)",
                    index,
                    call.tool_index,
                )
                continue
            kept.append(call)
        result.append((text, kept))
    return result


def admits_unstreamed_args(
    request: ChatCompletionRequest, parser: Any, detector: Any, tool_index: int
) -> bool:
    """Whether the arguments left at the end of a stream may be sent."""
    if request._allowed_tool_names is None:
        return True
    name = detector.prev_tool_call_arr[tool_index].get("name")
    if name and name not in request._allowed_tool_names:
        raise AllowedToolsOutputError(OUTPUT_ERROR)
    admitted_names = getattr(parser, "_allowed_tool_output_names", {})
    if tool_index not in admitted_names:
        return False
    if name and name != admitted_names[tool_index]:
        raise AllowedToolsOutputError(_RENAME_ERROR)
    return True


def stream_error(serving, error: AllowedToolsOutputError) -> str:
    return serving.create_streaming_error_response(
        str(error), err_type="InternalServerError", status_code=500
    )


def response_error(serving):
    return serving.create_error_response(
        OUTPUT_ERROR, err_type="InternalServerError", status_code=500
    )
