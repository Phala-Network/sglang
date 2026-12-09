"""K3 JSON output owns the complete native response, including reasoning.

The K3 reasoning parser also ends reasoning at an implicit channel transition
(a response opener without the think closer) and at any spelling of a marker.
A JSON matcher deferred until the canonical think-close token sequence cannot
constrain those transitions, so this format keeps the matcher active from the
first token.
"""

from typing import Any, Optional

from sglang.srt.constrained.json_schema_validation import validate_xgrammar_json_schema
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)


def _const(text: str) -> dict:
    return {"type": "const_string", "value": text}


def _sequence(*elements: dict) -> dict:
    return {"type": "sequence", "elements": list(elements)}


def _either(*elements: dict) -> dict:
    return {"type": "or", "elements": list(elements)}


# Reasoning cannot contain a channel marker, so a closing response marker can
# never turn arbitrary reasoning into unconstrained final text.
_REASONING_EXCLUDES = [
    THINK_OPEN,
    THINK_CLOSE,
    RESPONSE_OPEN,
    RESPONSE_CLOSE,
    MESSAGE_CLOSE,
    TOOLS_OPEN,
    TOOLS_CLOSE,
]


def _reasoning_until(marker: str) -> dict:
    return {
        "type": "tag",
        "begin": "",
        "content": {"type": "any_text", "excludes": _REASONING_EXCLUDES},
        "end": marker,
    }


def json_response_format(
    schema: Any, thinking: bool, max_whitespace_cnt: Optional[int] = None
) -> dict:
    """XGrammar structural tag for a K3 response_format answer: optional
    reasoning, then the schema-bound JSON in the response channel.

    Raises UnsupportedJSONSchemaFeature (a ValueError) for schemas XGrammar
    would not enforce, as response_format does on every model.
    """
    value = {
        "type": "json_schema",
        "json_schema": validate_xgrammar_json_schema(schema),
    }
    if max_whitespace_cnt is not None:
        value["max_whitespace_cnt"] = max_whitespace_cnt
    closing = _either(
        _const(""), _const(RESPONSE_CLOSE), _const(RESPONSE_CLOSE + MESSAGE_CLOSE)
    )
    final = _sequence(value, closing)
    response_open = _either(_const(""), _const(RESPONSE_OPEN))
    if not thinking:
        return {"type": "structural_tag", "format": _sequence(response_open, final)}
    # One schema-bearing suffix rather than one per boundary branch.
    boundary = _either(
        _sequence(_reasoning_until(THINK_CLOSE), response_open),
        _reasoning_until(RESPONSE_OPEN),
    )
    return {"type": "structural_tag", "format": _sequence(boundary, final)}
