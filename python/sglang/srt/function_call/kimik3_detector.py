import json
import logging
import re
from typing import List, Literal, Optional, Union

from xgrammar import StructuralTag

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.kimik3_format import (
    ARGUMENT_CLOSE,
    CALL_CLOSE,
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
    partial_suffix_len,
    strip_partial_marker_suffix,
    strip_response_wrappers,
)
from sglang.srt.function_call.kimik3_structural_tag import (
    get_kimik3_auto_tool_call_structural_tag,
    get_kimik3_structural_tag,
)

logger = logging.getLogger(__name__)

_CALL_OPEN_RE = re.compile(
    r"<\|open\|>call\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>", re.DOTALL
)
_ARG_OPEN_RE = re.compile(
    r"<\|open\|>argument\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>", re.DOTALL
)
_CALL_BOUNDARY_RE = re.compile(
    "|".join(map(re.escape, ("<|open|>argument", CALL_CLOSE, TOOLS_CLOSE)))
)
_TYPED_VALUE_SCAN_RE = re.compile(r'["\\]|' + re.escape(ARGUMENT_CLOSE))
_WIRE_TYPES = frozenset(
    ("string", "json-string", "number", "boolean", "array", "object", "null")
)
_INVALID = object()
_ATTR_RE = re.compile(r'(?P<k>\w+)="(?P<v>[^"]*)"')


def _unescape_attr(value: str) -> str:
    return value.replace("&quot;", '"').replace("&amp;", "&")


def _parse_attrs(attrs: str) -> dict:
    return {m["k"]: _unescape_attr(m["v"]) for m in _ATTR_RE.finditer(attrs)}


def _scan_typed_value(text: str, pos: int, in_string: bool) -> tuple[int, int, bool]:
    """Find the argument close that ends a JSON value: the first one outside
    a JSON string. Returns (end or -1, resume pos, resume in_string)."""
    while m := _TYPED_VALUE_SCAN_RE.search(text, pos):
        token = m.group()
        if token == ARGUMENT_CLOSE:
            if not in_string:
                return m.start(), pos, in_string
        elif token == '"':
            in_string = not in_string
        elif in_string:
            pos = m.end() + 1  # Skip the escaped character.
            continue
        pos = m.end()
    return -1, pos, in_string


def _decode_typed_value(wire_type: str, raw: str):
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return _INVALID
    if wire_type == "json-string" and not isinstance(value, str):
        return _INVALID
    return value


class KimiK3Detector(BaseFormatDetector):
    """Detector for the Kimi K3 XTML tool-call format.

    K3 emits tool calls in a ``tools`` channel built from dedicated special
    tokens; the plain reply lives in a preceding ``response`` channel:

    ```
    <|open|>response<|sep|>text<|close|>response<|sep|>
    <|open|>tools<|sep|>
      <|open|>call tool="name" index="1"<|sep|>
        <|open|>argument key="k" type="string"<|sep|>raw text<|close|>argument<|sep|>
      <|close|>call<|sep|>
    <|close|>tools<|sep|>
    ```

    ``type="string"`` argument values are raw text and end at the first
    argument close; the other types are JSON values (``json-string`` a JSON
    string), which end at the first argument close outside a JSON string. A
    malformed call ends parsing; calls before it are kept. Attribute values
    reverse the template's ``&amp;``/``&quot;`` escaping.
    """

    def __init__(self):
        super().__init__()
        self.bot_token = TOOLS_OPEN
        self.eot_token = TOOLS_CLOSE
        self._sent_normal_idx = 0
        self._tool_pos = None
        self._in_call = False
        self._argument_type = None
        self._argument_count = 0
        self._value_scan = (0, False)
        self._malformed = False
        self.incomplete_tool_call_indices: set[int] = set()

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def supports_structural_tag(self) -> bool:
        return True

    def parses_required_natively(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(
            "Kimi K3 uses its model-native structural tag implementation"
        )

    def get_auto_tool_call_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        return get_kimik3_auto_tool_call_structural_tag(
            tools or [],
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )

    def get_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        tool_choice: Union[ToolChoice, Literal["auto", "required", "none"]] = "auto",
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> StructuralTag:
        return get_kimik3_structural_tag(
            tools=tools or [],
            tool_choice=tool_choice,
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )

    def _parse_argument(self, text: str, start: int) -> tuple[str, object, int] | None:
        arg = _ARG_OPEN_RE.match(text, start)
        if arg is None:
            return None
        attrs = _parse_attrs(arg["attrs"])
        wire_type = attrs.get("type", "string")
        if wire_type not in _WIRE_TYPES:
            return None
        if wire_type == "string":
            end = text.find(ARGUMENT_CLOSE, arg.end())
            value = text[arg.end() : end]
        else:
            end = _scan_typed_value(text, arg.end(), False)[0]
            value = _decode_typed_value(wire_type, text[arg.end() : end])
        if end == -1 or value is _INVALID:
            return None
        return attrs.get("key", ""), value, end + len(ARGUMENT_CLOSE)

    def _parse_calls(self, section: str) -> List[dict]:
        calls = []
        pos = 0
        while call := _CALL_OPEN_RE.search(section, pos):
            tools_end = section.find(TOOLS_CLOSE, pos)
            if tools_end != -1 and tools_end < call.start():
                break
            pos = call.end()
            arguments = {}
            while boundary := _CALL_BOUNDARY_RE.search(section, pos):
                if section[pos : boundary.start()].strip():
                    return calls
                marker = boundary.group()
                if marker == TOOLS_CLOSE:
                    return calls
                if marker == CALL_CLOSE:
                    tool_name = _parse_attrs(call["attrs"]).get("tool", "")
                    if tool_name:
                        calls.append(
                            {
                                "name": tool_name,
                                "arguments": json.dumps(arguments, ensure_ascii=False),
                            }
                        )
                    pos = boundary.end()
                    break
                argument = self._parse_argument(section, boundary.start())
                if argument is None:
                    return calls
                key, value, pos = argument
                arguments[key] = value
            else:
                break
        return calls

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        open_idx = text.find(self.bot_token)
        if open_idx == -1:
            return StreamingParseResult(normal_text=strip_response_wrappers(text))
        # Computed outside the try so the error path can reuse it instead of
        # falling back to raw text, which would ship the XTML tools markup to
        # the client.
        before = strip_response_wrappers(text[:open_idx])
        try:
            # A tools close inside an argument value does not end the section.
            section = text[open_idx + len(self.bot_token) :]
            calls = [
                ToolCallItem(
                    tool_index=i,
                    name=call["name"],
                    parameters=call["arguments"],
                )
                for i, call in enumerate(self._parse_calls(section))
            ]
            return StreamingParseResult(normal_text=before, calls=calls)
        except Exception as e:
            logger.error("Error in Kimi K3 detect_and_parse: %s", e, exc_info=True)
            return StreamingParseResult(normal_text=before)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        self._buffer += new_text
        try:
            open_idx = self._buffer.find(self.bot_token)
            if open_idx == -1:
                return StreamingParseResult(normal_text=self._emit_normal_text())

            normal_text = self._emit_normal_text(limit=open_idx)
            if self._tool_pos is None:
                self._tool_pos = open_idx + len(self.bot_token)
            calls = self._stream_calls()
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(
                "Error in Kimi K3 parse_streaming_increment: %s", e, exc_info=True
            )
            # _sent_normal_idx indexes into _buffer, so it must be reset with it;
            # otherwise every later _emit_normal_text sees limit <= _sent_normal_idx
            # and silently drops the rest of the response.
            self._buffer = ""
            self._sent_normal_idx = 0
            self._tool_pos = None
            self._in_call = False
            self._argument_type = None
            self._argument_count = 0
            self._malformed = False
            return StreamingParseResult()

    def _stream_calls(self) -> list[ToolCallItem]:
        """Convert XTML to JSON as it arrives; a non-string argument waits for its
        close marker. Malformed XTML leaves the open call incomplete."""
        calls = []

        def emit(fragment: str, source: str, name: str | None = None):
            if fragment or name:
                self.streamed_args_for_tool[self.current_tool_id] += fragment
                calls.append(
                    ToolCallItem(
                        tool_index=self.current_tool_id,
                        name=name,
                        parameters=fragment,
                        source_text=source,
                    )
                )

        while not self._malformed and self._tool_pos < len(self._buffer):
            remaining = self._buffer[self._tool_pos :]
            if self._argument_type == "string":
                end = remaining.find(ARGUMENT_CLOSE)
                count = (
                    end
                    if end >= 0
                    else len(remaining)
                    - partial_suffix_len(remaining, [ARGUMENT_CLOSE])
                )
                value = remaining[:count]
                self._tool_pos += count
                emit(json.dumps(value, ensure_ascii=False)[1:-1], value)
                if end < 0:
                    break
                emit('"', ARGUMENT_CLOSE)
                self._tool_pos += len(ARGUMENT_CLOSE)
                self._argument_type = None
                continue
            if self._argument_type is not None:
                end, *scan = _scan_typed_value(self._buffer, *self._value_scan)
                self._value_scan = tuple(scan)
                if end < 0:
                    break
                raw = self._buffer[self._tool_pos : end]
                value = _decode_typed_value(self._argument_type, raw)
                if value is _INVALID:
                    self._malformed = True
                    break
                emit(json.dumps(value, ensure_ascii=False), raw + ARGUMENT_CLOSE)
                self._tool_pos = end + len(ARGUMENT_CLOSE)
                self._argument_type = None
                continue

            # Whitespace between XTML elements is not part of any argument.
            stripped = remaining.lstrip()
            self._tool_pos += len(remaining) - len(stripped)
            remaining = stripped
            if self._in_call and remaining.startswith(CALL_CLOSE):
                emit("}", CALL_CLOSE)
                self.prev_tool_call_arr[self.current_tool_id]["arguments"] = json.loads(
                    self.streamed_args_for_tool[self.current_tool_id]
                )
                self.incomplete_tool_call_indices.discard(self.current_tool_id)
                self._in_call = False
                self._tool_pos += len(CALL_CLOSE)
                continue

            tag = "argument" if self._in_call else "call"
            header = re.match(
                rf"<\|open\|>{tag}\s+(?P<attrs>(?:(?!<\|sep\|>).)*?)<\|sep\|>",
                remaining,
                re.DOTALL,
            )
            if header is None:
                break  # Incomplete header, tools close, or malformed XTML.
            attrs = _parse_attrs(header["attrs"])
            if not self._in_call:
                name = attrs.get("tool", "")
                if not name:
                    # Skip the whole call, as the non-streaming decoder does.
                    end = remaining.find(CALL_CLOSE, header.end())
                    if end < 0:
                        break
                    self._tool_pos += end + len(CALL_CLOSE)
                    continue
                self.current_tool_id += 1
                self.prev_tool_call_arr.append({"name": name})
                self.streamed_args_for_tool.append("")
                self.incomplete_tool_call_indices.add(self.current_tool_id)
                self._argument_count = 0
                self._in_call = True
                emit("{", header[0], name=name)
            else:
                prefix = ", " if self._argument_count else ""
                prefix += json.dumps(attrs.get("key", ""), ensure_ascii=False) + ": "
                self._argument_type = attrs.get("type", "string")
                if self._argument_type not in _WIRE_TYPES:
                    self._malformed = True
                    break
                if self._argument_type == "string":
                    prefix += '"'
                emit(prefix, header[0])
                self._argument_count += 1
            self._tool_pos += header.end()
            self._value_scan = (self._tool_pos, False)
        return calls

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        open_idx = self._buffer.find(self.bot_token)
        if open_idx != -1:
            section = self._buffer[open_idx + len(self.bot_token) :]
            if not self._parse_calls(section):
                logger.warning(
                    "Kimi K3 tools section ended with no complete tool call; "
                    "dropping %d buffered chars",
                    len(section),
                )
            return StreamingParseResult()
        pending = self._emit_normal_text(limit=len(self._buffer))
        return StreamingParseResult(normal_text=strip_partial_marker_suffix(pending))

    def _emit_normal_text(self, limit: int | None = None) -> str:
        if limit is None:
            holdback = partial_suffix_len(
                self._buffer,
                [self.bot_token, RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE],
            )
            limit = len(self._buffer) - holdback
        if limit <= self._sent_normal_idx:
            return ""
        pending = self._buffer[self._sent_normal_idx : limit]
        for marker in (RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE):
            if marker in pending:
                pending = pending.replace(marker, "")
        self._sent_normal_idx = limit
        return pending
