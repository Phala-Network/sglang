"""A real K3 chat handler over synthetic generation: no model, tokenizer or GPU."""

import asyncio
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.function_call.kimik3_format import (
    ARGUMENT_CLOSE,
    CALL_CLOSE,
    MESSAGE_CLOSE,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs


def argument(key, kind, value):
    raw = value if kind == "string" else json.dumps(value, ensure_ascii=False)
    return f'<|open|>argument key="{key}" type="{kind}"<|sep|>{raw}{ARGUMENT_CLOSE}'


def call(*arguments, name="fixture", index=1):
    return (
        f'<|open|>call tool="{name}" index="{index}"<|sep|>'
        + "".join(arguments)
        + CALL_CLOSE
    )


def section(*calls):
    return TOOLS_OPEN + "".join(calls) + TOOLS_CLOSE + MESSAGE_CLOSE


def item(text, *, index=0, finish="stop", completion_tokens=11, **finish_extra):
    return {
        "text": text,
        "index": index,
        "output_ids": [],
        "meta_info": {
            "id": f"synthetic-{index}",
            "prompt_tokens": 13,
            "completion_tokens": completion_tokens,
            "cached_tokens": 0,
            "output_token_logprobs_length": 0,
            "weight_version": "synthetic",
            "finish_reason": (
                {"type": finish, "matched": None, **finish_extra} if finish else None
            ),
        },
    }


class Generation:
    """Synthetic engine output (an exception item is raised, as the tokenizer
    manager does); records how far it was consumed and closed."""

    def __init__(self, items):
        self.items, self.generated, self.closed = items, 0, False

    async def __call__(self, *args):
        try:
            for value in self.items:
                self.generated += 1
                if isinstance(value, BaseException):
                    raise value
                yield copy.deepcopy(value)
        finally:
            self.closed = True


def make_chat(
    *, tool_call_parser="kimi_k3", reasoning_parser="kimi_k3", cls=OpenAIServingChat
):
    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            incremental_streaming_output=False,
            default_chat_template_kwargs=None,
        ),
        role="tokenizer",
    )
    config = {
        "tool_call_parser": tool_call_parser,
        "reasoning_parser": reasoning_parser,
    }
    tokenizer = Mock(chat_template=None, bos_token_id=1)
    tokenizer.encode.return_value = [1]
    tokenizer.apply_chat_template = Mock(return_value=[1, 2, 3])
    model_config = Mock(is_multimodal=False, vocab_size=32000, context_len=1 << 20)
    model_config.get_default_sampling_params.return_value = {}
    model_config.hf_config = Mock(architectures=["KimiK31ForCausalLM"])
    model_config.hf_config.model_type = "kimi_k31"
    tm = Mock(
        tokenizer=tokenizer,
        model_config=model_config,
        model_path="dummy",
        served_model_name="synthetic",
        request_logger=Mock(log_requests=False, log_requests_level=0),
    )
    tm.config_value = config.get
    tm.create_abort_task.return_value = None
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format="string",
        completion_template_name=None,
        reasoning_config=None,
        force_reasoning=False,
        jinja_template_may_reorder_tool_results=False,
        python_chat_template=None,
    )
    return cls(tm, template_manager)


def run(chat, items, **body):
    """One request through handle_request; a stream is read to its end."""
    generation = Generation(items)
    chat.tokenizer_manager.generate_request = generation
    body.setdefault("model", "synthetic")
    body.setdefault("messages", [{"role": "user", "content": "synthetic"}])
    request = ChatCompletionRequest(**body)

    async def go():
        response = await chat.handle_request(request, Mock(headers={}))
        if request.stream and hasattr(response, "body_iterator"):
            chunks = [chunk async for chunk in response.body_iterator]
            return response, "".join(chunks)
        return response, None

    response, wire = asyncio.run(go())
    return response, wire, generation


def events(wire):
    data = [line[6:] for line in wire.splitlines() if line.startswith("data: ")]
    assert data.count("[DONE]") == 1 and data[-1] == "[DONE]"
    return [json.loads(value) for value in data[:-1]]


def finishes(wire):
    return [
        (choice["index"], choice["finish_reason"])
        for event in events(wire)
        for choice in event.get("choices", [])
        if choice.get("finish_reason")
    ]


def streamed_calls(wire):
    """The arguments each streamed tool call accumulated, by (choice, call)."""
    calls = {}
    for event in events(wire):
        for choice in event.get("choices", []):
            for delta in choice.get("delta", {}).get("tool_calls") or []:
                key = (choice["index"], delta["index"])
                entry = calls.setdefault(key, {"name": None, "arguments": ""})
                function = delta.get("function") or {}
                entry["name"] = function.get("name") or entry["name"]
                entry["arguments"] += function.get("arguments") or ""
    return calls


def result(response):
    """(status, JSON body) of a non-streamed response."""
    if hasattr(response, "model_dump"):
        return 200, json.loads(response.model_dump_json())
    return response.status_code, json.loads(response.body)
