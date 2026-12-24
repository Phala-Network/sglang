"""CPU-only checks against the installed Qwen4 runtime; no weights or server."""

import logging
from types import SimpleNamespace

import pytest
from torch import nn

from sglang.srt.arg_groups.fields.lora import SUPPORTED_LORA_TARGET_MODULES
from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.lora.utils import auto_detect_lora_target_modules, get_hidden_dim
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpVLModel,
)


def test_qwen4_adapter_dimensions():
    # Use the serving wrapper and its real decoder methods without allocating
    # weights. Keep the linear-attention input distinct from the residual width.
    text = Qwen4ExpVLModel.__new__(Qwen4ExpVLModel)
    nn.Module.__init__(text)
    text.config = SimpleNamespace(
        hidden_size=2048,
        head_dim=256,
        num_attention_heads=16,
        linear_value_head_dim=128,
        linear_num_value_heads=32,
    )
    text.hidden_size = text.config.hidden_size
    model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    nn.Module.__init__(model)
    model.model = text
    targets = auto_detect_lora_target_modules(model)
    for path, shape in (
        ("linear_attn.out_proj", (4096, 2048)),
        ("self_attn.o_proj", (4096, 2048)),
        ("ffn_out", (2048, 2048)),
    ):
        name = path.split(".")[-1]
        assert name in SUPPORTED_LORA_TARGET_MODULES
        assert name in targets
        assert model.should_apply_lora(f"model.layers.0.{path}")
        assert get_hidden_dim(name, text.config, model, 0) == shape
    assert not model.should_apply_lora("visual.blocks.0.attn.out_proj")


@pytest.mark.parametrize("stream", [False, True])
def test_qwen4_malformed_tool_diagnostics_are_private(caplog, stream):
    marker = "private_qwen4_e91aa6"
    tool = Tool(
        type="function",
        function=Function(
            name=marker,
            parameters={"type": "object", "properties": {"s": {"type": "string"}}},
        ),
    )
    parser = FunctionCallParser([tool], "qwen4")
    output = (
        f"<tool_call>\n<function={marker}>\n<parameter=s>\n{marker}\n</parameter>\n"
        f"{marker}\n</function>\n</tool_call>"
    )
    logger = type(parser.detector).__module__
    with caplog.at_level(logging.DEBUG, logger=logger):
        if stream:
            for chunk in (output[:-5], output[-5:]):
                parser.parse_stream_chunk(chunk)
            parser.parse_stream_end()
        else:
            parser.parse_non_stream(output)
    error = parser.detector.parse_error
    assert error.error_type == "malformed_tool_call"
    assert marker not in str(error)
    diagnostics = [record for record in caplog.records if record.name == logger]
    assert diagnostics
    assert marker not in caplog.text
    assert all(marker not in repr(record.args) for record in diagnostics)
