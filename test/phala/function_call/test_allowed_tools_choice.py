import unittest

from pydantic import ValidationError

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    TokenizeRequest,
)


def make_tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Call {name}",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    }


def make_allowed_choice(mode: str, *names: str) -> dict:
    return {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": mode,
            "tools": [
                {"type": "function", "function": {"name": name}} for name in names
            ],
        },
    }


def make_request(
    tool_choice: object, response_format: dict | None = None
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "Use one tool."}],
        tools=[make_tool("get_weather"), make_tool("delete_file")],
        tool_choice=tool_choice,
        response_format=response_format,
    )


class AllowedToolsProtocolTest(unittest.TestCase):
    def test_reduces_to_mode_and_allowed_tools(self):
        for mode in ("auto", "required"):
            with self.subTest(mode=mode):
                request = make_request(make_allowed_choice(mode, "get_weather"))
                self.assertEqual(request.tool_choice, mode)
                self.assertEqual(
                    [tool.function.name for tool in request.tools], ["get_weather"]
                )
                self.assertEqual(request._allowed_tool_names, {"get_weather"})
                self.assertEqual(
                    [tool.function.name for tool in request._declared_tools],
                    ["get_weather", "delete_file"],
                )

    def test_filters_message_level_tools(self):
        request = ChatCompletionRequest(
            model="test",
            messages=[
                {
                    "role": "system",
                    "content": "Tools",
                    "tools": [make_tool("get_weather"), make_tool("delete_file")],
                },
                {"role": "user", "content": "Use one tool."},
            ],
            tool_choice=make_allowed_choice("auto", "get_weather"),
        )
        self.assertEqual(
            [tool.function.name for tool in request.messages[0].tools],
            ["get_weather"],
        )
        self.assertEqual(len(request._declared_tools), 2)

    def test_rejects_invalid_empty_duplicate_and_unknown_subsets(self):
        invalid_choices = [
            make_allowed_choice("sometimes", "get_weather"),
            make_allowed_choice("required"),
            make_allowed_choice("auto", "get_weather", "get_weather"),
        ]
        for choice in invalid_choices:
            with self.subTest(choice=choice), self.assertRaises(ValidationError):
                make_request(choice)
        with self.assertRaisesRegex(
            ValidationError,
            "Allowed tool\\(s\\) not found in tools list: missing_tool.",
        ):
            make_request(make_allowed_choice("required", "missing_tool"))

    def test_required_subset_conflicts_with_response_format(self):
        request = make_request(
            make_allowed_choice("required", "get_weather"),
            response_format={"type": "json_object"},
        )
        with self.assertRaisesRegex(ValueError, "tool_choice 'required'"):
            request.to_sampling_params(
                stop=[],
                model_generation_config={},
                tool_call_constraint=("structural_tag", object()),
            )

    def test_tokenize_request_accepts_allowed_tools(self):
        request = TokenizeRequest(
            messages=[{"role": "user", "content": "hi"}],
            tools=[make_tool("get_weather"), make_tool("delete_file")],
            tool_choice=make_allowed_choice("required", "get_weather"),
        ).to_chat_completion_request()
        self.assertEqual(request.tool_choice, "required")
        self.assertEqual(
            [tool.function.name for tool in request.tools], ["get_weather"]
        )


if __name__ == "__main__":
    unittest.main()
