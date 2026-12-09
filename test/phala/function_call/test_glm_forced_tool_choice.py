"""GLM-4.7/5.x full-assistant grammar: a forced tool call (tool_choice required or named)
leaves no room for text before the call, which a model could extend until max_tokens."""

import unittest

from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.openai.protocol import Function, Tool, ToolChoice
from sglang.srt.function_call.function_call_parser import FunctionCallParser

WEATHER = Tool(
    type="function",
    function=Function(
        name="get_weather",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    ),
)
EMAIL = Tool(
    type="function",
    function=Function(
        name="send_email",
        parameters={
            "type": "object",
            "properties": {"to": {"type": "string"}},
            "required": ["to"],
        },
    ),
)
WEATHER_CALL = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
EMAIL_CALL = (
    "<tool_call>send_email<arg_key>to</arg_key><arg_value>a@b.c</arg_value></tool_call>"
)


class TestGlmForcedToolChoice(unittest.TestCase):
    def grammar(self, tool_choice, thinking):
        parser = FunctionCallParser([WEATHER, EMAIL], "glm47")
        kind, ebnf = parser.get_structure_constraint(
            tool_choice, parallel_tool_calls=True, thinking_mode=thinking
        )
        self.assertEqual(kind, "full_assistant_ebnf")
        return ebnf

    def test_required_starts_with_a_call(self):
        for thinking, prefix in ((True, "Let me check.</think>"), (False, "")):
            with self.subTest(thinking=thinking):
                g = self.grammar("required", thinking)
                self.assertTrue(_is_grammar_accept_string(g, prefix + WEATHER_CALL))
                self.assertTrue(
                    _is_grammar_accept_string(g, prefix + WEATHER_CALL + EMAIL_CALL)
                )
                self.assertFalse(
                    _is_grammar_accept_string(g, prefix + "Sure." + WEATHER_CALL)
                )
                self.assertFalse(_is_grammar_accept_string(g, prefix + "Hello!"))

    def test_named_starts_with_that_call(self):
        named = ToolChoice(type="function", function={"name": "send_email"})
        for thinking, prefix in ((True, "Okay.</think>"), (False, "")):
            with self.subTest(thinking=thinking):
                g = self.grammar(named, thinking)
                self.assertTrue(_is_grammar_accept_string(g, prefix + EMAIL_CALL))
                self.assertFalse(_is_grammar_accept_string(g, prefix + WEATHER_CALL))
                self.assertFalse(
                    _is_grammar_accept_string(g, prefix + "Writing it." + EMAIL_CALL)
                )

    def test_forced_call_carries_its_required_arguments_once(self):
        named = ToolChoice(type="function", function={"name": "send_email"})
        for choice in ("required", named):
            with self.subTest(choice=choice):
                g = self.grammar(choice, False)
                self.assertFalse(
                    _is_grammar_accept_string(g, "<tool_call>send_email</tool_call>")
                )
                twice = EMAIL_CALL.replace(
                    "</tool_call>",
                    "<arg_key>to</arg_key><arg_value>x</arg_value></tool_call>",
                )
                self.assertFalse(_is_grammar_accept_string(g, twice))

    def test_named_is_one_call(self):
        named = ToolChoice(type="function", function={"name": "send_email"})
        g = self.grammar(named, False)
        self.assertFalse(_is_grammar_accept_string(g, EMAIL_CALL + EMAIL_CALL))
        self.assertTrue(
            _is_grammar_accept_string(
                self.grammar("required", False), EMAIL_CALL + WEATHER_CALL
            )
        )

    def test_auto_still_allows_text_and_no_call(self):
        g = self.grammar("auto", True)
        self.assertTrue(_is_grammar_accept_string(g, "Hm.</think>Hello!"))
        self.assertTrue(
            _is_grammar_accept_string(g, "Hm.</think>Checking." + WEATHER_CALL)
        )
        # Non-strict auto calls stay lenient about their arguments.
        self.assertTrue(
            _is_grammar_accept_string(
                g, "Hm.</think><tool_call>get_weather</tool_call>"
            )
        )


if __name__ == "__main__":
    unittest.main()
