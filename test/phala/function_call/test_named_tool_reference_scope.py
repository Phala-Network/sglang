"""Named-tool schema wrappers keep their local reference roots (upstream #46810
replaced the fork fix f60b85bb93; these are its regressions)."""

import copy
import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.openai.protocol import ToolChoice
from sglang.srt.function_call.utils import get_json_schema_constraint as BUILD


def tool(name, parameters):
    return SimpleNamespace(function=SimpleNamespace(name=name, parameters=parameters))


def named(name):
    return ToolChoice(function={"name": name})


class NamedToolReferenceScopeTests(unittest.TestCase):
    def test_named_local_reference_root_survives_array_wrapper(self):
        for key in ("$defs", "definitions"):
            with self.subTest(key=key):
                parameters = {
                    "type": "object",
                    key: {"city": {"type": "string", "enum": ["Paris"]}},
                    "properties": {"city": {"$ref": f"#/{key}/city"}},
                    "required": ["city"],
                }
                schema = BUILD([tool("weather", parameters)], named("weather"), False)
                reference = schema["items"]["properties"]["parameters"]["properties"][
                    "city"
                ]["$ref"]
                resolved = schema
                for part in reference.removeprefix("#/").split("/"):
                    resolved = resolved[part]
                self.assertEqual(resolved, {"type": "string", "enum": ["Paris"]})
                self.assertEqual(schema["maxItems"], 1)

    def test_named_only_retains_selected_tool_definitions(self):
        selected = {"$defs": {"value": {"type": "integer"}}}
        other = {"$defs": {"value": {"type": "string"}}}
        schema = BUILD(
            [tool("selected", selected), tool("other", other)], named("selected")
        )
        self.assertEqual(schema["$defs"], selected["$defs"])
        self.assertNotIn("maxItems", schema)

    def test_plain_named_schema_and_input_remain_unchanged(self):
        parameters = {"type": "object", "properties": {"x": {"type": "string"}}}
        before = copy.deepcopy(parameters)
        schema = BUILD([tool("plain", parameters)], named("plain"), False)
        self.assertNotIn("$defs", schema)
        self.assertNotIn("definitions", schema)
        self.assertEqual(parameters, before)
        self.assertEqual(schema["items"]["properties"]["name"]["enum"], ["plain"])

    def test_required_path_still_retains_defs(self):
        parameters = {"$defs": {"value": {"type": "integer"}}}
        schema = BUILD([tool("probe", parameters)], "required", False)
        self.assertEqual(schema["$defs"], parameters["$defs"])
        self.assertEqual(schema["maxItems"], 1)

    def test_unknown_named_tool_remains_none(self):
        self.assertIsNone(BUILD([tool("probe", {})], named("absent")))


if __name__ == "__main__":
    unittest.main()
