"""Null ``required`` / ``properties`` in tool schemas mean omitted (5decb7df4d)."""

import unittest

from jsonschema import Draft202012Validator

from sglang.srt.function_call.utils import normalize_json_schema_types


class TestNormalizeJsonSchemaNulls(unittest.TestCase):
    def _normalize(self, schema: dict) -> dict:
        normalize_json_schema_types(schema)
        Draft202012Validator.check_schema(schema)
        return schema

    def test_null_required_dropped(self):
        schema = self._normalize(
            {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": None,
            }
        )
        self.assertNotIn("required", schema)

    def test_null_properties_dropped(self):
        schema = self._normalize({"type": "object", "properties": None})
        self.assertNotIn("properties", schema)

    def test_null_required_dropped_in_nested_defs(self):
        schema = self._normalize(
            {
                "type": "object",
                "$defs": {
                    "Row": {
                        "type": "object",
                        "properties": {"id": {"type": "int"}},
                        "required": None,
                    }
                },
            }
        )
        row = schema["$defs"]["Row"]
        self.assertNotIn("required", row)
        self.assertEqual(row["properties"]["id"]["type"], "integer")

    def test_valid_required_list_preserved(self):
        schema = self._normalize(
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
            }
        )
        self.assertEqual(schema["required"], ["a"])


if __name__ == "__main__":
    unittest.main()
