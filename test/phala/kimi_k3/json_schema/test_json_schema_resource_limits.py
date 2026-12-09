"""Malformed identifiers, non-consuming cycles, pointer budget and bound compiles."""

import json
import time
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.json_schema_resources import (
    normalize_json_schema_resources,
    resolve_local_json_pointer,
)
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
)
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend


class TestResourceLimits(unittest.TestCase):
    def assert_reason(self, schema, reason):
        with self.assertRaises(UnsupportedJSONSchemaFeature) as caught:
            normalize_json_schema_resources(schema)
        self.assertEqual(caught.exception.reason_code, reason)

    def test_malformed_uris_are_typed_refusals(self):
        self.assert_reason({"$schema": "http://[::1#"}, "invalid_schema_dialect")
        self.assert_reason({"$id": "http://[::1#"}, "invalid_resource_identifier")
        self.assert_reason(
            {"properties": {"a": {"$id": "http://[::1"}}},
            "invalid_resource_identifier",
        )

    def test_applicator_cycles_are_refused(self):
        for schema in (
            {"allOf": [{"$ref": "#"}]},
            {"type": "string", "allOf": [{"$ref": "#"}]},
            {
                "anyOf": [{"type": "string"}, {"$ref": "#/$defs/a"}],
                "$defs": {"a": {"oneOf": [{"$ref": "#"}]}},
            },
        ):
            with self.subTest(schema=schema):
                self.assert_reason(schema, "nonconsuming_reference_cycle")
        # Recursion through a value is a consuming cycle.
        for schema in (
            {"type": "object", "properties": {"a": {"$ref": "#"}}},
            {"type": "array", "items": {"allOf": [{"$ref": "#"}]}},
        ):
            normalize_json_schema_resources(schema)

    def test_dispatch_json_refuses_applicator_cycle(self):
        backend = object.__new__(XGrammarGrammarBackend)
        backend.grammar_compiler = MagicMock()
        result = backend.dispatch_json('{"type":"string","allOf":[{"$ref":"#"}]}')
        self.assertIsInstance(result, InvalidGrammarObject)
        backend.grammar_compiler.compile_json_schema.assert_not_called()

    def test_pointer_resolution_is_budgeted(self):
        leaf = {"type": "integer"}
        for _ in range(120):
            leaf = {"properties": {"p": leaf}}
        parts = ["properties", "p"] * 120

        def pointer(i):
            # Distinct spellings of one long pointer defeat the memo.
            encoded = list(parts)
            for position in (i % 240, (i // 240) % 240):
                encoded[position] = "".join(f"%{ord(c):02X}" for c in parts[position])
            return "#/$defs/x/" + "/".join(encoded)

        schema = {
            "$defs": {"x": leaf},
            "properties": {str(i): {"$ref": pointer(i)} for i in range(9000)},
        }
        start = time.monotonic()
        self.assert_reason(schema, "schema_graph_limit")
        self.assertLess(time.monotonic() - start, 1.0)
        same = {
            "$defs": {"x": leaf},
            "properties": {str(i): {"$ref": pointer(0)} for i in range(9000)},
        }
        start = time.monotonic()
        self.assertEqual(len(normalize_json_schema_resources(same)["$defs"]), 1)
        self.assertLess(time.monotonic() - start, 1.0)

    def test_plain_resolver_refuses_nested_resource(self):
        root = {"$defs": {"r": {"$id": "inner", "$defs": {"a": {"type": "integer"}}}}}
        self.assertIsNone(resolve_local_json_pointer("#/$defs/missing", root))
        for ref in ("#/$defs/r", "#/$defs/r/$defs/a"):
            with self.assertRaises(UnsupportedJSONSchemaFeature) as caught:
                resolve_local_json_pointer(ref, root)
            self.assertEqual(caught.exception.reason_code, "nested_resource_reference")


class TestInklingCompilesBoundSchema(unittest.TestCase):
    def test_ref_length_sibling_reaches_the_compiler(self):
        from sglang.srt.constrained import inkling2_grammar

        schema = {"$ref": "#/$defs/S", "$defs": {"S": {"type": "string"}}}
        with (
            patch.object(
                inkling2_grammar.Grammar, "from_json_schema", side_effect=RuntimeError
            ) as compile_schema,
            self.assertRaises(ValueError),
        ):
            inkling2_grammar.json_response_grammar(
                json.dumps(dict(schema, minLength=2))
            )
        bound = json.loads(compile_schema.call_args.args[0])
        target = bound["$defs"][bound["$ref"].removeprefix("#/$defs/")]
        self.assertEqual(target, {"type": "string", "minLength": 2})


if __name__ == "__main__":
    unittest.main()
