"""XGrammar dispatch_json compiles the reference-bound schema only when it differs."""

import json
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend


class TestDispatchJsonNormalization(unittest.TestCase):
    def compiled_schema(self, key_string):
        backend = object.__new__(XGrammarGrammarBackend)
        backend.grammar_compiler = MagicMock()
        backend.any_whitespace = True
        backend.max_whitespace_cnt = None
        with patch.object(XGrammarGrammarBackend, "_from_context"):
            backend.dispatch_json(key_string)
        return backend.grammar_compiler.compile_json_schema.call_args.kwargs["schema"]

    def test_plain_schema_is_passed_through_verbatim(self):
        key = '{"type": "object", "properties": {"a": {"type": "integer"}}}'
        self.assertIs(self.compiled_schema(key), key)

    def test_ref_length_sibling_is_compiled_as_bound_intersection(self):
        key = json.dumps(
            {"$ref": "#/$defs/S", "$defs": {"S": {"type": "string"}}, "minLength": 2}
        )
        schema = json.loads(self.compiled_schema(key))
        target = schema["$defs"][schema["$ref"].removeprefix("#/$defs/")]
        self.assertEqual(target, {"type": "string", "minLength": 2})


if __name__ == "__main__":
    unittest.main()
