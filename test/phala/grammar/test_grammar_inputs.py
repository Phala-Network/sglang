"""Startup stop tokens, uniqueItems and tool schema patterns."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from jsonschema import Draft202012Validator
from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    create_grammar_backend,
    grammar_stop_token_ids,
    register_grammar_backend,
)
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    validate_xgrammar_json_schema,
)
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context


class TestStartupStopTokens(unittest.TestCase):
    def test_tokenizer_stop_tokens_join_config_eos(self):
        tokenizer = SimpleNamespace(eos_token_id=1, additional_stop_token_ids={3})
        self.assertEqual(grammar_stop_token_ids(tokenizer, {0, 2}), {0, 1, 2, 3})
        self.assertIsNone(grammar_stop_token_ids(SimpleNamespace(), None))

    def test_backend_factory_receives_them(self):
        received = {}

        def init_fn(server_args, tokenizer, vocab_size, eos_token_ids):
            received["eos"] = eos_token_ids
            return MagicMock(spec=BaseGrammarBackend)

        register_grammar_backend("phala_capture_stop", init_fn)
        override = get_context().override_server_args(
            grammar_backend="phala_capture_stop"
        )
        override.install()
        self.addCleanup(override.restore)
        tokenizer = SimpleNamespace(eos_token_id=1, additional_stop_token_ids={3})
        create_grammar_backend(MagicMock(), tokenizer, 50000, {0})
        self.assertEqual(received["eos"], {0, 1, 3})

    @patch.object(XGrammarGrammarBackend, "_new_framing_compiler")
    def test_init_xgrammar_tokenizer_keeps_its_stops_and_adds_model_eos(self, _):
        info = TokenizerInfo([chr(i) for i in range(16)], stop_token_ids=[2])
        for own, expected in ((None, [2, 5]), (4, [4, 5]), ([4, 6], [4, 5, 6])):
            tokenizer = SimpleNamespace(init_xgrammar=lambda own=own: (info, own))
            backend = XGrammarGrammarBackend(tokenizer, 16, model_eos_token_ids=[5])
            self.assertEqual(backend.override_stop_tokens, expected)


class TestUniqueItems(unittest.TestCase):
    schema = {"type": "array", "items": {"type": "string"}, "uniqueItems": True}

    def test_false_is_no_constraint(self):
        validate_xgrammar_json_schema({"type": "array", "uniqueItems": False})

    def test_switch_accepts_only_unique_items(self):
        with self.assertRaisesRegex(UnsupportedJSONSchemaFeature, "uniqueItems"):
            validate_xgrammar_json_schema(self.schema)
        with envs.SGLANG_XGRAMMAR_ALLOW_UNIQUE_ITEMS.override(True):
            validate_xgrammar_json_schema(self.schema)
            with self.assertRaisesRegex(UnsupportedJSONSchemaFeature, "multipleOf"):
                validate_xgrammar_json_schema({**self.schema, "multipleOf": 2})


class TestToolSchemaPattern(unittest.TestCase):
    def test_ecma_pattern_is_valid_structure(self):
        # serving_chat checks tool schemas with format_checker=None for this.
        Draft202012Validator.check_schema(
            {"type": "string", "pattern": r"\p{Z}"}, format_checker=None
        )


if __name__ == "__main__":
    unittest.main()
