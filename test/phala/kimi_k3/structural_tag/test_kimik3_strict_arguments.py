"""Strict K3 tool arguments on XGrammar 0.2.9: exact grammar or typed refusal."""

import json

import pytest
import xgrammar as xgr
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.constrained.json_schema_validation import UnsupportedJSONSchemaFeature
from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.kimik3_format import ARGUMENT_CLOSE, TOOLS_CLOSE
from sglang.srt.function_call.kimik3_structural_tag import get_kimik3_structural_tag

_CLOSE_TOKEN = "<|close|>"
_TOKEN_COMPILER = xgr.GrammarCompiler(
    xgr.TokenizerInfo(
        [bytes([token_id]) for token_id in range(256)] + [_CLOSE_TOKEN.encode()]
    )
)


def _tool(parameters, strict=True, name="lookup"):
    return Tool(
        type="function",
        function=Function(name=name, strict=strict, parameters=parameters),
    )


def _tag(parameters, strict=True):
    return get_kimik3_structural_tag(
        [_tool(parameters, strict)], tool_choice="required"
    )


def _grammar(parameters, strict=True):
    return xgr.Grammar.from_structural_tag(_tag(parameters, strict))


def _argument(key, kind, value):
    return f'<|open|>argument key="{key}" type="{kind}"<|sep|>{value}{ARGUMENT_CLOSE}'


def _json_string(key, value):
    return _argument(key, "json-string", json.dumps(value, ensure_ascii=False))


def _call(*arguments, name="lookup"):
    return (
        "<|open|>tools<|sep|>"
        f'<|open|>call tool="{name}" index="1"<|sep|>'
        + "".join(arguments)
        + "<|close|>call<|sep|>"
        + TOOLS_CLOSE
    )


def _accepts(grammar, *arguments):
    return _is_grammar_accept_string(grammar, _call(*arguments))


def _token_accepts(tag, text):
    matcher = xgr.GrammarMatcher(_TOKEN_COMPILER.compile_structural_tag(tag))
    pieces = text.split(_CLOSE_TOKEN)
    for index, piece in enumerate(pieces):
        for byte in piece.encode():
            if not matcher.accept_token(byte):
                return False
        if index < len(pieces) - 1 and not matcher.accept_token(256):
            return False
    return matcher.is_completed()


def _refusal(parameters):
    with pytest.raises(UnsupportedJSONSchemaFeature) as caught:
        _tag(parameters)
    return caught.value.reason_code


def _annotate(additional=False, label=None):
    return {
        "type": "object",
        "properties": {
            "label": label or {"type": "string"},
            "score": {"type": "integer"},
        },
        "required": ["label"],
        "additionalProperties": additional,
    }


def test_free_text_string_cannot_close_itself_early():
    """A free-text value must not end early and smuggle further arguments in."""
    tag = _tag(_annotate())
    grammar = xgr.Grammar.from_structural_tag(tag)
    label = _argument("label", "string", "sample")
    assert _accepts(grammar, label)
    assert _accepts(grammar, _argument("label", "string", "a<b|c>d"))
    assert _accepts(grammar, _json_string("label", f"a{ARGUMENT_CLOSE}b"))
    for smuggled in (
        (label, _argument("bogus", "string", "x")),
        (label, _argument("score", "string", "high")),
        (_argument("label", "string", f"a{ARGUMENT_CLOSE}b"),),
    ):
        assert not _accepts(grammar, *smuggled), smuggled
        assert not _token_accepts(tag, _call(*smuggled)), smuggled


def test_constrained_strings_keep_the_raw_k31_wire_type():
    """K3.1's encoder writes only raw type="string" values (D1)."""
    grammar = _grammar(
        {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["fast", "slow"]},
                "code": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "day": {"type": "string", "format": "date"},
                "tag": {"type": "string", "maxLength": 4},
            },
            "required": ["mode", "code", "day", "tag"],
            "additionalProperties": False,
        }
    )

    def call(mode="fast", code="ABC", day="2024-01-31", tag="t1"):
        return (
            _argument("mode", "string", mode),
            _argument("code", "string", code),
            _argument("day", "string", day),
            _argument("tag", "string", tag),
        )

    assert _accepts(grammar, *call())
    for bad in (
        call(mode="medium"),
        call(code="AB"),
        call(day="31/01/2024"),
        call(tag="12345"),
    ):
        assert not _accepts(grammar, *bad), bad
    assert not _accepts(grammar, _json_string("mode", "fast"), *call()[1:]), (
        "json-string is only for values raw text cannot carry"
    )


@pytest.mark.parametrize(
    "value",
    [
        {"type": "string", "minLength": 1},
        {"type": "string", "maxLength": 40},
        {"type": "string", "pattern": "^.+$"},
        {"type": "string", "format": "email"},
    ],
)
def test_constrained_strings_are_raw_only(value):
    """XGrammar's constrained JSON strings take no escapes: raw text only.

    Known gap: a raw value whose language contains the close marker (e.g.
    minLength alone) can still emit it, and the detector splits there.
    """
    grammar = _grammar(_single_value(value))
    sample = "a@b.co" if value.get("format") == "email" else 'a\n"b'
    assert _accepts(grammar, _argument("v", "string", sample))
    assert not _accepts(grammar, _json_string("v", sample))


@pytest.mark.parametrize("definitions_key", ["$defs", "definitions"])
def test_root_ref_uses_the_original_document_for_property_refs(definitions_key):
    parameters = {
        "$ref": f"#/{definitions_key}/Root",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Lookup",
        "description": "A referenced parameter object",
        definitions_key: {
            "Root": {"$ref": f"#/{definitions_key}/Parameters"},
            "Parameters": {
                "type": "object",
                definitions_key: {"Value": {"type": "string"}},
                "properties": {
                    "x": {
                        "$ref": f"#/{definitions_key}/Value",
                        "description": "Keep the reference's original document",
                    },
                    "nested": {
                        "type": "array",
                        "items": {"$ref": f"#/{definitions_key}/Value"},
                    },
                },
                "required": ["x"],
                "additionalProperties": False,
            },
            "Value": {"type": "integer", "minimum": 1, "maximum": 3},
        },
    }
    original = json.dumps(parameters, sort_keys=True)
    grammar = _grammar(parameters)
    assert _accepts(
        grammar, _argument("x", "number", "2"), _argument("nested", "array", "[1,3]")
    )
    for arguments in (
        (),
        (_argument("x", "string", "2"),),
        (_argument("x", "number", "4"),),
        (_argument("x", "number", "2"), _argument("extra", "number", "1")),
        (_argument("x", "number", "2"), _argument("nested", "array", '["1"]')),
    ):
        assert not _accepts(grammar, *arguments)
    assert json.dumps(parameters, sort_keys=True) == original


def test_root_ref_decodes_json_pointer_escapes():
    grammar = _grammar(
        {
            "$ref": "#/$defs/Root~1name~0",
            "$defs": {
                "Root/name~": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                    "additionalProperties": False,
                }
            },
        }
    )
    assert _accepts(grammar, _argument("x", "number", "1"))
    assert not _accepts(grammar)


def test_recursive_root_reference_is_rehomed():
    grammar = _grammar(
        {
            "type": "object",
            "properties": {"n": {"type": "integer"}, "child": {"$ref": "#"}},
            "required": ["n"],
            "additionalProperties": False,
        }
    )
    assert _accepts(
        grammar,
        _argument("n", "number", "1"),
        _argument("child", "object", '{"n":2,"child":{"n":3}}'),
    )
    assert not _accepts(
        grammar, _argument("n", "number", "1"), _argument("child", "object", "{}")
    )


def test_root_ref_additional_properties_use_original_definitions():
    grammar = _grammar(
        {
            "$ref": "#/$defs/Root",
            "$defs": {
                "Root": {
                    "type": "object",
                    "$defs": {"Extra": {"type": "string"}},
                    "properties": {"label": {"type": "string", "pattern": "[a-z]+"}},
                    "required": ["label"],
                    "additionalProperties": {"$ref": "#/$defs/Extra"},
                },
                "Extra": {"type": "integer", "minimum": 1, "maximum": 3},
            },
        }
    )
    label = _argument("label", "string", "sample")
    assert _accepts(grammar, label, _argument("extra", "number", "2"))
    for extra in (
        _argument("extra", "string", "2"),
        _argument("extra", "number", "4"),
        _argument("label", "number", "2"),
    ):
        assert not _accepts(grammar, label, extra)


@pytest.mark.parametrize("definitions_key", ["$defs", "definitions"])
def test_argument_schema_keeps_root_over_local_definitions(definitions_key):
    grammar = _grammar(
        {
            "$ref": f"#/{definitions_key}/Root",
            definitions_key: {
                "Root": {
                    "type": "object",
                    "properties": {
                        "nested": {
                            "type": "array",
                            definitions_key: {"Value": {"type": "string"}},
                            "items": {"$ref": f"#/{definitions_key}/Value"},
                        }
                    },
                    "required": ["nested"],
                    "additionalProperties": False,
                },
                "Value": {"type": "integer"},
            },
        }
    )
    assert _accepts(grammar, _argument("nested", "array", "[1]"))
    assert not _accepts(grammar, _argument("nested", "array", '["bad"]'))


@pytest.mark.parametrize(
    "keyword, constraint, reason",
    [
        ("maxProperties", 0, "empty_tool_arguments"),
        ("not", {"required": ["x"]}, "empty_tool_arguments"),
        (
            "dependentSchemas",
            {"x": {"required": ["y"]}},
            "unsupported_tool_root_keyword",
        ),
        ("patternProperties", {"^x$": {"minimum": 2}}, "unsupported_tool_root_keyword"),
        ("propertyNames", {"enum": ["y"]}, "unsupported_tool_root_keyword"),
        ("unevaluatedProperties", False, "unsupported_tool_root_keyword"),
        ("const", {"x": 1}, "unsupported_tool_root_keyword"),
        ("enum", [{"x": 1}], "unsupported_tool_root_keyword"),
    ],
)
def test_root_keywords_without_an_exact_grammar_are_refused(
    keyword, constraint, reason
):
    parameters = {
        "type": "object",
        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
        keyword: constraint,
    }
    assert _refusal(parameters) == reason


@pytest.mark.parametrize(
    "trivial", [{"minProperties": 1}, {"maxProperties": 2}, {"dependentRequired": {}}]
)
def test_trivially_true_presence_bounds_compile(trivial):
    parameters = {
        "type": "object",
        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
        **trivial,
    }
    grammar = _grammar(parameters)
    assert _accepts(grammar, _argument("x", "number", "1"))
    assert not _accepts(grammar)


def test_extension_keywords_are_annotations():
    grammar = _grammar(
        {
            "type": "object",
            "$defs": {"Value": {"type": "integer", "minimum": 1, "maximum": 3}},
            "properties": {"x": {"$ref": "#/$defs/Value", "x-assertion": True}},
            "required": ["x"],
            "additionalProperties": False,
            "x-unknown-constraint": True,
        }
    )
    assert _accepts(grammar, _argument("x", "number", "1"))


@pytest.mark.parametrize(
    "keyword, constraint",
    [
        ("type", "object"),
        ("properties", {"x": {"type": "integer"}}),
        ("required", ["x"]),
        ("additionalProperties", False),
        ("oneOf", [{"required": ["x"]}]),
    ],
)
def test_root_ref_assertion_siblings_are_refused(keyword, constraint):
    parameters = {
        "$ref": "#/$defs/Root",
        "$defs": {
            "Root": {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
                "additionalProperties": False,
            }
        },
        keyword: constraint,
    }
    assert _refusal(parameters) == "unsupported_reference_sibling"


@pytest.mark.parametrize(
    "keyword, constraint", [("minimum", 2), ("enum", [2]), ("type", "integer")]
)
def test_property_ref_assertion_siblings_are_refused(keyword, constraint):
    parameters = {
        "type": "object",
        "$defs": {"Value": {"type": "integer", "minimum": 1, "maximum": 3}},
        "properties": {"x": {"$ref": "#/$defs/Value", keyword: constraint}},
        "required": ["x"],
        "additionalProperties": False,
    }
    assert _refusal(parameters) == "unsupported_reference_sibling"


@pytest.mark.parametrize("ref", ["#/$defs/Missing", "https://example.com/schema", 42])
def test_unresolved_or_nonlocal_root_ref_is_refused(ref):
    assert _refusal({"$ref": ref}) == "unresolved_or_nonlocal_reference"


def test_root_reference_cycle_is_refused():
    parameters = {
        "$ref": "#/$defs/Root",
        "$defs": {
            "Root": {"$ref": "#/$defs/Alias"},
            "Alias": {"$ref": "#/$defs/Root"},
        },
    }
    assert _refusal(parameters) == "nonconsuming_reference_cycle"


@pytest.mark.parametrize("target", [True, False])
def test_root_ref_boolean_schema(target):
    parameters = {"$ref": "#/$defs/Root", "$defs": {"Root": target}}
    if not target:
        assert _refusal(parameters) == "empty_tool_arguments"
        return
    grammar = _grammar(parameters)
    assert _accepts(grammar)
    assert _accepts(grammar, _argument("x", "number", "1"))


def test_loose_tool_keeps_an_unsupported_root_schema_unconstrained():
    grammar = _grammar({"$ref": "#/$defs/Missing", "minProperties": 2}, strict=False)
    assert _accepts(grammar, _argument("custom", "string", "value"))


@pytest.mark.parametrize(
    "value",
    [
        {"type": "string", "pattern": "^[a-z]+$", "maxLength": 3},
        {"type": "string", "format": "date", "minLength": 3},
        {"anyOf": [{"type": "null"}, {"pattern": "^a", "minLength": 2}]},
        {"type": "array", "items": {"type": "string", "pattern": "^a", "maxLength": 2}},
    ],
)
def test_strict_pattern_with_length_is_refused(value):
    """XGrammar 0.2.9 drops the length; a strict tool refuses (decision N26)."""
    parameters = {
        "type": "object",
        "properties": {"v": value},
        "additionalProperties": False,
    }
    assert _refusal(parameters) == "combined_string_constraints"
    # A non-strict tool compiles no value schema at all.
    assert _accepts(_grammar(parameters, strict=False), _argument("v", "string", "x"))


def test_strict_pattern_with_ref_length_is_refused():
    parameters = {
        "type": "object",
        "properties": {"v": {"$ref": "#/$defs/S", "maxLength": 3}},
        "$defs": {"S": {"type": "string", "pattern": "^[a-z]+$"}},
    }
    assert _refusal(parameters) == "combined_string_constraints"


@pytest.mark.parametrize(
    "value, accepted, rejected",
    [
        ({"type": "string", "enum": ["x", "long"], "minLength": 2}, ["long"], ["x"]),
        ({"type": "integer", "enum": [1, 5], "minimum": 3}, [5], [1]),
        ({"type": "string", "enum": ["a", 1]}, ["a"], [1]),
        (
            {
                "type": "object",
                "properties": {"k": {"enum": ["a", "bb"], "maxLength": 1}},
            },
            [{"k": "a"}],
            [{"k": "bb"}],
        ),
    ],
)
def test_finite_domains_keep_their_sibling_assertions(value, accepted, rejected):
    """XGrammar compiles enum/const alone; siblings must filter the domain."""
    grammar = _grammar(
        {
            "type": "object",
            "properties": {"v": value},
            "required": ["v"],
            "additionalProperties": False,
        }
    )

    def wire(item):
        if isinstance(item, str):
            return _argument("v", "string", item)
        kind = "object" if isinstance(item, dict) else "number"
        return _argument("v", kind, json.dumps(item))

    for item in accepted:
        assert _accepts(grammar, wire(item)), item
    for item in rejected:
        assert not _accepts(grammar, wire(item)), item


def test_unsatisfiable_finite_domains():
    empty = {"type": "string", "const": "x", "maxLength": 0}
    assert (
        _refusal({"type": "object", "properties": {"v": empty}, "required": ["v"]})
        == "empty_tool_arguments"
    )
    grammar = _grammar(
        {"type": "object", "properties": {"v": empty}, "additionalProperties": False}
    )
    assert _accepts(grammar)
    # An empty item schema leaves only the empty array.
    grammar = _grammar(
        {
            "type": "object",
            "properties": {"v": {"type": "array", "items": empty}},
            "required": ["v"],
            "additionalProperties": False,
        }
    )
    assert _accepts(grammar, _argument("v", "array", "[]"))
    assert not _accepts(grammar, _argument("v", "array", '["x"]'))
    nested = {"type": "object", "properties": {"k": empty}}
    assert (
        _refusal({"type": "object", "properties": {"v": nested}})
        == "unsatisfiable_value_domain"
    )


def test_unreferenced_definition_does_not_relax_other_arguments():
    grammar = _grammar(
        {
            "type": "object",
            "properties": {"amount": {"$ref": "#/$defs/Money"}},
            "required": ["amount"],
            "additionalProperties": False,
            "$defs": {
                "Money": {"type": "integer"},
                "Loc": {
                    "type": "object",
                    "properties": {"город": {"type": "string"}},
                },
            },
        }
    )
    assert _accepts(grammar, _argument("amount", "number", "5"))
    assert not _accepts(grammar, _argument("amount", "string", "five"))


def test_additional_properties_default_to_any_value():
    grammar = _grammar(
        {
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "required": ["label"],
        }
    )
    assert _accepts(
        grammar,
        _argument("label", "string", "sample"),
        _argument("confidence", "number", "0.9"),
    )


@pytest.mark.parametrize("additional", [True, {"type": "string"}])
def test_additional_properties_do_not_relax_declared_keys(additional):
    grammar = _grammar(
        _annotate(additional, label={"type": "string", "pattern": "[a-z]+"})
    )
    label = _argument("label", "string", "sample")
    assert _accepts(grammar, label, _argument("note", "string", "x"))
    assert _accepts(grammar, label, _argument("score", "number", "3"))
    assert not _accepts(grammar, label, _argument("score", "string", "high"))
    assert not _accepts(grammar, label, _argument("label", "string", "again"))


def test_dynamic_keys_exclude_only_the_exact_declared_names():
    grammar = _grammar(
        {
            "type": "object",
            "properties": {"data": {"type": "integer"}, "database": {"type": "string"}},
            "additionalProperties": True,
        }
    )
    for key in ("dat", "datab", "databases", "data_x", "d", "x"):
        assert _accepts(grammar, _argument(key, "string", "v")), key
    assert not _accepts(grammar, _argument("data", "string", "v"))
    assert not _accepts(grammar, _argument("database", "number", "1"))


def test_dynamic_argument_key_accepts_unicode_without_xgrammar_warning(capfd):
    grammar = _grammar({"type": "object", "properties": {"置信": {"type": "integer"}}})
    assert _accepts(grammar, _argument("置信度", "number", "0.9"))
    assert not _accepts(grammar, _argument("置信", "string", "x"))
    assert "Negative Character class" not in capfd.readouterr().err


def test_empty_closed_object_accepts_no_arguments_only():
    grammar = _grammar(
        {"type": "object", "properties": {}, "additionalProperties": False}
    )
    assert _accepts(grammar)
    assert not _accepts(grammar, _argument("unexpected", "string", "value"))


def _single_value(value, required=True):
    return {
        "type": "object",
        "properties": {"v": value},
        "required": ["v"] if required else [],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "value, reason",
    [
        ({"type": "array", "uniqueItems": True}, "unsupported_schema_constraint"),
        ({"type": "integer", "not": {"const": 3}}, "unsupported_schema_constraint"),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "dependentRequired": {"a": ["b"]},
            },
            "unsupported_schema_constraint",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {}, "b": {}},
                "if": {"required": ["a"]},
                "then": {"required": ["b"]},
            },
            "unsupported_schema_constraint",
        ),
        (
            {"type": "array", "contains": {"type": "integer"}},
            "unsupported_schema_constraint",
        ),
        ({"type": "string", "format": "regex"}, "unsupported_schema_constraint"),
        (
            {"allOf": [{"pattern": "^a"}, {"pattern": "b$"}], "type": "string"},
            "unsupported_all_of",
        ),
        (
            {"type": "string", "pattern": "^a", "anyOf": [{"pattern": "b$"}]},
            "unsupported_applicator_siblings",
        ),
        (
            {"oneOf": [{"type": "integer"}, {"type": "number", "minimum": 2}]},
            "overlapping_one_of",
        ),
    ],
)
def test_value_logic_xgrammar_compiles_loosely_is_refused(value, reason):
    """Each value document is validated as response_format is (review B1)."""
    assert _refusal(_single_value(value)) == reason


def test_untyped_any_of_branches_inherit_the_parent_type():
    """Parent assertions move into untyped branches (review S4)."""
    value = {
        "type": "integer",
        "minimum": 0,
        "anyOf": [{"maximum": 5}, {"minimum": 10}],
    }
    for required in (True, False):
        grammar = _grammar(_single_value(value, required))
        for number, valid in [
            (-1, False),
            (0, True),
            (5, True),
            (7, False),
            (12, True),
        ]:
            assert _accepts(grammar, _argument("v", "number", str(number))) == valid
        assert not _accepts(grammar, _argument("v", "string", "a"))
        assert _accepts(grammar) == (not required)


def test_value_branches_keep_their_own_wire_types():
    grammar = _grammar(
        _single_value(
            {
                "anyOf": [
                    {"type": "integer", "maximum": 3},
                    {"type": "number", "minimum": 10.5},
                    {"type": "string", "enum": ["auto"]},
                ]
            }
        )
    )
    for wire, valid in [
        (_argument("v", "number", "2"), True),
        (_argument("v", "number", "5"), False),
        (_argument("v", "number", "11.5"), True),
        (_argument("v", "string", "auto"), True),
        (_argument("v", "string", "manual"), False),
    ]:
        assert _accepts(grammar, wire) == valid, wire


def test_value_required_must_be_declared():
    value = {"type": "object", "properties": {"a": {}}, "required": ["x"]}
    assert _refusal(_single_value(value)) == "undeclared_required_property"
