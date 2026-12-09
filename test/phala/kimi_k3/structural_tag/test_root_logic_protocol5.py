"""K3 strict tool root logic on XGrammar 0.2.9 against an independent oracle.

Adapted from the fork's protocol4/protocol5/presence-conditional tests. Their
presence counts, dependencies, conditionals and presence logic compiled to the
budget830 build's native unordered constraints, which XGrammar 0.2.9 lacks:
those now refuse with ``unordered_constraints_unsupported``. Trivially true
forms, ``not`` constants and discriminated ``oneOf`` unions still compile.
"""

import copy
import itertools
import json

import pytest
import xgrammar as xgr
from jsonschema import Draft202012Validator
from xgrammar.structural_tag import StructuralTag, TagFormat

from sglang.srt.constrained.json_schema_validation import UnsupportedJSONSchemaFeature
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.kimik3_structural_tag import _tool_arguments_format


def build(schema):
    before = copy.deepcopy(schema)
    result = _tool_arguments_format(
        Tool(
            type="function",
            function={"name": "synthetic", "strict": True, "parameters": schema},
        )
    )
    assert schema == before
    return result


def refusal(schema):
    with pytest.raises(UnsupportedJSONSchemaFeature) as caught:
        build(schema)
    return caught.value.reason_code


def compile_schema(schema):
    return xgr.GrammarCompiler(
        xgr.TokenizerInfo(["x", "[EOS]"], stop_token_ids=1)
    ).compile_structural_tag(
        StructuralTag(format=TagFormat(begin="[", end="]", content=build(schema)))
    )


def accepts(compiled, values):
    wire = "["
    for key, value in values.items():
        kind = (
            "json-string"
            if isinstance(value, str)
            else (
                "null"
                if value is None
                else (
                    "boolean"
                    if isinstance(value, bool)
                    else (
                        "array"
                        if isinstance(value, list)
                        else "object"
                        if isinstance(value, dict)
                        else "number"
                    )
                )
            )
        )
        wire += (
            f'<|open|>argument key="{key}" type="{kind}"<|sep|>'
            + json.dumps(value, ensure_ascii=False)
            + "<|close|>argument<|sep|>"
        )
    matcher = xgr.GrammarMatcher(compiled)
    return matcher.accept_string(wire + "]") and matcher.is_completed()


def obj(**kwargs):
    return dict(
        type="object",
        additionalProperties=False,
        properties={key: {"type": "integer"} for key in "cab"},
        **kwargs,
    )


def declared_order_samples(names="cab"):
    # XGrammar 0.2.9 has no unordered sequence: arguments follow declaration.
    return [
        {key: 1 for key in names if key in chosen}
        for size in range(len(names) + 1)
        for chosen in itertools.combinations(names, size)
    ]


@pytest.mark.parametrize(
    "logic",
    [
        {"minProperties": 2},
        {"maxProperties": 2},
        {"dependentRequired": {"c": ["a"]}},
        {"if": {"required": ["a"]}, "then": {"required": ["b"]}},
        {"not": {"required": ["a", "b"]}},
        {"not": {"type": "object", "required": ["a"]}},
        {"oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
        {"oneOf": [{"required": ["c"]}]},
    ],
)
def test_presence_logic_needs_native_unordered_constraints(logic):
    assert refusal(obj(**logic)) == "unordered_constraints_unsupported"


@pytest.mark.parametrize(
    "logic",
    [
        {"minProperties": 1, "required": ["a"]},
        {"maxProperties": 3},
        {"minProperties": 0, "dependentRequired": {}},
    ],
)
def test_trivially_true_presence_bounds_match_the_oracle(logic):
    schema = obj(**logic)
    compiled = compile_schema(schema)
    validator = Draft202012Validator(schema)
    for value in declared_order_samples():
        assert accepts(compiled, value) == validator.is_valid(value), value


@pytest.mark.parametrize(
    "changes",
    [
        {"minProperties": -1},
        {"maxProperties": True},
        {"minProperties": 1.0},
        {"minProperties": 5},
        {"maxProperties": 0, "required": ["a"]},
        {"dependentRequired": {"a": "b"}},
        {"dependentRequired": []},
        {"minProperties": 1, "additionalProperties": True},
        {"not": {"properties": {"a": {"const": 1}}}},
        {"not": {"required": ["a"]}, "oneOf": [{"required": ["b"]}]},
        {"if": {"required": ["a"]}},
        {"then": {"required": ["b"]}},
        {"else": {"required": ["b"]}},
    ],
)
def test_invalid_or_unsupported_roots_are_explicit(changes):
    schema = obj()
    schema.update(changes)
    with pytest.raises(UnsupportedJSONSchemaFeature):
        build(schema)


@pytest.mark.parametrize(
    "negative", [False, {"type": "string"}, {"type": ["null", "array"]}]
)
def test_not_constants_preserve_base(negative):
    compiled = compile_schema(obj(required=["a"], **{"not": negative}))
    assert accepts(compiled, {"a": 1})
    assert not accepts(compiled, {})
    assert not accepts(compiled, {"a": "wrong"})


@pytest.mark.parametrize(
    "negative", [True, {}, {"type": "object"}, {"type": ["object", "null"]}]
)
def test_not_constants_unsatisfiable(negative):
    assert refusal(obj(**{"not": negative})) == "empty_tool_arguments"


def branch(label, extra=None):
    return {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "const": label},
            "value": extra or {"type": "integer", "minimum": 1},
        },
        "required": ["kind", "value"],
        "additionalProperties": False,
    }


def test_disjoint_closed_branches_match_the_oracle():
    schema = {
        "type": "object",
        "oneOf": [branch("left"), branch("right", {"type": "string", "minLength": 2})],
    }
    compiled = compile_schema(schema)
    oracle = Draft202012Validator(schema)
    for label, value in itertools.product(
        ["left", "right", "unknown"], [0, 1, "a", "ab"]
    ):
        data = {"kind": label, "value": value}
        assert accepts(compiled, data) == oracle.is_valid(data), data
    for parent in [
        {"required": ["kind"]},
        {"additionalProperties": False},
        {"properties": {"x": True}},
    ]:
        assert refusal(dict(schema, **parent)) == "unsupported_tool_root_keyword"
    overlapping = {"oneOf": [branch("same"), branch("same")]}
    assert refusal(overlapping) == "unordered_constraints_unsupported"


def test_branch_values_keep_sibling_assertions_and_nested_values():
    left = branch("left", {"type": "string", "enum": ["x", "long"], "minLength": 2})
    right = branch(
        "right",
        {
            "type": "object",
            "properties": {
                "nested": {"type": "array", "items": {"type": "integer"}, "minItems": 1}
            },
            "required": ["nested"],
            "additionalProperties": False,
        },
    )
    compiled = compile_schema({"oneOf": [left, right]})
    assert accepts(compiled, {"kind": "left", "value": "long"})
    assert not accepts(compiled, {"kind": "left", "value": "x"})
    assert accepts(compiled, {"kind": "right", "value": {"nested": [1]}})
    assert not accepts(compiled, {"kind": "right", "value": {"nested": []}})


def test_branch_bound_and_overlap_at_eight():
    branches = [branch(str(i)) for i in range(8)]
    compiled = compile_schema({"oneOf": branches})
    assert accepts(compiled, {"kind": "7", "value": 1})
    assert refusal({"oneOf": branches + [branch("8")]}) == "root_branch_resource_limit"
    branches[-1] = branch("0")
    assert refusal({"oneOf": branches}) == "unordered_constraints_unsupported"


def test_empty_branch_does_not_widen_oneof():
    left = branch("left", {"type": "integer", "minimum": 5, "maximum": 2})
    left["properties"]["value"] = {"type": "string", "const": "x", "maxLength": 0}
    compiled = compile_schema({"oneOf": [left, branch("right")]})
    assert accepts(compiled, {"kind": "right", "value": 1})
    assert not accepts(compiled, {"kind": "left", "value": "x"})
    assert refusal({"oneOf": [left]}) == "empty_tool_arguments"


def test_open_or_presence_branches_refuse():
    open_branch = dict(branch("left"), additionalProperties=True)
    assert (
        refusal({"oneOf": [open_branch, branch("right")]})
        == "unordered_constraints_unsupported"
    )
    conditional = dict(
        branch("left"), **{"if": {"required": ["a"]}, "then": {"required": ["b"]}}
    )
    assert (
        refusal({"oneOf": [conditional, branch("right")]})
        == "unordered_constraints_unsupported"
    )


@pytest.mark.parametrize(
    "target",
    [
        True,
        False,
        {},
        {"type": "string"},
        {"type": "string", "minLength": 3, "maxLength": 5},
        {"type": ["string", "null"], "maxLength": 4},
        {"type": "integer", "minimum": 2},
        {"enum": ["a", "abc", 2, None]},
        {"const": "abc"},
        {"const": "x"},
        {"anyOf": [{"type": "string", "maxLength": 4}, {"type": "null"}]},
        {"type": "string", "maxLength": 1},
        {"type": ["string", "null"], "maxLength": 1},
    ],
)
def test_ref_min_length_preserves_intersection(target):
    parameters = {
        "type": "object",
        "properties": {"v": {"$ref": "#/$defs/V", "minLength": 2}},
        "$defs": {"V": target},
        "additionalProperties": False,
    }
    compiled = compile_schema(parameters)
    validator = Draft202012Validator(parameters)
    for value in ["", "a", "ab", "abc", "abcde", "abcdef", "ABC", "甲乙", 1, 2, None]:
        actual = accepts(compiled, {"v": value})
        assert actual == validator.is_valid({"v": value}), (target, value)


@pytest.mark.parametrize(
    "target",
    [
        {"type": "string", "pattern": "^[a-z]+$"},
        {"oneOf": [{"type": "string", "pattern": "^a"}, {"type": "null"}]},
    ],
)
def test_ref_min_length_with_pattern_is_refused(target):
    parameters = {
        "type": "object",
        "properties": {"v": {"$ref": "#/$defs/V", "minLength": 2}},
        "$defs": {"V": target},
        "additionalProperties": False,
    }
    assert refusal(parameters) == "combined_string_constraints"


def test_ref_chain_length_maximum_and_unproven_shapes():
    parameters = {
        "type": "object",
        "properties": {"v": {"$ref": "#/$defs/A", "minLength": 2}},
        "$defs": {"A": {"$ref": "#/$defs/V", "minLength": 4}, "V": {"type": "string"}},
        "additionalProperties": False,
    }
    assert '"minLength":4' in build(parameters).model_dump_json()
    for target in [
        {"type": "string", "format": "date"},
        {"allOf": [{"type": "string"}, {"pattern": "^a"}]},
        {"type": "string", "enum": ["ab"], "pattern": "^b"},
        {"oneOf": [{"type": "string"}, {"type": "string", "pattern": "^a"}]},
    ]:
        parameters["$defs"]["V"] = target
        assert refusal(parameters) == "unsupported_reference_intersection"
