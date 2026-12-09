"""K3 strict tool root logic on XGrammar 0.2.9 against an independent oracle.

Adapted from the fork's protocol4/protocol5/presence-conditional tests. Their
presence counts, dependencies, conditionals and presence logic compiled to the
budget830 build's native unordered constraints, which XGrammar 0.2.9 lacks.
Arguments follow declaration order, so the same logic is now a union of ordered
argument sequences; past the branch cap it refuses with
``unordered_constraints_unsupported``.

A string value is accepted if any of its wire forms is: raw ``type="string"``
text or a ``type="json-string"`` JSON string.
"""

import copy
import itertools
import json
import time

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


def _wires(key, value):
    def argument(kind, text):
        opening = f'<|open|>argument key="{key}" type="{kind}"<|sep|>'
        return opening + text + "<|close|>argument<|sep|>"

    if isinstance(value, str):
        forms = [argument("json-string", json.dumps(value, ensure_ascii=False))]
        if "<|close|>argument<|sep|>" not in value:
            forms.append(argument("string", value))
        return forms
    kind = (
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
    return [argument(kind, json.dumps(value, ensure_ascii=False))]


def accepts(compiled, values):
    for arguments in itertools.product(
        *(_wires(key, value) for key, value in values.items())
    ):
        matcher = xgr.GrammarMatcher(compiled)
        if matcher.accept_string("[" + "".join(arguments) + "]") and (
            matcher.is_completed()
        ):
            return True
    return False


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


PRESENCE_LOGIC = [
    {"minProperties": 1, "required": ["a"]},
    {"maxProperties": 3},
    {"minProperties": 0, "dependentRequired": {}},
    {"minProperties": 1},
    {"minProperties": 2},
    {"maxProperties": 1},
    {"maxProperties": 2},
    {"minProperties": 1, "maxProperties": 2},
    {"dependentRequired": {"c": ["a"]}},
    {"dependentRequired": {"c": ["a", "b"], "b": ["c"]}},
    {"if": {"required": ["a"]}, "then": {"required": ["b"]}},
    {
        "if": {"required": ["a"]},
        "then": {"required": ["b"]},
        "else": {"required": ["c"]},
    },
    {"if": {"required": ["a"]}},
    {"then": {"required": ["b"]}},
    {"else": {"required": ["b"]}},
    {"not": {"required": ["a", "b"]}},
    {"not": {"type": "object", "required": ["a"]}},
    {"not": {"anyOf": [{"required": ["a"]}, {"required": ["c"]}]}},
    {"oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
    {"oneOf": [{"required": ["c"]}]},
    {"oneOf": [{"required": ["a"]}, {"required": ["b"]}, {"required": ["c"]}]},
    {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
    {"anyOf": [{"required": ["a", "b"]}, {"maxProperties": 0}]},
    {"allOf": [{"minProperties": 1}, {"not": {"required": ["c"]}}]},
    {"not": {"required": ["a"]}, "oneOf": [{"required": ["b"]}]},
    {"required": ["c"], "oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
]


@pytest.mark.parametrize("logic", PRESENCE_LOGIC)
def test_presence_logic_matches_the_oracle_in_declaration_order(logic):
    schema = obj(**logic)
    compiled = compile_schema(schema)
    validator = Draft202012Validator(schema)
    for value in declared_order_samples():
        assert accepts(compiled, value) == validator.is_valid(value), value
    # Out of declaration order is never accepted.
    assert not accepts(compiled, {"b": 1, "c": 1})


def test_first_present_chain_scales_to_forty_optionals():
    names = [f"p{i}" for i in range(40)]
    schema = {
        "type": "object",
        "properties": {name: {"type": "integer"} for name in names},
        "additionalProperties": False,
        "minProperties": 1,
    }
    compiled = compile_schema(schema)
    assert not accepts(compiled, {})
    assert accepts(compiled, {"p39": 1})
    assert accepts(compiled, {"p3": 1, "p17": 2})


def test_presence_branch_cap_refuses():
    names = [f"p{i}" for i in range(80)]
    schema = {
        "type": "object",
        "properties": {name: {"type": "integer"} for name in names},
        "additionalProperties": False,
        "minProperties": 1,
    }
    assert refusal(schema) == "unordered_constraints_unsupported"
    for logic in [{"minProperties": 1}, {"dependentRequired": {"a": ["undeclared"]}}]:
        schema = obj(**logic)
        schema["additionalProperties"] = True
        assert refusal(schema) == "unordered_constraints_unsupported"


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
        {"dependentSchemas": {"a": {"required": ["b"]}}},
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


def test_open_and_presence_branches_match_the_oracle():
    open_branch = dict(branch("left"), additionalProperties=True)
    conditional = dict(
        branch("right"),
        properties=dict(branch("right")["properties"], a=True, b=True),
        **{"if": {"required": ["a"]}, "then": {"required": ["b"]}},
    )
    schema = {"oneOf": [open_branch, conditional]}
    compiled = compile_schema(schema)
    oracle = Draft202012Validator(schema)
    for data in [
        {"kind": "left", "value": 1},
        {"kind": "left", "value": 1, "extra": "x"},
        {"kind": "right", "value": 1},
        {"kind": "right", "value": 1, "a": 1},
        {"kind": "right", "value": 1, "a": 1, "b": 2},
        {"kind": "right", "value": 1, "b": 2},
        {"kind": "right", "value": 1, "extra": "x"},
    ]:
        assert accepts(compiled, data) == oracle.is_valid(data), data


def test_root_any_of_object_branches_may_overlap():
    schema = {"anyOf": [branch("same"), branch("same", {"type": "string"})]}
    compiled = compile_schema(schema)
    oracle = Draft202012Validator(schema)
    for value in [1, 0, "a", None]:
        data = {"kind": "same", "value": value}
        assert accepts(compiled, data) == oracle.is_valid(data), data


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


def _bounded(schema, limit=10):
    start = time.monotonic()
    try:
        build(schema)
        status = "ok"
    except UnsupportedJSONSchemaFeature as e:
        status = e.reason_code
    assert time.monotonic() - start < limit
    return status


def test_wide_presence_logic_is_bounded():
    names = [f"p{i}" for i in range(2000)]
    properties = {name: {"type": "integer"} for name in names}
    base = {"type": "object", "properties": properties, "additionalProperties": False}
    one_of = dict(base, oneOf=[{"required": [name]} for name in names])
    assert _bounded(one_of) == "unordered_constraints_unsupported"
    # Required parameters are fixed, not expanded: no recursion per key.
    assert _bounded(dict(base, required=names)) == "ok"
    assert _bounded(dict(base, required=names, minProperties=1)) == "ok"


def test_shared_presence_subschemas_are_bounded():
    node = {"required": ["a"]}
    for _ in range(10):
        node = {"if": node, "then": {"required": ["b"]}, "else": {"not": node}}
    assert _bounded(obj(allOf=[node])) == "unordered_constraints_unsupported"
