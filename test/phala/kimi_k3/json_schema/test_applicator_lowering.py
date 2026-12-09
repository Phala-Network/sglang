"""allOf/anyOf/oneOf/$ref/enum siblings: lowered for XGrammar, or refused.

The lowering serves strict Kimi-K3 tool values (``validate_k3_value_schema``);
generic response_format keeps N25's validator. Each accepted schema is
compiled as XGrammar 0.2.9's JSONSchemaFormat compiles it (strict mode) and
compared with the jsonschema oracle on synthetic instances: never wider, and
equal except where strict mode closes an object that declares properties.
"""

import json
import time

import pytest
import xgrammar as xgr
from jsonschema import validators
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.constrained.json_schema_applicators import (
    EmptyJSONSchemaLanguage,
    validate_k3_value_schema,
)
from sglang.srt.constrained.json_schema_resources import bound_xgrammar_json_schema
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    _iter_subschemas,
    validate_xgrammar_json_schema,
)

INSTANCES = [
    None,
    True,
    -7,
    0,
    3,
    5,
    7,
    10,
    12,
    2.5,
    "",
    "a",
    "bb",
    "ccc",
    "2024-01-01",
    [],
    [1],
    {},
    {"a": "x"},
    {"b": 1},
    {"a": "x", "b": 1},
    {"kind": "x", "a": "x"},
    {"kind": "y", "b": 1},
]


def _declared(schema):
    names = set()
    for node, _ in _iter_subschemas(schema):
        if isinstance(node.get("properties"), dict):
            names.update(node["properties"])
    return names


def assert_exact(schema, instances=INSTANCES):
    bound = validate_k3_value_schema(schema)
    grammar = xgr.Grammar.from_json_schema(json.dumps(bound), strict_mode=True)
    cls = validators.validator_for(schema)
    oracle = cls(schema, format_checker=cls.FORMAT_CHECKER)
    declared = _declared(schema)
    for instance in instances:
        accepted = _is_grammar_accept_string(grammar, json.dumps(instance))
        valid = oracle.is_valid(instance)
        assert valid or not accepted, ("wider", schema, bound, instance)
        if not isinstance(instance, dict) or set(instance) <= declared:
            assert accepted == valid, (schema, bound, instance)
    return bound


def assert_refused(schema, reason):
    with pytest.raises(UnsupportedJSONSchemaFeature) as caught:
        validate_k3_value_schema(schema)
    assert caught.value.reason_code == reason


@pytest.mark.parametrize(
    "schema",
    [
        {"allOf": [{"type": "integer"}, {"minimum": 3}, {"maximum": 7}]},
        {"type": "integer", "allOf": [{"minimum": 3}]},
        {"allOf": [{"type": ["integer", "string"]}, {"type": ["number", "null"]}]},
        {"allOf": [{"type": "string"}, {"minLength": 1}, {"maxLength": 2}]},
        {"allOf": [{"enum": [3, 5, "a"]}, {"enum": [5, "a", 7]}, {"type": "integer"}]},
        # The parent assertions move into each branch (S4 of the N26 review).
        {"type": "integer", "minimum": 0, "anyOf": [{"maximum": 5}, {"minimum": 10}]},
        {"type": "integer", "minimum": 0, "oneOf": [{"maximum": 5}, {"minimum": 10}]},
        {"type": "string", "anyOf": [{"minLength": 2}, {"const": "a"}]},
        {"type": "string", "anyOf": [{"maxLength": 1}, {"format": "date"}]},
        {"oneOf": [{"type": "integer"}, {"type": "string"}]},
        {
            "oneOf": [
                {"type": "integer", "maximum": 3},
                {"type": "integer", "minimum": 4},
            ]
        },
        {
            "type": "object",
            "oneOf": [
                {
                    "properties": {"kind": {"const": "x"}, "a": {"type": "string"}},
                    "required": ["kind"],
                    "additionalProperties": False,
                },
                {
                    "properties": {"kind": {"const": "y"}, "b": {"type": "integer"}},
                    "required": ["kind"],
                    "additionalProperties": False,
                },
            ],
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "additionalProperties": False,
            "anyOf": [{"required": ["a"]}],
        },
        # A lone allOf without sibling assertions is exact as written.
        {"allOf": [{"$ref": "#/$defs/V"}], "$defs": {"V": {"type": "integer"}}},
        # A parent type every referenced instance already has is redundant.
        {
            "type": ["integer", "null"],
            "anyOf": [{"$ref": "#/$defs/V"}, {"type": "null"}],
            "$defs": {"V": {"type": "integer", "minimum": 3}},
        },
        {
            "type": "integer",
            "allOf": [{"$ref": "#/$defs/V"}],
            "$defs": {"V": {"type": "integer", "minimum": 3}},
        },
    ],
)
def test_lowered_exactly(schema):
    assert_exact(schema)


def test_finite_domains_drop_values_siblings_reject():
    bound = assert_exact({"type": "string", "enum": ["a", 1, "bb"], "minLength": 2})
    assert bound["enum"] == ["bb"]
    bound = assert_exact(
        {"type": "string", "format": "date", "enum": ["2024-01-01", "x", 3]}
    )
    assert bound["enum"] == ["2024-01-01"]
    # Enums inside anyOf branches see the distributed parent assertions.
    assert_exact({"type": "string", "minLength": 2, "anyOf": [{"enum": ["a", "bb"]}]})
    assert_exact(
        {"anyOf": [{"type": "integer", "enum": [3, "a"]}, {"type": "null"}]},
    )


def test_unsatisfiable_branches_are_dropped():
    bound = assert_exact(
        {"type": "integer", "minimum": 0, "anyOf": [{"maximum": -5}, {"minimum": 10}]}
    )
    assert bound == {"type": "integer", "minimum": 10}


@pytest.mark.parametrize(
    "schema",
    [
        {"enum": [1], "type": "string"},
        {"allOf": [{"type": "integer"}, {"type": "string"}]},
        {"anyOf": [{"type": "integer", "enum": ["a"]}]},
    ],
)
def test_empty_languages_are_refused(schema):
    with pytest.raises(EmptyJSONSchemaLanguage):
        validate_k3_value_schema(schema)


@pytest.mark.parametrize(
    "schema,reason",
    [
        ({"allOf": [{"pattern": "^a"}, {"pattern": "b$"}]}, "unsupported_all_of"),
        (
            {"maximum": 3, "allOf": [{"$ref": "#/$defs/V"}], "$defs": {"V": {}}},
            "unsupported_all_of",
        ),
        (
            {"pattern": "^a", "anyOf": [{"pattern": "b$"}, {"type": "null"}]},
            "unsupported_applicator_siblings",
        ),
        (
            {
                "type": "string",
                "anyOf": [{"$ref": "#/$defs/V"}, {"maxLength": 1}],
                "$defs": {"V": {"type": ["string", "null"]}},
            },
            "unsupported_applicator_siblings",
        ),
        (
            {"anyOf": [{"type": "integer"}], "oneOf": [{"type": "integer"}]},
            "unsupported_applicator_siblings",
        ),
        ({"oneOf": [{"type": "integer"}, {"type": "number"}]}, "overlapping_one_of"),
        ({"oneOf": [{"minimum": 1}, {"maximum": 5}]}, "overlapping_one_of"),
        (
            {
                "$defs": {"V": {"type": "integer"}},
                "properties": {"x": {"$ref": "#/$defs/V", "minimum": 3}},
            },
            "unsupported_reference_sibling",
        ),
        (
            {"type": "object", "properties": {"x": {"enum": [1], "type": "string"}}},
            "unsatisfiable_value_domain",
        ),
    ],
)
def test_loose_logic_is_refused(schema, reason):
    assert_refused(schema, reason)


def test_response_format_keeps_the_n25_validator():
    """The lowering is scoped to strict K3 tool values."""
    text = '{"allOf": [{"type": "integer"}, {"minimum": 3}]}'
    assert bound_xgrammar_json_schema(text) is text
    schema = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
    assert validate_xgrammar_json_schema(schema) == schema


def test_const_and_enum_intersect():
    assert validate_k3_value_schema({"const": "a", "enum": ["a", "b"]}) == {
        "enum": ["a"]
    }
    with pytest.raises(EmptyJSONSchemaLanguage):
        validate_k3_value_schema({"type": "string", "const": "b", "enum": ["a"]})


def test_enum_filter_checks_only_reachable_definitions():
    """Pydantic: an enum beside unrelated date-time definitions."""
    schema = {
        "$defs": {
            "Color": {"enum": ["r", "g"], "type": "string"},
            "When": {"type": "string", "format": "uri"},
        },
        "type": "object",
        "properties": {
            "c": {"$ref": "#/$defs/Color"},
            "w": {"$ref": "#/$defs/When"},
        },
    }
    validate_k3_value_schema(schema)
    # Non-string values never reach a format check.
    assert validate_k3_value_schema(
        {"type": "integer", "format": "uri", "enum": [1, "x"]}
    ) == {"type": "integer", "format": "uri", "enum": [1]}


def test_enum_beside_date_time_is_filtered():
    # jsonschema checks date-time only with an extra package: RFC 3339 here.
    bound = validate_k3_value_schema(
        {
            "type": "string",
            "format": "date-time",
            "enum": ["2024-01-01T00:00:00Z", "2024-13-01T00:00:00Z", "x"],
        }
    )
    assert bound["enum"] == ["2024-01-01T00:00:00Z"]


def _pet(name, required_discriminator):
    return {
        "type": "object",
        "properties": {
            "pet_type": {"const": name, "type": "string"}
            | ({} if required_discriminator else {"default": name}),
            "noise": {"type": "integer"} if name == "cat" else {"type": "number"},
            name: {"type": "boolean"},
        },
        "required": [name] + (["pet_type"] if required_discriminator else []),
    }


def _pets(required_discriminator):
    return {
        "$defs": {
            "Cat": _pet("cat", required_discriminator),
            "Dog": _pet("dog", required_discriminator),
        },
        "oneOf": [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}],
    }


def test_pydantic_defaulted_discriminator_overlaps():
    # Open objects: {"cat": true, "dog": true} satisfies both branches.
    assert_refused(_pets(False), "overlapping_one_of")


def test_pydantic_discriminated_union_compiles():
    schema = _pets(True)
    assert_exact(
        schema,
        [
            {"pet_type": "cat", "cat": True},
            {"pet_type": "dog", "dog": True},
            {"pet_type": "dog", "cat": True},
            {"cat": True},
            {"cat": True, "dog": True},
            "x",
        ],
    )


def test_object_proofs_need_object_only_branches():
    # Without a type, a string satisfies both branches.
    assert_refused(
        {
            "oneOf": [
                {"required": ["a"], "properties": {"a": {}}},
                {"required": ["b"], "properties": {"b": {}}},
            ]
        },
        "overlapping_one_of",
    )


def test_required_undeclared_property_is_refused():
    assert_refused(
        {"type": "object", "properties": {"a": {}}, "required": ["x"]},
        "undeclared_required_property",
    )


@pytest.mark.parametrize("width", [5, 6])
def test_recursive_discriminator_is_bounded(width):
    names = [f"k{i}" for i in range(width)]
    node = {
        "type": "object",
        "required": names,
        "properties": {name: {"$ref": "#/$defs/A"} for name in names},
    }
    schema = {"$defs": {"A": node}, "oneOf": [{"$ref": "#/$defs/A"}] * 2}
    start = time.monotonic()
    assert_refused(schema, "overlapping_one_of")
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("width", [6, 8])
def test_chain_of_definitions_is_bounded(width):
    names = [f"k{i}" for i in range(width)]
    definitions = {
        f"L{depth}": {
            "type": "object",
            "required": names,
            "properties": {
                name: (
                    {"$ref": f"#/$defs/L{depth + 1}"}
                    if depth < 8
                    else {"type": "integer"}
                )
                for name in names
            },
        }
        for depth in range(9)
    }
    schema = {"$defs": definitions, "oneOf": [{"$ref": "#/$defs/L0"}] * 2}
    start = time.monotonic()
    assert_refused(schema, "overlapping_one_of")
    assert time.monotonic() - start < 5


@pytest.mark.parametrize(
    "schema",
    [
        {"maxLength": 1},
        {"type": "object", "properties": {"x": {"minimum": 3}}},
        {"anyOf": [{"exclusiveMaximum": 2}, {"type": "null"}]},
    ],
)
def test_untyped_type_keywords_are_refused(schema):
    """XGrammar 0.2.9 ignores scalar/count keywords on an untyped schema."""
    assert_refused(schema, "untyped_type_keywords")


def test_large_enum_discriminators_are_bounded():
    """Proof work counts enum sizes: branches^2 x enum size stays bounded."""
    width = 3000
    schema = {
        "type": "object",
        "oneOf": [
            {
                "type": "object",
                "properties": {"k": {"enum": list(range(i * width, (i + 1) * width))}},
                "required": ["k"],
            }
            for i in range(256)
        ],
    }
    start = time.monotonic()
    with pytest.raises(UnsupportedJSONSchemaFeature):
        validate_k3_value_schema(schema)
    assert time.monotonic() - start < 5


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "array",
            "prefixItems": [{"$ref": "#/$defs/Never"}],
            "$defs": {"Never": {"type": "string", "enum": [1]}},
        },
    ],
)
def test_values_xgrammar_cannot_compile_are_refused(schema):
    assert_refused(schema, "unsatisfiable_value_domain")


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "properties": {"a": {}},
            "additionalProperties": False,
            "minProperties": 2,
        },
        {"type": "object", "minProperties": 2, "maxProperties": 1},
        {
            "type": "object",
            "properties": {"a": {}},
            "required": ["a"],
            "maxProperties": 0,
        },
    ],
)
def test_contradictory_bounds_are_empty(schema):
    with pytest.raises(EmptyJSONSchemaLanguage):
        validate_k3_value_schema(schema)


@pytest.mark.parametrize(
    "schema, accepted, rejected",
    [
        ({"type": ["object", "null"], "minProperties": 1}, '{"a": 1}', "{}"),
        ({"type": "array", "minItems": 1}, "[1]", "[]"),
        ({"type": "array", "prefixItems": [{}], "minItems": 2}, "[1, 2, 3]", "[1]"),
    ],
)
def test_counted_containers_stay_open(schema, accepted, rejected):
    # XGrammar fails to compile these unless the open default is explicit.
    bound = validate_k3_value_schema(schema)
    grammar = xgr.Grammar.from_json_schema(json.dumps(bound), strict_mode=True)
    assert _is_grammar_accept_string(grammar, accepted)
    assert not _is_grammar_accept_string(grammar, rejected)


@pytest.mark.parametrize(
    "schema, accepted, rejected",
    [
        (
            {
                "type": ["object", "null"],
                "properties": {"a": {}},
                "additionalProperties": False,
                "minProperties": 2,
            },
            "null",
            '{"a": 1}',
        ),
        ({"type": ["integer", "string"], "minimum": 5, "maximum": 1}, '"x"', "3"),
        ({"type": ["string", "null"], "minLength": 2, "maxLength": 1}, "null", '"x"'),
        ({"type": ["integer", "string"], "minimum": 1.2, "maximum": 1.8}, '"x"', "1"),
        ({"type": ["integer", "number"], "minimum": 1.2, "maximum": 1.8}, "1.5", "2"),
    ],
)
def test_contradictory_bounds_narrow_type_lists(schema, accepted, rejected):
    bound = validate_k3_value_schema(schema)
    grammar = xgr.Grammar.from_json_schema(json.dumps(bound), strict_mode=True)
    assert _is_grammar_accept_string(grammar, accepted)
    assert not _is_grammar_accept_string(grammar, rejected)


def test_items_reference_to_an_empty_definition_is_inlined():
    schema = {
        "type": "array",
        "items": {"$ref": "#/$defs/Never"},
        "$defs": {"Never": {"type": "string", "enum": [1]}},
    }
    bound = validate_k3_value_schema(schema)
    grammar = xgr.Grammar.from_json_schema(json.dumps(bound), strict_mode=True)
    assert _is_grammar_accept_string(grammar, "[]")
    assert not _is_grammar_accept_string(grammar, '["x"]')


# Round-3 review: proofs read objects as JSON Schema does (open unless
# additionalProperties is false), and explicit open defaults never hide
# unevaluated* keywords.
@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "minProperties": 1, "unevaluatedProperties": False},
        {
            "type": "object",
            "minProperties": 1,
            "unevaluatedProperties": {"type": "integer"},
        },
        {
            "type": "array",
            "prefixItems": [{}],
            "minItems": 2,
            "unevaluatedItems": False,
        },
        {"type": "array", "minItems": 1, "unevaluatedItems": {"type": "integer"}},
        {
            "oneOf": [
                {"type": "object", "properties": {"a": {}}, "minProperties": 2},
                {"type": "object"},
            ]
        },
        {
            "oneOf": [
                {
                    "type": ["object", "string"],
                    "properties": {"a": {}},
                    "minProperties": 2,
                },
                {"type": "object"},
            ]
        },
        {
            "oneOf": [
                {"type": "object", "properties": {"a": {}}, "required": ["a"]},
                {
                    "type": "object",
                    "properties": {"b": {}},
                    "required": ["b"],
                    "additionalProperties": True,
                },
            ]
        },
    ],
)
def test_open_objects_never_widen(schema):
    try:
        assert_not_wider(schema, OPEN_INSTANCES)
    except UnsupportedJSONSchemaFeature:
        pass


def assert_not_wider(schema, instances):
    bound = validate_k3_value_schema(schema)
    grammar = xgr.Grammar.from_json_schema(json.dumps(bound), strict_mode=True)
    oracle = validators.validator_for(schema)(schema)
    for instance in instances:
        if _is_grammar_accept_string(grammar, json.dumps(instance)):
            assert oracle.is_valid(instance), (schema, bound, instance)
    return grammar


OPEN_INSTANCES = [
    {},
    {"a": 1},
    {"a": "x"},
    {"b": 1},
    {"a": 1, "b": 2},
    {"b": 1, "a": 1},
    [],
    [1],
    [1, 2],
    [1, "x"],
    "x",
]


def test_open_branches_are_not_disjoint_by_absence():
    assert_refused(
        {
            "oneOf": [
                {"type": "object", "properties": {"a": {}}, "required": ["a"]},
                {
                    "type": "object",
                    "properties": {"b": {}},
                    "required": ["b"],
                    "additionalProperties": True,
                },
            ]
        },
        "overlapping_one_of",
    )
    assert_refused(
        {
            "oneOf": [
                {"type": "object", "properties": {"a": {}}, "minProperties": 2},
                {"type": "object"},
            ]
        },
        "overlapping_one_of",
    )


def test_explicitly_closed_branches_are_disjoint():
    grammar = assert_not_wider(
        {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"a": {}},
                    "required": ["a"],
                    "additionalProperties": False,
                },
                {"type": "object", "properties": {"b": {}}, "required": ["b"]},
            ]
        },
        OPEN_INSTANCES,
    )
    assert _is_grammar_accept_string(grammar, '{"a": 1}')
    assert _is_grammar_accept_string(grammar, '{"b": 1}')


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "integer", "minimum": 1.5},
        {"type": ["integer", "number"], "minimum": 1.5, "maximum": 3},
        {"type": "object", "minProperties": 1, "unevaluatedProperties": False},
        {"type": "array", "minItems": 1, "unevaluatedItems": False},
        {"type": "array", "prefixItems": [{}, {}], "maxItems": 1},
        # Another node's unevaluated* could see an explicit open default.
        {
            "type": "object",
            "properties": {
                "x": {"type": "object", "minProperties": 1},
                "y": {"type": "object", "unevaluatedProperties": False},
            },
        },
    ],
)
def test_counts_xgrammar_cannot_compile_are_refused(schema):
    assert_refused(schema, "unsupported_schema_constraint")


def test_no_keys_left_for_min_properties_is_refused():
    assert_refused(
        {
            "type": "object",
            "minProperties": 2,
            "additionalProperties": {"$ref": "#/$defs/Never"},
            "$defs": {"Never": {"type": "string", "enum": [1]}},
        },
        "unsatisfiable_value_domain",
    )


def test_min_properties_beyond_declared_stays_open():
    grammar = assert_not_wider(
        {"type": "object", "properties": {"a": {}}, "minProperties": 2},
        OPEN_INSTANCES,
    )
    assert _is_grammar_accept_string(grammar, '{"a": 1, "b": 2}')
    assert not _is_grammar_accept_string(grammar, '{"a": 1}')


def test_reference_chain_to_an_empty_definition_is_inlined():
    schema = {
        "type": "array",
        "items": {"$ref": "#/$defs/B"},
        "$defs": {
            "B": {"$ref": "#/$defs/Never"},
            "Never": {"type": "string", "enum": [1]},
        },
    }
    bound = validate_k3_value_schema(schema)
    grammar = xgr.Grammar.from_json_schema(json.dumps(bound), strict_mode=True)
    assert _is_grammar_accept_string(grammar, "[]")
    assert not _is_grammar_accept_string(grammar, '["x"]')


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "array",
            "minItems": 1,
            "items": {"$ref": "#/$defs/Never"},
            "$defs": {"Never": {"type": "string", "enum": [1]}},
        },
        {"type": "array", "prefixItems": [{}], "minItems": 2, "items": False},
    ],
)
def test_closed_arrays_below_min_items_are_empty(schema):
    with pytest.raises(EmptyJSONSchemaLanguage):
        validate_k3_value_schema(schema)


def test_closed_arrays_below_min_items_narrow_type_lists():
    grammar = assert_not_wider(
        {
            "type": ["array", "string"],
            "prefixItems": [{}],
            "items": False,
            "minItems": 2,
        },
        OPEN_INSTANCES,
    )
    assert _is_grammar_accept_string(grammar, '"x"')


# Round-4 review: key keywords XGrammar combines loosely, and bounds it
# cannot compile.
@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "properties": {"ab": {"type": "string"}},
            "patternProperties": {"^a.*$": {"type": "integer"}},
        },
        {"properties": {"a": {"const": 2}}, "patternProperties": {"^a.*$": {}}},
        {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"k": {"type": "integer"}},
                    "patternProperties": {"^k$": {"type": "string"}},
                    "required": ["k"],
                },
                {"type": "null"},
            ]
        },
        {
            "type": "object",
            "properties": {"b": {"const": None}},
            "patternProperties": {"^k$": {}},
            "additionalProperties": {},
        },
        {
            "type": "object",
            "patternProperties": {"^k$": {"type": "integer"}},
            "unevaluatedProperties": {"type": "string"},
        },
        {
            "properties": {"bb": {}},
            "required": ["bb"],
            "propertyNames": {"type": "string", "maxLength": 1},
        },
        {
            "type": "object",
            "patternProperties": {"^k": {}},
            "additionalProperties": False,
            "propertyNames": {"maxLength": 1},
        },
        {
            "type": ["object", "null"],
            "additionalProperties": {"$ref": "#/$defs/F"},
            "propertyNames": {"type": "string", "maxLength": 1},
            "$defs": {"F": {"type": "string", "enum": [1]}},
        },
        {
            "type": "object",
            "unevaluatedProperties": False,
            "propertyNames": {"type": "string", "maxLength": 1},
        },
        {"type": "integer", "minimum": float("-inf"), "maximum": 3},
        {"type": "integer", "minimum": float("nan")},
        {"type": "number", "maximum": float("inf")},
        {"type": "integer", "minimum": 1e19},
        {"type": "integer", "maximum": 2**63},
        {"type": "integer", "minimum": -(2**63) - 1},
    ],
)
def test_loose_key_keywords_and_bounds_are_refused(schema):
    assert_refused(schema, "unsupported_schema_constraint")


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "patternProperties": {"^k$": {"type": "integer"}},
            "additionalProperties": False,
        },
        {"type": "object", "patternProperties": {"^k$": {"type": "integer"}}},
        {
            "type": "object",
            "propertyNames": {"type": "string", "maxLength": 1},
            "additionalProperties": {"type": "integer"},
        },
        {"type": "integer", "minimum": -(2**63), "maximum": 2**63 - 1},
    ],
)
def test_safe_key_keywords_and_bounds_compile(schema):
    extra = [{"k": 1}, {"k": "x"}, {"ab": 1}, 5]
    assert_not_wider(schema, OPEN_INSTANCES + extra)


def test_integer_enum_ignores_fractional_bounds():
    assert_exact({"type": "integer", "minimum": 0.5, "enum": [0, 1, 2]})


# Round-6 review: values that pass validation but fail XGrammar compilation
# (or that it silently makes unsatisfiable) are refused with a reason code.
@pytest.mark.parametrize(
    "schema",
    [
        {"type": "integer", "exclusiveMinimum": 2**63 - 1},
        {"type": "integer", "exclusiveMaximum": -(2**63)},
        {"type": "string", "maxLength": 2**63},
        {"type": "array", "maxItems": 2**64},
        {"type": "array", "items": {}, "minItems": 1.5},
        {"type": "object", "maxProperties": 2**64},
        {"type": "string", "minLength": 2**31},
        {"type": "string", "maxLength": 10**400},
        {"type": "number", "minimum": 10**400},
        {"type": "object", "propertyNames": False},
        {
            "type": "object",
            "propertyNames": True,
            "additionalProperties": {"type": "integer"},
        },
        {
            "type": "object",
            "propertyNames": {"type": "integer"},
            "additionalProperties": {"type": "integer"},
        },
        {"type": "object", "patternProperties": {"^a": False}},
        {"type": "array", "prefixItems": [{"type": "integer"}, False]},
        {
            "type": "object",
            "properties": {"x": {"type": "object", "properties": {"a": False}}},
        },
        {"type": "integer", "enum": [2**64]},
        {"enum": [2**64, 1]},
        {"type": "array", "const": [1, 2**64]},
    ],
)
def test_values_xgrammar_fails_on_are_refused(schema):
    assert_refused(schema, "unsupported_schema_constraint")


@pytest.mark.parametrize(
    "schema, accepted, rejected",
    [
        ({"type": "array", "prefixItems": [True], "items": False}, "[1]", "[1, 2]"),
        ({"type": "string", "maxLength": 1.0}, '"a"', '"ab"'),
        ({"type": "array", "items": {}, "minItems": 2.0}, "[1, 2]", "[1]"),
        ({"type": "integer", "exclusiveMinimum": 2**63 - 2}, str(2**63 - 1), "0"),
        (
            {
                "type": "object",
                "propertyNames": {"type": "string", "maxLength": 1},
                "additionalProperties": {"type": "integer"},
            },
            '{"a": 1}',
            '{"ab": 1}',
        ),
        (
            {
                "type": "object",
                "propertyNames": {"enum": ["a"]},
                "additionalProperties": {"type": "integer"},
            },
            '{"a": 1}',
            '{"b": 1}',
        ),
    ],
)
def test_xgrammar_limits_compile_exactly(schema, accepted, rejected):
    bound = validate_k3_value_schema(schema)
    grammar = xgr.Grammar.from_json_schema(json.dumps(bound), strict_mode=True)
    assert _is_grammar_accept_string(grammar, accepted)
    assert not _is_grammar_accept_string(grammar, rejected)
