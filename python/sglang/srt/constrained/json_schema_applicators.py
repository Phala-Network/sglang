"""Lowering of the JSON Schema logic XGrammar 0.2.9 compiles loosely (K3 only).

Used for strict Kimi-K3 tool parameters (``kimik3_strict_arguments``), whose
values compile as ``JSONSchemaFormat`` documents. Generic ``response_format``
keeps N25's ``validate_xgrammar_json_schema`` unchanged.

XGrammar 0.2.9 enforces a lone ``allOf`` branch and an ``anyOf``/``oneOf``
without sibling assertions, but silently accepts more than the schema allows
for:

- ``allOf`` with several branches, or with assertions next to it (it then
  ignores both the parent and the branches);
- ``anyOf``/``oneOf`` with sibling assertions (both are ignored);
- ``oneOf`` whose branches overlap (compiled as ``anyOf``);
- ``$ref`` with sibling assertions (the siblings are ignored);
- ``enum``/``const`` with sibling assertions (only the values are compiled).

``lower_applicators`` rewrites each of these into an equivalent schema, or
refuses it with a typed reason. This removes those widenings only; XGrammar's
own narrowings remain (listed in ``kimik3_strict_arguments``). Proofs of
emptiness and of disjoint branches read objects as JSON Schema does: open unless
``additionalProperties`` is false. Assertions merge only when the result is
provably the intersection: equal values, the tighter numeric or length bound,
the union of ``required``, or the intersection of types and finite domains. Keywords that evaluate together
(``properties`` and ``additionalProperties``, ``prefixItems`` and ``items``)
never merge across schemas.

Pure Python: no native compiler dependency. Instance-valued data (``enum``,
``const``, ``default``, ``examples``) is never walked as a schema.
"""

import copy
import datetime
import json
import math
import re
import sys
from typing import Any, Dict, List, Optional

from jsonschema.validators import validator_for

from sglang.srt.constrained.json_schema_intersections import (
    _JSON_TYPES,
    _json_type,
    _possible_types,
)
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    _iter_subschemas,
    validate_xgrammar_json_schema,
)

# Keywords that assert something about the instance. Anything else is an
# annotation (including unknown keywords, which JSON Schema ignores).
ASSERTION_KEYWORDS = frozenset(
    {
        "$dynamicRef",
        "$recursiveRef",
        "$ref",
        "additionalItems",
        "additionalProperties",
        "allOf",
        "anyOf",
        "const",
        "contains",
        "dependencies",
        "dependentRequired",
        "dependentSchemas",
        "else",
        "enum",
        "exclusiveMaximum",
        "exclusiveMinimum",
        "format",
        "if",
        "items",
        "maxContains",
        "maximum",
        "maxItems",
        "maxLength",
        "maxProperties",
        "minContains",
        "minimum",
        "minItems",
        "minLength",
        "minProperties",
        "multipleOf",
        "not",
        "oneOf",
        "pattern",
        "patternProperties",
        "prefixItems",
        "properties",
        "propertyNames",
        "required",
        "then",
        "type",
        "unevaluatedItems",
        "unevaluatedProperties",
        "uniqueItems",
    }
)
_LOWER_BOUNDS = frozenset(
    {"exclusiveMinimum", "minContains", "minimum", "minItems", "minLength"}
    | {"minProperties"}
)
_UPPER_BOUNDS = frozenset(
    {"exclusiveMaximum", "maxContains", "maximum", "maxItems", "maxLength"}
    | {"maxProperties"}
)
# Keywords whose meaning depends on each other within one schema object.
_EVALUATED_TOGETHER = (
    frozenset(
        {
            "additionalProperties",
            "patternProperties",
            "properties",
            "unevaluatedProperties",
        }
    ),
    frozenset({"additionalItems", "items", "prefixItems", "unevaluatedItems"}),
    frozenset({"contains", "maxContains", "minContains"}),
    frozenset({"else", "if", "then"}),
)
_SINGLE_CHILD = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_CHILD_LISTS = ("allOf", "anyOf", "oneOf", "prefixItems")
_CHILD_MAPS = (
    "$defs",
    "definitions",
    "dependentSchemas",
    "patternProperties",
    "properties",
)
_BRANCH_LIMIT = 256
_UNTYPED_IGNORED_KEYWORDS = frozenset(
    {
        "exclusiveMaximum",
        "exclusiveMinimum",
        "format",
        "maximum",
        "maxItems",
        "maxLength",
        "maxProperties",
        "minimum",
        "minItems",
        "minLength",
        "minProperties",
        "multipleOf",
        "pattern",
    }
)
_WORK_LIMIT = 100000
_DISJOINT_STEP_LIMIT = 100000


class EmptyJSONSchemaLanguage(UnsupportedJSONSchemaFeature):
    """The whole schema provably accepts no instance."""

    def __init__(self):
        super().__init__(
            "JSON Schema accepts no values", reason_code="unsatisfiable_value_domain"
        )


class _Unsatisfiable(Exception):
    pass


def _refuse(reason: str, detail: str):
    # Messages carry no schema content, names or values.
    raise UnsupportedJSONSchemaFeature(
        f"JSON Schema is not supported by xgrammar: {detail}", reason_code=reason
    )


def _assertions(schema: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in schema.items() if key in ASSERTION_KEYWORDS}


def _canonical(value: Any) -> str:
    """Equality key that keeps JSON types apart (1, 1.0, True, "1")."""

    def tag(item):
        if isinstance(item, dict):
            return {key: tag(child) for key, child in item.items()}
        if isinstance(item, list):
            return [tag(child) for child in item]
        kind = _json_type(item)
        if kind in ("integer", "number"):
            return ["number", float(item)]
        return [kind, item]

    return json.dumps(tag(value), sort_keys=True)


def finite_domain(schema: Any) -> Optional[List[Any]]:
    """The values ``const`` and ``enum`` together allow, or None if unbounded."""
    if not isinstance(schema, dict):
        return None
    enum = schema.get("enum")
    if "const" in schema:
        if isinstance(enum, list):
            key = _canonical(schema["const"])
            return [schema["const"]] if any(_canonical(v) == key for v in enum) else []
        return [schema["const"]]
    if isinstance(enum, list):
        return enum
    return None


def _type_set(value: Any) -> Optional[set]:
    kinds = [value] if isinstance(value, str) else value
    if not isinstance(kinds, list) or not all(kind in _JSON_TYPES for kind in kinds):
        return None
    kinds = set(kinds)
    if "number" in kinds:
        kinds.add("integer")
    return kinds


def _type_value(kinds: set) -> Any:
    if "number" in kinds:
        kinds = kinds - {"integer"}
    ordered = [kind for kind in _JSON_TYPES if kind in kinds]
    return ordered[0] if len(ordered) == 1 else ordered


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _merge_properties(left: Any, right: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    result = dict(left)
    for name, schema in right.items():
        if name in result and result[name] != schema:
            # Lowered again by _lower_merged_properties.
            schema = {"allOf": [result[name], schema]}
        result[name] = schema
    return result


def merge_schemas(left: Any, right: Any) -> Optional[Any]:
    """The exact intersection of two schemas, or None if it is not expressible.

    Raises _Unsatisfiable when the intersection provably accepts nothing.
    Neither argument is modified.
    """
    if right is True:
        return left
    if left is True:
        return right
    if left is False or right is False:
        raise _Unsatisfiable
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    if "$ref" in left or "$ref" in right:
        if _assertions(left) and _assertions(right):
            return None
    properties = None
    for group in _EVALUATED_TOGETHER:
        left_group = {key: left[key] for key in group if key in left}
        right_group = {key: right[key] for key in group if key in right}
        if left_group and right_group and left_group != right_group:
            if set(left_group) == set(right_group) == {"properties"}:
                # Without additional/pattern/unevaluated properties, each key
                # is checked against both maps: merge them key by key.
                properties = _merge_properties(left["properties"], right["properties"])
                if properties is None:
                    return None
                continue
            return None
    result = dict(left)
    if properties is not None:
        result["properties"] = properties
    for key, value in right.items():
        if key in ("enum", "const") or (key == "properties" and properties is not None):
            continue
        if key not in result:
            result[key] = value
            continue
        if key not in ASSERTION_KEYWORDS:
            continue
        current = result[key]
        if current == value:
            continue
        if key in _LOWER_BOUNDS or key in _UPPER_BOUNDS:
            if not (_is_number(current) and _is_number(value)):
                return None
            pick = max if key in _LOWER_BOUNDS else min
            result[key] = pick(current, value)
        elif key == "required":
            if not isinstance(current, list) or not isinstance(value, list):
                return None
            result[key] = current + [name for name in value if name not in current]
        elif key == "type":
            left_types, right_types = _type_set(current), _type_set(value)
            if left_types is None or right_types is None:
                return None
            common = left_types & right_types
            if not common:
                raise _Unsatisfiable
            result[key] = _type_value(common)
        else:
            return None
    left_domain, right_domain = finite_domain(left), finite_domain(right)
    if left_domain is not None or right_domain is not None:
        if left_domain is None:
            domain = list(right_domain)
        elif right_domain is None:
            domain = list(left_domain)
        else:
            keys = {_canonical(item) for item in right_domain}
            domain = [item for item in left_domain if _canonical(item) in keys]
        result.pop("const", None)
        result.pop("enum", None)
        if not domain:
            raise _Unsatisfiable
        result["enum"] = domain
    return result


class _Context:
    """Per-call state: the bound root, memo tables and work budgets."""

    def __init__(self, root: Any):
        self.root = root if isinstance(root, dict) else {}
        self.definitions = self.root.get("$defs", {})
        if not isinstance(self.definitions, dict):
            self.definitions = {}
        self.work = 0
        self.disjoint_steps = 0
        self.disjoint_memo: Dict[Any, bool] = {}
        self.domain_keys: Dict[int, Any] = {}
        self.reachable: Dict[str, frozenset] = {}

    def spend(self):
        self.work += 1
        if self.work > _WORK_LIMIT:
            _refuse("schema_resource_limit", "schema logic exceeds the work limit")

    def domain_keys_of(self, schema: Dict[str, Any]) -> frozenset:
        cached = self.domain_keys.get(id(schema))
        if cached is None or cached[0] is not schema:
            cached = (schema, frozenset(_canonical(v) for v in finite_domain(schema)))
            self.domain_keys[id(schema)] = cached
        return cached[1]

    def resolve(self, schema: Any) -> Any:
        seen = set()
        while isinstance(schema, dict) and isinstance(schema.get("$ref"), str):
            ref = schema["$ref"]
            if ref in seen:
                return True
            seen.add(ref)
            if ref == "#":
                schema = self.root
            elif ref.startswith("#/$defs/"):
                schema = self.definitions.get(ref[len("#/$defs/") :], True)
            else:
                return True
        return schema

    def reachable_definitions(self, schema: Any) -> Optional[frozenset]:
        """Definition names ``schema`` reaches; None if it reaches the root."""
        names = set()
        pending = [schema]
        while pending:
            node = pending.pop()
            for child, _ in _iter_subschemas(node):
                ref = child.get("$ref")
                if not isinstance(ref, str):
                    continue
                if ref == "#":
                    return None
                name = ref[len("#/$defs/") :] if ref.startswith("#/$defs/") else None
                if name is None or name in names:
                    continue
                names.add(name)
                target = self.definitions.get(name)
                if isinstance(target, dict):
                    pending.append(target)
        return frozenset(names)


def _numeric_interval(schema: Dict[str, Any]):
    low = high = None
    low_open = high_open = False
    if _is_number(schema.get("minimum")):
        low = schema["minimum"]
    if _is_number(schema.get("exclusiveMinimum")):
        if low is None or schema["exclusiveMinimum"] >= low:
            low, low_open = schema["exclusiveMinimum"], True
    if _is_number(schema.get("maximum")):
        high = schema["maximum"]
    if _is_number(schema.get("exclusiveMaximum")):
        if high is None or schema["exclusiveMaximum"] <= high:
            high, high_open = schema["exclusiveMaximum"], True
    return low, low_open, high, high_open


def _intervals_disjoint(left, right) -> bool:
    def before(first, second):
        _, _, high, high_open = first
        low, low_open, _, _ = second
        if high is None or low is None:
            return False
        return high < low or (high == low and (high_open or low_open))

    return before(left, right) or before(right, left)


def _closed_object(schema: Dict[str, Any], ctx: _Context) -> bool:
    """Whether JSON Schema admits no keys beyond ``properties``.

    Every proof of emptiness, disjoint branches or forbidden keys uses this, never
    XGrammar's strict-mode closing: an instance XGrammar emits for one oneOf
    branch must fail the other branches as JSON Schema reads them.
    """
    if "patternProperties" in schema or "unevaluatedProperties" in schema:
        return False
    return ctx.resolve(schema.get("additionalProperties", True)) is False


def _forbids(schema: Dict[str, Any], name: str, ctx: _Context) -> bool:
    """Whether every object instance of ``schema`` lacks key ``name``."""
    properties = schema.get("properties")
    properties = properties if isinstance(properties, dict) else {}
    if name in properties:
        return ctx.resolve(properties[name]) is False
    return _closed_object(schema, ctx)


def _required(schema: Dict[str, Any]) -> set:
    required = schema.get("required")
    return set(required) if isinstance(required, list) else set()


def _disjoint(left: Any, right: Any, ctx: _Context, depth: int = 0) -> bool:
    """True only if no instance can satisfy both schemas."""
    left, right = ctx.resolve(left), ctx.resolve(right)
    if left is False or right is False:
        return True
    if not isinstance(left, dict) or not isinstance(right, dict) or depth > 8:
        return False
    key = (id(left), id(right))
    if key in ctx.disjoint_memo:
        return ctx.disjoint_memo[key]
    ctx.disjoint_steps += 1
    if ctx.disjoint_steps > _DISJOINT_STEP_LIMIT:
        _refuse("overlapping_one_of", "oneOf branch proofs exceed the work limit")
    # In progress (a cycle) counts as not proven.
    ctx.disjoint_memo[key] = False
    result = _disjoint_uncached(left, right, ctx, depth)
    ctx.disjoint_memo[key] = result
    ctx.disjoint_memo[(id(right), id(left))] = result
    return result


def _disjoint_uncached(left, right, ctx: _Context, depth: int) -> bool:
    left_types, right_types = _possible_types(left), _possible_types(right)
    if not left_types & right_types:
        return True
    if finite_domain(left) is not None and finite_domain(right) is not None:
        left_keys, right_keys = ctx.domain_keys_of(left), ctx.domain_keys_of(right)
        # Charge the comparison so _DISJOINT_STEP_LIMIT bounds the total work.
        ctx.disjoint_steps += min(len(left_keys), len(right_keys))
        if ctx.disjoint_steps > _DISJOINT_STEP_LIMIT:
            _refuse("overlapping_one_of", "oneOf branch proofs exceed the work limit")
        if left_keys.isdisjoint(right_keys):
            return True
    numeric = {"integer", "number"}
    if (
        left_types <= numeric
        and right_types <= numeric
        and _intervals_disjoint(_numeric_interval(left), _numeric_interval(right))
    ):
        return True
    # Object proofs hold only if neither branch admits a non-object instance.
    if not (left_types <= {"object"} and right_types <= {"object"}):
        return False
    left_required, right_required = _required(left), _required(right)
    # A key one branch requires and the other forbids.
    if any(_forbids(right, name, ctx) for name in left_required) or any(
        _forbids(left, name, ctx) for name in right_required
    ):
        return True
    # A discriminator: a key both require, with disjoint values.
    left_properties = left.get("properties", {})
    right_properties = right.get("properties", {})
    if isinstance(left_properties, dict) and isinstance(right_properties, dict):
        for name in left_required & right_required:
            if name in left_properties and name in right_properties:
                if _disjoint(
                    left_properties[name], right_properties[name], ctx, depth + 1
                ):
                    return True
    return False


def _lower(schema: Any, ctx: _Context) -> Any:
    """Lower ``schema`` (children first). Raises _Unsatisfiable if empty."""
    if not isinstance(schema, dict):
        if schema is False:
            raise _Unsatisfiable
        return schema

    def lower_child(child, may_be_empty=True):
        try:
            return _lower(child, ctx)
        except _Unsatisfiable:
            if not may_be_empty and child is not False:
                # XGrammar cannot compile a false property or tuple item.
                _refuse("unsatisfiable_value_domain", "a subschema accepts no values")
            return False

    for keyword in _SINGLE_CHILD:
        child = schema.get(keyword)
        if isinstance(child, (bool, dict)):
            schema[keyword] = lower_child(child)
        elif keyword == "items" and isinstance(child, list):
            schema[keyword] = [lower_child(item) for item in child]
    for keyword in _CHILD_MAPS:
        children = schema.get(keyword)
        if isinstance(children, dict):
            for name, child in list(children.items()):
                if isinstance(child, (bool, dict)):
                    children[name] = lower_child(
                        child, keyword not in ("properties", "patternProperties")
                    )
    dependencies = schema.get("dependencies")
    if isinstance(dependencies, dict):
        for name, child in list(dependencies.items()):
            if isinstance(child, (bool, dict)):
                dependencies[name] = lower_child(child)
    for keyword in _CHILD_LISTS:
        children = schema.get(keyword)
        if isinstance(children, list):
            schema[keyword] = [
                lower_child(child, keyword != "prefixItems") for child in children
            ]
    return _lower_node(schema, ctx)


def _lower_merged_properties(schema: Dict[str, Any], ctx: _Context) -> None:
    """Lower the property intersections merge_schemas left as allOf."""
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return
    for name, child in list(properties.items()):
        if isinstance(child, dict) and set(child) == {"allOf"}:
            try:
                properties[name] = _lower(copy.deepcopy(child), ctx)
            except _Unsatisfiable:
                _refuse("unsatisfiable_value_domain", "a subschema accepts no values")


def _lower_node(schema: Dict[str, Any], ctx: _Context) -> Any:
    """Lower the applicators of one node whose children are already lowered."""
    ctx.spend()
    if isinstance(schema.get("allOf"), list):
        schema = _lower_all_of(schema, ctx)
        if not isinstance(schema, dict):
            return schema
    _lower_merged_properties(schema, ctx)

    applicators = [key for key in ("anyOf", "oneOf") if key in schema]
    if len(applicators) > 1:
        _refuse("unsupported_applicator_siblings", "anyOf next to oneOf")
    if applicators and isinstance(schema[applicators[0]], list):
        schema = _lower_union(schema, applicators[0], ctx)
        if not isinstance(schema, dict):
            return schema

    if "$ref" in schema and set(_assertions(schema)) - {"$ref"}:
        _refuse("unsupported_reference_sibling", "$ref with sibling assertions")
    schema = _narrow_by_bounds(schema, ctx)
    return _filter_finite_domain(schema, ctx)


_BOUND_PAIRS = (
    ({"integer", "number"}, None),
    ({"string"}, ("minLength", "maxLength")),
    ({"array"}, ("minItems", "maxItems")),
    ({"object"}, ("minProperties", "maxProperties")),
)


_COUNT_AND_NUMBER_BOUNDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
)


def _emptied_kinds(schema: Dict[str, Any], ctx: _Context) -> set:
    """Types whose instances the schema's own bounds leave empty."""
    for key in _COUNT_AND_NUMBER_BOUNDS:
        value = schema.get(key)
        if (isinstance(value, float) and not math.isfinite(value)) or (
            _is_number(value) and abs(value) > sys.float_info.max
        ):
            _refuse("unsupported_schema_constraint", f"a non-finite {key}")
    emptied = set()
    for group, pair in _BOUND_PAIRS:
        if pair is None:
            low, low_open, high, high_open = _numeric_interval(schema)
            empty = (
                low is not None
                and high is not None
                and (low > high or (low == high and (low_open or high_open)))
            )
            if not empty and low is not None and high is not None:
                first = math.floor(low) + 1 if low_open else math.ceil(low)
                last = math.ceil(high) - 1 if high_open else math.floor(high)
                if first > last:
                    emptied.add("integer")
        else:
            low, high = schema.get(pair[0]), schema.get(pair[1])
            empty = _is_number(low) and _is_number(high) and low > high
        if empty:
            emptied |= group
    low, prefix = schema.get("minItems"), schema.get("prefixItems", [])
    if (
        _is_number(low)
        and isinstance(prefix, list)
        and low > len(prefix)
        and "unevaluatedItems" not in schema
        and ctx.resolve(schema.get("items", True)) is False
    ):
        emptied.add("array")
    low, high = schema.get("minProperties"), schema.get("maxProperties")
    properties = schema.get("properties", {})
    required = schema.get("required")
    if (
        _is_number(low)
        and isinstance(properties, dict)
        and low > len(properties)
        and _closed_object(schema, ctx)
    ) or (
        _is_number(high) and isinstance(required, list) and high < len(set(required))
    ):
        emptied.add("object")
    return emptied


_KIND_KEYWORDS = {
    "integer": ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"),
    "number": ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"),
    "string": ("minLength", "maxLength"),
    "array": ("minItems", "maxItems"),
    "object": ("minProperties", "maxProperties"),
}


def _narrow_by_bounds(schema: Dict[str, Any], ctx: _Context) -> Dict[str, Any]:
    """Drop the types contradictory bounds empty (XGrammar fails on them).

    Raises _Unsatisfiable if no type is left.
    """
    emptied = _emptied_kinds(schema, ctx)
    if not emptied:
        return schema
    kinds = _possible_types(schema) - emptied
    if not kinds:
        raise _Unsatisfiable
    if not emptied & _possible_types(schema):
        return schema
    if "type" not in schema:
        # Untyped bounds are refused later (untyped_type_keywords).
        return schema
    schema["type"] = _type_value(kinds)
    kept = {keyword for kind in kinds for keyword in _KIND_KEYWORDS.get(kind, ())}
    for kind in emptied:
        for keyword in _KIND_KEYWORDS.get(kind, ()):
            if keyword not in kept:
                schema.pop(keyword, None)
    return schema


_RFC3339_TIME = r"(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(?:[Zz]|([+-])(\d{2}):(\d{2}))"
_DATE_TIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})[Tt]" + _RFC3339_TIME)
_TIME = re.compile(_RFC3339_TIME)


def _valid_time(match, offset: int) -> bool:
    hour, minute, second = (int(match.group(offset + i)) for i in range(3))
    if match.group(offset + 3):
        if int(match.group(offset + 4)) > 23 or int(match.group(offset + 5)) > 59:
            return False
    return hour <= 23 and minute <= 59 and second <= 60


def _check_date_time(value: Any) -> bool:
    if not isinstance(value, str):
        return True
    match = _DATE_TIME.fullmatch(value)
    if match is None:
        return False
    try:
        datetime.date(*(int(match.group(i)) for i in range(1, 4)))
    except ValueError:
        return False
    return _valid_time(match, 4)


def _check_time(value: Any) -> bool:
    if not isinstance(value, str):
        return True
    match = _TIME.fullmatch(value)
    return match is not None and _valid_time(match, 1)


# RFC 3339 checks for formats whose jsonschema checker needs an extra package.
_FALLBACK_FORMATS = {"date-time": _check_date_time, "time": _check_time}


def _format_checker(validator_class):
    checker = copy.copy(validator_class.FORMAT_CHECKER)
    checker.checkers = dict(checker.checkers)
    for name, check in _FALLBACK_FORMATS.items():
        if name not in checker.checkers:
            checker.checkers[name] = (check, ())
    return checker


def _filter_finite_domain(schema: Dict[str, Any], ctx: _Context) -> Any:
    """Drop ``enum``/``const`` values that sibling assertions reject.

    XGrammar compiles a finite domain alone and ignores everything next to it,
    even ``type``.
    """
    domain = finite_domain(schema)
    if domain is None:
        return schema
    rest = {
        key: value
        for key, value in _assertions(schema).items()
        if key not in ("enum", "const")
    }
    if not domain:
        raise _Unsatisfiable
    if not rest:
        if "const" in schema and "enum" in schema:
            schema.pop("const")
            schema["enum"] = domain
        return schema
    names = ctx.reachable_definitions(rest)
    if names is None:
        if schema is not ctx.root:
            _refuse(
                "unsupported_reference_intersection",
                "enum next to a reference to the whole schema",
            )
        names = frozenset(ctx.definitions)
    if names:
        rest["$defs"] = {name: ctx.definitions[name] for name in names}
    if "$schema" in ctx.root:
        rest["$schema"] = ctx.root["$schema"]
    validator_class = validator_for(rest)
    kept = [value for value in domain if validator_class(rest).is_valid(value)]
    # A format asserts only on strings; skip the check if no value holds one.
    if any(isinstance(value, (str, list, dict)) for value in kept):
        format_checker = _format_checker(validator_class)
        for node, _ in _iter_subschemas(rest):
            name = node.get("format")
            if isinstance(name, str) and name not in format_checker.checkers:
                _refuse(
                    "unsupported_schema_constraint",
                    "enum next to a format that cannot be checked",
                )
        validator = validator_class(rest, format_checker=format_checker)
        kept = [value for value in kept if validator.is_valid(value)]
    if not kept:
        raise _Unsatisfiable
    schema.pop("const", None)
    schema["enum"] = kept
    return schema


def _type_is_redundant(kinds: Any, schema: Any, ctx: _Context) -> bool:
    """Whether every instance of ``schema`` (a reference) has a type in ``kinds``."""
    allowed = _type_set(kinds)
    if allowed is None or not isinstance(schema, dict) or "$ref" not in schema:
        return False
    if set(_assertions(schema)) != {"$ref"}:
        return False
    target = ctx.resolve(schema)
    return isinstance(target, dict) and _possible_types(target) <= allowed


def _lower_all_of(schema: Dict[str, Any], ctx: _Context) -> Any:
    rest = {key: value for key, value in schema.items() if key != "allOf"}
    pending = []
    for branch in schema["allOf"]:
        ctx.spend()
        merged = merge_schemas(rest, branch)
        if merged is None:
            pending.append(branch)
        else:
            rest = merged
    # Retry: a branch can become mergeable once others have been folded in.
    progress = True
    while pending and progress:
        progress = False
        for branch in list(pending):
            ctx.spend()
            merged = merge_schemas(rest, branch)
            if merged is not None:
                rest = merged
                pending.remove(branch)
                progress = True
    if not pending:
        if "anyOf" in rest and "oneOf" in rest:
            _refuse("unsupported_applicator_siblings", "anyOf next to oneOf")
        return rest
    if len(pending) == 1 and set(_assertions(rest)) == {"type"}:
        if _type_is_redundant(rest["type"], pending[0], ctx):
            rest.pop("type")
    if len(pending) == 1 and not _assertions(rest):
        # A lone allOf without sibling assertions compiles exactly.
        rest["allOf"] = pending
        return rest
    _refuse(
        "unsupported_all_of",
        "allOf branches that cannot be merged into one schema",
    )


def _lower_union(schema: Dict[str, Any], keyword: str, ctx: _Context) -> Any:
    if len(schema[keyword]) > _BRANCH_LIMIT:
        _refuse("schema_resource_limit", f"more than {_BRANCH_LIMIT} branches")
    parent = {
        key: value for key, value in _assertions(schema).items() if key != keyword
    }
    branches = []
    for branch in schema[keyword]:
        if branch is False:
            continue
        if parent:
            try:
                merged = merge_schemas(parent, branch)
            except _Unsatisfiable:
                continue
            if (
                merged is None
                and set(parent) == {"type"}
                and _type_is_redundant(parent["type"], branch, ctx)
            ):
                merged = branch
            if merged is None:
                _refuse(
                    "unsupported_applicator_siblings",
                    f"{keyword} with sibling assertions that cannot be distributed",
                )
            if isinstance(merged, dict):
                try:
                    merged = _lower_node(merged, ctx)
                except _Unsatisfiable:
                    continue
            branch = merged
        branches.append(branch)
    if not branches:
        raise _Unsatisfiable
    result = {key: value for key, value in schema.items() if key not in parent}
    result.pop(keyword)
    if len(branches) == 1:
        merged = merge_schemas(result, branches[0])
        if merged is not None:
            return _lower_node(merged, ctx) if isinstance(merged, dict) else merged
    if keyword == "oneOf":
        for index, left in enumerate(branches):
            for right in branches[index + 1 :]:
                if not _disjoint(left, right, ctx):
                    _refuse(
                        "overlapping_one_of",
                        "oneOf branches that are not provably disjoint",
                    )
        # Disjoint branches: anyOf has the same language.
    result["anyOf" if parent else keyword] = branches
    return result


def disjoint_schemas(left: Any, right: Any, root: Any) -> bool:
    """True only if no instance satisfies both (bound) schemas."""
    return _disjoint(left, right, _Context(root))


def lower_applicators(schema: Any) -> Any:
    """Return ``schema`` (bound, see json_schema_resources) lowered.

    Proofs read objects as JSON Schema does (open unless
    ``additionalProperties`` is false). Raises EmptyJSONSchemaLanguage if the
    whole schema accepts nothing, and UnsupportedJSONSchemaFeature for logic
    XGrammar would widen.
    """
    schema = copy.deepcopy(schema)
    try:
        return _lower(schema, _Context(schema))
    except _Unsatisfiable:
        raise EmptyJSONSchemaLanguage() from None


_FALSE_ALLOWED = (
    "additionalProperties",
    "items",
    "unevaluatedItems",
    "unevaluatedProperties",
)


def _refuse_empty_subschemas(schema: Any) -> None:
    """Refuse what XGrammar fails to compile because it accepts nothing.

    A reference to a false definition is inlined where ``false`` is
    meaningful (no further items or properties) and refused elsewhere in
    the document or the definitions it still reaches.
    """
    if not isinstance(schema, dict):
        return
    ctx = _Context(schema)
    if ctx.resolve(schema) is False:
        raise EmptyJSONSchemaLanguage()
    for node, _ in _iter_subschemas(schema):
        for keyword in _FALSE_ALLOWED:
            child = node.get(keyword)
            if isinstance(child, dict) and ctx.resolve(child) is False:
                node[keyword] = False
    body = {key: value for key, value in schema.items() if key != "$defs"}
    names = ctx.reachable_definitions(body)
    if names is None:
        roots = [schema]
    else:
        roots = [body] + [ctx.definitions[name] for name in sorted(names)]
    for root in roots:
        for node, _ in _iter_subschemas(root):
            if "$ref" in node and ctx.resolve(node) is False:
                _refuse("unsatisfiable_value_domain", "a subschema accepts no values")


def _whole(value: Any) -> bool:
    return not isinstance(value, float) or value.is_integer()


def _check_xgrammar_bounds(node: Dict[str, Any], has_unevaluated: bool) -> None:
    """Refuse or spell out the bounds XGrammar 0.2.9 fails to compile.

    It counts an object without ``additionalProperties`` (or an array without
    ``items``) as closed when checking ``minProperties`` (``minItems``), and
    requires every prefix item and whole-number bounds on integers. An explicit open default is
    exact only when no ``unevaluated*`` keyword could see the difference.
    """
    if "type" not in node:
        return
    kinds = _possible_types(node)
    counts = (
        (
            "object",
            "minProperties",
            "properties",
            "additionalProperties",
            "unevaluatedProperties",
        ),
        ("array", "minItems", "prefixItems", "items", "unevaluatedItems"),
    )
    for kind, keyword, declared, extra, unevaluated in counts:
        low, fixed = node.get(keyword), node.get(declared, [])
        if kind not in kinds or not _is_number(low) or low <= len(fixed):
            continue
        if kind == "object" and "patternProperties" in node:
            continue
        rest = node.get(extra, node.get(unevaluated, ...))
        if rest is ... and not has_unevaluated:
            node[extra] = {}
        elif rest is ... or rest is False:
            _refuse(
                "unsupported_schema_constraint",
                f"{keyword} beyond the {declared} XGrammar allows",
            )
    high, prefix = node.get("maxItems"), node.get("prefixItems", [])
    if "array" in kinds and _is_number(high) and high < len(prefix):
        # XGrammar fails to compile this ("maxItems is less than the number
        # of prefixItems").
        _refuse(
            "unsupported_schema_constraint",
            "maxItems below the number of prefixItems",
        )
    bounds = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
    explicit = node["type"]
    explicit = [explicit] if isinstance(explicit, str) else explicit
    if "integer" in explicit and finite_domain(node) is None:
        # XGrammar compiles a finite domain alone, so its bounds do not matter.
        values = [node[key] for key in bounds if _is_number(node.get(key))]
        if not all(_whole(value) for value in values):
            _refuse(
                "unsupported_schema_constraint",
                "an integer bound that is not a whole number",
            )
        if not all(-(2**63) <= value <= 2**63 - 1 for value in values):
            _refuse("unsupported_schema_constraint", "an integer bound beyond int64")
        low, high = node.get("exclusiveMinimum"), node.get("exclusiveMaximum")
        if (_is_number(low) and low > 2**63 - 2) or (
            _is_number(high) and high < -(2**63) + 1
        ):
            # XGrammar reports an overflow converting these to inclusive bounds.
            _refuse("unsupported_schema_constraint", "an integer bound beyond int64")


_COUNT_KEYWORDS = (
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
)
# XGrammar 0.2.9 caps minLength and minItems here (and fails on some larger
# min/maxProperties); one cap keeps the rule simple.
_COUNT_LIMIT = 2**31 - 1
_INT64 = (-(2**63), 2**63 - 1)


def _huge_integer(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return not _INT64[0] <= value <= _INT64[1]
    if isinstance(value, list):
        return any(_huge_integer(item) for item in value)
    if isinstance(value, dict):
        return any(_huge_integer(item) for item in value.values())
    return False


def _check_xgrammar_limits(node: Dict[str, Any]) -> None:
    """Refuse values XGrammar 0.2.9 fails to compile or silently drops."""
    for key in _COUNT_KEYWORDS:
        if key not in node:
            continue
        value = node[key]
        if (
            not _is_number(value)
            or not 0 <= value <= _COUNT_LIMIT
            or value != int(value)
        ):
            _refuse(
                "unsupported_schema_constraint",
                f"{key} must be a whole number from 0 to {_COUNT_LIMIT}",
            )
        # XGrammar rejects 2.0; the integer is the same bound.
        node[key] = int(value)
    items = node.get("prefixItems")
    if isinstance(items, list):
        if any(item is False for item in items):
            _refuse("unsupported_schema_constraint", "false in prefixItems")
        # XGrammar rejects a boolean item; true is the empty schema.
        node["prefixItems"] = [{} if item is True else item for item in items]
    for key in ("properties", "patternProperties"):
        children = node.get(key)
        if isinstance(children, dict) and any(c is False for c in children.values()):
            _refuse("unsupported_schema_constraint", f"false in {key}")
    domain = finite_domain(node)
    if domain is not None and _huge_integer(domain):
        # XGrammar makes such a value unsatisfiable.
        _refuse(
            "unsupported_schema_constraint",
            "an integer enum or const value beyond int64",
        )


_OPEN_KEYS = ("additionalProperties", "unevaluatedProperties")


def _check_key_keywords(node: Dict[str, Any]) -> None:
    """Refuse key keywords XGrammar 0.2.9 combines more loosely than JSON Schema.

    For a declared key it accepts a value matching either ``properties`` or a
    matching ``patternProperties`` schema (JSON Schema needs both); with an
    additional or unevaluated schema next to ``patternProperties``, declared
    keys fall through to that schema; and it ignores ``propertyNames`` for
    keys named in ``properties`` or ``patternProperties``, and a false
    additional or unevaluated schema next to ``propertyNames``.
    """
    if "patternProperties" in node:
        rest = [node[key] for key in _OPEN_KEYS if key in node]
        if "properties" in node or any(value is not False for value in rest):
            _refuse(
                "unsupported_schema_constraint",
                "patternProperties next to properties or an open additional schema",
            )
    names = node.get("propertyNames", {})
    if "propertyNames" in node and (
        not isinstance(names, dict) or names.get("type", "string") != "string"
    ):
        # XGrammar fails to compile anything but a string schema here.
        _refuse(
            "unsupported_schema_constraint",
            "propertyNames that is not a string schema",
        )
    if "propertyNames" in node and (
        "properties" in node
        or "patternProperties" in node
        or any(node.get(key) is False for key in _OPEN_KEYS)
    ):
        _refuse(
            "unsupported_schema_constraint",
            "propertyNames next to declared keys or a closed object",
        )


def validate_k3_value_schema(schema: Any) -> Any:
    """Bind, lower and validate one strict K3 argument value for XGrammar."""
    # Imported here: json_schema_resources builds on json_schema_validation.
    from sglang.srt.constrained.json_schema_resources import (
        normalize_json_schema_resources,
    )

    lowered = lower_applicators(normalize_json_schema_resources(schema))
    lowered = validate_xgrammar_json_schema(lowered)
    _refuse_empty_subschemas(lowered)
    has_unevaluated = any(
        {"unevaluatedProperties", "unevaluatedItems"} & set(node)
        for node, _ in _iter_subschemas(lowered)
    )
    for node, _ in _iter_subschemas(lowered):
        if (
            "type" not in node
            and finite_domain(node) is None
            and _UNTYPED_IGNORED_KEYWORDS.intersection(node)
        ):
            # XGrammar ignores these without a type (checked on 0.2.9).
            _refuse(
                "untyped_type_keywords",
                "type-specific keywords on a schema without a type",
            )
        _check_xgrammar_bounds(node, has_unevaluated)
        _check_key_keywords(node)
        _check_xgrammar_limits(node)
        required = node.get("required")
        properties = node.get("properties", {})
        if isinstance(required, list) and isinstance(properties, dict):
            if any(name not in properties for name in required):
                # XGrammar drops such a requirement (it accepts {}).
                _refuse(
                    "undeclared_required_property",
                    "required names a property that properties does not declare",
                )
    return lowered
