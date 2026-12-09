"""Strict Kimi-K3 tool arguments: a grammar that never widens, or a refusal.

``kimik3_structural_tag._tool_arguments_format`` hands strict tools here. The
parameters are bound first (references, resources and dialects; see
``json_schema_resources``). Arguments follow declaration order, as in the
upstream grammar:

- The root's presence logic (``required``, ``minProperties``/
  ``maxProperties`` on closed objects, ``dependentRequired``, and
  ``allOf``/``anyOf``/``oneOf``/``not``/``if``-``then``-``else`` over them)
  is lowered to a union of ordered argument sequences: each key is required,
  absent or optional. XGrammar 0.2.9 has no unordered sequence; the union is
  capped (_PRESENCE_* limits) and refused beyond the caps. A root
  ``anyOf``/``oneOf`` of object schemas becomes a union of their grammars
  (``oneOf`` branches must be provably disjoint).
- Each argument value compiles as its own pruned document, lowered and
  validated by ``json_schema_applicators.validate_k3_value_schema``: logic
  XGrammar compiles loosely is lowered or refused, and values combining
  ``pattern``/``format`` with ``minLength``/``maxLength`` are refused.

Strings keep the K3.1 wire type ``type="string"`` (raw text, the only string
form the checkpoint's encoder writes). A free-text string may also be a JSON
string (``type="json-string"``), which can carry the argument close marker;
raw text ends at it. A constrained string is raw only: XGrammar 0.2.9's
constrained JSON strings take no escapes. Its raw language can still contain
the close marker (e.g. ``minLength`` alone), which the detector would split
on: a known gap.

What this guarantees: no value or presence logic that XGrammar 0.2.9 would
silently widen. XGrammar's own narrowings remain and are tolerated:

- declaration order of arguments and object keys;
- strict-mode closed containers: an object with any keyword besides
  ``type`` and no ``additionalProperties`` takes only its declared keys
  (``{"type": "object", "maxProperties": 5}`` or ``"minProperties": 0``
  allows only ``{}``), and an array with any keyword besides ``type`` and no
  ``items`` takes only its ``prefixItems`` (``{"type": "array",
  "maxItems": 3}`` allows only ``[]``); a bare ``{"type": "object"}`` or
  ``{"type": "array"}`` stays open;
- full-match ``pattern``;
- number bounds beyond int64 (near 2**64 and up) cut off valid numbers
  (``{"type": "number", "maximum": 2**70}`` rejects ``2**63``);
- constrained JSON strings, including nested length-bounded strings, cannot
  carry JSON escapes.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from xgrammar.structural_tag import (
    AnyTextFormat,
    ConstStringFormat,
    Format,
    JSONSchemaFormat,
    OptionalFormat,
    OrFormat,
    RegexFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
)

from sglang.srt.constrained.json_schema_applicators import (
    ASSERTION_KEYWORDS,
    EmptyJSONSchemaLanguage,
    _type_set,
    _Unsatisfiable,
    disjoint_schemas,
    finite_domain,
    merge_schemas,
    validate_k3_value_schema,
)
from sglang.srt.constrained.json_schema_intersections import (
    _SCHEMA_METADATA_KEYWORDS,
    _matches_json_type,
)
from sglang.srt.constrained.json_schema_resources import (
    normalize_json_schema_resources,
)
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    _can_describe_string,
    _iter_subschemas,
    _string_constraint_groups,
)
from sglang.srt.function_call import kimik3_structural_tag as k3
from sglang.srt.function_call.kimik3_format import ARGUMENT_CLOSE

Schema = Union[bool, Dict[str, Any]]

_ROOT_REF = "__k3_root"
_SHAPE_KEYWORDS = frozenset({"additionalProperties", "properties", "type"})
_PRESENCE_KEYWORDS = frozenset(
    {
        "allOf",
        "anyOf",
        "dependentRequired",
        "else",
        "if",
        "maxProperties",
        "minProperties",
        "not",
        "oneOf",
        "required",
        "then",
        "type",
    }
)
_PRESENCE_BRANCH_LIMIT = 64
_PRESENCE_PREFIX_LIMIT = 256
_PRESENCE_TERM_LIMIT = 1024
_PRESENCE_KEY_LIMIT = 128
_PRESENCE_BUILD_LIMIT = 8192
_UNION_BRANCH_LIMIT = 8
_UNION_PROPERTY_LIMIT = 512
_KEY_FORBIDDEN_CHARS = r'"& \t\r\n\f\v=<>'


def _refuse(reason: str, detail: str) -> None:
    # Messages carry no schema text, names or values.
    raise UnsupportedJSONSchemaFeature(
        f"Kimi K3 strict tool parameters: {detail}", reason
    )


def _bind_root(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Bound parameters in which every reference is ``#/$defs/<name>``.

    XTML compiles each argument value as its own document, so a reference to
    the whole parameters schema (``#``) moves to a definition.
    """
    root = normalize_json_schema_resources(parameters)
    root.pop("$id", None)
    recursive = False
    for node, _ in _iter_subschemas(root):
        if "$ref" in node:
            if set(node).difference(_SCHEMA_METADATA_KEYWORDS, {"$ref"}):
                _refuse("unsupported_reference_sibling", "$ref with assertions")
            if node["$ref"] == "#":
                node["$ref"] = f"#/$defs/{_ROOT_REF}"
                recursive = True
    if recursive:
        root.setdefault("$defs", {})[_ROOT_REF] = {
            key: value for key, value in root.items() if key != "$defs"
        }
    return root


def _dereference(schema: Schema, root: Dict[str, Any]) -> Schema:
    seen = set()
    while isinstance(schema, dict) and "$ref" in schema:
        if schema["$ref"] in seen:
            _refuse("invalid_tool_parameters", "a reference cycle")
        seen.add(schema["$ref"])
        schema = k3._resolve_local_ref(schema["$ref"], root)
        if schema is None:
            _refuse("invalid_tool_parameters", "an unresolved reference")
    return schema


# --- Presence logic --------------------------------------------------------
#
# Formulas over "key is present" are hashable tuples:
#   (True,) / (False,)       constants
#   ("var", key)
#   ("not", f)
#   ("and", fs) / ("or", fs) / ("one", fs)   fs: tuple; "one" is exactly one
#   ("count", keys, low, high)               low <= present among keys <= high
_TRUE = (True,)
_FALSE = (False,)


def _negate(formula):
    if formula in (_TRUE, _FALSE):
        return _FALSE if formula == _TRUE else _TRUE
    if formula[0] == "not":
        return formula[1]
    return ("not", formula)


def _conjoin(formulas):
    parts: Dict[Any, None] = {}
    for formula in formulas:
        if formula == _FALSE:
            return _FALSE
        if formula == _TRUE:
            continue
        for part in formula[1] if formula[0] == "and" else (formula,):
            parts[part] = None
    if not parts:
        return _TRUE
    return next(iter(parts)) if len(parts) == 1 else ("and", tuple(parts))


def _disjoin(formulas):
    parts: Dict[Any, None] = {}
    for formula in formulas:
        if formula == _TRUE:
            return _TRUE
        if formula == _FALSE:
            continue
        for part in formula[1] if formula[0] == "or" else (formula,):
            parts[part] = None
    if not parts:
        return _FALSE
    return next(iter(parts)) if len(parts) == 1 else ("or", tuple(parts))


def _exactly_one(formulas):
    holding = sum(1 for formula in formulas if formula == _TRUE)
    if holding > 1:
        return _FALSE
    rest = [formula for formula in formulas if formula not in (_TRUE, _FALSE)]
    if holding == 1:
        return _conjoin([_negate(formula) for formula in rest])
    if not rest:
        return _FALSE
    return rest[0] if len(rest) == 1 else ("one", tuple(rest))


def _count(keys, low, high):
    low = max(low, 0)
    if (high is not None and high < 0) or low > len(keys):
        return _FALSE
    if low == 0 and (high is None or high >= len(keys)):
        return _TRUE
    return ("count", tuple(keys), low, high)


def _assign(formula, key, present, memo):
    cached = memo.get((formula, key, present))
    if cached is not None:
        return cached
    tag = formula[0]
    if tag in (True, False):
        result = formula
    elif tag == "var":
        result = formula if formula[1] != key else (_TRUE if present else _FALSE)
    elif tag == "not":
        result = _negate(_assign(formula[1], key, present, memo))
    elif tag in ("and", "or", "one"):
        parts = [_assign(part, key, present, memo) for part in formula[1]]
        result = {"and": _conjoin, "or": _disjoin, "one": _exactly_one}[tag](parts)
    else:
        _, keys, low, high = formula
        if key in keys:
            keys = tuple(name for name in keys if name != key)
            if present:
                low, high = low - 1, None if high is None else high - 1
        result = _count(keys, low, high)
    memo[(formula, key, present)] = result
    return result


def _assign_present(formula, present: frozenset, memo):
    """``formula`` with every key in ``present`` present, in one pass."""
    cached = memo.get(id(formula))
    if cached is not None:
        return cached[1]
    tag = formula[0]
    if tag in (True, False):
        result = formula
    elif tag == "var":
        result = _TRUE if formula[1] in present else formula
    elif tag == "not":
        result = _negate(_assign_present(formula[1], present, memo))
    elif tag in ("and", "or", "one"):
        parts = [_assign_present(part, present, memo) for part in formula[1]]
        result = {"and": _conjoin, "or": _disjoin, "one": _exactly_one}[tag](parts)
    else:
        _, keys, low, high = formula
        hits = sum(1 for key in keys if key in present)
        result = _count(
            tuple(key for key in keys if key not in present),
            low - hits,
            None if high is None else high - hits,
        )
    memo[id(formula)] = (formula, result)
    return result


def _formula_keys(formula, limit: int) -> frozenset:
    """Keys ``formula`` mentions; refuses past ``limit`` nodes (iterative)."""
    keys = set()
    nodes = 0
    stack = [formula]
    while stack:
        node = stack.pop()
        nodes += 1 + (len(node[1]) if node[0] == "count" else 0)
        if nodes > limit:
            _refuse(
                "unordered_constraints_unsupported",
                f"presence logic larger than {limit} terms",
            )
        tag = node[0]
        if tag == "var":
            keys.add(node[1])
        elif tag == "count":
            keys.update(node[1])
        elif tag == "not":
            stack.append(node[1])
        elif tag in ("and", "or", "one"):
            stack.extend(node[1])
    return frozenset(keys)


class _Context:
    """The object a presence formula ranges over."""

    def __init__(self, declared: List[str], closed: bool, forced: Iterable[str]):
        self.declared = declared
        self.closed = closed
        self.forced = set(forced)
        # Terms built so far: shared subschemas are rebuilt per use, so this
        # bounds both the formula and the work (no exponential blow-up).
        self.terms = 0

    def spend(self, terms: int):
        self.terms += terms
        if self.terms > _PRESENCE_BUILD_LIMIT:
            _refuse(
                "unordered_constraints_unsupported",
                f"presence logic larger than {_PRESENCE_BUILD_LIMIT} terms",
            )

    def var(self, key):
        if key in self.declared:
            return ("var", key)
        if self.closed:
            return _FALSE
        _refuse(
            "unordered_constraints_unsupported",
            "presence of an undeclared parameter",
        )

    def count(self, low, high):
        if self.closed:
            return _count(self.declared, low, high)
        # Undeclared keys are additional properties, which have no count.
        if high is None and low <= len(self.forced):
            return _TRUE
        _refuse(
            "unordered_constraints_unsupported",
            "property counts on an object open to additional parameters",
        )


class _NotPresence(Exception):
    pass


def _presence(schema: Schema, root, context: _Context, depth: int = 0):
    """The presence formula ``schema`` asserts about the arguments object."""
    if depth > 32:
        _refuse("schema_resource_limit", "presence logic nests too deeply")
    schema = _dereference(schema, root)
    if schema is True:
        return _TRUE
    if schema is False:
        return _FALSE
    if not isinstance(schema, dict):
        _refuse("invalid_tool_parameters", "a schema must be an object")
    keys = set(schema).intersection(ASSERTION_KEYWORDS)
    if keys - _PRESENCE_KEYWORDS:
        raise _NotPresence
    parts = []
    if "type" in schema:
        kinds = _type_set(schema["type"])
        if kinds is None:
            _refuse("invalid_tool_parameters", "an invalid type")
        if "object" not in kinds:
            return _FALSE
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(
        isinstance(name, str) for name in required
    ):
        _refuse("invalid_tool_parameters", "required must be a string list")
    context.spend(1 + len(required))
    parts.extend(context.var(name) for name in required)
    dependencies = schema.get("dependentRequired", {})
    if not isinstance(dependencies, dict):
        _refuse("invalid_tool_parameters", "dependentRequired must be an object")
    for name, targets in dependencies.items():
        if not isinstance(targets, list) or not all(
            isinstance(target, str) for target in targets
        ):
            _refuse("invalid_tool_parameters", "dependentRequired must list names")
        context.spend(3 + len(targets))
        parts.append(
            _disjoin(
                [
                    _negate(context.var(name)),
                    _conjoin([context.var(target) for target in targets]),
                ]
            )
        )
    low, high = schema.get("minProperties", 0), schema.get("maxProperties")
    for bound in (low, high):
        if bound is not None and (type(bound) is not int or bound < 0):
            _refuse("invalid_tool_parameters", "property counts must be integers")
    if low or high is not None:
        parts.append(context.count(low, high))
    if "not" in schema:
        parts.append(_negate(_presence(schema["not"], root, context, depth + 1)))
    for keyword, combine in (
        ("allOf", _conjoin),
        ("anyOf", _disjoin),
        ("oneOf", _exactly_one),
    ):
        if keyword in schema:
            branches = schema[keyword]
            if not isinstance(branches, list) or not branches:
                _refuse("invalid_tool_parameters", f"{keyword} must list schemas")
            parts.append(
                combine(
                    [_presence(branch, root, context, depth + 1) for branch in branches]
                )
            )
    if "if" in schema:
        condition = _presence(schema["if"], root, context, depth + 1)
        then = _presence(schema.get("then", True), root, context, depth + 1)
        otherwise = _presence(schema.get("else", True), root, context, depth + 1)
        parts.append(
            _disjoin(
                [_conjoin([condition, then]), _conjoin([_negate(condition), otherwise])]
            )
        )
    return _conjoin(parts)


def _presence_cubes(formula, keys: List[str], possible: Dict[str, bool]):
    """Ordered cubes covering exactly the assignments satisfying ``formula``.

    ``keys`` are the keys ``formula`` mentions, in declaration order. A cube
    gives each "R" (present), "A" (absent) or "O" (either): a forward sweep
    over the keys keeps, for each residual formula, the prefixes leading to
    it, and merges prefixes that differ only in the last key. Bounded by
    _PRESENCE_PREFIX_LIMIT live prefixes and _PRESENCE_BRANCH_LIMIT cubes.
    """
    memo: Dict[Any, Any] = {}
    key_memo: Dict[Any, frozenset] = {}

    def mentions(residual, key):
        known = key_memo.get(residual)
        if known is None:
            known = key_memo[residual] = _formula_keys(residual, _PRESENCE_TERM_LIMIT)
        return key in known

    states: Dict[Any, set] = {formula: {()}}
    for key in keys:
        following: Dict[Any, set] = {}
        for residual, prefixes in states.items():
            if not mentions(residual, key):
                state = "O" if possible[key] else "A"
                following.setdefault(residual, set()).update(
                    prefix + (state,) for prefix in prefixes
                )
                continue
            if possible[key]:
                present = _assign(residual, key, True, memo)
                if present != _FALSE:
                    following.setdefault(present, set()).update(
                        prefix + ("R",) for prefix in prefixes
                    )
            absent = _assign(residual, key, False, memo)
            if absent != _FALSE:
                following.setdefault(absent, set()).update(
                    prefix + ("A",) for prefix in prefixes
                )
        for residual, prefixes in following.items():
            both = {
                prefix[:-1]
                for prefix in prefixes
                if prefix[-1] == "R" and prefix[:-1] + ("A",) in prefixes
            }
            if both:
                prefixes.difference_update(
                    prefix + (state,) for prefix in both for state in "RA"
                )
                prefixes.update(prefix + ("O",) for prefix in both)
        states = following
        if sum(len(prefixes) for prefixes in states.values()) > _PRESENCE_PREFIX_LIMIT:
            _refuse(
                "unordered_constraints_unsupported",
                "presence logic exceeds the grammar size limit",
            )
    for residual in states:
        if residual not in (_TRUE, _FALSE):  # pragma: no cover - all assigned
            raise AssertionError("unresolved presence formula")
    cubes = sorted(states.get(_TRUE, ()), reverse=True)
    if len(cubes) > _PRESENCE_BRANCH_LIMIT:
        _refuse(
            "unordered_constraints_unsupported",
            f"presence logic needs more than {_PRESENCE_BRANCH_LIMIT} ordered branches",
        )
    return cubes


# --- Root object ------------------------------------------------------------


def _split_root(schema: Schema, root, depth: int = 0):
    """(shape, presence schemas) of an arguments object schema.

    The shape holds ``type``, ``properties`` and ``additionalProperties``;
    everything else must be presence logic. ``allOf`` branches contribute
    both.
    """
    if depth > 32:
        _refuse("schema_resource_limit", "allOf nests too deeply")
    schema = _dereference(schema, root)
    if schema is True:
        return {}, []
    if schema is False:
        _refuse("empty_tool_arguments", "the schema accepts no values")
    if not isinstance(schema, dict):
        _refuse("invalid_tool_parameters", "parameters must be an object schema")
    shape = {key: schema[key] for key in _SHAPE_KEYWORDS if key in schema}
    presence = {
        key: value
        for key, value in schema.items()
        if key in ASSERTION_KEYWORDS and key not in _SHAPE_KEYWORDS
    }
    unsupported = set(presence) - _PRESENCE_KEYWORDS
    if unsupported:
        _refuse("unsupported_tool_root_keyword", "unsupported root schema keywords")
    schemas = []
    branches = presence.pop("allOf", None)
    if branches is not None:
        if not isinstance(branches, list) or not branches:
            _refuse("invalid_tool_parameters", "allOf must list schemas")
        for branch in branches:
            branch_shape, branch_presence = _split_root(branch, root, depth + 1)
            try:
                merged = merge_schemas(shape, branch_shape)
            except _Unsatisfiable:
                _refuse("empty_tool_arguments", "the schema accepts no values")
            if merged is None:
                _refuse(
                    "unsupported_all_of",
                    "allOf branches declare parameters differently",
                )
            shape = merged
            schemas.extend(branch_presence)
    if presence:
        schemas.append(presence)
    return shape, schemas


def _union_branches(schema: Dict[str, Any], root):
    """A root anyOf/oneOf whose branches are themselves object schemas."""
    keyword = "oneOf" if "oneOf" in schema else "anyOf"
    branches = schema[keyword]
    if not isinstance(branches, list) or not branches:
        _refuse("invalid_tool_parameters", f"{keyword} must list schemas")
    if len(branches) > _UNION_BRANCH_LIMIT:
        _refuse(
            "root_branch_resource_limit",
            f"at most {_UNION_BRANCH_LIMIT} root branches",
        )
    parent = {
        key: value
        for key, value in schema.items()
        if key in ASSERTION_KEYWORDS and key != keyword
    }
    if set(parent) - {"type"} or "object" not in (
        _type_set(parent.get("type", "object")) or ()
    ):
        _refuse("unsupported_tool_root_keyword", f"{keyword} with parent assertions")
    branches = [_dereference(branch, root) for branch in branches]
    if (
        sum(
            len(branch.get("properties", {}))
            for branch in branches
            if isinstance(branch, dict)
        )
        > _UNION_PROPERTY_LIMIT
    ):
        _refuse(
            "root_branch_resource_limit",
            f"at most {_UNION_PROPERTY_LIMIT} branch properties",
        )
    if keyword == "oneOf":
        for index, left in enumerate(branches):
            for right in branches[index + 1 :]:
                if not disjoint_schemas(left, right, root):
                    _refuse(
                        "unordered_constraints_unsupported",
                        "oneOf branches that are not provably disjoint",
                    )
    formats = []
    for branch in branches:
        try:
            formats.append(_object_format(branch, root, allow_union=False))
        except UnsupportedJSONSchemaFeature as e:
            if e.reason_code != "empty_tool_arguments":
                raise
    if not formats:
        _refuse("empty_tool_arguments", "no root branch accepts a value")
    return formats[0] if len(formats) == 1 else OrFormat(elements=formats)


def _object_format(schema: Schema, root, allow_union: bool = True) -> Format:
    schema = _dereference(schema, root)
    if (
        allow_union
        and isinstance(schema, dict)
        and ("anyOf" in schema or "oneOf" in schema)
    ):
        try:
            context = _Context([], True, ())
            for keyword in ("anyOf", "oneOf"):
                for branch in schema.get(keyword, ()):
                    _presence(branch, root, context)
        except _NotPresence:
            return _union_branches(schema, root)
        except UnsupportedJSONSchemaFeature:
            pass
    shape, presence_schemas = _split_root(schema, root)
    if "object" not in (_type_set(shape.get("type", "object")) or ()):
        _refuse("invalid_tool_parameters", "parameters must be an object schema")
    properties = shape.get("properties", {})
    if not isinstance(properties, dict) or not all(
        isinstance(value, (bool, dict)) for value in properties.values()
    ):
        _refuse("invalid_tool_parameters", "properties must map names to schemas")
    additional = shape.get("additionalProperties", True)
    if not isinstance(additional, (bool, dict)):
        _refuse("invalid_tool_parameters", "additionalProperties must be a schema")

    keys = list(properties)
    arguments = {
        key: _known_argument_format(key, properties[key], root) for key in keys
    }
    additional_format = (
        None
        if additional is False
        else _additional_argument_format(additional, root, properties)
    )
    closed = additional_format is None
    forced = [
        name
        for presence in presence_schemas
        if isinstance(presence.get("required"), list)
        for name in presence["required"]
    ]
    context = _Context(keys, closed, forced)
    try:
        formula = _conjoin(
            [_presence(presence, root, context) for presence in presence_schemas]
        )
    except _NotPresence:
        _refuse(
            "unordered_constraints_unsupported",
            "root logic over parameter values",
        )
    possible = {key: arguments[key] is not None for key in keys}
    # Top-level required keys are fixed; only the rest of the logic expands.
    parts = formula[1] if formula[0] == "and" else (formula,)
    fixed = {part[1] for part in parts if part[0] == "var"}
    rest = _conjoin([part for part in parts if part[0] != "var"])
    if any(not possible[key] for key in fixed):
        _refuse("empty_tool_arguments", "a required parameter accepts no values")
    rest = _assign_present(rest, frozenset(fixed), {})
    involved = _formula_keys(rest, _PRESENCE_TERM_LIMIT)
    if len(involved) > _PRESENCE_KEY_LIMIT:
        _refuse(
            "unordered_constraints_unsupported",
            f"presence logic over more than {_PRESENCE_KEY_LIMIT} parameters",
        )
    involved_keys = [key for key in keys if key in involved]
    cubes = _presence_cubes(rest, involved_keys, possible)
    if not cubes:
        _refuse("empty_tool_arguments", "no set of parameters satisfies the schema")
    tail = [] if additional_format is None else [StarFormat(content=additional_format)]
    sequences = []
    for cube in cubes:
        states = dict(zip(involved_keys, cube))
        elements: List[Format] = []
        for key in keys:
            state = (
                "R" if key in fixed else states.get(key, "O" if possible[key] else "A")
            )
            if state == "R":
                elements.append(arguments[key])
            elif state == "O":
                elements.append(OptionalFormat(content=arguments[key]))
        elements.extend(tail)
        sequences.append(
            SequenceFormat(elements=elements)
            if elements
            else ConstStringFormat(value="")
        )
    return sequences[0] if len(sequences) == 1 else OrFormat(elements=sequences)


# --- Argument values ----------------------------------------------------------


def _value_types(schema: Schema, root, depth: int = 0) -> set:
    """Every JSON type an instance of ``schema`` can have (number covers integer)."""
    if depth > 64:
        return set(k3._JSON_TYPES)
    if isinstance(schema, dict) and "$ref" in schema:
        schema = _dereference(schema, root)
    if schema is False:
        return set()
    if schema is True:
        return set(k3._JSON_TYPES)
    kinds = _type_set(schema.get("type", list(k3._JSON_TYPES))) or set(k3._JSON_TYPES)
    domain = finite_domain(schema)
    if domain is not None:
        kinds = {
            kind for kind in kinds if any(_matches_json_type(v, kind) for v in domain)
        }
    for keyword in ("anyOf", "oneOf"):
        if isinstance(schema.get(keyword), list):
            kinds &= set().union(
                *(_value_types(branch, root, depth + 1) for branch in schema[keyword])
            )
    if isinstance(schema.get("allOf"), list):
        for branch in schema["allOf"]:
            kinds &= _value_types(branch, root, depth + 1)
    return kinds


def _restrict(schema: Schema, json_type: str, root) -> Schema:
    """``schema`` limited to instances of ``json_type`` (number covers integer)."""
    if isinstance(schema, dict) and "$ref" in schema:
        schema = _dereference(schema, root)
    if schema is False:
        return False
    if schema is True:
        return {"type": json_type}
    result = dict(schema)
    kinds = _type_set(result.get("type", list(k3._JSON_TYPES)))
    if kinds is None or json_type not in kinds:
        if not (json_type == "number" and kinds and "integer" in kinds):
            return False
        result["type"] = "integer"
    else:
        result["type"] = json_type
    domain = finite_domain(result)
    if domain is not None:
        kept = [value for value in domain if _matches_json_type(value, json_type)]
        if not kept:
            return False
        if "enum" in result:
            result["enum"] = kept
    for keyword in ("anyOf", "oneOf", "allOf"):
        branches = result.get(keyword)
        if not isinstance(branches, list):
            continue
        restricted = [_restrict(branch, json_type, root) for branch in branches]
        if keyword == "allOf":
            if any(branch is False for branch in restricted):
                return False
        else:
            restricted = [branch for branch in restricted if branch is not False]
            if not restricted:
                return False
        result[keyword] = restricted
    return result


def _is_free_text(schema: Dict[str, Any]) -> bool:
    return not set(schema).intersection(ASSERTION_KEYWORDS) - {"type"}


def _value_document(schema: Schema, root: Dict[str, Any]) -> Schema:
    if not isinstance(schema, dict):
        return schema
    document = dict(schema)
    for key in ("$defs", "$schema"):
        if key in root:
            document[key] = root[key]
    return document


def _validated(document: Schema) -> Optional[Schema]:
    """The document validated for XGrammar, or None if it accepts nothing."""
    if document is False:
        return None
    if document is True:
        return {}
    document = normalize_json_schema_resources(document)
    for node, _ in _iter_subschemas(document):
        if _can_describe_string(node) and len(_string_constraint_groups(node)) > 1:
            _refuse(
                "combined_string_constraints",
                "XGrammar cannot enforce pattern/format together with "
                "minLength/maxLength",
            )
    try:
        return validate_k3_value_schema(document)
    except EmptyJSONSchemaLanguage:
        return None


def _value_variants(schema: Schema, root: Dict[str, Any]) -> List[Tuple[str, Format]]:
    """(wire type, value format) for each JSON type ``schema`` admits."""
    document = _validated(_value_document(schema, root))
    if document is None:
        return []
    variants = []
    for json_type in k3._JSON_TYPES:
        if json_type not in _value_types(document, document):
            continue
        if json_type == "integer" and "number" in _value_types(document, document):
            continue  # The number variant covers integers.
        restricted = _restrict(document, json_type, document)
        if isinstance(restricted, dict) and "$defs" in document:
            restricted["$defs"] = document["$defs"]
        restricted = _validated(restricted)
        if restricted is None:
            continue
        if json_type == "string":
            if _is_free_text(restricted):
                # Raw XTML text ends at the argument close marker; the JSON
                # string form can still carry any value, including the marker.
                variants.append(("string", AnyTextFormat()))
                variants.append(
                    (
                        "json-string",
                        JSONSchemaFormat(json_schema=restricted, style="json"),
                    )
                )
            else:
                # XGrammar's constrained JSON strings take no escapes, so a
                # constrained string is raw K3.1 text (upstream's qwen_xml).
                variants.append(("string", k3._value_format(restricted, "string")))
            continue
        value_format = k3._value_format(restricted, json_type)
        definitions = restricted.get("$defs")
        if definitions and "$defs" not in value_format.json_schema:
            # The negative-integer split wraps the schema in anyOf.
            value_format.json_schema["$defs"] = definitions
        variants.append((k3._JSON_TO_XTML_TYPE[json_type], value_format))
    return variants


def _known_argument_format(key: str, schema: Schema, root) -> Format | None:
    escaped_key = k3._escape_attr(key)
    variants = [
        TagFormat(
            begin=f'<|open|>argument key="{escaped_key}" type="{wire_type}"<|sep|>',
            content=value_format,
            end=ARGUMENT_CLOSE,
        )
        for wire_type, value_format in _value_variants(schema, root)
    ]
    if len(variants) > 1:
        return OrFormat(elements=variants)
    return variants[0] if variants else None


def _regex_literal(text: str) -> str:
    """Escape ``text`` for XGrammar's regex dialect, inside or outside a class."""
    return "".join(
        (
            char
            if char.isascii() and (char.isalnum() or char == "_")
            else (
                f"\\{char}"
                if char.isascii()
                else (
                    f"\\u{ord(char):04x}"
                    if ord(char) <= 0xFFFF
                    else f"\\U{ord(char):08x}"
                )
            )
        )
        for char in text
    )


def _dynamic_key_pattern(excluded_keys: Iterable[str]) -> str:
    """Regex for an argument key that is none of ``excluded_keys``.

    JSON Schema applies ``additionalProperties`` only to keys ``properties``
    does not name, so a declared key must not come back under the looser
    schema. XGrammar's regex dialect has no lookahead: walk a trie of the
    names instead. A key is accepted when it leaves the trie with a character
    no name continues with, or stops at a proper prefix of a name.
    """
    any_key_char = f"[^{_KEY_FORBIDDEN_CHARS}]"
    forbidden = set('"& \t\r\n\f\v=<>')
    names = {key for key in excluded_keys if key and not set(key) & forbidden}
    if not names:
        return any_key_char + "+"
    trie: Dict[str, Any] = {}
    for name in names:
        node = trie
        for char in name:
            node = node.setdefault(char, {})
        node[""] = {}

    alternatives: List[str] = []

    def walk(node: Dict[str, Any], prefix: str) -> None:
        children = [char for char in node if char]
        diverge = f"[^{_KEY_FORBIDDEN_CHARS}{''.join(map(_regex_literal, children))}]"
        alternatives.append(f"{_regex_literal(prefix)}{diverge}{any_key_char}*")
        if prefix and "" not in node:
            alternatives.append(_regex_literal(prefix))
        for char in children:
            walk(node[char], prefix + char)

    walk(trie, "")
    return "(?:" + "|".join(alternatives) + ")"


def _additional_argument_format(schema: Schema, root, declared) -> Format | None:
    key = RegexFormat(pattern=_dynamic_key_pattern(declared))
    variants = [
        SequenceFormat(
            elements=[
                key,
                ConstStringFormat(value=f'" type="{wire_type}"<|sep|>'),
                value_format,
            ]
        )
        for wire_type, value_format in _value_variants(schema, root)
    ]
    if not variants:
        return None
    return TagFormat(
        begin='<|open|>argument key="',
        content=variants[0] if len(variants) == 1 else OrFormat(elements=variants),
        end=ARGUMENT_CLOSE,
    )


def strict_arguments_format(parameters: Dict[str, Any]) -> Format:
    root = _bind_root(parameters)
    return _object_format(root, root)
