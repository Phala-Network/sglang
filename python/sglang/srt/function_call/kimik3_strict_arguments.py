"""Strict Kimi-K3 tool arguments: an exact grammar or a typed refusal.

``kimik3_structural_tag._tool_arguments_format`` hands strict tools here. The
parameters are bound first (references, resources and dialects; see
``json_schema_resources``), then every assertion XGrammar 0.2.9 would drop is
refused instead of silently widening the tool's language:

- ``$ref`` with assertion siblings, and root keywords other than ``type``,
  ``properties``, ``required`` and ``additionalProperties``. Presence counts,
  dependencies and root logic (``minProperties``, ``maxProperties``,
  ``dependentRequired``, ``if``/``then``, ``oneOf``, ``not``) need native
  unordered constraints that XGrammar 0.2.9 lacks; only their trivially true
  forms are accepted.
- string values combining ``pattern``/``format`` with ``minLength``/
  ``maxLength`` (as ``response_format`` refuses them).

Values keep their own XTML wire type, except that a constrained string is a
JSON string (``type="json-string"``): raw XTML text cannot carry a schema-bound
value safely. A free-text string may use either form.
"""

from typing import Any, Dict, Iterable, List, Tuple, Union

from jsonschema.validators import validator_for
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

from sglang.srt.constrained.json_schema_intersections import _SCHEMA_METADATA_KEYWORDS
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

_ROOT_KEYWORDS = _SCHEMA_METADATA_KEYWORDS | {
    "additionalProperties",
    "properties",
    "required",
    "type",
}
_ROOT_REF = "__k3_root"
_STRING_SHAPE_KEYWORDS = k3._STRING_KEYWORDS | {
    "$ref",
    "allOf",
    "anyOf",
    "const",
    "enum",
    "not",
    "oneOf",
}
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
    while isinstance(schema, dict) and "$ref" in schema:
        schema = k3._resolve_local_ref(schema["$ref"], root)
    return schema


def _object_root(root: Dict[str, Any]) -> Dict[str, Any]:
    """Follow references and exact single-branch ``allOf`` wrappers."""
    schema = _dereference(root, root)
    while isinstance(schema, dict) and "allOf" in schema:
        branches = schema["allOf"]
        assertions = set(schema).difference(_SCHEMA_METADATA_KEYWORDS, {"allOf"})
        object_only = assertions == {"type"} and schema["type"] == "object"
        if not isinstance(branches, list) or len(branches) != 1:
            break
        if assertions and not object_only:
            break
        branch = _dereference(branches[0], root)
        if object_only:
            if "object" not in k3._schema_types(branch, root):
                _refuse("empty_tool_arguments", "the schema accepts no values")
            if isinstance(branch, dict):
                branch = dict(branch, type="object")
        schema = branch
    if schema is True:
        return {}
    if schema is False:
        _refuse("empty_tool_arguments", "the schema accepts no values")
    return schema


def _drop_trivial_root_logic(schema: Dict[str, Any], root) -> Dict[str, Any]:
    """The root without assertions every object satisfies; refuse the rest."""
    schema = dict(schema)
    negated = schema.pop("not", False)
    if negated is not False:
        types = (
            negated.get("type", list(k3._JSON_TYPES))
            if isinstance(negated, dict)
            else None
        )
        types = [types] if isinstance(types, str) else types
        if (
            isinstance(negated, dict)
            and isinstance(types, list)
            and not set(negated).difference(_SCHEMA_METADATA_KEYWORDS, {"type"})
        ):
            if "object" in types:
                _refuse("empty_tool_arguments", "not excludes every object")
        elif negated is True:
            _refuse("empty_tool_arguments", "not:true accepts no object")
        else:
            _refuse("unordered_constraints_unsupported", "root not")

    properties = schema.get("properties", {})
    properties = properties if isinstance(properties, dict) else {}
    required = schema.get("required", [])
    closed = schema.get("additionalProperties", True) is False
    minimum = schema.pop("minProperties", 0)
    maximum = schema.pop("maxProperties", None)
    dependencies = schema.pop("dependentRequired", {})
    for bound in (minimum, maximum):
        if bound is not None and (type(bound) is not int or bound < 0):
            _refuse("invalid_schema", "property counts must be nonnegative integers")
    if (
        minimum > len(set(required) if isinstance(required, list) else ())
        or (maximum is not None and not (closed and maximum >= len(properties)))
        or dependencies != {}
    ):
        _refuse(
            "unordered_constraints_unsupported",
            "property counts and dependencies need native unordered constraints",
        )
    unsupported = set(schema).difference(_ROOT_KEYWORDS)
    if unsupported:
        _refuse(
            (
                "unordered_constraints_unsupported"
                if unsupported & {"if", "then", "else", "oneOf", "anyOf"}
                else "unsupported_tool_root_keyword"
            ),
            "unsupported root schema keywords",
        )
    if "object" not in k3._schema_types(schema, root):
        _refuse("invalid_tool_parameters", "parameters must be an object schema")
    return schema


def _string_domain(schema: Schema, root) -> set | None:
    """The finite set of strings ``schema`` is limited to, if it says so."""
    schema = _dereference(schema, root)
    if not isinstance(schema, dict):
        return None
    if "const" in schema:
        values = [schema["const"]]
    elif isinstance(schema.get("enum"), list) and schema["enum"]:
        values = schema["enum"]
    else:
        return None
    return set(values) if all(isinstance(value, str) for value in values) else None


def _discriminated_union(schema: Dict[str, Any], root) -> Format:
    """Closed object branches told apart by one required string discriminator.

    Branch languages are disjoint, so their union is exactly ``oneOf``.
    """
    branches = schema["oneOf"]
    if not isinstance(branches, list) or not branches:
        _refuse("invalid_schema", "oneOf must have branches")
    if len(branches) > 8:
        _refuse("root_branch_resource_limit", "at most 8 oneOf branches")
    branches = [_dereference(branch, root) for branch in branches]
    if not all(
        isinstance(branch, dict)
        and branch.get("type") == "object"
        and branch.get("additionalProperties") is False
        for branch in branches
    ):
        _refuse(
            "unordered_constraints_unsupported",
            "oneOf branches must be closed objects",
        )
    assertions = set(schema).difference(_SCHEMA_METADATA_KEYWORDS, {"oneOf"})
    if assertions and not (assertions == {"type"} and schema["type"] == "object"):
        _refuse("unsupported_tool_root_keyword", "oneOf with parent assertions")
    if sum(len(branch.get("properties", {})) for branch in branches) > 512:
        _refuse("root_branch_resource_limit", "at most 512 branch properties")
    viable = []
    for branch in branches:
        try:
            viable.append((branch, _object_format(branch, root)))
        except UnsupportedJSONSchemaFeature as e:
            if e.reason_code != "empty_tool_arguments":
                raise
    if not viable:
        _refuse("empty_tool_arguments", "no oneOf branch accepts a value")
    if len(viable) == 1:
        return viable[0][1]
    common = set.intersection(
        *(
            set(branch.get("required", [])) & set(branch.get("properties", {}))
            for branch, _ in viable
        )
    )
    for key in sorted(common):
        seen: set = set()
        for branch, _ in viable:
            domain = _string_domain(branch["properties"][key], root)
            if domain is None or seen & domain:
                break
            seen |= domain
        else:
            return OrFormat(elements=[format for _, format in viable])
    _refuse(
        "unordered_constraints_unsupported",
        "oneOf needs a common required disjoint string discriminator",
    )


def _is_free_text(schema: Schema) -> bool:
    return schema is True or not _STRING_SHAPE_KEYWORDS.intersection(schema)


def _filter_finite_domains(document: Dict[str, Any]) -> bool:
    """Drop ``enum``/``const`` values their sibling assertions reject.

    XGrammar 0.2.9 compiles a finite domain alone and ignores everything next
    to it (even ``type``). Returns False if the whole document accepts nothing.
    """
    definitions = {
        key: document[key] for key in ("$defs", "$schema") if key in document
    }
    for node, pointer in _iter_subschemas(document):
        if "const" in node:
            key, values = "const", [node["const"]]
        elif isinstance(node.get("enum"), list):
            key, values = "enum", node["enum"]
        else:
            continue
        rest = {
            name: value
            for name, value in node.items()
            if name != key and name not in _SCHEMA_METADATA_KEYWORDS
        }
        if not rest:
            continue
        rest.update(definitions)
        validator = validator_for(rest)(rest)
        kept = [value for value in values if validator.is_valid(value)]
        if kept:
            if key == "enum":
                node["enum"] = kept
            continue
        if pointer == "#":
            return False
        _refuse("unsatisfiable_value_domain", "a value schema accepts no values")
    return True


def _value_variants(schema: Schema, root: Dict[str, Any]) -> List[Tuple[str, Format]]:
    """(wire type, value format) for each JSON type ``schema`` admits."""
    variants = []
    for json_type in k3._schema_types(schema, root):
        restricted = k3._restrict_schema_type(schema, json_type, root)
        if restricted is False:
            continue
        # One document per value: only the definitions it reaches, renamed.
        if isinstance(restricted, dict) and "$schema" in root:
            restricted = {"$schema": root["$schema"], **restricted}
        restricted = normalize_json_schema_resources(restricted)
        if isinstance(restricted, dict) and not _filter_finite_domains(restricted):
            continue
        for node, _ in _iter_subschemas(restricted):
            if _can_describe_string(node) and len(_string_constraint_groups(node)) > 1:
                _refuse(
                    "combined_string_constraints",
                    "XGrammar cannot enforce pattern/format together with "
                    "minLength/maxLength",
                )
        if json_type == "string":
            if _is_free_text(restricted):
                # Raw XTML text ends at the argument close marker; the JSON
                # string form can still carry any value, including the marker.
                variants.append(("string", AnyTextFormat()))
            variants.append(
                ("json-string", JSONSchemaFormat(json_schema=restricted, style="json"))
            )
            continue
        value_format = k3._value_format(restricted, json_type)
        definitions = isinstance(restricted, dict) and restricted.get("$defs")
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


def _object_format(schema: Dict[str, Any], root) -> Format:
    schema = _drop_trivial_root_logic(schema, root)
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not all(
        isinstance(value, (bool, dict)) for value in properties.values()
    ):
        _refuse("invalid_tool_parameters", "properties must map names to schemas")
    if not isinstance(required, list) or not all(
        isinstance(key, str) for key in required
    ):
        _refuse("invalid_tool_parameters", "required must be a string list")
    if set(required).difference(properties):
        if schema.get("additionalProperties", True) is False:
            _refuse("empty_tool_arguments", "a required parameter has no schema")
        _refuse(
            "unordered_constraints_unsupported",
            "a required parameter must be declared in properties",
        )

    elements: List[Format] = []
    for key, value in properties.items():
        argument = _known_argument_format(key, value, root)
        if argument is None:
            if key in required:
                _refuse(
                    "empty_tool_arguments", "a required parameter accepts no values"
                )
            continue
        elements.append(
            argument if key in required else OptionalFormat(content=argument)
        )

    additional = schema.get("additionalProperties", True)
    if not isinstance(additional, (bool, dict)):
        _refuse("invalid_tool_parameters", "additionalProperties must be a schema")
    if additional is not False:
        argument = _additional_argument_format(additional, root, properties)
        if argument is not None:
            elements.append(StarFormat(content=argument))
    if not elements:
        return ConstStringFormat(value="")
    return SequenceFormat(elements=elements)


def strict_arguments_format(parameters: Dict[str, Any]) -> Format:
    root = _bind_root(parameters)
    schema = _object_root(root)
    if "oneOf" in schema:
        return _discriminated_union(schema, root)
    return _object_format(schema, root)
