"""Bind local JSON Schema references, resources and dialects for grammar backends.

Local fragments bind to their nearest resource root and are lifted into root
``$defs``; URI, anchor and dynamic references stay unsupported and nothing is
retrieved remotely. Errors carry a reason code that is safe to show to clients.
"""

import copy
import json
import re
from typing import Any
from urllib.parse import unquote, urldefrag, urljoin

from sglang.srt.constrained.json_schema_dialect import (
    DEFAULT_JSON_SCHEMA_DIALECT,
    NON_ASSERTION_DIALECT_KEYWORDS,
    JSONSchemaDialectError,
    resolve_json_schema_dialect,
)
from sglang.srt.constrained.json_schema_intersections import normalize_ref_min_length
from sglang.srt.constrained.json_schema_validation import (
    _SINGLE_SUBSCHEMA_KEYWORDS,
    _SUBSCHEMA_ARRAY_KEYWORDS,
    _SUBSCHEMA_MAP_KEYWORDS,
    UnsupportedJSONSchemaFeature,
    _iter_subschemas,
    validate_xgrammar_json_schema,
)

_ROOT_URI = "https://sglang.invalid/__schema__/root"


def _raise_unsupported(reason: str, pointer: str = "#") -> None:
    raise UnsupportedJSONSchemaFeature(
        f"JSON Schema at {pointer} is not supported by xgrammar: {reason}", reason
    )


def _resource_scope(node, resource, base_uri):
    """Advance only when an ID changes the current resource's base URI."""
    if not isinstance(node, dict) or "$id" not in node or node is resource:
        return resource, base_uri
    identifier = node["$id"]
    if not isinstance(identifier, str):
        _raise_unsupported("invalid_resource_identifier")
    try:
        uri, fragment = urldefrag(urljoin(base_uri, identifier))
    except ValueError:
        _raise_unsupported("invalid_resource_identifier")
    if fragment:
        _raise_unsupported("unsupported_resource_identifier_fragment")
    return (resource, base_uri) if uri == base_uri else (node, uri)


def _schema_scope(node, resource, base_uri, dialect, resource_dialect, dialects=None):
    """Bind the dialect before dropping IDs or interpreting schema keywords."""
    if dialect is None or (isinstance(node, dict) and "$schema" in node):
        try:
            declaration = (
                node["$schema"]
                if isinstance(node, dict) and "$schema" in node
                else DEFAULT_JSON_SCHEMA_DIALECT
            )
            # This memo lives for one normalization only. It avoids rechecking
            # the same immutable declaration at every root-relative reference.
            cached = (
                dialects.get(declaration)
                if dialects is not None and isinstance(declaration, str)
                else None
            )
            dialect = cached or resolve_json_schema_dialect(declaration)
            if dialects is not None:
                dialects[declaration] = dialect
        except JSONSchemaDialectError as exc:
            _raise_unsupported(exc.reason_code)
    if not isinstance(node, dict):
        return resource, base_uri, dialect, resource_dialect or dialect
    # Draft 6/7 reference objects ignore all siblings, including identifiers.
    if not (dialect.ignores_ref_siblings and "$ref" in node):
        resource, base_uri = _resource_scope(node, resource, base_uri)
    if node is resource or resource_dialect is None:
        resource_dialect = dialect
    return resource, base_uri, dialect, resource_dialect


def resolve_local_json_pointer(
    ref: str,
    root_schema: Any,
    *,
    _resource_uri=None,
    _resource_dialect=None,
    _dialect_info=False,
    _dialects=None,
) -> Any:
    """Resolve a local JSON pointer within one resource, or return None.

    With ``_dialect_info`` it also returns the bound resource, base URI and
    dialects; otherwise a nested ``$id`` on the path is rejected.
    """
    if ref == "":
        ref = "#"
    if (
        not isinstance(ref, str)
        or not ref.startswith("#")
        or re.search(r"%(?![0-9A-Fa-f]{2})", ref)
    ):
        return None
    try:
        pointer = unquote(ref[1:], encoding="utf-8", errors="strict")
    except UnicodeError:
        return None
    resource = root_schema
    resource_uri = _resource_uri or _ROOT_URI
    dialect = resource_dialect = _resource_dialect
    if _dialect_info:
        resource, resource_uri, dialect, resource_dialect = _schema_scope(
            root_schema, resource, resource_uri, dialect, resource_dialect, _dialects
        )
    if not pointer:
        if _dialect_info:
            return root_schema, resource, resource_uri, dialect, resource_dialect
        return root_schema
    if not pointer.startswith("/"):
        return None
    value = root_schema
    location = "schema"
    for part in pointer[1:].split("/"):
        if location == "schema" and _dialect_info:
            resource, resource_uri, dialect, resource_dialect = _schema_scope(
                value, resource, resource_uri, dialect, resource_dialect, _dialects
            )
        if (
            not _dialect_info
            and location == "schema"
            and isinstance(value, dict)
            and value is not root_schema
            and "$id" in value
        ):
            _raise_unsupported("nested_resource_reference", ref)
        if re.search(r"~(?![01])", part):
            return None
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            child = value[key]
            if location == "schema_map":
                location = "schema"
            elif location == "schema":
                if _dialect_info and (
                    key not in dialect.keywords or key in NON_ASSERTION_DIALECT_KEYWORDS
                ):
                    location = "data"
                elif key in _SUBSCHEMA_MAP_KEYWORDS or key == "dependencies":
                    location = "schema_map"
                elif key in _SUBSCHEMA_ARRAY_KEYWORDS or (
                    key == "items" and isinstance(child, list)
                ):
                    location = "schema_array"
                elif key not in _SINGLE_SUBSCHEMA_KEYWORDS:
                    location = "data"
            else:
                location = "data"
            value = child
        elif isinstance(value, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
            if len(key) > len(str(len(value))) or int(key) >= len(value):
                return None
            value = value[int(key)]
            location = "schema" if location == "schema_array" else "data"
        else:
            return None
    if _dialect_info:
        resource, resource_uri, dialect, resource_dialect = _schema_scope(
            value, resource, resource_uri, dialect, resource_dialect, _dialects
        )
    elif isinstance(value, dict) and value is not root_schema and "$id" in value:
        _raise_unsupported("nested_resource_reference", ref)
    if not isinstance(value, (bool, dict)):
        return None
    if _dialect_info:
        return value, resource, resource_uri, dialect, resource_dialect
    return value


def normalize_json_schema_resources(schema: Any) -> Any:
    """Remove harmless resource IDs only after binding the active reference graph.

    Local fragments bind to their nearest resource root before IDs are removed.
    URI/anchor/dynamic refs remain unsupported; there is no remote retrieval.
    Unused definitions and unknown annotations are pruned. Literal data is never
    treated as schema unless an explicit reference selects it. Dialects bind
    before resource flattening, and the original input is never changed.
    """
    if not isinstance(schema, (dict, bool)):
        _raise_unsupported("invalid_schema")
    root_uri = _ROOT_URI
    dialects = {}
    _, _, root_dialect, _ = _schema_scope(
        schema, schema, root_uri, None, None, dialects
    )
    if isinstance(schema, bool):
        return schema
    output = {}
    if "$id" in schema and not (root_dialect.ignores_ref_siblings and "$ref" in schema):
        _, root_uri = _resource_scope(schema, None, root_uri)
    targets = {(id(schema), id(schema), root_dialect.uri): "#"}
    definitions = {}
    # Edges that consume no input: a $ref to its target and an applicator
    # (allOf/anyOf/oneOf) to its branches. A cycle among them never terminates.
    ref_edges = {}
    resolved_refs = {}
    pending = [(schema, output, schema, root_uri, root_dialect, root_dialect, 0, None)]
    resource_nodes = {root_uri: {id(schema)}}
    referenced_resources = set()
    count = 0
    scheduled = 1
    needs_intersection = False

    def destination(
        source,
        resource,
        resource_uri,
        dialect,
        resource_dialect,
        depth,
        *,
        lifted=False,
        parent=None,
    ):
        nonlocal scheduled
        scheduled += 1
        if scheduled > 10000 or depth > 128:
            _raise_unsupported("schema_graph_limit")
        if isinstance(source, bool):
            return source
        if not isinstance(source, dict):
            _raise_unsupported("invalid_subschema")
        result = {}
        # A reference may select a descendant whose resource inherited another
        # dialect. Its new position in root $defs must not change that dialect.
        if lifted and dialect != root_dialect and "$schema" not in source:
            result["$schema"] = dialect.uri
        pending.append(
            (
                source,
                result,
                resource,
                resource_uri,
                dialect,
                resource_dialect,
                depth,
                parent,
            )
        )
        return result

    while pending:
        (
            node,
            result,
            resource,
            resource_uri,
            dialect,
            resource_dialect,
            depth,
            parent,
        ) = pending.pop()
        count += 1
        if count > 10000 or depth > 128:
            _raise_unsupported("schema_graph_limit")
        resource, resource_uri, dialect, resource_dialect = _schema_scope(
            node, resource, resource_uri, dialect, resource_dialect, dialects
        )
        resource_nodes.setdefault(resource_uri, set()).add(id(resource))
        identity = (id(node), id(resource), dialect.uri)
        if parent is not None:
            ref_edges.setdefault(parent, set()).add(identity)
        legacy_ref = dialect.ignores_ref_siblings and "$ref" in node
        if not legacy_ref and any(
            key in node and key in dialect.keywords
            for key in ("$dynamicRef", "$recursiveRef")
        ):
            _raise_unsupported("unsupported_reference_kind")
        if not legacy_ref and isinstance(node.get("items"), list):
            _raise_unsupported(
                "unsupported_tuple_items" if dialect.tuple_items else "invalid_schema",
            )
        for key, value in node.items():
            if legacy_ref and key not in ("$ref", "$schema"):
                continue
            if key not in dialect.keywords or key in NON_ASSERTION_DIALECT_KEYWORDS:
                continue
            if key in ("$defs", "definitions") or (key == "$id" and node is not schema):
                continue
            if key == "additionalItems" or (key == "dependencies" and value == {}):
                # additionalItems has no effect without tuple items, which the
                # pinned converter does not support. Empty dependencies is true.
                continue
            if key == "$ref":
                needs_intersection |= not legacy_ref and (
                    "minLength" in node or "maxLength" in node
                )
                referenced_resources.add(resource_uri)
                memo_key = (value, id(resource), resource_uri, resource_dialect.uri)
                if memo_key not in resolved_refs:
                    # Charge pointer segments to the same graph budget.
                    scheduled += value.count("/") if isinstance(value, str) else 0
                    if scheduled > 10000:
                        _raise_unsupported("schema_graph_limit")
                    resolved_refs[memo_key] = resolve_local_json_pointer(
                        value,
                        resource,
                        _resource_uri=resource_uri,
                        _resource_dialect=resource_dialect,
                        _dialect_info=True,
                        _dialects=dialects,
                    )
                resolved = resolved_refs[memo_key]
                if resolved is None:
                    _raise_unsupported("unresolved_or_nonlocal_reference")
                (
                    target,
                    target_resource,
                    target_uri,
                    target_dialect,
                    target_resource_dialect,
                ) = resolved
                target_identity = (
                    id(target),
                    id(target_resource),
                    target_dialect.uri,
                )
                ref_edges.setdefault(identity, set()).add(target_identity)
                if target_identity not in targets:
                    name = "__sglang_ref_" + str(len(targets))
                    targets[target_identity] = "#/$defs/" + name
                    definitions[name] = destination(
                        target,
                        target_resource,
                        target_uri,
                        target_dialect,
                        target_resource_dialect,
                        0,
                        lifted=True,
                    )
                result[key] = targets[target_identity]
            elif key in _SINGLE_SUBSCHEMA_KEYWORDS and isinstance(value, (dict, bool)):
                result[key] = destination(
                    value, resource, resource_uri, dialect, resource_dialect, depth + 1
                )
            elif (key in _SUBSCHEMA_ARRAY_KEYWORDS or key == "items") and isinstance(
                value, list
            ):
                result[key] = [
                    destination(
                        child,
                        resource,
                        resource_uri,
                        dialect,
                        resource_dialect,
                        depth + 1,
                        parent=(
                            identity if key in ("allOf", "anyOf", "oneOf") else None
                        ),
                    )
                    for child in value
                ]
            elif key in _SUBSCHEMA_MAP_KEYWORDS and isinstance(value, dict):
                result[key] = {
                    name: destination(
                        child,
                        resource,
                        resource_uri,
                        dialect,
                        resource_dialect,
                        depth + 1,
                    )
                    for name, child in value.items()
                }
            elif key == "dependencies" and isinstance(value, dict):
                result[key] = {
                    name: (
                        destination(
                            child,
                            resource,
                            resource_uri,
                            dialect,
                            resource_dialect,
                            depth + 1,
                        )
                        if isinstance(child, (dict, bool))
                        else copy.deepcopy(child)
                    )
                    for name, child in value.items()
                }
            else:
                result[key] = copy.deepcopy(value)
    if any(len(resource_nodes[uri]) > 1 for uri in referenced_resources):
        _raise_unsupported("ambiguous_resource_identifier")
    # Reject only non-consuming cycles, not recursive object/array grammars.
    state = {}
    for origin in ref_edges:
        if origin in state:
            continue
        state[origin] = 1
        stack = [(origin, iter(ref_edges[origin]))]
        while stack:
            current, edges = stack[-1]
            nxt = next(edges, None)
            if nxt is None:
                state[current] = 2
                stack.pop()
            elif state.get(nxt) == 1:
                _raise_unsupported("nonconsuming_reference_cycle")
            elif nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(ref_edges.get(nxt, ()))))
    if definitions:
        output["$defs"] = definitions
    if needs_intersection:
        try:
            # Legacy reference siblings have already been removed. Derive only
            # the exact supported modern intersection, then prune inactive defs.
            reduced = normalize_ref_min_length(output, _iter_subschemas)
        except ValueError:
            _raise_unsupported("unsupported_reference_intersection")
        return normalize_json_schema_resources(reduced)
    return output


def bound_xgrammar_json_schema(key_string: str) -> str:
    """Validate a JSON schema string and return what XGrammar must compile.

    The original string is kept when binding leaves the schema unchanged, so
    XGrammar parses it as given; otherwise (references, resources, dialects,
    pruned annotations or unused definitions) the language-preserving bound
    schema is serialized.
    """
    schema = json.loads(key_string)
    bound = validate_xgrammar_json_schema(schema)
    return key_string if bound == schema else json.dumps(bound)
