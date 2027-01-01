"""Deterministic static checks used by the production-readiness gate.

These checks borrow the useful parts of webprobe's static audit model:
typed result states, explicit not-detected semantics, and artifact-backed
evidence. They deliberately do not run browser, network, or LLM probes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

from pact.schemas_production import StaticCheckResult


_EXCLUDED_DIRS = {
    ".git",
    ".pact",
    ".venv",
    "__pycache__",
    "dist",
    "docs",
    "node_modules",
    "tests",
}
_SOURCE_SUFFIXES = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".env",
}
_SECRET_RE = re.compile(
    r"(?i)\b(?:secret|api[_-]?key|token|password|passwd|access[_-]?token)\b"
    r"\s*[:=]\s*['\"]([^'\"]{8,})['\"]"
)
_OPENAPI_NAMES = {
    "openapi.json",
    "openapi.yaml",
    "openapi.yml",
    "swagger.json",
    "swagger.yaml",
    "swagger.yml",
}
_MANIFEST_NAMES = {
    "pyproject.toml",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "uv.lock",
    "requirements.txt",
    "requirements.lock",
    "Cargo.toml",
    "Cargo.lock",
    "go.mod",
}
_SBOM_NAMES = {
    "sbom.json",
    "bom.json",
    "cyclonedx.json",
    "sbom.cdx.json",
}


def _iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _EXCLUDED_DIRS for part in path.relative_to(root).parts):
            continue
        files.append(path)
    return files


def _relative(root: Path, paths: list[Path]) -> list[str]:
    return [str(path.relative_to(root)) for path in paths]


def _is_placeholder(value: str) -> bool:
    normalized = value.strip().lower()
    return (
        not normalized
        or normalized.startswith("${")
        or normalized in {"todo", "tbd", "fixme", "placeholder", "example", "dummy"}
        or "your-" in normalized
        or "<" in normalized
        or "os.environ" in normalized
        or "env.get" in normalized
    )


def _find_secret_hits(root: Path) -> list[str]:
    hits: list[str] = []
    for path in _iter_files(root):
        if path.suffix not in _SOURCE_SUFFIXES:
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        for match in _SECRET_RE.finditer(text):
            value = match.group(1)
            if not _is_placeholder(value):
                hits.append(f"{path.relative_to(root)}:{text[:match.start()].count(chr(10)) + 1}")
    return hits


def _find_named_files(root: Path, names: set[str]) -> list[Path]:
    return [path for path in _iter_files(root) if path.name in names]


def _load_openapi(path: Path) -> tuple[dict[str, Any] | None, str]:
    try:
        if path.suffix == ".json":
            data = json.loads(path.read_text())
        else:
            data = yaml.safe_load(path.read_text())
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        return None, str(exc)
    if not isinstance(data, dict):
        return None, "OpenAPI document is not an object"
    if not any(key in data for key in ("openapi", "swagger")):
        return None, "OpenAPI document is missing openapi or swagger version field"
    return data, ""


def _operations(spec: dict[str, Any]) -> list[dict[str, Any]]:
    operations: list[dict[str, Any]] = []
    paths = spec.get("paths", {})
    if not isinstance(paths, dict):
        return operations
    for path_item in paths.values():
        if not isinstance(path_item, dict):
            continue
        for method, operation in path_item.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete", "head", "options"}:
                continue
            if isinstance(operation, dict):
                operations.append(operation)
    return operations


def _schema_children(node: dict[str, Any], *, include_defs: bool = False) -> Iterator[Any]:
    """Yield schema positions, with None for malformed branches. Never descend into literals."""
    for key, value in node.items():
        if key in {"allOf", "anyOf", "oneOf", "prefixItems"}:
            if not isinstance(value, list) or not value:
                yield None
            else:
                yield from value
        elif key in {"properties", "patternProperties", "dependentSchemas", "dependencies"}:
            if not isinstance(value, dict):
                yield None
                continue
            for child in value.values():
                if key == "dependencies" and isinstance(child, list):
                    if not all(isinstance(name, str) for name in child):
                        yield None
                    continue
                yield child
        elif key in {
            "items", "not", "if", "then", "else", "contains", "propertyNames",
            "additionalItems", "additionalProperties", "unevaluatedItems",
            "unevaluatedProperties", "contentSchema",
        }:
            if key in {"additionalItems", "additionalProperties"} and isinstance(value, bool):
                continue
            yield value
        elif include_defs and key in {"$defs", "definitions"} and isinstance(value, dict):
            yield from value.values()


def _document_schemas(spec: dict[str, Any]) -> Iterator[Any]:
    """Find schema roots for document anchors, excluding examples and extensions."""
    components = spec.get("components")
    pending: list[Any] = [spec]
    seen: set[int] = set()
    while pending:
        node = pending.pop()
        if not isinstance(node, (dict, list)) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, list):
            pending.extend(node)
            continue
        for key, value in node.items():
            if key in {"example", "examples"} or str(key).startswith("x-"):
                continue
            if node is components and key == "schemas" and isinstance(value, dict):
                yield from value.values()
            elif key in {"schema", "itemSchema"}:
                yield value
            elif isinstance(value, dict) and (
                node is components or key in {
                    "headers", "content", "encoding", "webhooks", "callbacks",
                    "additionalOperations",
                }
            ):
                # Map entries can be named "example" or "schema" without being keywords.
                pending.extend(value.values())
            else:
                pending.append(value)


def _schema_anchors(root: dict[str, Any], cache: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Index one resource without applying unused definitions or entering nested resources."""
    if id(root) in cache:
        return cache[id(root)]
    pending = [root] if "$id" in root else list(_document_schemas(root))
    seen: set[int] = set()
    anchors: dict[str, Any] = {}
    while pending:
        node = pending.pop()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        if node is not root and "$id" in node:
            continue
        seen.add(id(node))
        for key in ("$anchor", "$dynamicAnchor"):
            name = node.get(key)
            if isinstance(name, str):
                # A duplicate name in the same resource is ambiguous.
                anchors[name] = node if name not in anchors else None
        pending.extend(_schema_children(node, include_defs=True))
    cache[id(root)] = anchors
    return anchors


def _local_ref(
    root: dict[str, Any], ref: object, *, anchors: dict[int, dict[str, Any]] | None = None,
    dynamic_scope: tuple[dict[str, Any], ...] = (),
) -> tuple[Any, dict[str, Any]]:
    """Return the target and its fragment base without loading another document."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None, root
    if re.search(r"%(?![0-9a-fA-F]{2})", ref):
        return None, root
    node: Any = root
    try:
        pointer = unquote(ref[1:], errors="strict")
        if anchors is not None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9._-]*", pointer):
            target = _schema_anchors(root, anchors).get(pointer)
            # Only a matching local dynamic anchor can be rebound by an outer resource.
            if target is not None and target.get("$dynamicAnchor") == pointer:
                for resource in dynamic_scope:
                    outer = _schema_anchors(resource, anchors).get(pointer)
                    if outer is not None and outer.get("$dynamicAnchor") == pointer:
                        return outer, resource
            return target, root
        if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
            return None, root
        for part in pointer[1:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and key in node:
                node = node[key]
            elif isinstance(node, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
                node = node[int(key)]
            elif isinstance(node, dict) and re.match(r"-?[0-9]", key):
                # Compare numeric YAML keys as text so 429 and 429.0 stay distinct.
                node = next(
                    (v for k, v in node.items() if type(k) in (int, float) and str(k) == key),
                    None,
                )
            else:
                return None, root
            # A pointer can enter a resource below its $id, e.g. directly into $defs.
            if anchors is not None and isinstance(node, dict) and isinstance(node.get("$id"), str):
                root = node
    except (IndexError, ValueError):
        return None, root
    return node, root


def _valid_schema_refs(spec: dict[str, Any], schema: Any, active: set[int]) -> bool:
    """Follow applied schemas and their refs, ignoring literals and unused definitions."""
    version = spec.get("openapi")
    json_schema = isinstance(version, str) and version.startswith(("3.1.", "3.2."))
    ref_keys = ("$ref", "$dynamicRef") if json_schema else ("$ref",)
    anchors: dict[int, dict[str, Any]] | None = {} if json_schema else None
    scope: tuple[dict[str, Any], ...] = ()
    pending = [(schema, spec, scope, False)]
    checked: set[tuple[int, ...]] = set()
    while pending:
        node, root, scope, leaving = pending.pop()
        identity = id(node)
        if leaving:
            active.remove(identity)
            continue
        if json_schema and isinstance(node, bool):
            continue
        if not isinstance(node, dict) or identity in active:
            return False
        if json_schema and "$id" in node:
            if not isinstance(node["$id"], str):
                return False
            root = node
        if not scope or scope[-1] is not root:
            scope = (*scope, root)
        # A shared schema can resolve a dynamic anchor differently on another path.
        context = (identity, *map(id, scope))
        if context in checked:
            continue
        checked.add(context)
        # Only a return to the current path is a cycle. Siblings may share a target.
        active.add(identity)
        pending.append((node, root, scope, True))
        for key in ref_keys:
            if key not in node:
                continue
            ref = node[key]
            if root is not spec and ref in ("", "#"):
                # An empty reference or fragment selects the identified schema resource.
                target, base = root, root
            else:
                target, base = _local_ref(
                    root, ref, anchors=anchors, dynamic_scope=scope if key == "$dynamicRef" else (),
                )
            pending.append((target, base, scope, False))
        # In 3.0 this is a Reference Object, whose siblings are ignored.
        if "$ref" in node and isinstance(version, str) and version.startswith("3.0."):
            continue
        pending.extend((child, root, scope, False) for child in _schema_children(node))
    return True


def _has_retry_after(spec: dict[str, Any], response: Any) -> bool:
    active: set[int] = set()

    def resolve(value: Any, seen: set[int]) -> dict[str, Any] | None:
        while isinstance(value, dict) and id(value) not in seen:
            seen.add(id(value))
            if "$ref" not in value:
                return value
            value, _ = _local_ref(spec, value["$ref"])
        return None

    response = resolve(response, active)
    headers = response.get("headers") if response is not None else None
    if not isinstance(headers, dict) or id(headers) in active:
        return False
    active.add(id(headers))
    header = resolve(headers.get("Retry-After"), active)
    if header is None:
        return False
    if "schema" in header and not _valid_schema_refs(spec, header["schema"], active):
        return False
    content = header.get("content", {})
    if not isinstance(content, dict) or id(content) in active:
        return False
    active.add(id(content))
    version = spec.get("openapi")
    media_refs = isinstance(version, str) and version.startswith("3.2.")
    schema_keys = ("schema", "itemSchema") if media_refs else ("schema",)
    for item in content.values():
        branch = active.copy()
        if media_refs:
            item = resolve(item, branch)
        if not isinstance(item, dict):
            return False
        for key in schema_keys:
            if key in item and not _valid_schema_refs(spec, item[key], branch):
                return False
    return True


def _openapi_results(root: Path) -> list[StaticCheckResult]:
    files = _find_named_files(root, _OPENAPI_NAMES)
    if not files:
        return [
            StaticCheckResult(
                check_id="static.openapi_present",
                title="OpenAPI document present",
                status="not_detected",
                severity="suggestion",
                reason="artifact_unavailable:openapi:none_found",
            )
        ]

    path = files[0]
    spec, error = _load_openapi(path)
    evidence = [str(path.relative_to(root))]
    if spec is None:
        return [
            StaticCheckResult(
                check_id="static.openapi_valid",
                title="OpenAPI document parses cleanly",
                status="fail",
                severity="warning",
                evidence=evidence,
                reason=error,
            )
        ]

    results = [
        StaticCheckResult(
            check_id="static.openapi_valid",
            title="OpenAPI document parses cleanly",
            status="pass",
            evidence=evidence,
        )
    ]
    components = spec.get("components", {})
    security_schemes = components.get("securitySchemes", {}) if isinstance(components, dict) else {}
    top_level_security = spec.get("security", [])
    if security_schemes or top_level_security:
        results.append(
            StaticCheckResult(
                check_id="static.openapi_auth_schemes",
                title="OpenAPI auth scheme documented",
                status="pass",
                evidence=evidence,
            )
        )
    else:
        results.append(
            StaticCheckResult(
                check_id="static.openapi_auth_schemes",
                title="OpenAPI auth scheme documented",
                status="fail",
                severity="warning",
                evidence=evidence,
                reason="OpenAPI has no securitySchemes or top-level security declaration",
            )
        )

    operations = _operations(spec)
    if not operations:
        results.append(
            StaticCheckResult(
                check_id="static.openapi_error_responses",
                title="OpenAPI error responses defined",
                status="not_detected",
                severity="suggestion",
                evidence=evidence,
                reason="OpenAPI has no operations",
            )
        )
    else:
        missing_errors = 0
        has_429 = False
        missing_retry_after = False
        for operation in operations:
            responses = operation.get("responses", {})
            if not isinstance(responses, dict):
                missing_errors += 1
                continue
            has_error_response = False
            for code, response in responses.items():
                status = str(code)
                if status.startswith(("4", "5")) or status == "default":
                    has_error_response = True
                if status != "429":
                    continue
                has_429 = True
                if not _has_retry_after(spec, response):
                    missing_retry_after = True
            if not has_error_response:
                missing_errors += 1
        if missing_errors:
            results.append(
                StaticCheckResult(
                    check_id="static.openapi_error_responses",
                    title="OpenAPI error responses defined",
                    status="fail",
                    severity="warning",
                    evidence=evidence,
                    reason=f"{missing_errors} operation(s) have no 4xx, 5xx, or default response",
                )
            )
        else:
            results.append(
                StaticCheckResult(
                    check_id="static.openapi_error_responses",
                    title="OpenAPI error responses defined",
                    status="pass",
                    evidence=evidence,
                )
            )
        if has_429 and missing_retry_after:
            results.append(
                StaticCheckResult(
                    check_id="static.openapi_rate_limit_shape",
                    title="OpenAPI 429 response includes Retry-After",
                    status="fail",
                    severity="warning",
                    evidence=evidence,
                    reason="At least one 429 response has no Retry-After header",
                )
            )
        elif has_429:
            results.append(
                StaticCheckResult(
                    check_id="static.openapi_rate_limit_shape",
                    title="OpenAPI 429 response includes Retry-After",
                    status="pass",
                    evidence=evidence,
                )
            )
        else:
            results.append(
                StaticCheckResult(
                    check_id="static.openapi_rate_limit_shape",
                    title="OpenAPI 429 response includes Retry-After",
                    status="not_detected",
                    severity="suggestion",
                    evidence=evidence,
                    reason="No 429 response declared",
                )
            )
    return results


def run_static_checks(project_dir: str | Path) -> list[StaticCheckResult]:
    """Run deterministic static checks without network, browser, or LLM access."""

    root = Path(project_dir).resolve()
    results: list[StaticCheckResult] = []

    secret_hits = _find_secret_hits(root)
    if secret_hits:
        results.append(
            StaticCheckResult(
                check_id="static.secret_scan",
                title="No likely hard-coded secrets",
                status="fail",
                severity="critical",
                evidence=secret_hits,
                reason="Likely hard-coded secret values found in source or config",
            )
        )
    else:
        results.append(
            StaticCheckResult(
                check_id="static.secret_scan",
                title="No likely hard-coded secrets",
                status="pass",
            )
        )

    manifests = _find_named_files(root, _MANIFEST_NAMES)
    if manifests:
        results.append(
            StaticCheckResult(
                check_id="static.supply_chain_manifest",
                title="Dependency manifest present",
                status="pass",
                evidence=_relative(root, manifests),
            )
        )
    else:
        results.append(
            StaticCheckResult(
                check_id="static.supply_chain_manifest",
                title="Dependency manifest present",
                status="not_detected",
                severity="suggestion",
                reason="artifact_unavailable:dependency_manifest:none_found",
            )
        )

    sboms = _find_named_files(root, _SBOM_NAMES)
    if sboms:
        results.append(
            StaticCheckResult(
                check_id="static.sbom",
                title="SBOM present",
                status="pass",
                evidence=_relative(root, sboms),
            )
        )
    else:
        results.append(
            StaticCheckResult(
                check_id="static.sbom",
                title="SBOM present",
                status="not_detected",
                severity="suggestion",
                reason="artifact_unavailable:sbom:none_found",
            )
        )

    results.extend(_openapi_results(root))
    return results
