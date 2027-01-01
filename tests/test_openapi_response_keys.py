"""OpenAPI rate-limit checks across YAML response keys and local references."""

from __future__ import annotations

import json
import os
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from pact.production import initialize_production_pack, validate_production_pack
from pact.production_static import run_static_checks
from pact.schemas_production import StaticCheckResult
from tests.test_attempt_diff import _OPEN, _intercept
from tests.test_production import _make_ready_pack, _write_yaml
from tests.test_production_recheck import _validate
from tests.test_production_recheck import fixed_clock as fixed_clock
from tests.test_production_static import _result


RATE_LIMIT = "static.openapi_rate_limit_shape"
MISSING_HEADER = "At least one 429 response has no Retry-After header"
HOLD = "#/components/responses/Hold"
WAIT = "#/components/responses/Wait"
DELAY_HEADER = "#/components/headers/Delay"
DELAY = "#/components/schemas/Delay"
DELAY_MEDIA = "#/components/mediaTypes/Delay"
EXTERNAL = "https://ponds.invalid/delays.yaml"


def _write_spec(
    root: Path, paths: dict, *, components: dict | None = None, filename: str = "openapi.yaml",
    version: str = "3.0.3",
) -> None:
    spec = {
        "openapi": version,
        "info": {"title": "Ponds", "version": "1"},
        "components": {
            "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}},
            **(components or {}),
        },
        "paths": paths,
    }
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(spec))
    else:
        _write_yaml(path, spec)


def _get(responses: dict) -> dict:
    return {"get": {"responses": responses}}


def _retry_after(header: object) -> dict:
    return {"description": "rate limited", "headers": {"Retry-After": header}}


def _response(schema: dict) -> dict:
    return _retry_after({"schema": schema})


def _assert_rate_limit(
    results: list[StaticCheckResult], status: str, severity: str, filename: str = "openapi.yaml",
) -> None:
    checks = [check for check in results if check.check_id == RATE_LIMIT]
    assert len(checks) == 1, checks
    check = checks[0]
    assert check.status == status, check
    assert check.severity == severity
    assert check.evidence == [filename]
    if status == "fail":
        assert check.reason == MISSING_HEADER
    elif status == "not_detected":
        assert check.reason == "No 429 response declared"


@pytest.fixture
def no_external_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def guard(path: Path) -> None:
        # Resolving the project also stats pytest's temporary directory and its parents.
        if tmp_path.is_relative_to(path):
            return
        candidate = path.relative_to(tmp_path) if path.is_relative_to(tmp_path) else path
        if any(part.partition("#")[0] == "delays.yaml" for part in candidate.parts):
            pytest.fail(f"Unexpected external reference lookup: {path}")

    def reject_network(*args, **kwargs) -> None:
        pytest.fail("OpenAPI reference lookup must stay offline")

    _intercept(monkeypatch, [*_OPEN, (os, "open"), (os, "stat"), (os, "lstat")], guard)
    monkeypatch.setattr("urllib.request.urlopen", reject_network)
    monkeypatch.setattr(socket, "getaddrinfo", reject_network)
    monkeypatch.setattr(socket, "create_connection", reject_network)
    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_network)


class TestOpenAPIPackEnvironment:
    # Class scope simulates the host clock before the per-test fixed_clock takes over.
    @pytest.fixture(scope="class", autouse=True, params=[0, -1], ids=["steady", "backward"])
    @classmethod
    def host_clock(cls, request):
        written = datetime(2026, 2, 1, tzinfo=timezone.utc)
        with (
            patch("tests.test_production.datetime", wraps=datetime) as writer,
            patch("pact.production_validation.datetime", wraps=datetime) as reader,
        ):
            writer.now.return_value = written
            reader.now.return_value = written + timedelta(seconds=request.param)
            yield

    @pytest.mark.parametrize("directory", ["delays-yaml-tests", "delays.yaml-tests"])
    def test_valid_pack_ignores_host_clock_and_parent_name(
        self, tmp_path: Path, no_external_lookup, directory: str,
    ) -> None:
        root = tmp_path / directory
        initialize_production_pack(root)
        _write_spec(root, {"/ponds": _get({"429": _response({"type": "integer"})})})
        _make_ready_pack(root)

        report = validate_production_pack(root)

        _assert_rate_limit(report.static_checks, "pass", "info")
        assert report.passed is True, report.findings


@pytest.mark.parametrize("reference", ["delays.yaml", f"delays.yaml{HOLD}"])
def test_external_document_lookup_is_blocked(
    tmp_path: Path, no_external_lookup, reference: str,
) -> None:
    with pytest.raises(pytest.fail.Exception, match="Unexpected external reference lookup"):
        (tmp_path / reference).stat()


def test_numeric_429_counts_as_an_error_response(tmp_path: Path) -> None:
    _write_spec(tmp_path, {"/ponds": _get({429: _response({"type": "integer"})})})

    results = run_static_checks(tmp_path)

    assert _result(results, "static.openapi_error_responses").status == "pass"
    _assert_rate_limit(results, "pass", "info")


@pytest.mark.parametrize("response", [
    pytest.param({"description": "rate limited"}, id="missing-headers"),
    pytest.param({"description": "rate limited", "headers": None}, id="null-headers"),
    pytest.param({"description": "rate limited", "headers": ["Retry-After"]}, id="headers-list"),
    pytest.param(_retry_after(None), id="null-retry-after"),
    pytest.param(_retry_after("5"), id="scalar-retry-after"),
    pytest.param({"description": "rate limited", "headers": {"Other": {}}}, id="unrelated-header"),
    pytest.param(None, id="null-response"),
    pytest.param([], id="response-list"),
])
def test_numeric_429_requires_retry_after_object(tmp_path: Path, response) -> None:
    paths = {"/rafts": {"post": {"responses": {429: response}}}}
    _write_spec(tmp_path, paths, filename="api/openapi.yml")

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning", "api/openapi.yml")


@pytest.mark.parametrize("west_first", [False, True], ids=["east-first", "west-first"])
def test_missing_header_across_operations(tmp_path: Path, west_first: bool) -> None:
    paths = {
        "/east": _get({"429": _response({"type": "integer"})}),
        "/west": _get({429: {"description": "rate limited"}}),
    }
    if west_first:
        paths = dict(reversed(paths.items()))
    _write_spec(tmp_path, paths)

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


@pytest.mark.parametrize("numeric_first", [False, True], ids=["quoted-first", "numeric-first"])
@pytest.mark.parametrize("numeric, targets", [
    pytest.param({"description": "rate limited"}, {}, id="missing-headers"),
    pytest.param({"$ref": HOLD}, {}, id="missing-hold"),
    pytest.param({"$ref": HOLD}, {"Hold": {"$ref": HOLD}}, id="cyclic-hold"),
    pytest.param({"$ref": HOLD}, {"Hold": []}, id="malformed-hold"),
    pytest.param({"$ref": []}, {}, id="malformed-response-ref"),
    pytest.param(
        {"$ref": f"delays.yaml{HOLD}"}, {"Hold": _response({"type": "integer"})}, id="external-hold",
    ),
])
def test_quoted_429_cannot_hide_invalid_numeric_429(
    tmp_path: Path, no_external_lookup, numeric_first, numeric, targets,
) -> None:
    responses = {"429": _response({"type": "integer"}), 429: numeric}
    if numeric_first:
        responses = dict(reversed(responses.items()))
    _write_spec(tmp_path, {"/docks": _get(responses)}, components={"responses": targets})

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


@pytest.mark.parametrize("method", ["get", "post", "put", "patch", "delete", "head", "options"])
def test_numeric_429_cannot_hide_invalid_quoted_429(tmp_path: Path, method: str) -> None:
    responses = {429: _response({"type": "integer"}), "429": {"description": "rate limited"}}
    _write_spec(tmp_path, {"/docks": {method: {"responses": responses}}})

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


def test_numeric_429_follows_response_and_header_references(tmp_path: Path) -> None:
    paths = {"/lilies": _get({429: {"$ref": "#/components/responses/Pause"}})}
    components = {
        "responses": {
            "Pause": {"$ref": "#/components/responses/Rest"},
            "Rest": _retry_after({"$ref": DELAY_HEADER}),
        },
        "headers": {"Delay": {"schema": {"type": "integer"}}},
    }
    _write_spec(tmp_path, paths, components=components, filename="openapi.yml")

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info", "openapi.yml")


def test_production_accepts_shared_response_and_schema(tmp_path: Path) -> None:
    initialize_production_pack(tmp_path)
    paths = {
        "/reeds": _get({"429": _response({"type": "integer"}), 429: {"$ref": WAIT}}),
        "/marsh": _get({"429": {"$ref": WAIT}}),
    }
    components = {
        "responses": {"Wait": _response({"allOf": [{"$ref": DELAY}]})},
        "schemas": {"Delay": {"type": "integer"}},
    }
    _write_spec(tmp_path, paths, components=components)
    _make_ready_pack(tmp_path)

    report = validate_production_pack(tmp_path)

    _assert_rate_limit(report.static_checks, "pass", "info")
    assert _result(report.static_checks, "static.openapi_auth_schemes").status == "pass"
    assert report.passed is True, report.findings


@pytest.mark.parametrize("schemas", [
    pytest.param({}, id="missing-delay"),
    pytest.param({"Delay": {"$ref": DELAY}}, id="cyclic-delay"),
    pytest.param({"Delay": {"$ref": f"delays.yaml{DELAY}"}}, id="external-delay"),
    pytest.param({"Delay": {"$ref": "#/components/schemas/Seconds"}}, id="missing-next-schema"),
    pytest.param({"Delay": {"allOf": [{"$ref": DELAY}]}}, id="cycle-through-all-of"),
    pytest.param({"Delay": "integer"}, id="malformed-delay"),
])
def test_inline_json_429_checks_later_all_of_member(
    tmp_path: Path, no_external_lookup, schemas,
) -> None:
    schema = {"allOf": [{"type": "integer"}, {"$ref": DELAY}]}
    paths = {"/shells": _get({"429": _response(schema)})}
    _write_spec(tmp_path, paths, components={"schemas": schemas}, filename="openapi.json")

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning", "openapi.json")


@pytest.fixture
def rushes_pack(tmp_path: Path) -> Path:
    initialize_production_pack(tmp_path)
    paths = {"/rushes": _get({"429": _response({"type": "integer"}), 429: {"$ref": WAIT}})}
    schema = {"allOf": [{"type": "integer"}, {"allOf": [{"$ref": DELAY}]}]}
    _write_spec(tmp_path, paths, components={"responses": {"Wait": _response(schema)}})
    _make_ready_pack(tmp_path)
    return tmp_path


def test_missing_nested_schema_blocks_production(rushes_pack: Path) -> None:
    report = validate_production_pack(rushes_pack)

    _assert_rate_limit(report.static_checks, "fail", "warning")
    assert _result(report.static_checks, "static.openapi_auth_schemes").status == "pass"
    assert report.passed is False
    errors = [finding for finding in report.findings if finding.severity == "error"]
    assert [(e.artifact_id, e.item_id) for e in errors] == [("static_checks", RATE_LIMIT)]
    assert MISSING_HEADER in errors[0].message


def test_validate_command_exits_one_for_missing_nested_schema(rushes_pack: Path, capsys) -> None:
    report = _validate(rushes_pack, capsys, passed=False)

    errors = [f["item_id"] for f in report["findings"] if f["severity"] == "error"]
    assert errors == [RATE_LIMIT]


@pytest.mark.parametrize("components, passed", [
    pytest.param({"schemas": {"Delay": {"type": "integer"}}}, True, id="valid"),
    pytest.param({}, False, id="missing"),
    pytest.param({"schemas": {"Delay": {"$dynamicRef": DELAY}}}, False, id="cycle"),
    pytest.param({"schemas": {"Delay": {"$dynamicRef": EXTERNAL + DELAY}}}, False, id="external"),
])
def test_nested_dynamic_ref_controls_production_validation(
    tmp_path: Path, capsys, no_external_lookup, components: dict, passed: bool,
) -> None:
    initialize_production_pack(tmp_path)
    schema = {"allOf": [{"type": "integer"}, {"allOf": [{"$dynamicRef": DELAY}]}]}
    wait = {"description": "wait", "headers": {"Retry-After": {"schema": schema}}}
    spec = {
        "openapi": "3.1.2",
        "info": {"title": "Pond", "version": "1"},
        "paths": {"/rushes": _get({"429": {"$ref": WAIT}})},
        "components": {
            "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}},
            "responses": {"Wait": wait},
            **components,
        },
    }
    (tmp_path / "openapi.json").write_text(json.dumps(spec))
    _make_ready_pack(tmp_path)

    results = run_static_checks(tmp_path)
    if passed:
        _assert_rate_limit(results, "pass", "info", "openapi.json")
    else:
        _assert_rate_limit(results, "fail", "warning", "openapi.json")
    report = _validate(tmp_path, capsys, passed=passed)
    errors = [f["item_id"] for f in report["findings"] if f["severity"] == "error"]
    assert errors == ([] if passed else [RATE_LIMIT])


@pytest.mark.parametrize("headers", [
    pytest.param({}, id="missing-header-target"),
    pytest.param({"Delay": None}, id="null-header-target"),
    pytest.param({"Delay": []}, id="header-target-list"),
    pytest.param({"Delay": {"$ref": None}}, id="malformed-header-ref"),
    pytest.param({"Delay": {"$ref": DELAY_HEADER}}, id="cyclic-header"),
    pytest.param({"Delay": {"$ref": "delays.yaml"}}, id="external-header"),
    pytest.param({"Delay": {"schema": {"$ref": DELAY}}}, id="missing-header-schema-target"),
])
def test_invalid_retry_after_reference(tmp_path: Path, no_external_lookup, headers) -> None:
    paths = {"/lilies": _get({"429": _retry_after({"$ref": DELAY_HEADER})})}
    _write_spec(tmp_path, paths, components={"headers": headers})

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


def test_header_and_schema_chains_can_reuse_a_target_in_sibling_branches(tmp_path: Path) -> None:
    paths = {"/lilies": _get({"429": _retry_after({"$ref": DELAY_HEADER})})}
    components = {
        "headers": {
            "Delay": {"$ref": "#/components/headers/Rest"},
            "Rest": {"schema": {"allOf": [{"$ref": DELAY}, {"allOf": [{"$ref": DELAY}]}]}},
        },
        "schemas": {
            "Delay": {"$ref": "#/components/schemas/Seconds"},
            "Seconds": {"type": "integer"},
        },
    }
    _write_spec(tmp_path, paths, components=components)

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


@pytest.mark.parametrize("schema", [
    pytest.param({"$ref": []}, id="malformed-schema-ref"),
    pytest.param({"allOf": [{"$ref": DELAY}, {"type": "integer"}]}, id="first-all-of"),
    pytest.param({"anyOf": [{"type": "integer"}, {"$ref": DELAY}]}, id="any-of"),
    pytest.param({"oneOf": [{"type": "integer"}, {"$ref": DELAY}]}, id="one-of"),
    pytest.param({"not": {"$ref": DELAY}}, id="not"),
    pytest.param({"type": "array", "items": {"$ref": DELAY}}, id="items"),
    pytest.param({"type": "object", "properties": {"seconds": {"$ref": DELAY}}}, id="property"),
    pytest.param({"type": "object", "additionalProperties": {"$ref": DELAY}}, id="additional"),
])
def test_missing_reference_in_declared_schema_branch(tmp_path: Path, schema: dict) -> None:
    _write_spec(tmp_path, {"/shells": _get({"429": _response(schema)})})

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


def test_unrelated_schemas_and_literal_examples_are_ignored(tmp_path: Path) -> None:
    schema = {"type": "object", "example": {"$ref": "#/components/schemas/Literal"}}
    response = _response(schema)
    response["headers"]["Other"] = {"schema": {"$ref": DELAY}}
    components = {"schemas": {"Unused": {"$ref": DELAY}}}
    _write_spec(tmp_path, {"/ponds": _get({"429": response})}, components=components)

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


def test_only_exact_429_keys_declare_a_rate_limit(tmp_path: Path) -> None:
    responses = {404: {}, "4XX": {}, "4290": {}, "0429": {}, "429 ": {}}
    _write_spec(tmp_path, {"/ponds": _get(responses)})

    results = run_static_checks(tmp_path)

    assert _result(results, "static.openapi_error_responses").status == "pass"
    _assert_rate_limit(results, "not_detected", "suggestion")


@pytest.mark.parametrize("version, status, severity", [
    ("3.0.3", "pass", "info"),
    ("3.1.2", "fail", "warning"),
    ("3.2.0", "fail", "warning"),
])
def test_schema_ref_siblings_follow_openapi_version(
    tmp_path: Path, version: str, status: str, severity: str,
) -> None:
    schema = {"allOf": [{"$ref": "#/components/schemas/Missing"}], "$ref": DELAY}
    paths = {"/ponds": _get({429: _response(schema)})}
    components = {"schemas": {"Delay": {"type": "integer"}}}
    _write_spec(tmp_path, paths, components=components, version=version)

    _assert_rate_limit(run_static_checks(tmp_path), status, severity)


@pytest.mark.parametrize("entry", [DELAY, f"{DELAY}/$defs/Wait"])
@pytest.mark.parametrize("ref", ["#/$defs/Seconds", "#seconds"])
def test_schema_fragments_use_the_enclosing_resource(
    tmp_path: Path, no_external_lookup, entry: str, ref: str,
) -> None:
    delay = {
        "$id": "https://ponds.invalid/delay",
        "$defs": {
            "Seconds": {"$anchor": "seconds", "type": "integer"},
            "Wait": {"allOf": [{"$ref": ref}, {"allOf": [{"$ref": ref}]}]},
            "Unused": {"$ref": "#missing"},
        },
        "$ref": "#/$defs/Wait",
    }
    paths = {"/ponds": _get({429: _response({"$ref": entry})})}
    _write_spec(tmp_path, paths, components={"schemas": {"Delay": delay}}, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


@pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef"])
@pytest.mark.parametrize("ref", ["#", "", "#/$defs/Seconds"])
def test_fragment_in_definition_can_select_resource_root(
    tmp_path: Path, keyword: str, ref: str,
) -> None:
    delay = {
        "$id": "urn:pond:delay",
        "type": "integer",
        "$defs": {"Wait": {keyword: ref}, "Seconds": {"type": "integer"}},
    }
    schema = {"$ref": f"{DELAY}/$defs/Wait"}
    paths = {"/ponds": _get({"429": _response(schema)})}
    _write_spec(tmp_path, paths, components={"schemas": {"Delay": delay}}, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


@pytest.mark.parametrize("schema", [
    {"$ref": "#"},
    {"$dynamicRef": "#"},
    {"$id": "urn:pond:wait", "$dynamicRef": "#"},
    {"$id": "urn:pond:wait", "$ref": ""},
])
def test_empty_reference_cannot_select_document_or_form_cycle(tmp_path: Path, schema: dict) -> None:
    paths = {"/ponds": _get({"429": _response(schema)})}
    _write_spec(tmp_path, paths, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


@pytest.mark.parametrize("keyword, ref, broken, status, severity", [
    ("$dynamicRef", "#seconds", "outer", "fail", "warning"),
    ("$dynamicRef", "#seconds", "inner", "pass", "info"),
    ("$dynamicRef", "#/$defs/Seconds", "outer", "pass", "info"),
    ("$ref", "#seconds", "outer", "pass", "info"),
])
def test_only_named_dynamic_references_use_the_outer_dynamic_anchor(
    tmp_path: Path, keyword: str, ref: str, broken: str, status: str, severity: str,
) -> None:
    def seconds(scope: str) -> dict:
        target = {"$ref": "#missing"} if scope == broken else {"type": "integer"}
        return {"$dynamicAnchor": "seconds", **target}

    delay = {
        "$id": "urn:pond:delay",
        "$defs": {"Seconds": seconds("inner")},
        keyword: ref,
    }
    schema = {
        "$id": "urn:pond:wait",
        "$defs": {"Delay": delay, "Seconds": seconds("outer")},
        "$ref": "#/$defs/Delay",
    }
    _write_spec(tmp_path, {"/ponds": _get({"429": _response(schema)})}, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), status, severity)


@pytest.mark.parametrize("broken, status, severity", [
    (None, "pass", "info"),
    ("east", "fail", "warning"),
    ("west", "fail", "warning"),
])
def test_shared_yaml_schema_resolves_dynamic_anchor_in_each_branch(
    tmp_path: Path, no_external_lookup, broken: str | None, status: str, severity: str,
) -> None:
    shared = {
        "$id": "delay",
        "$defs": {"Seconds": {"$dynamicAnchor": "seconds", "type": "integer"}},
        "$dynamicRef": "#seconds",
    }

    def branch(side: str) -> dict:
        target = {"$ref": "#missing"} if side == broken else {"type": "integer"}
        return {
            "$id": f"https://ponds.invalid/{side}/",
            "$defs": {"Delay": shared, "Seconds": {"$dynamicAnchor": "seconds", **target}},
            "$ref": "#/$defs/Delay",
        }

    schema = {"allOf": [branch("east"), branch("west")]}
    _write_spec(tmp_path, {"/ponds": _get({"429": _response(schema)})}, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), status, severity)


@pytest.mark.parametrize("version, status, severity", [
    ("3.0.3", "pass", "info"),
    ("3.1.2", "fail", "warning"),
    ("3.2.0", "fail", "warning"),
])
def test_dynamic_ref_beside_valid_ref_follows_openapi_version(
    tmp_path: Path, version: str, status: str, severity: str,
) -> None:
    schema = {"$ref": DELAY, "$dynamicRef": "#missing"}
    components = {"schemas": {"Delay": {"type": "integer"}}}
    paths = {"/ponds": _get({429: _response(schema)})}
    _write_spec(tmp_path, paths, components=components, version=version)

    _assert_rate_limit(run_static_checks(tmp_path), status, severity)


@pytest.mark.parametrize("schemas, token, status, severity", [
    ({-1: {"type": "integer"}}, "-1", "pass", "info"),
    ({0: {"type": "integer"}}, "0", "pass", "info"),
    ({-1.5: {"type": "integer"}}, "-1.5", "pass", "info"),
    ({429.0: {"type": "integer"}}, "429", "fail", "warning"),
    ({429: {"type": "integer"}}, "429.0", "fail", "warning"),
    ({-1: {"$ref": "#missing"}, "-1": {"type": "integer"}}, "-1", "pass", "info"),
    ({"Delay": {"allOf": [{"type": "integer"}]}}, "Delay/allOf/-1", "fail", "warning"),
])
def test_dynamic_pointer_matches_yaml_number_keys_exactly(
    tmp_path: Path, schemas: dict, token: str, status: str, severity: str,
) -> None:
    schema = {"$dynamicRef": f"#/components/schemas/{token}"}
    paths = {"/ponds": _get({"429": _response(schema)})}
    _write_spec(tmp_path, paths, components={"schemas": schemas}, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), status, severity)


@pytest.mark.parametrize("ref", [DELAY, "#seconds"])
def test_fragment_cannot_escape_a_nested_schema_resource(tmp_path: Path, ref: str) -> None:
    schema = {
        "allOf": [{"$id": "urn:pond:wait", "$ref": ref}],
        "examples": [{"$anchor": "seconds", "type": "integer"}],
    }
    paths = {"/ponds": _get({429: _response(schema)})}
    components = {"schemas": {"Delay": {"$anchor": "seconds", "type": "integer"}}}
    _write_spec(tmp_path, paths, components=components, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


@pytest.mark.parametrize("components", [
    {"schemas": {"Delay": {"$anchor": "seconds", "type": "integer"}}},
    {"headers": {"Delay": {"schema": {"$anchor": "seconds", "type": "integer"}}}},
    {"headers": {"example": {"schema": {"$anchor": "seconds", "type": "integer"}}}},
])
def test_document_anchor_resolves_only_schema_positions(tmp_path: Path, components: dict) -> None:
    schema = {"$ref": "#seconds", "examples": [{"$anchor": "seconds", "$ref": "#bad"}]}
    paths = {"/ponds": _get({429: _response(schema)})}
    _write_spec(tmp_path, paths, components=components, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


@pytest.mark.parametrize("name", [
    "event", "example", "examples", "schema", "itemSchema", "x-event",
])
def test_webhook_name_does_not_hide_schema_anchor(tmp_path: Path, name: str) -> None:
    media = {
        "schema": {"$anchor": "seconds", "type": "integer"},
        "example": {"schema": {"$anchor": "seconds", "$ref": "#missing"}},
    }
    operation = {
        "requestBody": {"content": {"application/json": media}},
        "responses": {"204": {"description": "ok"}},
    }
    spec = {
        "openapi": "3.1.2",
        "info": {"title": "Pond", "version": "1"},
        "paths": {"/ponds": _get({"429": _response({"$ref": "#seconds"})})},
        "webhooks": {name: {"post": operation}},
    }
    _write_yaml(tmp_path / "openapi.yaml", spec)

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


@pytest.mark.parametrize("location", ["callbacks", "encoding", "additionalOperations"])
def test_operation_map_names_do_not_hide_schema_anchors(tmp_path: Path, location: str) -> None:
    header = {"schema": {"$anchor": "seconds", "type": "integer"}}
    event = {"responses": {"200": {"description": "ok", "headers": {"Delay": header}}}}
    paths = {"/ponds": _get({"429": _response({"$ref": "#seconds"})})}
    if location == "callbacks":
        callback = {"{$request.body#/url}": {"post": event}}
        paths["/ponds"]["get"]["callbacks"] = {"example": callback}
    elif location == "encoding":
        media = {"encoding": {"example": {"headers": {"Delay": header}}}}
        paths["/ponds"]["post"] = {
            "requestBody": {"content": {"multipart/form-data": media}},
            "responses": {"400": {"description": "invalid request"}},
        }
    else:
        paths["/ponds"]["additionalOperations"] = {"example": event}
    _write_spec(tmp_path, paths, version="3.2.0")

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


@pytest.mark.parametrize("target", [
    {"examples": [{"$anchor": "seconds"}]},
    {"$id": "urn:pond:other", "$anchor": "seconds"},
    {"$anchor": "seconds", "$ref": "#seconds"},
    {"$anchor": "seconds", "allOf": [{"$ref": "#missing"}]},
])
def test_anchor_requires_a_valid_target_in_the_same_resource(tmp_path: Path, target: dict) -> None:
    paths = {"/ponds": _get({429: _response({"$ref": "#seconds"})})}
    components = {"schemas": {"Delay": target}}
    _write_spec(tmp_path, paths, components=components, version="3.1.2")

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")


@pytest.mark.parametrize("media, targets", [
    pytest.param({"$ref": DELAY_MEDIA}, {}, id="missing-media-type"),
    pytest.param({"$ref": DELAY_MEDIA}, {"Delay": None}, id="null-media-type"),
    pytest.param({"$ref": DELAY_MEDIA}, {"Delay": {"$ref": DELAY_MEDIA}}, id="cyclic-media-type"),
    pytest.param({"$ref": DELAY_MEDIA}, {"Delay": {"schema": {"$ref": DELAY}}}, id="media-schema"),
    pytest.param({"itemSchema": {"$ref": DELAY}}, {}, id="inline-item-schema"),
    pytest.param(
        {"$ref": DELAY_MEDIA}, {"Delay": {"itemSchema": {"allOf": [{"$ref": DELAY}]}}},
        id="referenced-item-schema",
    ),
])
def test_invalid_media_type_blocks_production(tmp_path: Path, media, targets) -> None:
    initialize_production_pack(tmp_path)
    header = {"content": {"application/jsonl": media}}
    paths = {"/ponds": _get({429: _retry_after(header)})}
    _write_spec(tmp_path, paths, components={"mediaTypes": targets}, version="3.2.0")
    _make_ready_pack(tmp_path)

    report = validate_production_pack(tmp_path)

    _assert_rate_limit(report.static_checks, "fail", "warning")
    assert report.passed is False
    assert [f.item_id for f in report.findings if f.severity == "error"] == [RATE_LIMIT]


def test_media_type_chain_with_valid_item_schema(tmp_path: Path) -> None:
    header = {"content": {"application/jsonl": {"$ref": DELAY_MEDIA}}}
    paths = {"/ponds": _get({429: _retry_after(header)})}
    components = {
        "mediaTypes": {
            "Delay": {"$ref": "#/components/mediaTypes/Seconds"},
            "Seconds": {"itemSchema": {"$ref": DELAY}},
        },
        "schemas": {"Delay": {"type": "integer"}},
    }
    _write_spec(tmp_path, paths, components=components, version="3.2.0")

    _assert_rate_limit(run_static_checks(tmp_path), "pass", "info")


@pytest.mark.parametrize("response", [
    pytest.param({"$ref": EXTERNAL + HOLD}, id="response"),
    pytest.param(_retry_after({"$ref": EXTERNAL + DELAY_HEADER}), id="header"),
    pytest.param(_response({"$ref": EXTERNAL + DELAY}), id="schema"),
    pytest.param(
        _retry_after({"content": {"application/jsonl": {"$ref": EXTERNAL + DELAY_MEDIA}}}),
        id="media-type",
    ),
])
def test_https_references_fail_without_lookup(tmp_path: Path, no_external_lookup, response) -> None:
    components = {
        "responses": {"Hold": _response({"type": "integer"})},
        "headers": {"Delay": {"schema": {"type": "integer"}}},
        "schemas": {"Delay": {"type": "integer"}},
        "mediaTypes": {"Delay": {"itemSchema": {"type": "integer"}}},
    }
    _write_spec(tmp_path, {"/ponds": _get({429: response})}, components=components, version="3.2.0")

    _assert_rate_limit(run_static_checks(tmp_path), "fail", "warning")
