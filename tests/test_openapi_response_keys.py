"""OpenAPI rate-limit checks for YAML response keys and local references."""

from __future__ import annotations

from pathlib import Path

import pytest

from pact.production import initialize_production_pack, validate_production_pack
from pact.production_static import run_static_checks
from pact.schemas_production import StaticCheckResult
from tests.test_production import _make_ready_pack, _write_yaml
from tests.test_production_recheck import fixed_clock as fixed_clock
from tests.test_production_static import _result


def _write_openapi(
    path: Path, paths: dict, responses: dict | None = None, schemas: dict | None = None,
) -> None:
    components = {
        "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}},
        "responses": responses or {},
    }
    if schemas is not None:
        components["schemas"] = schemas
    _write_yaml(
        path,
        {
            "openapi": "3.0.3",
            "info": {"title": "Garden API", "version": "1"},
            "components": components,
            "paths": paths,
        },
    )


def _retry_response() -> dict:
    return {
        "description": "rate limited",
        "headers": {"Retry-After": {"schema": {"type": "integer"}}},
    }


def _rate_limit(
    results: list[StaticCheckResult], evidence: str = "openapi.yaml",
) -> StaticCheckResult:
    checks = [result for result in results if result.check_id == "static.openapi_rate_limit_shape"]
    assert len(checks) == 1
    assert checks[0].evidence == [evidence]
    return checks[0]


def _assert_missing_retry_after(root: Path, evidence: str = "openapi.yaml") -> None:
    result = _rate_limit(run_static_checks(root), evidence)
    assert result.status == "fail"
    assert result.severity == "warning"
    assert result.reason == "At least one 429 response has no Retry-After header"


def test_numeric_429_counts_as_an_error_and_has_retry_after(tmp_path: Path) -> None:
    paths = {"/sprouts": {"get": {"responses": {429: _retry_response()}}}}
    _write_openapi(tmp_path / "openapi.yaml", paths)

    results = run_static_checks(tmp_path)

    assert _result(results, "static.openapi_error_responses").status == "pass"
    result = _rate_limit(results)
    assert result.status == "pass"
    assert result.severity == "info"


def test_numeric_429_without_headers(tmp_path: Path) -> None:
    paths = {"/pots": {"post": {"responses": {429: {"description": "rate limited"}}}}}
    _write_openapi(tmp_path / "openapi.yml", paths)

    _assert_missing_retry_after(tmp_path, "openapi.yml")


@pytest.mark.parametrize("headers", [None, ["Retry-After"]], ids=["null", "list"])
def test_numeric_429_requires_a_headers_mapping(tmp_path: Path, headers) -> None:
    (tmp_path / "api").mkdir()
    response = {"description": "rate limited", "headers": headers}
    paths = {"/leaves": {"get": {"responses": {429: response}}}}
    _write_openapi(tmp_path / "api" / "openapi.yaml", paths)

    _assert_missing_retry_after(tmp_path, "api/openapi.yaml")


@pytest.mark.parametrize("west_first", [False, True], ids=["east-first", "west-first"])
def test_every_path_must_document_retry_after(tmp_path: Path, west_first: bool) -> None:
    paths = {
        "/east": {"get": {"responses": {"429": _retry_response()}}},
        "/west": {"get": {"responses": {429: {"description": "rate limited"}}}},
    }
    if west_first:
        paths = dict(reversed(paths.items()))
    _write_openapi(tmp_path / "openapi.yaml", paths)

    _assert_missing_retry_after(tmp_path)


@pytest.mark.parametrize("numeric_first", [False, True], ids=["quoted-first", "numeric-first"])
def test_quoted_429_cannot_hide_numeric_429(tmp_path: Path, numeric_first: bool) -> None:
    responses = {"429": _retry_response(), 429: {"description": "rate limited"}}
    if numeric_first:
        responses = dict(reversed(responses.items()))
    _write_openapi(tmp_path / "openapi.yaml", {"/beds": {"get": {"responses": responses}}})

    _assert_missing_retry_after(tmp_path)


def test_numeric_429_cannot_hide_quoted_429_with_other_headers(tmp_path: Path) -> None:
    responses = {
        429: _retry_response(),
        "429": {
            "description": "rate limited",
            "headers": {"X-Quota": {"schema": {"type": "integer"}}},
        },
    }
    _write_openapi(tmp_path / "openapi.yaml", {"/beds": {"get": {"responses": responses}}})

    _assert_missing_retry_after(tmp_path)


@pytest.mark.parametrize("missing_error", [False, True], ids=["unchanged", "missing-error"])
def test_shared_429_reference_passes_production_validation(
    tmp_path: Path, missing_error: bool,
) -> None:
    initialize_production_pack(tmp_path)
    reeds = {"429": _retry_response(), 429: {"$ref": "#/components/responses/Wait"}}
    marsh = {"429": {"$ref": "#/components/responses/Wait"}}
    paths = {
        "/reeds": {"get": {"responses": reeds}},
        "/marsh": {"get": {"responses": marsh}},
    }
    _write_openapi(tmp_path / "openapi.yaml", paths, {"Wait": _retry_response()})
    _make_ready_pack(tmp_path)

    report = validate_production_pack(tmp_path)

    assert _result(report.static_checks, "static.openapi_auth_schemes").status == "pass"
    result = _rate_limit(report.static_checks)
    assert result.status == "pass"
    assert result.severity == "info"
    assert report.passed is True, report.findings

    # An operation without an error response must not change the 429 result.
    if missing_error:
        paths["/seeds"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        _write_openapi(tmp_path / "openapi.yaml", paths, {"Wait": _retry_response()})
        _make_ready_pack(tmp_path)
    recheck = validate_production_pack(tmp_path)

    assert _rate_limit(recheck.static_checks) == result
    if missing_error:
        assert recheck.passed is False
        assert [finding.message for finding in recheck.findings] == [
            "OpenAPI error responses defined: "
            "1 operation(s) have no 4xx, 5xx, or default response",
        ]
    else:
        assert recheck.passed is True, recheck.findings


@pytest.mark.parametrize("schemas", [
    pytest.param(None, id="missing"),
    pytest.param({"Delay": {"type": "integer"}}, id="defined"),
])
def test_retry_after_schema_reference_controls_production_validation(
    tmp_path: Path, schemas: dict | None,
) -> None:
    initialize_production_pack(tmp_path)
    wait = _retry_response()
    wait["headers"]["Retry-After"]["schema"] = {"$ref": "#/components/schemas/Delay"}
    paths = {"/moss": {"get": {"responses": {"429": {"$ref": "#/components/responses/Wait"}}}}}
    _write_openapi(tmp_path / "openapi.yaml", paths, {"Wait": wait}, schemas)
    _make_ready_pack(tmp_path)

    report = validate_production_pack(tmp_path)

    result = _rate_limit(report.static_checks)
    if schemas is None:
        assert result.status == "fail"
        assert result.severity == "warning"
        assert result.reason == "At least one 429 response has no Retry-After header"
        assert report.passed is False
        assert [finding.message for finding in report.findings] == [
            "OpenAPI 429 response includes Retry-After: "
            "At least one 429 response has no Retry-After header",
        ]
    else:
        assert result.status == "pass"
        assert result.severity == "info"
        assert report.passed is True, report.findings


def test_numeric_429_follows_a_chain_of_local_references(tmp_path: Path) -> None:
    paths = {"/moss": {"get": {"responses": {429: {"$ref": "#/components/responses/Pause"}}}}}
    responses = {
        "Pause": {"$ref": "#/components/responses/Rest"},
        "Rest": _retry_response(),
    }
    _write_openapi(tmp_path / "openapi.yml", paths, responses)

    result = _rate_limit(run_static_checks(tmp_path), "openapi.yml")

    assert result.status == "pass"
    assert result.severity == "info"


@pytest.mark.parametrize("responses", [
    pytest.param({"Hold": {"description": "rate limited"}}, id="no-headers"),
    pytest.param({}, id="missing-target"),
    pytest.param({"Hold": {"$ref": "#/components/responses/Hold"}}, id="self-reference"),
    pytest.param({
        "Hold": {"$ref": "#/components/responses/Pause"},
        "Pause": {"$ref": "#/components/responses/Hold"},
    }, id="cycle"),
    pytest.param({"Hold": None}, id="null-target"),
])
def test_quoted_429_cannot_hide_invalid_numeric_reference(tmp_path: Path, responses: dict) -> None:
    entries = {"429": _retry_response(), 429: {"$ref": "#/components/responses/Hold"}}
    paths = {"/ferns": {"get": {"responses": entries}}}
    _write_openapi(tmp_path / "openapi.yaml", paths, responses)

    _assert_missing_retry_after(tmp_path)


def test_429_reference_requires_headers_on_its_target(tmp_path: Path) -> None:
    response = {"$ref": "#/components/responses/Hold", "headers": _retry_response()["headers"]}
    paths = {"/ferns": {"get": {"responses": {"429": response}}}}
    _write_openapi(tmp_path / "openapi.yaml", paths, {"Hold": {"description": "rate limited"}})

    _assert_missing_retry_after(tmp_path)


@pytest.mark.parametrize("response", [
    pytest.param(None, id="null"),
    pytest.param(["Retry-After"], id="list"),
    pytest.param({"$ref": ["#/components/responses/Wait"]}, id="malformed-reference"),
])
def test_malformed_429_response_counts_as_missing_retry_after(tmp_path: Path, response) -> None:
    paths = {"/ferns": {"get": {"responses": {429: response}}}}
    _write_openapi(tmp_path / "openapi.yaml", paths)

    _assert_missing_retry_after(tmp_path)


@pytest.mark.parametrize("schema_ref", [False, True], ids=["response", "schema"])
def test_external_429_reference_is_not_read(tmp_path: Path, monkeypatch, schema_ref: bool) -> None:
    project = tmp_path / "project"
    project.mkdir()
    external = tmp_path / "responses.yaml"
    _write_openapi(external, {}, {"Wait": _retry_response()})
    reference = "../responses.yaml#/components/responses/Wait"
    if schema_ref:
        response = _retry_response()
        response["headers"]["Retry-After"]["schema"] = {
            "$ref": f"{reference}/headers/Retry-After/schema",
        }
    else:
        response = {"$ref": reference}
    paths = {"/reeds": {"get": {"responses": {"429": response}}}}
    _write_openapi(project / "openapi.yaml", paths, {"Wait": _retry_response()})
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path.resolve() != external
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    _assert_missing_retry_after(project)


@pytest.mark.parametrize("code", ["4290", "429 ", 429.0])
def test_only_exact_429_keys_count(tmp_path: Path, code) -> None:
    responses = {404: {"description": "not found"}, code: {"description": "other"}}
    _write_openapi(tmp_path / "openapi.yaml", {"/seeds": {"get": {"responses": responses}}})

    results = run_static_checks(tmp_path)

    assert _result(results, "static.openapi_error_responses").status == "pass"
    result = _rate_limit(results)
    assert result.status == "not_detected"
    assert result.severity == "suggestion"
    assert result.reason == "No 429 response declared"


def test_missing_error_response_does_not_imply_a_missing_retry_header(tmp_path: Path) -> None:
    paths = {"/seeds": {"get": {"responses": {"200": {"description": "ok"}}}}}
    _write_openapi(tmp_path / "openapi.yaml", paths)

    results = run_static_checks(tmp_path)

    assert _result(results, "static.openapi_error_responses").status == "fail"
    result = _rate_limit(results)
    assert result.status == "not_detected"
    assert result.severity == "suggestion"
    assert result.reason == "No 429 response declared"


def test_429_reference_to_a_path_template_requires_encoded_braces(tmp_path: Path) -> None:
    reference = {"$ref": "#/paths/~1beds~1{bed}/get/responses/429"}
    paths = {
        "/beds/{bed}": {
            "parameters": [
                {"name": "bed", "in": "path", "required": True, "schema": {"type": "string"}},
            ],
            "get": {"responses": {429: _retry_response()}},
        },
        "/ferns": {"get": {"responses": {"429": reference}}},
    }
    _write_openapi(tmp_path / "openapi.yaml", paths)

    _assert_missing_retry_after(tmp_path)

    reference["$ref"] = "#/paths/~1beds~1%7Bbed%7D/get/responses/429"
    _write_openapi(tmp_path / "openapi.yaml", paths)
    result = _rate_limit(run_static_checks(tmp_path))
    assert result.status == "pass"
    assert result.severity == "info"


@pytest.mark.parametrize("target", [
    pytest.param({"headers": _retry_response()["headers"]}, id="missing-description"),
    pytest.param({**_retry_response(), "description": 429}, id="numeric-description"),
])
def test_429_reference_requires_a_string_description(tmp_path: Path, target: dict) -> None:
    paths = {"/moss": {"get": {"responses": {429: {"$ref": "#/components/responses/Wait"}}}}}
    _write_openapi(tmp_path / "openapi.yaml", paths, {"Wait": target})

    _assert_missing_retry_after(tmp_path)


@pytest.mark.parametrize("header", [
    pytest.param(None, id="null"),
    pytest.param("later", id="string"),
    pytest.param([], id="list"),
    pytest.param({}, id="empty-object"),
    pytest.param({"schema": None}, id="null-schema"),
    pytest.param({"schema": True}, id="boolean-schema-in-openapi-3-0"),
    pytest.param({"schema": {"$ref": None}}, id="malformed-schema-reference"),
    pytest.param({"schema": {"$ref": "schemas.yaml#/Delay"}}, id="external-schema"),
    pytest.param({
        "schema": {"$ref": "#/components/responses/Wait/headers/Retry-After/schema"},
    }, id="schema-cycle"),
    pytest.param({
        "schema": {"$ref": "#/components/responses/Wait/description"},
    }, id="scalar-schema"),
    pytest.param({"schema": {}, "content": {"text/plain": {}}}, id="schema-and-content"),
    pytest.param({"content": {"text/plain": None}}, id="null-media-type"),
    pytest.param({
        "content": {"text/plain": {"schema": {"$ref": "#/components/schemas/Delay"}}},
    }, id="missing-content-schema"),
    pytest.param({"name": "delay", "in": "query", "schema": {"type": "integer"}}, id="parameter"),
    pytest.param({"$ref": "#/components/headers/Missing"}, id="missing-target"),
    pytest.param({"$ref": "#/components/responses/Wait/headers/Retry-After"}, id="cycle"),
    pytest.param({"$ref": "headers.yaml#/Delay"}, id="external"),
])
def test_429_reference_requires_a_retry_after_header_object(tmp_path: Path, header: object) -> None:
    paths = {"/moss": {"get": {"responses": {429: {"$ref": "#/components/responses/Wait"}}}}}
    target = {"description": "rate limited", "headers": {"Retry-After": header}}
    _write_openapi(tmp_path / "openapi.yaml", paths, {"Wait": target})

    _assert_missing_retry_after(tmp_path)


def test_429_response_can_reference_a_shared_retry_after_header(tmp_path: Path) -> None:
    paths = {"/moss": {"get": {"responses": {429: {"$ref": "#/components/responses/Wait"}}}}}
    header = {"$ref": "#/components/responses/Rest/headers/Retry-After"}
    target = {"description": "rate limited", "headers": {"Retry-After": header}}
    _write_openapi(tmp_path / "openapi.yaml", paths, {"Wait": target, "Rest": _retry_response()})

    result = _rate_limit(run_static_checks(tmp_path))

    assert result.status == "pass"
    assert result.severity == "info"


@pytest.mark.parametrize("spec, header", [
    pytest.param({"swagger": "2.0"}, {"type": "integer"}, id="swagger-type"),
    pytest.param({"openapi": "3.0.3"}, {"content": {"text/plain": {}}}, id="content"),
    pytest.param({"openapi": "3.1.0"}, {"schema": True}, id="boolean-schema"),
    pytest.param(
        {"openapi": "3.1.0", "components": {"schemas": {"Delay": False}}},
        {"schema": {"$ref": "#/components/schemas/Delay"}},
        id="referenced-boolean-schema",
    ),
    pytest.param(
        {
            "openapi": "3.0.3",
            "components": {
                "schemas": {
                    "Delay": {"$ref": "#/components/schemas/Seconds"},
                    "Seconds": {"type": "integer"},
                },
            },
        },
        {"content": {"text/plain": {"schema": {"$ref": "#/components/schemas/Delay"}}}},
        id="content-schema-chain",
    ),
])
def test_inline_retry_after_header_shapes(tmp_path: Path, spec: dict, header: dict) -> None:
    response = {"description": "rate limited", "headers": {"Retry-After": header}}
    _write_yaml(
        tmp_path / "openapi.yaml",
        {
            **spec,
            "info": {"title": "Garden API", "version": "1"},
            "paths": {"/buds": {"get": {"responses": {"429": response}}}},
        },
    )

    result = _rate_limit(run_static_checks(tmp_path))

    assert result.status == "pass"
    assert result.severity == "info"
