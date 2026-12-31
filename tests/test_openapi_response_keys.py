"""Every YAML 429 response must document Retry-After, regardless of key type."""

from __future__ import annotations

from pathlib import Path

import pytest

from pact.production_static import run_static_checks
from pact.schemas_production import StaticCheckResult
from tests.test_production import _write_yaml
from tests.test_production_static import _result


_WITH_RETRY_AFTER = {
    "description": "rate limited",
    "headers": {"Retry-After": {"schema": {"type": "integer"}}},
}
_WITH_LOWERCASE_RETRY_AFTER = {
    "description": "wait",
    "headers": {"retry-after": {"schema": {"type": "integer"}}},
}
_WITHOUT_RETRY_AFTER = {"description": "rate limited"}


def _rate_limit_result(
    root: Path,
    paths: dict,
    filename: str = "openapi.yaml",
    *,
    version: str = "3.0.3",
) -> StaticCheckResult:
    spec = {
        "openapi": version,
        "info": {"title": "API", "version": "1"},
        "paths": paths,
    }
    _write_yaml(root / filename, spec)

    results = run_static_checks(root)

    assert _result(results, "static.openapi_valid").status == "pass"
    errors = _result(results, "static.openapi_error_responses")
    assert isinstance(errors, StaticCheckResult)
    assert errors.status == "pass"
    assert errors.evidence == [filename]
    (result,) = [r for r in results if r.check_id == "static.openapi_rate_limit_shape"]
    assert isinstance(result, StaticCheckResult)
    assert result.evidence == [filename]
    return result


def _assert_missing_retry_after(result: StaticCheckResult) -> None:
    assert result.status == "fail"
    assert result.severity == "warning"
    assert "Retry-After" in result.reason


def test_unquoted_429_with_retry_after(tmp_path: Path) -> None:
    responses = {200: {"description": "ok"}, 429: _WITH_RETRY_AFTER}
    paths = {"/seeds": {"get": {"responses": responses}}}

    result = _rate_limit_result(tmp_path, paths)

    assert result.status == "pass"


def test_unquoted_429_without_headers(tmp_path: Path) -> None:
    paths = {"/pots": {"post": {"responses": {429: _WITHOUT_RETRY_AFTER}}}}

    result = _rate_limit_result(tmp_path, paths, "openapi.yml")

    _assert_missing_retry_after(result)


def test_unquoted_429_with_null_headers(tmp_path: Path) -> None:
    response = {"description": "rate limited", "headers": None}
    paths = {"/leaves": {"get": {"responses": {429: response}}}}

    result = _rate_limit_result(tmp_path, paths)

    _assert_missing_retry_after(result)


def test_unquoted_429_with_header_list_keeps_relative_evidence(tmp_path: Path) -> None:
    (tmp_path / "api").mkdir()
    response = {"description": "rate limited", "headers": ["Retry-After"]}
    paths = {"/leaves": {"get": {"responses": {429: response}}}}

    result = _rate_limit_result(tmp_path, paths, "api/openapi.yaml")

    _assert_missing_retry_after(result)


@pytest.mark.parametrize(
    "order",
    [("/north", "/south"), ("/south", "/north")],
    ids=["north-first", "south-first"],
)
def test_missing_retry_after_fails_in_either_path_order(
    tmp_path: Path,
    order: tuple[str, str],
) -> None:
    paths = {
        "/north": {"get": {"responses": {"429": _WITH_RETRY_AFTER}}},
        "/south": {"get": {"responses": {429: _WITHOUT_RETRY_AFTER}}},
    }

    result = _rate_limit_result(tmp_path, {path: paths[path] for path in order})

    _assert_missing_retry_after(result)


@pytest.mark.parametrize(
    "responses",
    [
        {429: _WITHOUT_RETRY_AFTER, "429": _WITH_RETRY_AFTER},
        {"429": _WITH_RETRY_AFTER, 429: _WITHOUT_RETRY_AFTER},
        {429: _WITH_RETRY_AFTER, "429": _WITHOUT_RETRY_AFTER},
    ],
    ids=["numeric-first", "numeric-last", "quoted-missing-header"],
)
def test_both_429_keys_in_one_response_map_are_checked(
    tmp_path: Path,
    responses: dict,
) -> None:
    paths = {"/seeds": {"get": {"responses": responses}}}

    result = _rate_limit_result(tmp_path, paths)

    _assert_missing_retry_after(result)


def test_mixed_429_keys_accept_lowercase_retry_after(tmp_path: Path) -> None:
    (tmp_path / "openapi.yaml").write_text(
        "{openapi: 3.0.3, info: {title: Seeds, version: '1'}, security: [{}], "
        "paths: {/seeds: {get: {responses: {"
        "429: {description: limited, headers: "
        "{retry-after: {schema: {type: integer}}}}, "
        "'429': {description: limited, headers: "
        "{Retry-After: {schema: {type: integer}}}}}}}}}"
    )

    result = _result(run_static_checks(tmp_path), "static.openapi_rate_limit_shape")

    assert isinstance(result, StaticCheckResult)
    assert result.status == "pass"
    assert result.severity == "info"
    assert result.evidence == ["openapi.yaml"]


def test_similar_header_does_not_count_as_retry_after(tmp_path: Path) -> None:
    response = {
        "description": "rate limited",
        "headers": {None: {}, 42: {}, "X-Retry-After": {"schema": {"type": "integer"}}},
    }
    paths = {"/seeds": {"get": {"responses": {"429": response}}}}

    result = _rate_limit_result(tmp_path, paths)

    _assert_missing_retry_after(result)


def test_quoted_429_accepts_mixed_case_retry_after(tmp_path: Path) -> None:
    response = {
        "description": "rate limited",
        "headers": {None: {}, 42: {}, "rEtRy-AfTeR": {"schema": {"type": "integer"}}},
    }
    paths = {"/seeds": {"get": {"responses": {"429": response}}}}

    result = _rate_limit_result(tmp_path, paths)

    assert result.status == "pass"


@pytest.mark.parametrize("method", ["post", "trace", "TrAcE"])
def test_missing_retry_after_on_second_operation(tmp_path: Path, method: str) -> None:
    (tmp_path / "openapi.yaml").write_text(
        "{openapi: 3.0.3, info: {title: Seeds, version: '1'}, security: [{}], "
        "paths: {/north: {get: {responses: {'429': {description: limited, headers: "
        "{retry-after: {schema: {type: integer}}}}}}}, /south: {"
        f"{method}: "
        "{responses: {429: {description: limited}}}}}}"
    )

    results = run_static_checks(tmp_path)

    assert _result(results, "static.openapi_error_responses").status == "pass"
    result = _result(results, "static.openapi_rate_limit_shape")
    assert isinstance(result, StaticCheckResult)
    assert result.evidence == ["openapi.yaml"]
    _assert_missing_retry_after(result)


@pytest.mark.parametrize("key", ["x-trace", None, 42])
def test_documented_429_on_trace_ignores_non_method_keys(
    tmp_path: Path,
    key: str | int | None,
) -> None:
    paths = {
        "/south": {
            "trace": {"responses": {429: _WITH_RETRY_AFTER}},
            key: {"responses": {429: _WITHOUT_RETRY_AFTER}},
        },
    }

    result = _rate_limit_result(tmp_path, paths)

    assert result.status == "pass"


@pytest.mark.parametrize(
    ("path", "expected"),
    [("/x-template", "fail"), ("x-template", "pass")],
)
def test_trace_route_and_paths_extension_are_distinct(
    tmp_path: Path,
    path: str,
    expected: str,
) -> None:
    paths = {
        "/north": {"get": {"responses": {"429": _WITH_RETRY_AFTER}}},
        path: {"trace": {"responses": {"429": _WITHOUT_RETRY_AFTER}}},
    }

    result = _rate_limit_result(tmp_path, paths)

    assert result.status == expected


@pytest.mark.parametrize("method", ["query", "QuErY", "post"])
def test_openapi_32_missing_retry_after_on_same_path(
    tmp_path: Path,
    method: str,
) -> None:
    (tmp_path / "openapi.yaml").write_text(
        "{openapi: 3.2.0, info: {title: Garden, version: '1'}, security: [{}], "
        "paths: {/seeds: {get: {responses: {'429': {description: wait, headers: "
        "{retry-after: {schema: {type: integer}}}}}}, "
        f"{method}: "
        "{responses: {'429': {description: wait}}}}}}"
    )

    results = run_static_checks(tmp_path)

    assert _result(results, "static.openapi_error_responses").status == "pass"
    result = _result(results, "static.openapi_rate_limit_shape")
    assert isinstance(result, StaticCheckResult)
    assert result.evidence == ["openapi.yaml"]
    _assert_missing_retry_after(result)


@pytest.mark.parametrize(
    "response",
    [_WITH_RETRY_AFTER, _WITH_LOWERCASE_RETRY_AFTER],
    ids=["canonical", "lowercase"],
)
def test_openapi_32_documented_query_ignores_extension(
    tmp_path: Path,
    response: dict,
) -> None:
    methods = {
        "get": {"responses": {"429": response}},
        "query": {"responses": {429: _WITH_RETRY_AFTER}},
        "x-query": {"responses": {"429": _WITHOUT_RETRY_AFTER}},
    }

    result = _rate_limit_result(tmp_path, {"/seeds": methods}, version="3.2.0")

    assert result.status == "pass"
    assert result.severity == "info"
    assert result.evidence == ["openapi.yaml"]


@pytest.mark.parametrize(
    ("method", "code"),
    [("PROPFIND", "429"), ("PROPFIND", 429), ("M-SEARCH", 429)],
    ids=["quoted", "numeric", "hyphenated"],
)
def test_openapi_32_checks_each_additional_operation(
    tmp_path: Path,
    method: str,
    code: str | int,
) -> None:
    methods = {
        "get": {"responses": {"429": _WITH_LOWERCASE_RETRY_AFTER}},
        "additionalOperations": {
            "COPY": {"responses": {"429": _WITH_RETRY_AFTER}},
            method: {"responses": {code: _WITHOUT_RETRY_AFTER}},
        },
    }

    result = _rate_limit_result(tmp_path, {"/seeds": methods}, version="3.2.0")

    assert result.evidence == ["openapi.yaml"]
    _assert_missing_retry_after(result)


def test_openapi_32_documented_additional_operation_only(tmp_path: Path) -> None:
    additional = {
        "PROPFIND": {"responses": {429: _WITH_RETRY_AFTER}},
        "MOVE": None,
        None: {"responses": {429: _WITHOUT_RETRY_AFTER}},
        "": {"responses": {429: _WITHOUT_RETRY_AFTER}},
    }
    methods = {"additionalOperations": additional}

    result = _rate_limit_result(tmp_path, {"/seeds": methods}, version="3.2.0")

    assert result.status == "pass"


@pytest.mark.parametrize("name", ["GET /seeds", "COPY ", "plant/id"])
def test_openapi_32_ignores_invalid_method_name(tmp_path: Path, name: str) -> None:
    methods = {
        "get": {"responses": {"429": _WITH_RETRY_AFTER}},
        "additionalOperations": {name: {"responses": {"429": _WITHOUT_RETRY_AFTER}}},
    }

    result = _rate_limit_result(tmp_path, {"/seeds": methods}, version="3.2.0")

    assert result.status == "pass"
