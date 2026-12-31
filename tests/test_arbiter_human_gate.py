"""Offline Arbiter decisions must reach the scheduler's human review pause."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from http.client import HTTPMessage, responses
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from pact import arbiter
from pact.arbiter import register_with_arbiter
from tests.test_approval_user_model import _scheduler
from tests.test_project import tmp_project as tmp_project

ENDPOINT = "https://arbiter.invalid"


def _http_error(status, body):
    headers = HTTPMessage()
    headers["Content-Type"] = "application/json"
    return HTTPError(f"{ENDPOINT}/register", status, responses[status], headers, body)


def _response(payload, status):
    body = BytesIO(json.dumps(payload).encode())
    if status == 200:
        return patch("pact.arbiter.urlopen", return_value=body)
    return patch("pact.arbiter.urlopen", side_effect=_http_error(status, body))


def _register(payload, status=200):
    with _response(payload, status):
        return asyncio.run(register_with_arbiter(ENDPOINT, {}))


def _run_arbiter(pm, payload, status):
    scheduler = _scheduler(pm)
    scheduler.project_config.arbiter_endpoint = ENDPOINT
    state = pm.create_run()
    state.phase = "arbiter"
    pm.save_state(state)

    with _response(payload, status):
        return asyncio.run(scheduler.run_once())


def _assert_paused(pm, payload, status=200):
    result = _run_arbiter(pm, payload, status)
    saved = pm.load_state()
    assert result.status == saved.status == "paused", result.pause_reason
    assert result.phase == saved.phase == "arbiter"
    assert result.arbiter_response == saved.arbiter_response == payload
    assert json.loads((pm.project_dir / "arbiter_gate.json").read_text()) == payload


@pytest.mark.parametrize("status", [200, 409])
def test_null_blast_radius_preserves_required_gate(tmp_project, status):
    payload = {
        "HUMAN_GATE": "required",
        "blast_radius": None,
        "soak_requirements": {"component": "reed"},
    }
    _assert_paused(tmp_project, payload, status)
    response = _register(payload, status)
    assert response.blast_radius == {}
    assert response.soak_requirements == {"component": "reed"}


def test_null_soak_requirements_preserve_trust_summary(tmp_project):
    payload = {
        "HUMAN_GATE": "required",
        "soak_requirements": None,
        "trust_summary": {"component": "reed"},
    }
    _assert_paused(tmp_project, payload)
    response = _register(payload)
    assert response.soak_requirements == {}
    assert response.trust_summary == {"component": "reed"}


def test_pending_trust_summary_preserves_blast_radius(tmp_project):
    payload = {
        "HUMAN_GATE": "required",
        "trust_summary": "pending",
        "blast_radius": {"components": 3},
    }
    _assert_paused(tmp_project, payload)
    response = _register(payload)
    assert response.trust_summary == {}
    assert response.blast_radius == {"components": 3}


def test_http_409_pauses_for_pine(tmp_project):
    payload = {"HUMAN_GATE": "required", "component": "pine"}
    _assert_paused(tmp_project, payload, status=409)


def test_http_403_preserves_review_reason(tmp_project, caplog):
    payload = {"HUMAN_GATE": "required", "reason": "missing approval"}
    _assert_paused(tmp_project, payload, status=403)
    assert not any(
        record.name == "pact.arbiter" and record.levelno >= logging.ERROR
        for record in caplog.records
    )


def test_http_403_without_an_explicit_gate_does_not_require_review(tmp_project, caplog):
    payload = {"reason": "missing approval"}
    response = _register(payload, status=403)
    assert not response.human_gate_required
    assert response.raw == {"error": "HTTP Error 403: Forbidden"}
    assert any(
        record.name == "pact.arbiter" and record.levelno == logging.ERROR
        and response.raw["error"] in record.getMessage()
        for record in caplog.records
    )

    result = _run_arbiter(tmp_project, payload, status=403)
    saved = tmp_project.load_state()
    assert result.status == saved.status == "active"
    assert result.phase == saved.phase == "polish"
    assert result.arbiter_response == saved.arbiter_response == response.raw
    assert not (tmp_project.project_dir / "arbiter_gate.json").exists()


@pytest.mark.parametrize("extra", [0, 1])
def test_http_error_read_is_bounded_and_off_the_event_loop(extra):
    reads = []

    class Body(BytesIO):
        def read(self, size=-1):
            reads.append((threading.get_ident(), size))
            return super().read(size)

    limit = arbiter._MAX_ERROR_BODY_BYTES
    payload = {"HUMAN_GATE": "required", "component": "pine"}
    body = Body(json.dumps(payload).encode().ljust(limit + extra))
    error = _http_error(409, body)
    with patch("pact.arbiter.urlopen", side_effect=error):
        response = asyncio.run(register_with_arbiter(ENDPOINT, {}))

    assert reads
    for thread, size in reads:
        assert thread != threading.get_ident()
        assert 0 < size <= limit + 1
    assert body.closed
    if extra:
        assert not response.human_gate_required
        assert response.raw == {"error": str(error)}
    else:
        assert response.human_gate_required
        assert response.raw == payload


@pytest.mark.parametrize("stalled", [False, True], ids=["readable", "stalled"])
def test_stalled_error_body_falls_back_to_original_http_error(stalled):
    configured_timeout = arbiter._ERROR_BODY_TIMEOUT
    assert 0 < configured_timeout < float("inf")
    error = _http_error(409, BytesIO(b'{"HUMAN_GATE":"required"}'))

    async def register():
        # Zero cancels at the next event loop turn. None lets the same read finish.
        deadline = asyncio.timeout(0 if stalled else None)
        with patch("pact.arbiter.asyncio.timeout", return_value=deadline) as timeout:
            response = await register_with_arbiter(ENDPOINT, {})
        timeout.assert_called_once_with(configured_timeout)
        assert deadline.expired() is stalled
        return response

    with patch("pact.arbiter.urlopen", side_effect=error):
        response = asyncio.run(register())

    if not stalled:
        assert response.human_gate_required
        assert response.raw == {"HUMAN_GATE": "required"}
        return

    assert not response.human_gate_required
    assert response.raw == {"error": str(error)}
