"""Offline Arbiter decisions must reach the scheduler's human review pause."""

from __future__ import annotations

import asyncio
import json
from http.client import HTTPMessage, responses
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from pact.arbiter import register_with_arbiter
from tests.test_approval_user_model import _scheduler
from tests.test_project import tmp_project as tmp_project

ENDPOINT = "https://arbiter.invalid"


def _response(payload, status):
    body = BytesIO(json.dumps(payload).encode())
    if status == 200:
        return patch("pact.arbiter.urlopen", return_value=body)

    headers = HTTPMessage()
    headers["Content-Type"] = "application/json"
    error = HTTPError(f"{ENDPOINT}/register", status, responses[status], headers, body)
    return patch("pact.arbiter.urlopen", side_effect=error)


def _register(payload, status=200):
    with _response(payload, status):
        return asyncio.run(register_with_arbiter(ENDPOINT, {}))


def _assert_paused(pm, payload, status=200):
    scheduler = _scheduler(pm)
    scheduler.project_config.arbiter_endpoint = ENDPOINT
    state = pm.create_run()
    state.phase = "arbiter"
    pm.save_state(state)

    with _response(payload, status):
        result = asyncio.run(scheduler.run_once())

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


def test_http_403_preserves_review_reason(tmp_project):
    payload = {"HUMAN_GATE": "required", "reason": "missing approval"}
    _assert_paused(tmp_project, payload, status=403)


def test_http_403_without_an_explicit_gate_does_not_require_review():
    response = _register({"reason": "missing approval"}, status=403)
    assert not response.human_gate_required
