"""Offline Arbiter decisions must reach the scheduler's human review pause."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPMessage, responses
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from pact import arbiter
from pact.arbiter import register_with_arbiter
from pact.project import ProjectManager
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


def _arbiter_scheduler(pm, endpoint=ENDPOINT):
    scheduler = _scheduler(pm)
    scheduler.project_config.arbiter_endpoint = endpoint
    state = pm.create_run()
    state.phase = "arbiter"
    pm.save_state(state)
    return scheduler


def _run_arbiter(pm, payload, status):
    scheduler = _arbiter_scheduler(pm)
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


@pytest.mark.parametrize("workers", [1, 2])
def test_pine_409_read_is_not_queued_behind_reed(tmp_path, workers):
    def scheduler(name):
        pm = ProjectManager(tmp_path / name)
        pm.init()
        return _arbiter_scheduler(pm, f"https://{name}.invalid")

    pine, reed = scheduler("pine"), scheduler("reed")
    payload = {"HUMAN_GATE": "required", "component": "pine"}
    release_reed = threading.Event()
    reed_run = None
    reads = []

    class Body(BytesIO):
        def read(self, size=-1):
            reads.append(release_reed.is_set())
            return super().read(size)

    class SharedPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            # If Pine queues behind Reed, let the queue drain without a timer.
            if workers == 1 and reed_run is not None:
                release_reed.set()
            return super().submit(fn, *args, **kwargs)

    pool = SharedPool(max_workers=workers)

    def offline(req, timeout):
        nonlocal reed_run
        if req.host == "pine.invalid":
            # Reed occupies the next worker before Pine can dispatch its read.
            reed_run = pool.submit(asyncio.run, reed.run_once())
            raise _http_error(409, Body(json.dumps(payload).encode()))
        assert req.host == "reed.invalid"
        release_reed.wait()
        return BytesIO(b"{}")

    async def run():
        asyncio.get_running_loop().set_default_executor(pool)
        try:
            return await pine.run_once()
        finally:
            release_reed.set()

    with patch("pact.arbiter.urlopen", offline):
        result = asyncio.run(run())

    assert reads == [False]
    saved = pine.project.load_state()
    assert result.status == saved.status == "paused"
    assert result.phase == saved.phase == "arbiter"
    assert result.arbiter_response == saved.arbiter_response == payload
    assert json.loads((tmp_path / "pine" / "arbiter_gate.json").read_text()) == payload
    assert reed_run is not None
    other, stored = reed_run.result(), reed.project.load_state()
    assert other.status == stored.status == "active"
    assert other.phase == stored.phase == "polish"
    assert other.arbiter_response == stored.arbiter_response == {}


@pytest.mark.parametrize("status", [200, 409])
@pytest.mark.parametrize("concurrent", [False, True], ids=["sequential", "concurrent"])
def test_unavailable_retry_preserves_human_pause(tmp_project, concurrent, status):
    scheduler = _arbiter_scheduler(tmp_project)
    payload = {"HUMAN_GATE": "required", "component": "pine"}

    async def run():
        first = asyncio.create_task(scheduler.run_once())
        if not concurrent:
            return await first, await scheduler.run_once()

        async def wait_for_pause(event):
            # phase_start follows load_state. Delay only the second request
            # until the first run has saved its pause.
            if event.kind == "phase_start" and asyncio.current_task() is not first:
                await first

        scheduler.event_bus.emit.side_effect = wait_for_pause
        return await asyncio.gather(first, scheduler.run_once())

    body = BytesIO(b'{"HUMAN_GATE":"required","component":"pine"}')
    replies = [body if status == 200 else _http_error(status, body), URLError("unavailable")]
    with patch("pact.arbiter.urlopen", side_effect=replies):
        first, second = asyncio.run(run())

    saved = tmp_project.load_state()
    assert first.status == "paused"
    assert first.phase == "arbiter"
    assert first.arbiter_response == payload
    assert second.status == saved.status == "paused"
    assert second.phase == saved.phase == "polish"
    assert second.pause_reason == saved.pause_reason == first.pause_reason
    assert second.arbiter_response == saved.arbiter_response == {
        "error": "<urlopen error unavailable>",
    }
    assert json.loads((tmp_project.project_dir / "arbiter_gate.json").read_text()) == payload


@pytest.mark.parametrize("status", [200, 403])
@pytest.mark.parametrize("payload", [{}, {"HUMAN_GATE": "REQUIRED"}])
def test_concurrent_runs_register_only_once_without_a_gate(tmp_project, payload, status):
    scheduler = _arbiter_scheduler(tmp_project)

    async def run():
        return await asyncio.gather(scheduler.run_once(), scheduler.run_once())

    with _response(payload, status) as post:
        first, second = asyncio.run(run())

    post.assert_called_once()
    saved = tmp_project.load_state()
    assert first.phase == "polish"
    assert second.phase == saved.phase == "retrospective"
    assert first.status == second.status == saved.status == "active"
    expected = payload if status == 200 else {"error": "HTTP Error 403: Forbidden"}
    assert first.arbiter_response == expected
    assert second.arbiter_response == saved.arbiter_response == expected
    assert not (tmp_project.project_dir / "arbiter_gate.json").exists()


def test_reader_start_failure_preserves_http_error(tmp_project):
    scheduler = _arbiter_scheduler(tmp_project)
    body = BytesIO(b'{"reason":"missing approval"}')
    error = _http_error(403, body)
    failure = RuntimeError("can't start new thread")
    with (
        patch("pact.arbiter.urlopen", side_effect=error),
        patch.object(threading.Thread, "start", side_effect=failure),
    ):
        result = asyncio.run(scheduler.run_once())

    saved = tmp_project.load_state()
    assert result.status == saved.status == "active"
    assert result.phase == saved.phase == "polish"
    assert result.arbiter_response == saved.arbiter_response == {"error": str(error)}
    assert body.closed
    assert not (tmp_project.project_dir / "arbiter_gate.json").exists()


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


@pytest.mark.parametrize(
    "blocked_at", [None, "read", "close"], ids=["readable", "stalled", "closing"],
)
def test_stalled_error_body_falls_back_to_original_http_error(blocked_at):
    configured_timeout = arbiter._ERROR_BODY_TIMEOUT
    assert 0 < configured_timeout < float("inf")
    caller = threading.current_thread()
    ready = threading.Event()
    release = threading.Event()
    reads = []
    waits = []

    def block():
        assert threading.current_thread() is not caller
        ready.set()
        release.wait()

    class Body(BytesIO):
        def read(self, size=-1):
            reads.append(size)
            if blocked_at == "read":
                block()
                raise TimeoutError("body read stalled")
            return super().read(size)

        def close(self):
            if blocked_at == "close":
                block()
            super().close()

    class Reader(threading.Thread):
        def run(self):
            try:
                super().run()
            finally:
                ready.set()

        def join(self, timeout=None):
            # Observe either a blocked stream or a completed read without a clock.
            ready.wait()
            if body.closed:
                super().join()
            waits.append((self, timeout, self.is_alive()))

    body = Body(b"" if blocked_at == "read" else b'{"HUMAN_GATE":"required"}')
    error = _http_error(409, body)
    try:
        with (
            patch("pact.arbiter.urlopen", side_effect=error),
            patch("pact.arbiter.Thread", Reader),
        ):
            response = asyncio.run(register_with_arbiter(ENDPOINT, {}))
    finally:
        release.set()
        for reader, _, _ in waits:
            threading.Thread.join(reader)

    assert reads == [arbiter._MAX_ERROR_BODY_BYTES + 1]
    assert len(waits) == 1
    reader, timeout, pending = waits[0]
    assert timeout == configured_timeout
    assert pending is (blocked_at is not None)
    assert reader.daemon
    assert body.closed

    if blocked_at != "read":
        assert response.human_gate_required
        assert response.raw == {"HUMAN_GATE": "required"}
        return

    assert not response.human_gate_required
    assert response.raw == {"error": str(error)}
