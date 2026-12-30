"""Seeded run-state sequences with a forced restart during update_state."""

from __future__ import annotations

import fcntl
import multiprocessing as mp
import os
import random
import signal
from pathlib import Path
from unittest.mock import patch

import pytest

from pact.project import ProjectManager
from pact.schemas import RunState


@pytest.fixture
def tmp_project(tmp_path: Path) -> ProjectManager:
    pm = ProjectManager(tmp_path / "test-project")
    pm.init()
    return pm


def _worker_update(project_dir, initial, loaded, resume, finished):
    pm = ProjectManager(project_dir)
    mutated = False

    def pause_old_run(state: RunState):
        nonlocal mutated
        assert state == initial
        loaded.set()
        assert resume.wait(5)
        state.pause("old update")
        mutated = True

    try:
        result = pm.update_state(pause_old_run)
    except Exception:
        # Rejecting a stale commit is allowed, but setup and callback
        # failures must still fail the worker.
        if not mutated:
            raise
    else:
        initial.pause("old update")
        assert result == initial
    finished.set()


def _clear_with_probe(pm, name, resume):
    # Probe the actual acquisition, without taking a lock on behalf of clear.
    target = pm._lock_file(name).stat()
    flock = fcntl.flock

    def probe(fd, operation):
        if operation == fcntl.LOCK_EX and os.path.samestat(os.fstat(fd), target):
            try:
                return flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                resume.set()
        return flock(fd, operation)

    with patch.object(fcntl, "flock", probe):
        pm.clear_state()


def _worker_restart(project_dir, fresh, loaded, resume, finished):
    pm = ProjectManager(project_dir)
    assert loaded.wait(5)
    _clear_with_probe(pm, "state", resume)
    pm.save_state(fresh)
    pm.append_audit("restart", fresh.id)
    resume.set()
    assert finished.wait(5)

    # Exercise both locks again under the parent's join deadline.
    assert pm.update_state(lambda state: None) == fresh
    pm.append_audit("verified", fresh.id)


def _overlap(pm, initial, fresh):
    ctx = mp.get_context("spawn")
    events = tuple(ctx.Event() for _ in range(3))
    workers = [
        ctx.Process(target=_worker_update, args=(pm.project_dir, initial, *events)),
        ctx.Process(target=_worker_restart, args=(pm.project_dir, fresh, *events)),
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=8)
            assert not worker.is_alive(), "restart sequence timed out"
        actual = pm.load_state()
        assert actual.id == fresh.id
        assert actual == fresh
        for worker in workers:
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=2)
            worker.close()


@pytest.mark.parametrize("seed", range(10))
def test_concurrent_restart_sequence(seed, tmp_project):
    rng = random.Random(seed)
    pm = tmp_project
    expected = pm.create_run()
    pm.save_state(expected)
    audit = []
    overlapped = False

    for step in range(50):
        action = rng.choices(
            ["update", "audit", "reload", "restart"],
            weights=[40, 30, 15, 15],
        )[0]
        if action == "update":
            tokens = rng.randint(1, 100)
            expected.record_tokens(tokens, 1, 0.25)
            assert pm.update_state(lambda state: state.record_tokens(tokens, 1, 0.25)) == expected
        elif action == "audit":
            detail = f"{expected.id}-{step}"
            pm.append_audit("progress", detail)
            audit.append(("progress", detail))
        elif action == "reload":
            pm = ProjectManager(pm.project_dir)
        else:
            fresh = pm.create_run()
            assert fresh.id != expected.id
            fresh.health_snapshot = {"seed": seed, "step": step}
            fresh.total_tokens = step + 1
            if not overlapped:
                pm.append_audit("old", expected.id)
                with pm._lock_file("state").open() as state, pm._lock_file("audit").open() as log:
                    _overlap(pm, expected, fresh)
                    assert os.path.samefile(pm._lock_file("state"), state.fileno())
                    assert os.path.samefile(pm._lock_file("audit"), log.fileno())
                overlapped = True
                audit = [("restart", fresh.id), ("verified", fresh.id)]
            else:
                pm.clear_state()
                pm.save_state(fresh)
                audit = []
            expected = fresh

        assert pm.load_state() == expected
        entries = pm.load_audit()
        assert [(entry["action"], entry["detail"]) for entry in entries] == audit
        assert all(entry["timestamp"] for entry in entries)

    assert overlapped


def _worker_clear(project_dir, writing, contended):
    assert writing.wait(5)
    _clear_with_probe(ProjectManager(project_dir), "audit", contended)


def test_restart_waits_for_audit_writer(tmp_project):
    pm = tmp_project
    ctx = mp.get_context("spawn")
    writing, contended = ctx.Event(), ctx.Event()
    worker = ctx.Process(target=_worker_clear, args=(pm.project_dir, writing, contended))
    flock = fcntl.flock

    def pause_writer(fd, operation):
        flock(fd, operation)
        if operation == fcntl.LOCK_EX:
            writing.set()
            assert contended.wait(5)

    worker.start()
    try:
        with patch.object(fcntl, "flock", pause_writer):
            pm.append_audit("old", "in progress")
        worker.join(timeout=5)
        assert worker.exitcode == 0
        assert pm.load_audit() == []
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=2)
        worker.close()


def test_restart_rejects_directory_swap(tmp_project):
    pm = tmp_project
    outside = pm.project_dir.parent / "outside"
    outside.mkdir()
    marker = outside / "keep"
    marker.write_text("untouched")
    flock = fcntl.flock

    def swap_on_lock(fd, operation):
        if operation == fcntl.LOCK_EX and not pm._pact_dir.is_symlink():
            pm._pact_dir.rename(pm.project_dir / "original")
            pm._pact_dir.symlink_to(outside, target_is_directory=True)
        flock(fd, operation)

    with patch.object(fcntl, "flock", swap_on_lock), pytest.raises(OSError):
        pm.clear_state()
    assert list(outside.iterdir()) == [marker]
    assert marker.read_text() == "untouched"


def _worker_clear_twice(project_dir):
    pm = ProjectManager(project_dir)
    for _ in range(2):
        signal.alarm(1)
        pm.clear_state()
        signal.alarm(0)
        assert not pm.has_state()
        assert pm.load_audit() == []


@pytest.mark.parametrize("hardlinked", [False, True])
def test_restart_with_lock_files(tmp_project, hardlinked):
    pm = tmp_project
    initial = pm.create_run()
    pm.save_state(initial)
    if hardlinked:
        os.link(pm._lock_file("state"), pm._lock_file("audit"))
    pm.append_audit("old", initial.id)
    assert pm._lock_file("state").samefile(pm._lock_file("audit")) == hardlinked

    worker = mp.get_context("spawn").Process(target=_worker_clear_twice, args=(pm.project_dir,))
    worker.start()
    try:
        worker.join(timeout=5)
        assert worker.exitcode != -signal.SIGALRM, "clear_state exceeded one second"
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=2)
        worker.close()

    fresh = pm.create_run()
    pm.save_state(fresh)
    pm.append_audit("restart", fresh.id)
    assert pm.load_state() == fresh
    assert [(e["action"], e["detail"]) for e in pm.load_audit()] == [("restart", fresh.id)]


def _worker_audited_restart(project_dir):
    pm = ProjectManager(project_dir)

    def record(state):
        pm.append_audit("update", state.id)
        state.total_tokens += 1

    signal.alarm(2)
    pm.clear_state()
    if pm._lock_file("audit").exists():
        assert pm._lock_file("audit").read_bytes() == b""
    fresh = pm.create_run()
    fresh.id = "fresh"
    pm.save_state(fresh)
    result = pm.update_state(record)
    signal.alarm(0)
    fresh.total_tokens = 1
    assert result == fresh == pm.load_state()


@pytest.mark.parametrize("layout", ["separate", "linked", "fifo", "data", "uppercase"])
def test_audited_update_after_restart(tmp_project, layout):
    pm = tmp_project
    old = pm.create_run()
    old.id = "old"
    pm.save_state(old)
    state = pm._lock_file("state")
    audit = pm._lock_file("audit")
    if layout == "linked":
        os.link(state, audit)
    elif layout == "data":
        os.link(pm.state_path, audit)
    elif layout == "uppercase":
        state.rename(state.with_name(".STATE.LOCK"))
    pm.append_audit("old", old.id)
    if layout == "fifo":
        audit.unlink()
        os.mkfifo(audit)

    worker = mp.get_context("spawn").Process(target=_worker_audited_restart, args=(pm.project_dir,))
    with state.open("a") as original:
        worker.start()
        try:
            worker.join(timeout=5)
            assert worker.exitcode != -signal.SIGALRM, "restart or audited update blocked"
            assert worker.exitcode == 0
            assert os.path.samefile(state, original.fileno())
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=2)
            worker.close()
    assert [(e["action"], e["detail"]) for e in pm.load_audit()] == [("update", "fresh")]
