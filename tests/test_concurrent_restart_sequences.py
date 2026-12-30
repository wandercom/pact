"""Seeded run-state sequences with a forced restart during update_state."""

from __future__ import annotations

import multiprocessing as mp
import random
from pathlib import Path

import pytest

from pact.project import ProjectManager
from pact.schemas import RunState


@pytest.fixture
def tmp_project(tmp_path: Path) -> ProjectManager:
    pm = ProjectManager(tmp_path / "test-project")
    pm.init()
    return pm


def _worker_update(project_dir, initial, loaded, restarting, saved, finished):
    pm = ProjectManager(project_dir)
    mutated = False

    def pause_old_run(state: RunState):
        nonlocal mutated
        assert state == initial
        loaded.set()
        assert restarting.wait(5)
        # A serialized clear cannot finish until this callback returns.
        # Otherwise hold the old snapshot until the new run is on disk.
        saved.wait(0.5)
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


def _worker_restart(project_dir, fresh, loaded, restarting, saved, finished):
    pm = ProjectManager(project_dir)
    assert loaded.wait(5)
    restarting.set()
    pm.clear_state()
    pm.save_state(fresh)
    pm.append_audit("restart", fresh.id)
    saved.set()
    assert finished.wait(5)

    # Exercise both locks again under the parent's join deadline.
    assert pm.update_state(lambda state: None) == fresh
    pm.append_audit("verified", fresh.id)


def _overlap(pm, initial, fresh):
    ctx = mp.get_context("spawn")
    events = tuple(ctx.Event() for _ in range(4))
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
                _overlap(pm, expected, fresh)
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
