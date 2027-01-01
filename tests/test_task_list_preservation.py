"""Task list consistency across completions, regeneration and exports."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from pact.cli import cmd_build, cmd_export_tasks, cmd_tasks
from pact.config import GlobalConfig
from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract, ContractTestSuite, DecompositionNode, DecompositionTree, TestResults,
)
from pact.schemas_tasks import TaskList

ODDS = {
    "complete": 22, "repeat": 8, "bad-id": 6, "list": 8, "json": 7,
    "phase": 6, "component": 6, "bad-phase": 4, "export": 9,
    "interrupt": 4, "regenerate": 12, "reorder": 5, "overlap": 3,
}
Action = tuple[str, str]
Key = tuple[str, str, str, str]


def key(row: dict) -> Key:
    return row["phase"], row["component_id"], row["category"], row["description"]


def tree(leaves: list[str]) -> DecompositionTree:
    nodes = {
        "root": DecompositionNode(
            component_id="root", name="Root", description="Root", children=leaves,
        ),
    }
    for leaf in leaves:
        nodes[leaf] = DecompositionNode(
            component_id=leaf, name=leaf.title(), description=leaf, parent_id="root", depth=1,
        )
    return DecompositionTree(root_id="root", nodes=nodes)


def boxes(text: str) -> list[tuple[str, str]]:
    return re.findall(r"^\s*-? \[([ x])\] (T\d+) ", text, re.MULTILINE)


def expected_boxes(rows: list[dict]) -> list[tuple[str, str]]:
    return [("x" if t["status"] == "completed" else " ", t["id"]) for t in rows]


class Trial:
    def __init__(self, path: Path):
        self.pm = ProjectManager(path / "sample")
        self.pm.init()
        self.pm.save_state(self.pm.create_run())
        self.leaves = ["input", "output"]
        self.pm.save_tree(tree(self.leaves))
        self.done: set[Key] = set()
        self.rows = json.loads(self.command(json_output=True))
        self.keys = {key(t) for t in self.rows}
        assert len(self.keys) == len(self.rows) == 19
        self.check()

    def command(self, export=False, **options) -> str:
        args = argparse.Namespace(
            project_dir=str(self.pm.project_dir), regenerate=False, json_output=False,
            phase=None, component=None, complete=None,
        )
        vars(args).update(options)
        with redirect_stdout(io.StringIO()) as output:
            (cmd_export_tasks if export else cmd_tasks)(args)
        return output.getvalue()

    def check(self) -> None:
        raw = json.loads(self.pm.tasks_json_path.read_text())
        loaded = self.pm.load_task_list()
        assert isinstance(loaded, TaskList)
        assert loaded.model_dump(mode="json") == raw
        assert raw["project_id"] == "sample"
        assert raw["tasks"] == self.rows
        assert len(self.rows) == len(self.keys) == len({key(t) for t in self.rows})
        assert {key(t) for t in self.rows} == self.keys
        ready = []
        ids = {t["id"] for t in self.rows if key(t) in self.done}
        for i, row in enumerate(self.rows, 1):
            assert row["id"] == f"T{i:03d}"
            assert row["status"] == ("completed" if key(row) in self.done else "pending")
            if key(row) not in self.done and ids.issuperset(row["depends_on"]):
                ready.append(row["id"])
        assert [t.id for t in loaded.ready_tasks()] == ready
        assert loaded.completed == len(self.done)
        md = self.pm.tasks_md_path.read_text()
        n = len(self.done)
        header = [
            "# TASKS — sample", f"Progress: {n}/19 completed ({n / 19:.0%})",
        ]
        assert (md.splitlines()[:2], boxes(md)) == (header, expected_boxes(self.rows))

    def choose(self, rng: random.Random) -> Action:
        name = rng.choices(list(ODDS), weights=list(ODDS.values()))[0]
        if name in {"complete", "repeat", "overlap"}:
            pool = [t for t in self.rows if (key(t) in self.done) == (name == "repeat")]
            return name, rng.choice(pool or self.rows)["id"]
        if name in {"component", "phase"}:
            field = "component_id" if name == "component" else name
            return name, rng.choice([t[field] for t in self.rows if t[field]])
        return name, ""

    def complete(self, task_id: str) -> None:
        assert f"Marked {task_id} as completed" in self.command(complete=task_id)
        row = next(t for t in self.rows if t["id"] == task_id)
        row["status"] = "completed"
        self.done.add(key(row))

    def overlap(self, task_id: str) -> None:
        """Schedule a real completion between export's read and write."""
        write = Path.write_text
        paused = False

        def schedule(path, data, *args, **kwargs):
            nonlocal paused
            if path == self.pm.tasks_md_path and not paused:
                paused = True
                worker.submit(self.complete, task_id).result(timeout=5)
                self.check()
            return write(path, data, *args, **kwargs)

        with ThreadPoolExecutor(max_workers=1) as worker, patch.object(Path, "write_text", schedule):
            assert "Exported:" in self.command(export=True)
        assert paused
        self.check()

    def interrupt_and_retry(self) -> None:
        before = self.pm.tasks_json_path.read_bytes()
        self.pm.tasks_md_path.unlink()
        with patch.object(Path, "write_text", side_effect=InterruptedError):
            with pytest.raises(InterruptedError):
                self.command(export=True)
        assert self.pm.tasks_json_path.read_bytes() == before
        assert "Exported:" in self.command(export=True)
        assert self.pm.tasks_json_path.read_bytes() == before
        self.check()

    def step(self, action: Action) -> None:
        name, value = action
        before = self.pm.tasks_json_path.read_bytes()
        if name in {"complete", "repeat"}:
            self.complete(value)
            if name == "repeat":
                self.check()
                self.complete(value)
        elif name == "overlap":
            self.overlap(value)
        elif name in {"regenerate", "reorder"}:
            if name == "reorder":
                self.leaves.reverse()
                self.pm.save_tree(tree(self.leaves))
            self.rows = json.loads(self.command(regenerate=True, json_output=True))
            assert self.rows[2]["component_id"] == self.leaves[0]
            if self.done and all(t["status"] == "pending" for t in self.rows):
                # Forced regeneration may start a fresh list. Partial resets
                # and marks transferred to different work still fail check().
                self.done.clear()
        else:
            if name == "bad-id":
                assert "Task not found" in self.command(complete="T999")
            elif name == "bad-phase":
                assert "Unknown phase" in self.command(phase="bogus")
            elif name == "json":
                assert json.loads(self.command(json_output=True)) == self.rows
            elif name == "list":
                assert self.command().rstrip() == self.pm.tasks_md_path.read_text().rstrip()
            elif name in {"phase", "component"}:
                field = "component_id" if name == "component" else name
                rows = [t for t in self.rows if t[field] == value]
                out = self.command(**{name: value})
                assert boxes(out) == expected_boxes(rows)
                assert f"{len(rows)} task(s)" in out
            elif name == "export":
                self.pm.tasks_md_path.unlink()
                assert "Exported:" in self.command(export=True)
            elif name == "interrupt":
                self.interrupt_and_retry()
            else:
                raise ValueError(name)
            assert before == self.pm.tasks_json_path.read_bytes()
        self.check()


@pytest.fixture
def trial(tmp_path: Path) -> Trial:
    return Trial(tmp_path)


def test_repeated_completion_counts_once(trial: Trial):
    trial.complete("T017")
    trial.check()
    trial.step(("repeat", "T019"))
    trial.step(("export", ""))


def test_interrupted_export_retry(trial: Trial):
    trial.complete("T014")
    trial.complete("T019")
    trial.check()
    trial.interrupt_and_retry()


def test_unknown_task_preserves_progress(trial: Trial):
    trial.complete("T017")
    trial.step(("bad-id", ""))


def test_unknown_phase_preserves_progress(trial: Trial):
    trial.complete("T017")
    trial.step(("bad-phase", ""))


def test_completion_during_export(trial: Trial):
    trial.overlap("T019")


def test_seeded_task_commands(tmp_path: Path):
    start = time.monotonic()
    failures = []
    for seed in range(10):
        rng = random.Random(seed)
        run = Trial(tmp_path / str(seed))
        for draw in range(1, 51):
            action = run.choose(rng)
            try:
                run.step(action)
            except AssertionError as exc:
                if action[0] != "overlap":
                    exc.add_note(f"seed={seed}, draw={draw}, action={action}")
                    raise
                # Record the failure before restoring the export for later draws.
                failures.append((seed, draw, action, str(exc)))
                run.step(("export", ""))
    assert time.monotonic() - start < 30
    assert not failures


def test_export_during_completion_save(trial: Trial):
    before = trial.pm.tasks_json_path.read_bytes()
    write = Path.write_text
    paused = False

    def schedule(path, data, *args, **kwargs):
        nonlocal paused
        if path.name in {"tasks.json", "tasks.json.tmp"} and not paused:
            paused = True
            write(path, data[:len(data) // 2], *args, **kwargs)
            assert "Exported:" in trial.command(export=True)
            assert trial.pm.tasks_json_path.read_bytes() == before
            trial.check()
        return write(path, data, *args, **kwargs)

    with patch.object(Path, "write_text", schedule):
        trial.complete("T019")
    assert paused
    trial.check()


@pytest.mark.parametrize("overlap", [False, True])
def test_repeat_preserves_other_completion(trial: Trial, capsys, overlap: bool):
    trial.complete("T017")
    written = Event()
    repeating = Event()
    finished = Event()
    write = Path.write_text
    lock = ProjectManager._file_lock

    def schedule(path, data, *args, **kwargs):
        result = write(path, data, *args, **kwargs)
        if path.name == "tasks.json.tmp" and not written.is_set():
            written.set()
            assert repeating.wait(5)
        return result

    def before_lock(project, name, **kwargs):
        # Before the fix, the repeat has already read stale JSON at this point.
        if name == "tasks" and written.is_set():
            repeating.set()
            assert finished.wait(5)
        return lock(project, name, **kwargs)

    def complete(task_id):
        cmd_tasks(argparse.Namespace(project_dir=str(trial.pm.project_dir), complete=task_id))

    def repeat():
        assert written.wait(5)
        complete("T017")

    if overlap:
        with (
            ThreadPoolExecutor(max_workers=1) as worker,
            patch.object(Path, "write_text", schedule),
            patch.object(ProjectManager, "_file_lock", before_lock),
        ):
            future = worker.submit(repeat)
            complete("T019")
            finished.set()
            future.result(timeout=5)
    else:
        complete("T019")
        complete("T017")

    output = capsys.readouterr().out
    assert "Marked T019 as completed" in output
    assert "Marked T017 as completed" in output
    trial.rows[18]["status"] = "completed"
    trial.done.add(key(trial.rows[18]))
    trial.check()
    trial.interrupt_and_retry()


def test_export_without_generated_at(trial: Trial):
    trial.complete("T019")
    saved = json.loads(trial.pm.tasks_json_path.read_text())
    del saved["generated_at"]
    trial.pm.tasks_json_path.write_text(json.dumps(saved))
    expected = trial.pm.tasks_md_path.read_text()
    trial.pm.tasks_md_path.unlink()
    write = Path.write_text

    def write_once(path, data, *args, **kwargs):
        assert not path.exists(), "export retried unchanged JSON"
        return write(path, data, *args, **kwargs)

    with patch.object(Path, "write_text", write_once):
        assert "Exported:" in trial.command(export=True)
    assert trial.pm.tasks_md_path.read_text() == expected
    assert json.loads(trial.pm.tasks_json_path.read_text()) == saved


@pytest.mark.parametrize("overlap", [False, True])
def test_build_preserves_completion(trial: Trial, overlap: bool):
    trial.complete("T017")
    trial.pm.save_contract(ComponentContract(component_id="input", name="Input", description="Input"))
    trial.pm.save_test_suite(ContractTestSuite(component_id="input", contract_version=1))
    args = argparse.Namespace(
        project_dir=str(trial.pm.project_dir), component_id="input", competitive=False, agents=1,
    )
    written = Event()
    building = Event()
    write = Path.write_text
    lock = ProjectManager._file_lock

    def schedule(path, data, *args, **kwargs):
        result = write(path, data, *args, **kwargs)
        if path.name == "tasks.json.tmp" and not written.is_set():
            written.set()
            assert building.wait(5)
        return result

    def before_lock(project, name, **kwargs):
        if name == "tasks" and written.is_set():
            building.set()
            future.result(timeout=5)
        return lock(project, name, **kwargs)

    with (
        patch("pact.cli.load_global_config", return_value=GlobalConfig()),
        patch("pact.scheduler.is_iterative_backend", return_value=True),
        patch("pact.scheduler.implement_component_iterative", return_value=TestResults(total=1, passed=1)),
    ):
        if overlap:
            with (
                ThreadPoolExecutor(max_workers=1) as worker,
                patch.object(Path, "write_text", schedule),
                patch.object(ProjectManager, "_file_lock", before_lock),
            ):
                future = worker.submit(trial.complete, "T019")
                assert written.wait(5)
                asyncio.run(cmd_build(args))
                future.result(timeout=5)
                assert building.is_set()
        else:
            trial.complete("T019")
            asyncio.run(cmd_build(args))

    for row in trial.rows[2:7]:
        assert row["component_id"] == "input"
        row["status"] = "completed"
        trial.done.add(key(row))
    trial.step(("export", ""))


def test_missing_list_does_not_create_nested_project(trial: Trial):
    nested = trial.pm.project_dir / "src"
    nested.mkdir(exist_ok=True)
    assert "No task list found" in trial.command(project_dir=str(nested), complete="T019")
    assert not (nested / ".pact").exists()
    trial.check()


def test_clear_state_preserves_completion_lock(trial: Trial):
    trial.complete("T017")
    write = Path.write_text

    def clear(path, data, *args, **kwargs):
        result = write(path, data, *args, **kwargs)
        if path.name == "tasks.json.tmp":
            lock = trial.pm._lock_file("tasks")
            original = lock.stat()
            trial.pm.clear_state()
            assert lock.stat().st_ino == original.st_ino
        return result

    with patch.object(Path, "write_text", clear):
        trial.complete("T019")
    trial.step(("repeat", "T017"))
