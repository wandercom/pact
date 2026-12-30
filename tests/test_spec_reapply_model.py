"""Model repeated build specification revisions in temporary projects."""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest
import yaml

from pact import readiness
from pact.cli import cmd_spec
from pact.production_templates import production_dir
from pact.project import ProjectManager
from pact.readiness import BuildSpecError, default_build_spec

ODDS = {
    "yaml": 12, "json": 10, "sparse": 8, "reapply": 7, "show": 5,
    "version": 6, "syntax": 6, "dimension": 5, "extension": 5,
    "stop-track": 6, "stop-sops": 7, "overlap": 5,
    "symbol": 6, "rate": 6, "crlf": 6,
}
INVALID = {
    "version": "version: '2'\n",
    "syntax": "readiness: [",
    "dimension": "readiness:\n  securty: strict\n",
    "extension": "task: Outline\n",
}
STOP = {"stop-track": "build_spec.yaml", "stop-sops": "sops.md"}
DEFAULT = default_build_spec().model_dump(mode="json")


def revision(action: str) -> tuple[str, str, dict]:
    """Build the input and expected normalized values without reading back the output."""
    if action in INVALID:
        return "txt" if action == "extension" else "yaml", INVALID[action], {}
    data: dict = {
        "task": f"Sort shapes ({action})",
        "sops": f"Check edges ({action})",
        "config": {"budget": 25, "build_mode": "hierarchy"},
        "readiness": {"testing": {"level": "strict", "controls": ["Count shapes"]}},
    }
    if action == "sparse":
        data = {"config": {"budget": 14}}
    elif action == "symbol":
        data = {"task": "📚"}
    elif action == "rate":
        data = {"config": {"register_check_rate": 1e-5}}
    elif action == "crlf":
        data = {"task": "List\r\nShapes\r\n"}
    elif action == "json":
        data.update(task="Draw △", config={"budget": 18})

    expected = DEFAULT | data
    expected["readiness"] = DEFAULT["readiness"] | data.get("readiness", {})
    if action == "crlf":
        return "json", json.dumps(data, indent=2).replace("\n", "\r\n"), expected
    if action in {"json", "symbol", "rate"}:
        return "json", json.dumps(data), expected
    suffix = "yml" if action == "sparse" else "yaml"
    return suffix, yaml.safe_dump(data, sort_keys=False), expected


def snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}


def show(path: Path) -> dict:
    out = io.StringIO()
    with redirect_stdout(out):
        cmd_spec(argparse.Namespace(spec_command="show", spec_file=str(path), json_output=True))
    return json.loads(out.getvalue())


def apply(directory: Path, source: Path, action: str) -> None:
    args = argparse.Namespace(
        spec_command="apply", project_dir=str(directory), spec_file=str(source),
    )
    write = readiness._atomic_write_text
    barrier = Barrier(2, timeout=5)
    interrupted = False

    def scheduled_write(path: Path, content: str) -> None:
        nonlocal interrupted
        if action == "overlap" and path.name == "pact.yaml":
            barrier.wait()
        if not interrupted and path.name == STOP.get(action):
            interrupted = True
            with patch.object(readiness.os, "fsync", side_effect=OSError("simulated disk full")):
                write(path, content)
            return
        write(path, content)

    out = io.StringIO()
    with redirect_stdout(out), patch.object(readiness, "_atomic_write_text", scheduled_write):
        try:
            if action == "overlap":
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = [pool.submit(cmd_spec, args) for _ in range(2)]
                    for result in results:
                        result.result()
            else:
                cmd_spec(args)
        except SystemExit as exc:
            assert action in INVALID and exc.code not in (None, 0), "unexpected exit"
        except BuildSpecError as exc:
            assert interrupted and "Unable to apply build spec" in str(exc), "wrong write error"
        else:
            assert action not in INVALID and action not in STOP, "unexpected success"
    count = 0 if action in INVALID or action in STOP else 2 if action == "overlap" else 1
    assert out.getvalue().count("Applied build spec") == count, "success message count"


def step(project: ProjectManager, action: str, tracked: dict, before: dict[str, bytes]) -> dict:
    directory = project.project_dir
    target = directory / "build_spec.yaml"
    config = yaml.safe_load(before["pact.yaml"])
    expected = before.copy()
    if action != "show":
        if action == "reapply":
            source, text, spec = target, target.read_bytes().decode("utf-8"), tracked
        else:
            suffix, text, spec = revision(action)
            source = directory.parent / f"revision.{suffix}"
            source.write_bytes(text.encode())
        apply(directory, source, action)
        assert source.read_bytes() == text.encode(), "source changed"
        if action not in INVALID and action not in STOP:
            tracked = spec
            config.update(spec["config"])
            config["readiness"] = spec["readiness"]
            expected["build_spec.yaml"] = text.encode()
            for key in ("task", "sops"):
                if spec[key]:
                    expected[f"{key}.md"] = spec[key].encode()

    after = snapshot(directory)
    assert after.keys() == expected.keys(), "unexpected file set"
    for name in expected:
        if name == "pact.yaml" and action not in INVALID and action not in STOP and action != "show":
            continue
        assert after[name] == expected[name], f"{name} changed {expected[name]!r} -> {after[name]!r}"
    assert yaml.safe_load(after["pact.yaml"]) == config, "config mismatch"
    assert project.load_config().readiness.model_dump(mode="json") == config["readiness"], "profile"
    assert show(target) == tracked
    assert snapshot(directory) == after, "show modified project"
    return tracked


@pytest.fixture
def project(tmp_path: Path) -> ProjectManager:
    manager = ProjectManager(tmp_path / "project")
    manager.init()
    return manager


@pytest.mark.parametrize("action", ["symbol", "rate"])
def test_inspect_tracked_json(project: ProjectManager, action: str) -> None:
    step(project, action, DEFAULT, snapshot(project.project_dir))


@pytest.mark.parametrize("action", ["symbol", "rate"])
def test_reapply_tracked_json(project: ProjectManager, action: str) -> None:
    directory = project.project_dir
    source = directory.parent / "revision.json"
    _, text, spec = revision(action)
    source.write_text(text, encoding="utf-8")
    apply(directory, source, action)
    before = snapshot(directory)
    if action == "symbol":
        assert before["task.md"] == "📚".encode()
    else:
        assert yaml.safe_load(before["pact.yaml"])["register_check_rate"] == 1e-5

    for _ in range(2):
        step(project, "reapply", spec, before)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_flow_yaml_task_remains_text(project: ProjectManager, value: str) -> None:
    directory = project.project_dir
    source = directory.parent / "revision.yaml"
    source.write_text('{"task": ' + value + '}', encoding="utf-8")
    apply(directory, source, "yaml")
    assert (directory / "task.md").read_text(encoding="utf-8") == value
    step(project, "reapply", DEFAULT | {"task": value}, snapshot(directory))


@pytest.mark.parametrize("text", ['{"task": 1e3}', '{"task": "1e3"}'])
def test_tracked_exponent_task(project: ProjectManager, text: str) -> None:
    directory = project.project_dir
    tracked = directory / "build_spec.yaml"
    tracked.write_text(text, encoding="utf-8")
    assert show(tracked)["task"] == "1e3"
    apply(directory, tracked, "reapply")
    assert (directory / "task.md").read_text(encoding="utf-8") == "1e3"
    assert tracked.read_bytes() == text.encode()


@pytest.mark.parametrize("value", ["154e003", '"154e003"'])
def test_tracked_exponent_directory(project: ProjectManager, value: str) -> None:
    directory = project.project_dir
    tracked = directory / "build_spec.yaml"
    text = '{"config": {"production_artifact_dir": ' + value + '}}'
    tracked.write_text(text, encoding="utf-8")
    assert readiness.load_build_spec(tracked).config["production_artifact_dir"] == "154e003"
    assert show(tracked)["config"]["production_artifact_dir"] == "154e003"
    apply(directory, tracked, "reapply")
    artifact_dir = project.load_config().production_artifact_dir
    assert artifact_dir == "154e003"
    assert production_dir(directory, artifact_dir) == directory.resolve() / "154e003"
    assert tracked.read_bytes() == text.encode()


def test_reapply_preserves_crlf(project: ProjectManager) -> None:
    directory = project.project_dir
    tracked = step(project, "crlf", DEFAULT, snapshot(directory))
    before = snapshot(directory)
    assert b"\r\n" in before["build_spec.yaml"]
    step(project, "reapply", tracked, before)
    assert snapshot(directory)["build_spec.yaml"] == before["build_spec.yaml"]


@pytest.mark.parametrize("action", [*INVALID, *STOP])
def test_failed_revision_preserves_files(project: ProjectManager, action: str) -> None:
    tracked = step(project, "crlf", DEFAULT, snapshot(project.project_dir))
    step(project, action, tracked, snapshot(project.project_dir))


def test_concurrent_duplicates_match_single_apply(project: ProjectManager) -> None:
    directory = project.project_dir
    other = ProjectManager(directory.parent / "single")
    other.init()
    _, text, _ = revision("overlap")
    source = directory.parent / "revision.yaml"
    source.write_text(text, encoding="utf-8")
    apply(other.project_dir, source, "yaml")
    step(project, "overlap", DEFAULT, snapshot(directory))
    assert snapshot(directory) == snapshot(other.project_dir)


def test_seeded_spec_revisions(tmp_path: Path) -> None:
    start = time.monotonic()
    failures = []
    for seed in range(10):
        directory = tmp_path / str(seed)
        project = ProjectManager(directory)
        project.init()
        tracked = DEFAULT
        rng = random.Random(seed)
        actions = rng.choices(list(ODDS), weights=list(ODDS.values()), k=50)
        for index, action in enumerate(actions, start=1):
            before = snapshot(directory)
            try:
                tracked = step(project, action, tracked, before)
            except (Exception, SystemExit) as exc:
                failures.append(f"seed {seed}, draw {index} ({action}): {exc!r}")
                # Continue from the last verified state so every draw runs.
                for name in snapshot(directory).keys() - before.keys():
                    (directory / name).unlink()
                for name, content in before.items():
                    (directory / name).write_bytes(content)
    assert time.monotonic() - start < 30
    assert not failures, failures[:3]
