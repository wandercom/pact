"""Exercise production rechecks on isolated, synthetic projects."""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier

import yaml
import pytest

from pact.cli import cmd_production
from pact.production import initialize_production_pack, validate_production_pack
from pact.project import ProjectManager
from pact.schemas_tasks import (
    AnalysisFinding,
    AnalysisReport,
    ChecklistCategory,
    ChecklistItem,
    FindingCategory,
    FindingSeverity,
    RequirementsChecklist,
)
from tests.test_production import _make_ready_pack, _write_yaml


ODDS = {
    "edit": 10, "restore": 6, "toggle": 6, "rename": 5, "switch": 6,
    "analysis": 5, "checklist": 5, "test": 5, "task": 4, "stamp": 14,
    "replay": 6, "expire": 5, "future": 4, "interrupt": 4, "repeat": 5,
    "pair": 5, "clear": 5,
}
Snapshot = dict[str, bytes | Path]


def snapshot(root: Path) -> Snapshot:
    files: Snapshot = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if name == "production/reports/validation.json":
            continue
        if path.is_symlink():
            files[name] = path.readlink()
        elif path.is_file():
            files[name] = path.read_bytes()
    return files


def inputs(files: Snapshot) -> Snapshot:
    return {k: v for k, v in files.items() if not k.startswith("production/")}


def command(root: Path, name: str) -> tuple[int, str]:
    output = io.StringIO()
    args = argparse.Namespace(production_command=name, project_dir=str(root), json_output=True)
    with redirect_stdout(output):
        try:
            cmd_production(args)
        except SystemExit as exc:
            assert isinstance(exc.code, int)
            return exc.code, output.getvalue()
    return 0, output.getvalue()


def fingerprint(root: Path) -> str:
    code, value = command(root, "fingerprint")
    assert code == 0 and value.strip()
    return value.strip()


class Project:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.pack = initialize_production_pack(root)
        self.project = ProjectManager(root)
        self.src = root / "src"
        self.module = self.src / "value.py"
        self.module.write_text("value = 0\n")
        (self.src / "left.py").write_text("value = 1\n")
        (self.src / "right.py").write_text("value = 2\n")
        self.link = self.src / "current.py"
        self.link.symlink_to("left.py")
        (self.src / "first.py").write_text("number = 3\n")
        self.analysis = AnalysisReport(project_id="demo")
        self.checklist = RequirementsChecklist(
            project_id="demo",
            items=[ChecklistItem(
                id="C001",
                category=ChecklistCategory.testability,
                question="Is the boundary covered?",
                satisfied=True,
            )],
        )
        self.project.save_analysis(self.analysis)
        self.project.save_checklist(self.checklist)
        _make_ready_pack(root)
        gate_path = self.pack / "done_gate.yaml"
        gate = yaml.safe_load(gate_path.read_text())
        for source in ("analysis", "checklist"):
            gate["items"].append({
                "id": source,
                "category": "planning",
                "description": f"Recorded {source}.",
                "evidence_kind": "derived",
                "evidence_source": source,
            })
        _write_yaml(gate_path, gate)
        self.manifest = self.pack / "manifest.yaml"
        self.original = yaml.safe_load(self.manifest.read_text())
        self.original["source_fingerprint"] = fingerprint(root)
        _write_yaml(self.manifest, self.original)
        self.original_inputs = inputs(snapshot(root))
        self.saved = self.original_inputs
        self.data = self.original.copy()
        self.invalid = ""

    def act(self, action: str, step: int) -> None:
        if action in ("edit", "restore"):
            self.module.write_text(f"value = {step if action == 'edit' else 0}\n")
        elif action == "toggle":
            extra = self.src / "extra.py"
            if extra.exists():
                extra.unlink()
            else:
                extra.write_text("extra = True\n")
        elif action == "rename":
            a, b = self.src / "first.py", self.src / "second.py"
            if a.exists():
                a.rename(b)
            else:
                b.rename(a)
        elif action == "switch":
            target = "right.py" if self.link.readlink().name == "left.py" else "left.py"
            self.link.unlink()
            self.link.symlink_to(target)
        elif action == "analysis":
            finding = AnalysisFinding(
                id="F001",
                severity=FindingSeverity.error,
                category=FindingCategory.coverage_gap,
                description="Missing boundary case.",
            )
            self.analysis.findings = [] if self.analysis.findings else [finding]
            self.project.save_analysis(self.analysis)
        elif action == "checklist":
            item = self.checklist.items[0]
            item.satisfied = not item.satisfied
            self.project.save_checklist(self.checklist)
        elif action == "test":
            (self.root / "tests/test_value.py").write_text(f"def test_value():\n    assert {step} > 0\n")
        elif action == "task":
            with (self.root / "task.md").open("a") as task:
                task.write("Check the boundary.\n")
        elif action == "interrupt":
            self.manifest.write_text("required_files: [")
            self.invalid = action
        elif action in ("stamp", "replay", "expire", "future", "clear"):
            if action == "stamp":
                self.saved = inputs(snapshot(self.root))
                self.data = self.original.copy()
                self.data["source_fingerprint"] = fingerprint(self.root)
                self.data["validated_at"] = datetime.now(timezone.utc).isoformat()
                self.invalid = ""
            elif action == "replay":
                self.saved = self.original_inputs
                self.data = self.original.copy()
                self.invalid = ""
            elif action == "clear":
                self.data["source_fingerprint"] = ""
                self.invalid = action
            else:
                days = -10 if action == "expire" else 1
                self.data["validated_at"] = (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()
                self.invalid = action
            _write_yaml(self.manifest, self.data)
        else:
            assert action in ("repeat", "pair")

    def check(self, action: str) -> bool:
        before = snapshot(self.root)
        actual = fingerprint(self.root)
        code, output = command(self.root, "validate")
        report = json.loads(output)
        assert report == json.loads((self.pack / "reports/validation.json").read_text())
        errors = [f["message"] for f in report["findings"] if f["severity"] == "error"]
        assert report["passed"] == (not errors)
        if self.invalid:
            assert report["passed"] is False
        assert code == int(not report["passed"])
        if action == "repeat":
            status, again = command(self.root, "status")
            assert status == 0 and json.loads(again) == report
        if action == "pair":
            barrier = Barrier(2)

            def read() -> dict:
                barrier.wait(timeout=5)
                return validate_production_pack(self.root).model_dump(mode="json")

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = [pool.submit(read) for _ in range(2)]
                assert all(result.result() == report for result in results)
        assert snapshot(self.root) == before
        for source in ("analysis", "checklist"):
            assert report["derived_evidence"][source] == [str(self.root / f"{source}.json")]
        if self.invalid == "interrupt":
            assert any("Invalid manifest" in error for error in errors)
            return False
        declared = self.data["source_fingerprint"]
        assert report["declared_source_fingerprint"] == declared
        assert report["current_source_fingerprint"] == actual
        if self.invalid == "expire":
            assert any("older than max_age_hours" in error for error in errors)
        if self.invalid == "future":
            assert any("future" in error for error in errors)
        if not declared:
            assert any("source_fingerprint is required" in error for error in errors)
            return False
        if actual != declared:
            assert any("does not match the current project snapshot" in error for error in errors)
        assert report["passed"] == (actual == declared and not self.invalid), errors
        return report["passed"]


@pytest.mark.parametrize("action", ["switch", "analysis", "checklist"])
def test_changed_input_requires_fresh_evidence(tmp_path: Path, action: str) -> None:
    project = Project(tmp_path)
    assert project.check("initial")
    project.act(action, 1)
    assert inputs(snapshot(tmp_path)) != project.saved
    assert not project.check(action)


@pytest.mark.parametrize("action", ["switch", "analysis", "checklist"])
def test_restored_and_refreshed_evidence_passes(tmp_path: Path, action: str) -> None:
    project = Project(tmp_path)
    assert project.check("initial")
    project.act(action, 1)
    assert inputs(snapshot(tmp_path)) != project.saved
    project.act(action, 2)
    assert inputs(snapshot(tmp_path)) == project.saved
    assert project.check(action)

    project.act(action, 3)
    project.act("stamp", 4)
    assert project.check("stamp")


@pytest.mark.parametrize("action", ["expire", "future", "interrupt", "clear"])
def test_invalid_manifest_blocks_recheck(tmp_path: Path, action: str) -> None:
    project = Project(tmp_path)
    assert project.check("initial")
    project.act(action, 1)
    assert not project.check(action)
    project.act("stamp", 2)
    assert project.check("stamp")


@pytest.mark.parametrize("source", ["analysis", "checklist"])
def test_linked_report_tracks_target_contents(tmp_path: Path, source: str) -> None:
    project = Project(tmp_path)
    report = tmp_path / f"{source}.json"
    target = report.rename(tmp_path / "record.json")
    report.symlink_to(target.name)
    project.act("stamp", 1)
    assert project.check("stamp")
    original = target.read_bytes()
    target.write_bytes(original + b"\n")
    assert not project.check(source)
    target.write_bytes(original)
    assert project.check("restore")


@pytest.mark.parametrize("action", ["move", "switch"])
def test_linked_source_directory_recheck(tmp_path: Path, action: str) -> None:
    project = Project(tmp_path)
    target = project.src.rename(tmp_path / "impl")
    project.src.symlink_to(target.name)
    project.act("stamp", 1)
    assert project.check("stamp")

    old = tmp_path / "impl.old"
    if action == "move":
        target.rename(old)
    else:
        project.act("switch", 2)
    assert project.src.readlink() == Path("impl")
    assert not project.check(action)

    if action == "move":
        old.rename(target)
    else:
        project.act("switch", 3)
    assert project.check("restore")


def test_nested_source_link_recheck(tmp_path: Path) -> None:
    project = Project(tmp_path)
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "left.py").write_text("value = 1\n")
    (modules / "right.py").write_text("value = 2\n")
    package = project.src / "pkg"
    package.symlink_to("../modules")
    current = package / "current.py"
    current.symlink_to("left.py")
    project.act("stamp", 1)
    assert project.check("repeat")

    current.unlink()
    current.symlink_to("right.py")
    assert not project.check("switch")
    current.unlink()
    current.symlink_to("left.py")
    assert project.check("restore")


def test_linked_source_with_nested_production_pack(tmp_path: Path) -> None:
    project = Project(tmp_path)
    app = project.src.rename(tmp_path / "app")
    project.src.symlink_to("app")
    project.pack = project.pack.rename(app / "production")
    project.manifest = project.pack / "manifest.yaml"
    config_path = tmp_path / "pact.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["production_artifact_dir"] = "app/production"
    config["constrain_dir"] = "app/production"
    _write_yaml(config_path, config)

    for step in range(3):
        project.act("stamp", step)
        code, output = command(tmp_path, "validate")
        report = json.loads(output)
        assert report == json.loads((project.pack / "reports/validation.json").read_text())
        assert code == 0 and report["passed"] is True
        assert fingerprint(tmp_path) == project.data["source_fingerprint"]

    project.act("switch", 3)
    code, output = command(tmp_path, "validate")
    assert code == 1 and json.loads(output)["passed"] is False


def test_report_link_outside_project_blocks_validation(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    project = Project(root)
    report = project.project.analysis_path
    target = report.rename(tmp_path / "outside.json")
    report.symlink_to(target)
    code, output = command(root, "validate")
    assert code == 1
    assert "analysis.json must resolve to a file inside the project" in output


def test_unreadable_report_replaces_saved_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = Project(tmp_path)
    assert project.check("initial")
    original_open = Path.open

    def deny_report(path, *args, **kwargs):
        if path == project.project.analysis_path:
            raise PermissionError("Cannot read analysis.json")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_report)
    code, output = command(tmp_path, "validate")
    report = json.loads(output)
    assert code == 1
    assert report == json.loads((project.pack / "reports/validation.json").read_text())
    assert report["passed"] is False
    assert any("Cannot read analysis.json" in finding["message"] for finding in report["findings"])


def test_fingerprint_mismatch_explains_upgrade(tmp_path: Path) -> None:
    project = Project(tmp_path)
    project.act("switch", 1)
    code, output = command(tmp_path, "validate")
    assert code == 1
    assert "Revalidate" in output
    assert "pact production fingerprint" in output


def test_seeded_production_rechecks(tmp_path: Path) -> None:
    started = time.monotonic()
    mismatches = []
    for seed in range(10):
        root = tmp_path / str(seed)
        root.mkdir()
        project = Project(root)
        assert project.check("initial")
        rng = random.Random(seed)
        actions = rng.choices(list(ODDS), weights=list(ODDS.values()), k=50)
        for step, action in enumerate(actions, 1):
            project.act(action, step)
            expected = not project.invalid and inputs(snapshot(root)) == project.saved
            if project.check(action) != expected:
                mismatches.append((seed, step, action))
    assert time.monotonic() - started < 30
    assert not mismatches
