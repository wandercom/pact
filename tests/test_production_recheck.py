"""Production evidence must survive rechecks only while its inputs match."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from pact import production_validation
from pact.cli import cmd_production
from pact.production import compute_source_fingerprint, initialize_production_pack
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
from tests import test_production
from tests.test_production import _make_ready_pack, _write_yaml
from tests.test_project import tmp_project as tmp_project


NOW = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(production_validation, "datetime", FixedDatetime)
    monkeypatch.setattr(test_production, "datetime", FixedDatetime)


def _ready(project: ProjectManager, artifact_dir: str = "production") -> Path:
    config = yaml.safe_load(project.config_path.read_text())
    config.update(production_artifact_dir=artifact_dir, constrain_dir=artifact_dir)
    _write_yaml(project.config_path, config)
    pack = initialize_production_pack(project.project_dir)
    _make_ready_pack(project.project_dir, artifact_dir)
    return pack


@pytest.fixture
def ready(tmp_project: ProjectManager) -> Path:
    _ready(tmp_project)
    return tmp_project.project_dir


def _pack(root: Path) -> Path:
    return root / ProjectManager(root).load_config().production_artifact_dir


def _stamp(root: Path, action: str = "stamp") -> str:
    validated_at = {
        "stamp": NOW.isoformat(),
        "invalid": "invalid",
        "expired": (NOW - timedelta(days=8)).isoformat(),
        "bad_fingerprint": NOW.isoformat(),
    }[action]
    path = _pack(root) / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text())
    fingerprint = "invalid" if action == "bad_fingerprint" else compute_source_fingerprint(root)
    manifest.update(source_fingerprint=fingerprint, validated_at=validated_at)
    _write_yaml(path, manifest)
    return fingerprint


def _validate(root: Path, capsys, passed: bool, *, saved: Path | None = None) -> dict:
    args = argparse.Namespace(
        production_command="validate", project_dir=str(root), json_output=True,
    )
    try:
        cmd_production(args)
    except SystemExit as exc:
        code = exc.code
    else:
        code = 0
    report = json.loads(capsys.readouterr().out)
    assert code == (0 if passed else 1), report["findings"]
    assert report["passed"] is passed
    if saved is None:
        saved = _pack(root) / "reports" / "validation.json"
    assert saved.is_file()
    assert json.loads(saved.read_text()) == report
    return report


def _recheck(root: Path, capsys, stamp: str, *, changed: bool = False) -> None:
    report = _validate(root, capsys, not changed)
    current = compute_source_fingerprint(root)
    assert report["current_source_fingerprint"] == current
    assert report["declared_source_fingerprint"] == stamp
    if changed:
        assert current != stamp
        assert any(
            "does not match the current project snapshot" in finding["message"]
            for finding in report["findings"]
        )
    else:
        assert current == stamp


def _sources(directory: Path, right: int = 2) -> Path:
    (directory / "left.py").write_text("value = 1\n")
    (directory / "right.py").write_text(f"value = {right}\n")
    link = directory / "current.py"
    link.symlink_to("left.py")
    return link


def _switch(link: Path) -> None:
    target = "right.py" if link.readlink() == Path("left.py") else "left.py"
    link.unlink()
    link.symlink_to(target)


def test_linked_reports_exclude_only_the_generated_report(tmp_project, capsys):
    ready = tmp_project.project_dir
    pack = initialize_production_pack(ready)
    (ready / "src" / "pack").symlink_to("../production", target_is_directory=True)
    run = pack / "run-1"
    run.mkdir()
    reports = pack / "reports"
    reports.rmdir()
    reports.symlink_to("run-1", target_is_directory=True)
    helper = run / "helper.py"
    helper.write_text("value = 1\n")
    assert not (run / "validation.json").exists()
    _make_ready_pack(ready)
    stamp = yaml.safe_load((pack / "manifest.yaml").read_text())["source_fingerprint"]
    for _ in range(3):
        _recheck(ready, capsys, stamp)
        assert (run / "validation.json").is_file()

    helper.write_text("value = 2\n")
    _recheck(ready, capsys, stamp, changed=True)
    helper.write_text("value = 1\n")
    _recheck(ready, capsys, stamp)


@pytest.mark.parametrize("layout", ["root", "same_bytes", "nested", "configured"])
def test_retarget_source_link(tmp_project, capsys, layout):
    root = tmp_project.project_dir
    src = root / "src"
    _ready(tmp_project, "app/production" if layout == "configured" else "production")
    if layout in {"root", "configured"}:
        src.rmdir()
        src.symlink_to("." if layout == "root" else "app", target_is_directory=True)
    elif layout == "nested":
        (root / "modules").mkdir()
        src = src / "pkg"
        src.symlink_to("../modules", target_is_directory=True)

    link = _sources(src, right=1 if layout == "same_bytes" else 2)
    stamp = _stamp(root)
    _recheck(root, capsys, stamp)
    if layout == "configured":
        _recheck(root, capsys, stamp)
    _switch(link)
    _recheck(root, capsys, stamp, changed=True)
    _switch(link)
    _recheck(root, capsys, stamp)
    if layout == "same_bytes":
        _switch(link)
        _recheck(root, capsys, _stamp(root))


def test_missing_linked_app_and_configured_pack(tmp_project, capsys):
    root = tmp_project.project_dir
    _ready(tmp_project, "app/production")
    src = root / "src"
    src.rmdir()
    src.symlink_to("app", target_is_directory=True)
    _sources(src)
    stamp = _stamp(root)
    _recheck(root, capsys, stamp)
    app = root / "app"
    moved = app.rename(root / "moved")
    assert compute_source_fingerprint(root) != stamp
    fallback = root / ".pact" / "production-validation" / "reports" / "validation.json"
    _validate(root, capsys, False, saved=fallback)
    moved.rename(app)
    _recheck(root, capsys, stamp)


def test_root_source_ignores_fallback_report_after_restore(tmp_project, capsys):
    root = tmp_project.project_dir
    _ready(tmp_project, "app/production")
    src = root / "src"
    src.rmdir()
    src.symlink_to(".", target_is_directory=True)
    stamp = _stamp(root)
    _recheck(root, capsys, stamp)

    app = root / "app"
    moved = app.rename(root / "moved")
    fallback = root / ".pact" / "production-validation" / "reports" / "validation.json"
    _validate(root, capsys, False, saved=fallback)
    moved.rename(app)
    _recheck(root, capsys, stamp)
    fallback.with_name("helper.py").write_text("value = 1\n")
    _recheck(root, capsys, stamp, changed=True)


@pytest.mark.parametrize("linked", [False, True])
def test_source_link_to_missing_reports_directory(ready, capsys, linked):
    reports = _pack(ready) / "reports"
    reports.rmdir()
    if linked:
        reports.symlink_to("run-1", target_is_directory=True)
    (ready / "src" / "results").symlink_to("../production/reports", target_is_directory=True)
    assert not reports.exists()
    stamp = _stamp(ready)
    _recheck(ready, capsys, stamp)
    _recheck(ready, capsys, stamp)
    (reports / "helper.py").write_text("value = 1\n")
    _recheck(ready, capsys, stamp, changed=True)


@pytest.mark.parametrize("directory", [False, True])
def test_intermediate_link_switch_with_same_endpoint(ready, capsys, directory):
    shared = ready / "shared"
    if directory:
        shared.mkdir()
        (shared / "helper.py").write_text("value = 1\n")
    else:
        shared.write_text("value = 1\n")
    for name in ("left", "right"):
        (ready / name).symlink_to("shared", target_is_directory=directory)
    link = ready / "current"
    link.symlink_to("left", target_is_directory=directory)
    source = ready / "src" / "selected.py"
    source.symlink_to("../current/helper.py" if directory else "../current")
    endpoint = source.resolve()
    stamp = _stamp(ready)
    _recheck(ready, capsys, stamp)

    link.unlink()
    link.symlink_to("right", target_is_directory=directory)
    assert source.resolve() == endpoint
    _recheck(ready, capsys, stamp, changed=True)
    link.unlink()
    link.symlink_to("left", target_is_directory=directory)
    _recheck(ready, capsys, stamp)


@pytest.mark.parametrize("location", ["src", "src/pkg"])
def test_missing_empty_directory_target(ready, capsys, location):
    target = ready / "modules"
    target.mkdir()
    link = ready / location
    if location == "src":
        link.rmdir()
    link.symlink_to(target, target_is_directory=True)
    stamp = _stamp(ready)
    _recheck(ready, capsys, stamp)
    target.rmdir()
    _recheck(ready, capsys, stamp, changed=True)
    target.mkdir()
    _recheck(ready, capsys, stamp)


@pytest.mark.parametrize("filename", ["helper.py", "manifest.yaml", "validation.json"])
def test_files_beyond_two_directory_links(ready, capsys, filename):
    modules = ready / "modules"
    modules.mkdir()
    (ready / "src" / "pkg").symlink_to("../modules", target_is_directory=True)
    library = ready / "library"
    library.mkdir()
    (modules / "lib").symlink_to("../library", target_is_directory=True)
    # A source file can share a basename with a generated output.
    source = library / filename
    source.write_text("1\n")
    stamp = _stamp(ready)
    _recheck(ready, capsys, stamp)
    source.write_text("2\n")
    _recheck(ready, capsys, stamp, changed=True)
    source.write_text("1\n")
    _recheck(ready, capsys, stamp)


def test_source_file_link_covers_internal_target_bytes(ready, capsys):
    source = ready / "module.py"
    source.write_text("value = 1\n")
    (ready / "src" / "current.py").symlink_to("../module.py")
    stamp = _stamp(ready)
    _recheck(ready, capsys, stamp)
    source.write_text("value = 2\n")
    _recheck(ready, capsys, stamp, changed=True)
    source.write_text("value = 1\n")
    _recheck(ready, capsys, stamp)


def test_link_name_matters_even_when_target_is_unchanged(ready, capsys):
    link = _sources(ready / "src")
    stamp = _stamp(ready)
    _recheck(ready, capsys, stamp)
    renamed = link.rename(link.with_name("selected.py"))
    _recheck(ready, capsys, stamp, changed=True)
    renamed.rename(link)
    _recheck(ready, capsys, stamp)


def test_fingerprint_does_not_read_external_link_contents(ready, monkeypatch):
    outside = ready.parent / "outside.py"
    outside.write_text("value = 1\n")
    (ready / "src" / "current.py").symlink_to(outside)
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path.resolve() != outside
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guarded)
        before = compute_source_fingerprint(ready)
    outside.write_text("value = 2\n")
    assert compute_source_fingerprint(ready) == before


def _analysis(project: ProjectManager, revised: bool) -> None:
    report = AnalysisReport(project_id="sample", analyzed_at=NOW.isoformat())
    if revised:
        report.findings.append(AnalysisFinding(
            id="F001", severity=FindingSeverity.warning, category=FindingCategory.coverage_gap,
            description="Missing edge case coverage.",
        ))
    project.save_analysis(report)


def _checklist(project: ProjectManager, revised: bool) -> None:
    item = ChecklistItem(
        id="C001", category=ChecklistCategory.testability,
        question="Can the result be verified?", satisfied=not revised,
    )
    project.save_checklist(RequirementsChecklist(
        project_id="sample", items=[item], generated_at=NOW.isoformat(),
    ))


@pytest.fixture
def records(tmp_project: ProjectManager) -> ProjectManager:
    pack = _ready(tmp_project)
    path = pack / "done_gate.yaml"
    gate = yaml.safe_load(path.read_text())
    for name in ("analysis", "checklist"):
        gate["items"].append({
            "id": name, "category": "planning", "description": f"Require {name}.",
            "evidence_kind": "derived", "evidence_source": name,
        })
    _write_yaml(path, gate)
    _analysis(tmp_project, False)
    _checklist(tmp_project, False)
    return tmp_project


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("name", ["analysis", "checklist"])
def test_revised_required_record(records, capsys, name, linked):
    root = records.project_dir
    if name == "analysis":
        path, write = records.analysis_path, _analysis
    else:
        path, write = records.checklist_path, _checklist
    if linked:
        target = path.rename(root / "record.json")
        path.symlink_to(target.name)
    original = path.read_bytes()
    stamp = _stamp(root)
    _recheck(root, capsys, stamp)
    write(records, True)
    _recheck(root, capsys, stamp, changed=True)
    path.write_bytes(original)
    _recheck(root, capsys, stamp)
    write(records, True)
    _recheck(root, capsys, _stamp(root))


@pytest.mark.parametrize("name", ["analysis", "checklist"])
def test_unreadable_record_replaces_saved_pass(records, capsys, monkeypatch, name):
    root = records.project_dir
    record = records.analysis_path if name == "analysis" else records.checklist_path
    stamp = _stamp(root)
    _recheck(root, capsys, stamp)
    original = Path.open

    def deny_read(path, *args, **kwargs):
        if path.resolve() == record:
            raise PermissionError(f"Permission denied: {record}")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", deny_read)
        assert record.exists()
        report = _validate(root, capsys, False)
        assert any(
            finding["severity"] == "error" and name in json.dumps(finding).lower()
            for finding in report["findings"]
        )
    _recheck(root, capsys, stamp)


@pytest.mark.parametrize("action", ["invalid", "expired", "bad_fingerprint"])
def test_invalid_stamp_replaces_saved_pass(ready, capsys, action):
    stamp = _stamp(ready)
    _recheck(ready, capsys, stamp)
    _stamp(ready, action)
    report = _validate(ready, capsys, False)
    assert report["current_source_fingerprint"] == stamp
    assert any(
        finding["artifact_id"] == "manifest" and finding["severity"] == "error"
        for finding in report["findings"]
    )
    _recheck(ready, capsys, _stamp(ready))


@pytest.mark.parametrize("seed", range(10))
def test_production_recheck_sequences(records, capsys, seed):
    rng = random.Random(seed)
    root = records.project_dir
    src = root / "src"
    link = _sources(src, right=1)
    source = src / "left.py"
    manifest = root / "production" / "manifest.yaml"
    inputs = (source, src / "right.py", records.analysis_path, records.checklist_path)

    def snapshot():
        # All other inputs are constant. Compare bytes and link names directly,
        # independently of the fingerprint used to fill in the real manifest.
        files = {path: path.read_bytes() for path in inputs}
        return files, {link: link.readlink()}

    original, targets = snapshot()
    history = []
    actions = [
        "stamp", "validate", "validate", "switch", "stamp", "replay", "restore",
        "analysis", "restore", "checklist", "restore", "edit", "stamp", "invalid", "expired",
        "bad_fingerprint",
    ]
    actions.extend(rng.choices(actions, k=50 - len(actions)))
    for step, action in enumerate(actions):
        try:
            if action in {"stamp", "invalid", "expired", "bad_fingerprint"}:
                _stamp(root, action)
                stamped = snapshot()
                valid = action == "stamp"
                history.append((manifest.read_bytes(), stamped, valid))
            elif action == "replay":
                data, stamped, valid = rng.choice(history[:-1] or history)
                manifest.write_bytes(data)
            elif action == "switch":
                _switch(link)
            elif action == "edit":
                source.write_text(f"value = {step + 2}\n")
            elif action == "analysis":
                _analysis(records, records.analysis_path.read_bytes() == original[records.analysis_path])
            elif action == "checklist":
                _checklist(records, records.checklist_path.read_bytes() == original[records.checklist_path])
            elif action == "restore":
                for path, data in original.items():
                    path.write_bytes(data)
                if link.readlink() != targets[link]:
                    _switch(link)
            else:
                assert action == "validate"

            current = snapshot()
            _validate(root, capsys, valid and current == stamped)
            assert snapshot() == current
        except Exception as exc:
            raise AssertionError(f"seed={seed} step={step} action={action}: {exc}") from exc
