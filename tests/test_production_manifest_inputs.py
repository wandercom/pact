"""Production manifests identify the configured pack and its planning inputs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pact.production import (
    compute_source_fingerprint,
    initialize_production_pack,
    validate_production_pack,
)
from pact.project import ProjectManager
from tests.test_boundary_register import _equal_entry, _write_register
from tests.test_production import _write_yaml
from tests.test_production_recheck import _ready, _recheck
from tests.test_project import tmp_project as tmp_project


@pytest.fixture
def edited_manifest(tmp_project: ProjectManager) -> Path:
    config = yaml.safe_load(tmp_project.config_path.read_text())
    config.update(production_artifact_dir="checks/reed", constrain_dir="planning")
    _write_yaml(tmp_project.config_path, config)
    pack = initialize_production_pack(tmp_project.project_dir)
    path = pack / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest.update(artifact_dir="production", max_age_hours=24)
    _write_yaml(path, manifest)
    return path


def _passing_stamp(project: ProjectManager, artifact_dir: str = "production") -> str:
    _ready(project, artifact_dir)
    report = validate_production_pack(project.project_dir)
    assert report.passed is True, report.findings
    assert report.declared_source_fingerprint == compute_source_fingerprint(project.project_dir)
    return report.declared_source_fingerprint


def _assert_manifest_mismatch(root: Path, stamp: str) -> None:
    current = compute_source_fingerprint(root)
    report = validate_production_pack(root)

    assert current != stamp
    assert report.passed is False
    assert report.declared_source_fingerprint == stamp
    assert report.current_source_fingerprint == current
    assert any(
        finding.artifact_id == "manifest"
        and finding.severity == "error"
        and "source_fingerprint does not match the current project snapshot" in finding.message
        for finding in report.findings
    )


def test_new_manifest_records_configured_pack_directory(tmp_project: ProjectManager) -> None:
    config = yaml.safe_load(tmp_project.config_path.read_text())
    config["production_artifact_dir"] = "release/fern"
    _write_yaml(tmp_project.config_path, config)

    pack = initialize_production_pack(tmp_project.project_dir)

    assert pack == tmp_project.project_dir / "release/fern"
    assert yaml.safe_load((pack / "manifest.yaml").read_text())["artifact_dir"] == "release/fern"


def test_overwrite_records_pack_directory_with_separate_constrain_dir(
    tmp_project: ProjectManager,
    edited_manifest: Path,
) -> None:
    pack = initialize_production_pack(tmp_project.project_dir, overwrite=True)

    assert pack == tmp_project.project_dir / "checks/reed"
    assert yaml.safe_load(edited_manifest.read_text())["artifact_dir"] == "checks/reed"
    assert tmp_project.load_config().constrain_dir == "planning"


def test_reinitializing_preserves_user_edits_without_overwrite(
    tmp_project: ProjectManager,
    edited_manifest: Path,
) -> None:
    original = edited_manifest.read_bytes()

    initialize_production_pack(tmp_project.project_dir)

    assert edited_manifest.read_bytes() == original


def test_build_spec_task_change_blocks_passing_report(tmp_project: ProjectManager) -> None:
    root = tmp_project.project_dir
    spec = root / "build_spec.yaml"
    _write_yaml(spec, {"task": "Sort leaves"})
    stamp = _passing_stamp(tmp_project)

    _write_yaml(spec, {"task": "Group leaves"})

    _assert_manifest_mismatch(root, stamp)


def test_adding_empty_boundary_register_changes_fingerprint(tmp_project: ProjectManager) -> None:
    root = tmp_project.project_dir
    before = compute_source_fingerprint(root)

    _write_register(root, [])

    assert compute_source_fingerprint(root) != before


def test_editing_existing_boundary_register_changes_fingerprint(tmp_project: ProjectManager) -> None:
    root = tmp_project.project_dir
    entry = _equal_entry(root)
    _write_register(root, [])
    before = compute_source_fingerprint(root)

    _write_register(root, [entry])

    assert compute_source_fingerprint(root) != before


def test_removing_boundary_register_invalidates_manifest(tmp_project: ProjectManager) -> None:
    root = tmp_project.project_dir
    _write_register(root, [_equal_entry(root)])
    stamp = _passing_stamp(tmp_project)

    (root / "boundary_register.yaml").unlink()

    _assert_manifest_mismatch(root, stamp)


def test_build_spec_readiness_change_invalidates_configured_pack(tmp_project: ProjectManager) -> None:
    root = tmp_project.project_dir
    path = root / "build_spec.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["readiness"]["privacy"]["level"] = "basic"
    _write_yaml(path, spec)
    stamp = _passing_stamp(tmp_project, "release/fern")

    spec["readiness"]["privacy"]["level"] = "strict"
    _write_yaml(path, spec)

    _assert_manifest_mismatch(root, stamp)


@pytest.mark.parametrize("artifact_dir", ["release/fern", "src/release/fern"])
def test_generated_report_keeps_fingerprint_stable(
    tmp_project: ProjectManager,
    capsys: pytest.CaptureFixture[str],
    artifact_dir: str,
) -> None:
    root = tmp_project.project_dir
    _write_register(root, [])
    stamp = _passing_stamp(tmp_project, artifact_dir)

    _recheck(root, capsys, stamp)
    _recheck(root, capsys, stamp)
