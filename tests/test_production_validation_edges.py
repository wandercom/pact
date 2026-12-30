"""Readiness boundaries must block invalid evidence and preserve every finding."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from pact.production import (
    initialize_production_pack,
    render_production_report,
    save_production_report,
    validate_production_pack,
)
from pact.project import ProjectManager
from pact.schemas_production import ProductionFinding
from tests.test_production import _make_ready_pack, _write_yaml


@pytest.fixture
def ready_pack(tmp_path: Path) -> Path:
    ProjectManager(tmp_path).init()
    root = initialize_production_pack(tmp_path)
    _make_ready_pack(tmp_path)
    report = validate_production_pack(tmp_path)
    assert report.passed, report.findings
    return root


def _assert_blocked(root: Path, artifact: str, message: str, item: str = "") -> None:
    report = validate_production_pack(root.parent)
    assert not report.passed
    assert [f for f in report.findings if f.severity == "error"] == [
        ProductionFinding(severity="error", artifact_id=artifact, item_id=item, message=message)
    ]


def test_prompt_size_limit_is_inclusive(ready_pack: Path) -> None:
    prompt = ready_pack / "prompt.md"
    prompt.write_bytes(prompt.read_bytes().ljust(524288, b"x"))
    assert prompt.stat().st_size == 524288
    assert validate_production_pack(ready_pack.parent).passed

    prompt.write_bytes(prompt.read_bytes() + b"x")
    _assert_blocked(ready_pack, "prompt", "prompt.md exceeds the 512 KiB artifact limit")


def test_manifest_requires_timezone(ready_pack: Path) -> None:
    path = ready_pack / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["validated_at"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    _write_yaml(path, manifest)
    _assert_blocked(
        ready_pack, "manifest", "Manifest validated_at must be an ISO 8601 timestamp with timezone."
    )


def test_manifest_rejects_future_timestamp(ready_pack: Path) -> None:
    path = ready_pack / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["validated_at"] = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    _write_yaml(path, manifest)
    _assert_blocked(ready_pack, "manifest", "Manifest validated_at must not be in the future.")


def _add_placeholder(root: Path) -> None:
    path = root / "trust_policy.yaml"
    policy = yaml.safe_load(path.read_text())
    assertion = policy["trust_assertions"][0]
    assert assertion["status"] == "satisfied"
    assert assertion["evidence_kind"] == "external"
    assertion["evidence"].append("TODO")
    _write_yaml(path, policy)


def test_satisfied_external_evidence_rejects_placeholder(ready_pack: Path) -> None:
    _add_placeholder(ready_pack)
    _assert_blocked(ready_pack, "trust_policy", "External evidence contains a placeholder.", "authz")


def _set_live_status(root: Path, status: str) -> None:
    path = root / "live_validation.yaml"
    live = yaml.safe_load(path.read_text())
    live["status"] = status
    _write_yaml(path, live)


@pytest.mark.parametrize("status", ["failed", "pending"])
def test_live_validation_must_pass(ready_pack: Path, status: str) -> None:
    _set_live_status(ready_pack, status)
    _assert_blocked(ready_pack, "live_validation", "Live validation has not passed.")


def test_saved_and_rendered_reports_keep_all_findings(ready_pack: Path) -> None:
    _add_placeholder(ready_pack)
    _set_live_status(ready_pack, "failed")
    report = validate_production_pack(ready_pack.parent)
    assert not report.passed
    assert report.error_count == 2

    expected = report.model_dump(mode="json")
    path = save_production_report(report, ready_pack.parent)
    assert path == ready_pack / "reports" / "validation.json"
    assert json.loads(path.read_text()) == expected

    lines = render_production_report(report).splitlines()
    assert "Production readiness: blocked" in lines
    assert "[ERROR] authz: External evidence contains a placeholder." in lines
    assert "[ERROR] live_validation: Live validation has not passed." in lines
    for finding in report.findings:
        label = finding.item_id or finding.artifact_id or "production"
        assert f"[{finding.severity.upper()}] {label}: {finding.message}" in lines
