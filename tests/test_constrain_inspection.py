"""Bounded user-facing artifact shape diagnostics. No project/run/provider."""
import json
import os
from pathlib import Path
import subprocess
import sys

from pact.constrain import inspect_constrain_artifacts


def _invoke(path: Path, *args: str) -> subprocess.CompletedProcess:
    # Use exact source CLI dispatch without any model or project settings.
    return subprocess.run(
        [sys.executable, "-c", "from pact.cli import main; main()",
         "constrain", "inspect", str(path), *args],
        capture_output=True, text=True,
        env={"PATH": os.defpath, "HOME": str(path / "unused-home")},
    )


def test_cli_reports_optional_files_without_values_or_writes(tmp_path):
    (tmp_path / "prompt.md").write_text("synthetic prompt: do not echo me")
    (tmp_path / "component_map.yaml").write_text("components: [{id: synthetic-private-id}]\n")
    initial = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = _invoke(tmp_path, "--json")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["schema"] == "pact-constrain-inspection/1"
    assert report["assessment"] == "shape-only"
    assert report["shape_valid"]
    assert report["files"]["component_map.yaml"]["component_count"] == 1
    assert report["files"]["constraints.yaml"] == {"status": "missing", "optional": True}
    assert "do not echo me" not in result.stdout + result.stderr
    assert "synthetic-private-id" not in result.stdout + result.stderr
    assert initial == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_cli_reports_multiple_bad_files_without_payloads(tmp_path):
    (tmp_path / "component_map.yaml").write_text("components: 7\n")
    (tmp_path / "constraints.yaml").write_text("[synthetic-private-constraint]\n")
    (tmp_path / "trust_policy.yaml").write_text("private-synthetic: [unterminated\n")
    result = _invoke(tmp_path, "--json")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert not report["shape_valid"]
    assert len(report["errors"]) == 3
    assert all(report["files"][f]["status"] == "invalid" for f in (
        "constraints.yaml", "component_map.yaml", "trust_policy.yaml"
    ))
    assert "synthetic-private" not in result.stdout + result.stderr
    assert "Traceback" not in result.stdout + result.stderr


def test_file_and_directory_boundaries(tmp_path):
    assert not inspect_constrain_artifacts(tmp_path)["shape_valid"]
    assert not inspect_constrain_artifacts(tmp_path / "missing")["shape_valid"]
    (tmp_path / "component_map.yaml").write_text("components: [idless]\n")
    assert inspect_constrain_artifacts(tmp_path)["files"]["component_map.yaml"]["status"] == "invalid"
    (tmp_path / "prompt.md").symlink_to(tmp_path / "component_map.yaml")
    assert inspect_constrain_artifacts(tmp_path)["files"]["prompt.md"]["status"] == "invalid"
    (tmp_path / "constraints.yaml").write_bytes(b"x" * (1024 * 1024 + 1))
    assert inspect_constrain_artifacts(tmp_path)["files"]["constraints.yaml"]["status"] == "invalid"
