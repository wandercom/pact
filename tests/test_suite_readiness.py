"""Read-only checks of the visible and Goodhart artifacts for one contract."""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

from pact.project import ProjectManager
from pact.schemas import GateResult
from tests.test_archive_artifact_sequences import _snapshot
from tests.test_boundary_register import _contract, _suite
from tests.test_project import tmp_project as tmp_project


UNREADABLE = re.compile(
    r"unreadable|invalid|malformed|corrupt|parse|decode|read error|could not read|failed to load"
)


@pytest.fixture
def suites(tmp_project: ProjectManager) -> dict[str, tuple[Path, Path]]:
    contract = _contract("amber", version=3)
    tmp_project.save_contract(contract)
    visible = _suite("amber")
    visible.contract_version = contract.version
    visible.generated_code = (
        "from amber import handle\n\n"
        "def test_handle():\n"
        '    assert handle("oak") == "oak"\n'
    )
    hidden = visible.model_copy(deep=True)
    hidden.test_cases[0].description = "plum-hidden"
    hidden.generated_code = (
        "from amber import handle\n\n"
        "def test_edge():\n"
        '    assert handle("plum-hidden") == "plum-hidden"\n'
    )
    return {
        "visible": (tmp_project.save_test_suite(visible), tmp_project.test_code_path("amber")),
        "goodhart": (
            tmp_project.save_goodhart_suite(hidden),
            tmp_project.goodhart_test_code_path("amber"),
        ),
    }


def _edit_metadata(path: Path, **changes) -> None:
    # Saving through ProjectManager would also overwrite the executable.
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


def _finding_text(finding, root: Path) -> str:
    # Match diagnostic values, so a field named "code" cannot satisfy a code check.
    if isinstance(finding, BaseModel):
        finding = finding.model_dump()
    elif is_dataclass(finding):
        finding = asdict(finding)
    if isinstance(finding, dict):
        finding = " ".join(map(str, finding.values()))
    # pytest's temporary directory name can itself contain the expected diagnosis.
    return str(finding).replace(str(root), "").lower().replace("_", " ")


def _findings(project: ProjectManager) -> list[str]:
    from pact import suite_readiness

    # The ticket names the module only. Locate its public project/contract check.
    checks = [
        fn for name, fn in inspect.getmembers(suite_readiness, inspect.isfunction)
        if not name.startswith("_") and fn.__module__ == suite_readiness.__name__
        and {"project", "contract"} <= inspect.signature(fn).parameters.keys()
    ]
    assert len(checks) == 1, checks
    contract = project.load_contract("amber")
    assert contract is not None
    before = _snapshot(project.project_dir)
    report = checks[0](project=project, contract=contract)
    if isinstance(report, GateResult):
        assert report.passed == (not report.details)
        items = report.details
    elif isinstance(report, dict):
        items = report["findings"]
    else:
        items = getattr(report, "findings", report)
    findings = [_finding_text(item, project.project_dir) for item in items]
    assert _snapshot(project.project_dir) == before
    assert project.load_contract("amber") == contract
    assert "plum-hidden" not in repr(report)
    assert all("plum-hidden" not in item for item in findings)
    return findings


def _problem(project: ProjectManager, side: str) -> str:
    findings = _findings(project)
    assert len(findings) == 1, findings
    finding = findings[0]
    assert "amber" in finding
    assert ("visible" in finding) == (side == "visible")
    assert ("goodhart" in finding or "hidden" in finding) == (side == "goodhart")
    return finding


def test_current_suites_are_ready(tmp_project, suites):
    assert _findings(tmp_project) == []


def test_unreadable_suite_for_another_contract_is_ignored(tmp_project, suites):
    tmp_project.save_contract(_contract("cobalt"))
    other = tmp_project.save_goodhart_suite(_suite("cobalt"))
    other.write_text("{")

    assert _findings(tmp_project) == []


def test_readiness_does_not_run_generated_code(tmp_project, suites):
    marker = tmp_project.project_dir / "executed"
    probe = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    for metadata, executable in suites.values():
        code = probe + executable.read_text()
        _edit_metadata(metadata, generated_code=code)
        executable.write_text(code)

    assert _findings(tmp_project) == []
    assert not marker.exists()


def test_uses_project_paths_in_separate_audit_tree(tmp_project):
    root = tmp_project.project_dir
    project = ProjectManager(root, audit_dir=root / "audit")
    project.config_path.write_text("language: typescript\n")
    project.save_contract(_contract("amber", version=3))
    suite = _suite("amber")
    suite.contract_version = 3
    suite.test_language = project.language
    suite.generated_code = 'test("sample", () => { expect(1).toBe(1); });\n'
    project.save_test_suite(suite)
    project.save_goodhart_suite(suite)

    assert _findings(project) == []


def test_no_goodhart_suite_for_amber(tmp_project, suites):
    metadata, executable = suites["goodhart"]
    metadata.unlink()
    executable.unlink()
    metadata.parent.rmdir()

    findings = _findings(tmp_project)
    assert any(
        "amber" in item and ("goodhart" in item or "hidden" in item)
        and "missing" in item and ("suite" in item or "metadata" in item)
        for item in findings
    ), findings
    assert not any("visible" in item for item in findings)


def test_bad_visible_metadata_does_not_hide_missing_goodhart_file(tmp_project, suites):
    visible, _ = suites["visible"]
    _, hidden = suites["goodhart"]
    visible.write_text("{")
    hidden.unlink()

    findings = _findings(tmp_project)
    assert len(findings) == 2, findings
    assert any("visible" in item and UNREADABLE.search(item) for item in findings)
    assert any(
        ("goodhart" in item or "hidden" in item) and "missing" in item
        and ("file" in item or "executable" in item)
        for item in findings
    ), findings


@pytest.mark.parametrize("side", ["visible", "goodhart"])
class TestSuiteReadiness:
    def test_missing_metadata_with_executable(self, tmp_project, suites, side):
        metadata, _ = suites[side]
        metadata.unlink()

        problem = _problem(tmp_project, side)
        assert "missing" in problem and ("suite" in problem or "metadata" in problem)

    @pytest.mark.parametrize("version", [2, 4])
    def test_wrong_contract_version(self, tmp_project, suites, side, version):
        metadata, _ = suites[side]
        _edit_metadata(metadata, contract_version=version)

        problem = _problem(tmp_project, side)
        assert "version" in problem and re.search(rf"\bv?{version}\b", problem)

    def test_wrong_component_in_amber_directory(self, tmp_project, suites, side):
        metadata, _ = suites[side]
        _edit_metadata(metadata, component_id="cobalt")

        problem = _problem(tmp_project, side)
        assert "component" in problem
        assert re.search(r"mismatch|wrong|does not match|expected|cobalt", problem)

    def test_whitespace_generated_code_with_valid_executable(self, tmp_project, suites, side):
        metadata, executable = suites[side]
        _edit_metadata(metadata, generated_code="   ")
        assert executable.read_text().strip()

        problem = _problem(tmp_project, side)
        assert "code" in problem and re.search(r"blank|empty|missing|whitespace", problem)

    def test_absent_generated_code_with_valid_executable(self, tmp_project, suites, side):
        metadata, executable = suites[side]
        data = json.loads(metadata.read_text())
        del data["generated_code"]
        metadata.write_text(json.dumps(data))
        assert executable.read_text().strip()

        problem = _problem(tmp_project, side)
        assert "code" in problem and re.search(r"blank|empty|missing|absent", problem)

    def test_no_cases_with_generated_code(self, tmp_project, suites, side):
        metadata, _ = suites[side]
        _edit_metadata(metadata, test_cases=[])

        problem = _problem(tmp_project, side)
        assert "case" in problem and re.search(r"missing|empty|\bno\b|zero", problem)

    def test_missing_executable_is_not_recreated(self, tmp_project, suites, side):
        metadata, executable = suites[side]
        executable.unlink()

        problem = _problem(tmp_project, side)
        assert "missing" in problem and ("file" in problem or "executable" in problem)
        assert not executable.exists()
        assert metadata.is_file()

    def test_blank_executable_with_valid_metadata(self, tmp_project, suites, side):
        _, executable = suites[side]
        executable.write_text(" \t\n")

        problem = _problem(tmp_project, side)
        assert "file" in problem or "executable" in problem
        assert re.search(r"blank|empty|whitespace", problem)

    def test_unreadable_suite(self, tmp_project, suites, side):
        metadata, _ = suites[side]
        marker = "plum-hidden" if side == "goodhart" else "truncated"
        metadata.write_text('{"generated_code": "' + marker + '",')

        problem = _problem(tmp_project, side)
        assert UNREADABLE.search(problem)

    def test_invalid_utf8_in_suite(self, tmp_project, suites, side):
        metadata, _ = suites[side]
        metadata.write_bytes(metadata.read_bytes() + b"\xff")

        problem = _problem(tmp_project, side)
        assert UNREADABLE.search(problem)

    def test_invalid_suite_data(self, tmp_project, suites, side):
        metadata, _ = suites[side]
        # Pydantic's validation error includes the rejected input value.
        _edit_metadata(metadata, contract_version="plum-hidden" if side == "goodhart" else "bad")

        problem = _problem(tmp_project, side)
        assert UNREADABLE.search(problem)
