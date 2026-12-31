"""Cross-artifact analysis must match saved suites to the planned contracts."""

from __future__ import annotations

import argparse
import re

import pytest

from pact.analyzer import analyze_project
from pact.cli import cmd_analyze
from pact.project import ProjectManager
from pact.schemas import FunctionContract
from pact.schemas_tasks import AnalysisFinding, AnalysisReport, FindingCategory, FindingSeverity
from tests.test_analyzer import _contract, _suite, _tree
from tests.test_project import tmp_project as tmp_project


def _save_plan(project: ProjectManager, versions: dict[str, tuple[int, int]]) -> None:
    """Save a complete plan with (contract version, suite version) for each leaf."""
    project.save_tree(_tree("root", *versions))
    project.save_contract(_contract(
        "root", deps=list(versions),
        description="Coordinates the counters and collects their totals for the final report.",
    ))
    project.save_test_suite(_suite("root"))
    for cid, (version, suite_version) in versions.items():
        contract = _contract(
            cid, description="Counts the items added since the last reset of this counter.",
            functions=[
                FunctionContract(
                    name="count", description="Read total", inputs=[], output_type="int",
                ),
                FunctionContract(
                    name="reset", description="Clear total", inputs=[], output_type="None",
                ),
            ],
        )
        contract.version = version
        suite = _suite(cid, functions=["count", "reset"], categories=["happy_path", "happy_path"])
        suite.contract_version = suite_version
        project.save_contract(contract)
        project.save_test_suite(suite)


def _saved_inputs(project: ProjectManager):
    return {
        path: path.read_bytes()
        for folder in ("decomposition", "contracts", "tests")
        for path in (project.project_dir / folder).rglob("*") if path.is_file()
    }


def _analyze(project: ProjectManager) -> AnalysisReport:
    before = _saved_inputs(project)
    tree = project.load_tree()
    assert tree is not None
    contracts = project.load_all_contracts()
    suites = project.load_all_test_suites()
    report = analyze_project(tree, contracts, suites)
    assert _saved_inputs(project) == before
    assert tree == project.load_tree()
    assert contracts == project.load_all_contracts()
    assert suites == project.load_all_test_suites()
    return report


def _mismatch(report: AnalysisReport, cid: str, artifact: str) -> AnalysisFinding:
    findings = [f for f in report.findings if f.category == FindingCategory.consistency]
    assert [f.component_id for f in findings] == [cid]
    finding = findings[0]
    assert finding.severity == FindingSeverity.error
    assert artifact in finding.artifacts
    return finding


def _version_error(
    report: AnalysisReport, cid: str, expected: int, actual: int,
) -> AnalysisFinding:
    finding = _mismatch(report, cid, f"tests/{cid}/contract_test_suite.json")
    versions = re.findall(r"\d+", finding.description)
    assert str(expected) in versions
    assert str(actual) in versions
    return finding


def test_older_suite_covering_every_function(tmp_project):
    _save_plan(tmp_project, {"fern": (4, 3)})
    _version_error(_analyze(tmp_project), "fern", expected=4, actual=3)


def test_newer_suite_is_also_a_mismatch(tmp_project):
    _save_plan(tmp_project, {"pebble": (2, 5)})
    _version_error(_analyze(tmp_project), "pebble", expected=2, actual=5)


def test_incomplete_suite_only_reports_function_gaps_at_the_matching_version(tmp_project):
    _save_plan(tmp_project, {"fern": (4, 3)})
    suite = _suite("fern", functions=["count"])
    suite.contract_version = 3
    tmp_project.save_test_suite(suite)

    report = _analyze(tmp_project)
    _version_error(report, "fern", expected=4, actual=3)
    assert all(f.category != FindingCategory.coverage_gap for f in report.findings)

    suite.contract_version = 4
    tmp_project.save_test_suite(suite)
    gaps = [f for f in _analyze(tmp_project).warnings if f.category == FindingCategory.coverage_gap]
    assert len(gaps) == 1
    assert gaps[0].component_id == "fern"
    assert "reset" in gaps[0].description


@pytest.mark.parametrize("folder, filename", [
    ("contracts", "interface.json"),
    ("tests", "contract_test_suite.json"),
])
def test_misfiled_artifact_does_not_trigger_version_error(tmp_project, folder, filename):
    _save_plan(tmp_project, {"clay": (2, 2), "sand": (5, 5)})
    directory = tmp_project.project_dir / folder
    (directory / "clay" / filename).write_bytes((directory / "sand" / filename).read_bytes())

    finding = _mismatch(_analyze(tmp_project), "clay", f"{folder}/clay/{filename}")
    assert "sand" in finding.description
    assert "regenerate" not in finding.suggestion.lower()


@pytest.mark.parametrize("contracts, suites, artifact, missing", [
    ({"root": _contract("sand")}, {}, "contracts/root/interface.json", "no test suite"),
    ({}, {"root": _suite("sand")}, "tests/root/contract_test_suite.json", "no contract"),
])
def test_missing_counterpart_does_not_hide_id_mismatch(contracts, suites, artifact, missing):
    report = analyze_project(_tree("root"), contracts, suites)
    finding = _mismatch(report, "root", artifact)
    assert "sand" in finding.description
    gaps = [f for f in report.errors if f.category == FindingCategory.coverage_gap]
    assert len(gaps) == 1
    assert missing in gaps[0].description


def test_suite_from_another_component_with_the_same_functions(tmp_project):
    _save_plan(tmp_project, {"reed": (1, 1), "moss": (1, 1)})
    tests = tmp_project.project_dir / "tests"
    path = tests / "reed" / "contract_test_suite.json"
    path.write_bytes((tests / "moss" / "contract_test_suite.json").read_bytes())

    finding = _mismatch(_analyze(tmp_project), "reed", "tests/reed/contract_test_suite.json")
    assert "reed" in finding.description
    assert "moss" in finding.description


def test_contract_declares_another_component(tmp_project):
    _save_plan(tmp_project, {"clay": (1, 1)})
    contract = tmp_project.load_contract("clay")
    assert contract is not None
    contract.component_id = "sand"
    path = tmp_project.contract_dir("clay") / "interface.json"
    path.write_text(contract.model_dump_json())

    finding = _mismatch(_analyze(tmp_project), "clay", "contracts/clay/interface.json")
    assert "clay" in finding.description
    assert "sand" in finding.description


def test_reopened_project_saves_and_renders_only_the_stale_pair(tmp_project, capsys):
    _save_plan(tmp_project, {"pine": (6, 6), "oak": (7, 6)})
    root = tmp_project.project_dir
    before = _saved_inputs(tmp_project)

    cmd_analyze(argparse.Namespace(project_dir=str(root), json_output=False))
    out = capsys.readouterr().out
    assert _saved_inputs(tmp_project) == before
    report = ProjectManager(root).load_analysis()
    assert isinstance(report, AnalysisReport)
    finding = _version_error(report, "oak", expected=7, actual=6)
    assert all(f.component_id != "pine" for f in report.findings)
    assert "pine" not in finding.description
    assert f"[oak] [consistency] {finding.description}" in out
    assert "[pine]" not in out
