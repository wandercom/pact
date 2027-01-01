"""Visible suites must match the planned component and its current contract.

Callers must keep inputs stable during analysis and may replace entries between calls.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from threading import Lock

import pytest
from pydantic import PrivateAttr, field_serializer

from pact.analyzer import analyze_project
from pact.project import ProjectManager
from pact.schemas import ComponentContract, ContractTestSuite, DecompositionTree, FunctionContract
from pact.schemas_tasks import AnalysisFinding, AnalysisReport, FindingCategory, FindingSeverity
from tests.test_analyzer import _suite
from tests.test_boundary_register import _tree
from tests.test_project import tmp_project as tmp_project


def _parent_and_child(parent: str, child: str) -> DecompositionTree:
    tree = _tree(parent, child)
    tree.nodes[parent].children = [child]
    tree.nodes[child].parent_id = parent
    tree.nodes[child].depth = 1
    return tree


def _contract(
    cid: str, version: int, *functions: str, deps: list[str] | None = None,
) -> ComponentContract:
    return ComponentContract(
        component_id=cid, name=cid.title(), version=version, dependencies=deps or [],
        description="Tracks the number of samples collected in the current batch.",
        functions=[
            FunctionContract(
                name=name, description=f"{name.title()} the current batch", inputs=[],
                output_type="int" if name == "count" else "str",
            )
            for name in functions
        ],
    )


def _visible(cid: str, version: int, *functions: str) -> ContractTestSuite:
    suite = _suite(cid, functions=list(functions), categories=["happy_path"] * len(functions))
    suite.contract_version = version
    return suite


def _assert_mismatch(
    finding: AnalysisFinding, cid: str, path: str, field: str,
    expected: str | int, actual: str | int,
):
    assert finding.component_id == cid
    assert finding.category == FindingCategory.consistency
    assert finding.severity == FindingSeverity.error
    assert path in finding.artifacts
    assert path in finding.description
    # The directory name alone cannot supply the expected component_id.
    details = finding.description.replace(path, "")
    assert re.search(rf"\b{field}\b", details)
    assert re.search(rf"\b(?i:expected)\W+{expected}\b", details), details
    assert re.search(rf"\b(?i:actual|got|found)\W+{actual}\b", details), details


def _assert_version_error(report: AnalysisReport, cid: str, expected: int, actual: int):
    assert len(report.errors) == 1, report.findings
    error = report.errors[0]
    _assert_mismatch(
        error, cid, f"tests/{cid}/contract_test_suite.json", "contract_version", expected, actual,
    )
    assert report.warnings == []
    assert not any(f.category == FindingCategory.coverage_gap for f in report.findings)
    assert [f for f in report.findings if f.category == FindingCategory.consistency] == [error]


@pytest.mark.parametrize("version", [3, 5], ids=["older", "newer"])
def test_complete_suite_for_a_different_contract_version(version):
    report = analyze_project(
        _tree("fern"), {"fern": _contract("fern", 4, "count", "fold")},
        {"fern": _visible("fern", version, "count", "fold")},
    )
    _assert_version_error(report, "fern", 4, version)


def test_unplanned_files_cannot_supply_a_matching_pair_by_declared_id():
    contracts = {"fern": _contract("fern", 4, "count"), "old": _contract("fern", 3, "count")}
    suites = {"fern": _visible("fern", 3, "count"), "old": _visible("fern", 4, "count")}

    report = analyze_project(_tree("fern"), contracts, suites)

    _assert_version_error(report, "fern", 4, 3)


def test_coverage_follows_replacements_in_the_same_dictionaries():
    tree = _tree("pebble")
    contracts = {"pebble": _contract("pebble", 3, "count", "reset")}
    suites = {"pebble": _visible("pebble", 3, "count")}

    original = analyze_project(tree, contracts, suites)
    contracts["pebble"] = _contract("pebble", 4, "count", "reset")
    older = analyze_project(tree, contracts, suites)
    suites["pebble"] = _visible("pebble", 4, "count")
    restored = analyze_project(tree, contracts, suites)
    suites["pebble"] = _visible("pebble", 5, "count")
    newer = analyze_project(tree, contracts, suites)

    for report in (original, restored):
        warning, = report.findings
        assert warning.severity == FindingSeverity.warning
        assert warning.category == FindingCategory.coverage_gap
        assert warning.component_id == "pebble"
        assert "reset" in warning.description
    _assert_version_error(older, "pebble", 4, 3)
    _assert_version_error(newer, "pebble", 4, 5)


def test_suite_declaring_another_planned_component_is_reported_under_its_own_key():
    tree = _parent_and_child("reed", "moss")
    contracts = {
        "reed": _contract("reed", 2, "count", deps=["moss"]),
        "moss": _contract("moss", 2, "count"),
    }
    suites = {cid: _visible("moss", 2, "count") for cid in tree.nodes}

    report = analyze_project(tree, contracts, suites)

    assert len(report.findings) == 2
    error, = report.errors
    _assert_mismatch(
        error, "reed", "tests/reed/contract_test_suite.json", "component_id", "reed", "moss",
    )
    assert report.warnings == []
    duplicate, = [f for f in report.findings if f.category == FindingCategory.duplication]
    assert duplicate.severity == FindingSeverity.info
    assert "reed.count" in duplicate.description
    assert "moss.count" in duplicate.description


def test_wrong_suite_id_prevents_function_coverage():
    report = analyze_project(
        _tree("reed"), {"reed": _contract("reed", 2, "count", "reset")},
        {"reed": _visible("moss", 2, "count")},
    )
    error, = report.findings
    _assert_mismatch(
        error, "reed", "tests/reed/contract_test_suite.json", "component_id", "reed", "moss",
    )


def test_wrong_contract_id_prevents_function_coverage():
    report = analyze_project(
        _tree("clay"), {"clay": _contract("sand", 2, "count", "reset")},
        {"clay": _visible("clay", 2, "count")},
    )
    error, = report.findings
    _assert_mismatch(
        error, "clay", "contracts/clay/interface.json", "component_id", "clay", "sand",
    )


@pytest.mark.parametrize("contracts, suites, missing, path, cid, declared", [
    ({"clay": _contract("sand", 2, "count", "reset")}, {}, "no test suite",
     "contracts/clay/interface.json", "clay", "sand"),
    ({}, {"flax": _visible("hemp", 7, "count")}, "no contract",
     "tests/flax/contract_test_suite.json", "flax", "hemp"),
], ids=["missing-suite", "missing-contract"])
def test_id_error_survives_missing_counterpart(contracts, suites, missing, path, cid, declared):
    report = analyze_project(_tree(cid), contracts, suites)

    assert len(report.findings) == 2
    gap, = [f for f in report.errors if f.category == FindingCategory.coverage_gap]
    assert gap.component_id == cid
    assert missing in gap.description
    error, = [f for f in report.errors if f.category == FindingCategory.consistency]
    _assert_mismatch(error, cid, path, "component_id", cid, declared)
    assert gap.id != error.id


def test_equal_declared_ids_can_both_disagree_with_the_plan():
    tree = _tree("birch")
    # The saved tree indexes nodes by key, independently of the embedded ID.
    tree.nodes["birch"].component_id = "ash"
    report = analyze_project(
        tree, {"birch": _contract("ash", 6, "count", "reset")},
        {"birch": _visible("ash", 6, "count")},
    )
    assert len(report.findings) == 2
    for path in ("contracts/birch/interface.json", "tests/birch/contract_test_suite.json"):
        error, = [f for f in report.findings if path in f.artifacts]
        _assert_mismatch(error, "birch", path, "component_id", "birch", "ash")


@pytest.mark.parametrize("contract_id, suite_id, path, declared", [
    ("ash", "birch", "contracts/birch/interface.json", "ash"),
    ("birch", "elm", "tests/birch/contract_test_suite.json", "elm"),
], ids=["wrong-contract-id", "wrong-suite-id"])
def test_version_checked_when_just_one_id_is_wrong(contract_id, suite_id, path, declared):
    report = analyze_project(
        _tree("birch"), {"birch": _contract(contract_id, 6, "count")},
        {"birch": _visible(suite_id, 5, "count")},
    )
    assert len(report.findings) == 2
    identity, = [f for f in report.errors if "component_id" in f.description]
    _assert_mismatch(identity, "birch", path, "component_id", "birch", declared)
    error, = [f for f in report.errors if "contract_version" in f.description]
    _assert_mismatch(
        error, "birch", "tests/birch/contract_test_suite.json", "contract_version", 6, 5,
    )


def test_both_wrong_ids_and_version_have_separate_findings():
    tree = _tree("birch")
    contracts = {"birch": _contract("ash", 6, "count", "reset")}
    suites = {"birch": _visible("elm", 5, "count")}
    report = analyze_project(tree, contracts, suites)

    assert report.summary == "3 error(s), 0 warning(s), 0 info(s)"
    assert len(report.findings) == 3
    assert len({f.id for f in report.findings if f.id}) == 3
    for path, field, expected, actual in [
        ("contracts/birch/interface.json", "component_id", "birch", "ash"),
        ("tests/birch/contract_test_suite.json", "component_id", "birch", "elm"),
        ("tests/birch/contract_test_suite.json", "contract_version", 6, 5),
    ]:
        finding, = [f for f in report.findings if path in f.artifacts and field in f.description]
        _assert_mismatch(finding, "birch", path, field, expected, actual)
    assert tree == _tree("birch")
    assert contracts == {"birch": _contract("ash", 6, "count", "reset")}
    assert suites == {"birch": _visible("elm", 5, "count")}


def test_stale_parent_suite_preserves_dependency_and_child_coverage_checks():
    tree = _parent_and_child("pine", "oak")
    contracts = {
        "pine": _contract("pine", 4, "count", "fold"),
        "oak": _contract("oak", 4, "count", "reset"),
    }
    suites = {"pine": _visible("pine", 3, "fold"), "oak": _visible("oak", 4, "count")}

    report = analyze_project(tree, contracts, suites)

    assert len(report.errors) == 2
    version, = [f for f in report.errors if "contract_version" in f.description]
    _assert_mismatch(
        version, "pine", "tests/pine/contract_test_suite.json", "contract_version", 4, 3,
    )
    dependency, = [f for f in report.errors if "missing dependencies" in f.description]
    assert dependency.category == FindingCategory.consistency
    assert dependency.component_id == "pine"
    assert "oak" in dependency.description
    warning, = report.warnings
    assert warning.category == FindingCategory.coverage_gap
    assert warning.component_id == "oak"
    assert "reset" in warning.description


@pytest.mark.parametrize("options", [["--json"], []], ids=["json", "markdown"])
def test_analyze_reopens_saved_project(tmp_project: ProjectManager, monkeypatch, capsys, options):
    from pact.cli import main

    tree = _parent_and_child("pine", "oak")
    tmp_project.save_tree(tree)
    paths = [tmp_project.tree_path]
    for cid, version in (("pine", 3), ("oak", 4)):
        contract = _contract(cid, version, "count", deps=tree.nodes[cid].children)
        paths.append(tmp_project.save_contract(contract))
        paths.append(tmp_project.save_test_suite(_visible(cid, 3, "count")))
    before = {path: path.read_bytes() for path in paths}

    monkeypatch.setattr("sys.argv", ["pact", "analyze", str(tmp_project.project_dir), *options])
    main()
    output = capsys.readouterr().out

    assert {path: path.read_bytes() for path in paths} == before
    saved = AnalysisReport.model_validate_json(tmp_project.analysis_path.read_bytes())
    _assert_version_error(saved, "oak", 4, 3)
    if options:
        assert AnalysisReport.model_validate_json(output) == saved
    else:
        assert "## ERRORS (1)" in output
        assert f"[oak] [consistency] {saved.errors[0].description}" in output
        assert "[pine]" not in output


def _analyze_in_limited_locale(project: ProjectManager) -> AnalysisReport:
    # A child process keeps the locale away from pytest. Hosts without this locale use ASCII.
    env = {name: value for name, value in os.environ.items() if name != "PYTHONIOENCODING"}
    source = str(Path(__file__).resolve().parents[1] / "src")
    env.update({
        "LC_ALL": "en_US.ISO8859-1",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONUTF8": "0",
        "PYTHONPATH": os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")])),
    })
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pact.cli", "analyze", str(project.project_dir), "--json"],
        env=env, capture_output=True, stdin=subprocess.DEVNULL,
    )
    assert result.returncode == 0, result.stderr
    saved = AnalysisReport.model_validate_json(project.analysis_path.read_bytes())
    assert AnalysisReport.model_validate_json(result.stdout).model_dump() == saved.model_dump()
    return saved


def _declared_ids(finding: AnalysisFinding, path: str) -> list[str]:
    details = finding.description.replace(path, "")
    assert details.isascii(), details
    return [ast.literal_eval(literal) for literal in re.findall(r"'[^']*'", details)]


@pytest.mark.parametrize(
    "declared", ["fern", "moss", "\u677e"], ids=["matching", "ascii", "unencodable"],
)
def test_missing_contract_report_is_saved_in_a_limited_locale(
    tmp_project: ProjectManager, declared,
):
    tree = _tree("fern")
    tmp_project.save_tree(tree)
    tmp_project.save_analysis(analyze_project(tree, {}, {}))
    path = "tests/fern/contract_test_suite.json"
    suite = tmp_project.project_dir / path
    suite.parent.mkdir(parents=True)
    payload = json.dumps({
        "component_id": declared,
        "contract_version": 4,
        "test_cases": [
            {"id": "t1", "description": "Test", "function": "count", "category": "happy_path"},
        ],
    }, separators=(",", ":")).encode("ascii")
    suite.write_bytes(payload)

    report = _analyze_in_limited_locale(tmp_project)
    retry = _analyze_in_limited_locale(tmp_project)

    assert retry.findings == report.findings
    assert retry.summary == report.summary
    assert suite.read_bytes() == payload
    gap, = [f for f in report.errors if f.category == FindingCategory.coverage_gap]
    assert gap.description == "Component 'Fern' (fern) has no contract"
    assert gap.component_id == "fern"
    if declared == "fern":
        assert report.findings == [gap]
        return
    assert len(report.findings) == 2
    assert report.summary == "2 error(s), 0 warning(s), 0 info(s)"
    error, = [f for f in report.errors if f.category == FindingCategory.consistency]
    assert error.component_id == "fern"
    assert error.artifacts == [path]
    assert path in error.description
    assert "component_id" in error.description
    assert "contract_version" not in error.description
    assert _declared_ids(error, path) == ["fern", declared]


@pytest.mark.parametrize("side", ["contract", "suite"])
@pytest.mark.parametrize("declared", [
    "Fern", "\u677e", "caf\u00e9", "cafe\u0301", "fern\u200b", "\U0001f332", "fern\u2028",
], ids=["case", "cjk", "composed", "combining", "zero-width", "astral", "line-separator"])
def test_declared_id_is_reported_in_ascii(side, declared):
    contract_id, suite_id = (declared, "fern") if side == "contract" else ("fern", declared)
    path = "contracts/fern/interface.json" if side == "contract" else (
        "tests/fern/contract_test_suite.json"
    )
    report = analyze_project(
        _tree("fern"), {"fern": _contract(contract_id, 2, "count", "reset")},
        {"fern": _visible(suite_id, 2, "count")},
    )

    error, = report.findings
    assert error.severity == FindingSeverity.error
    assert error.category == FindingCategory.consistency
    assert error.component_id == "fern"
    assert error.artifacts == [path]
    assert path in error.description
    assert _declared_ids(error, path) == ["fern", declared]
    saved = report.model_dump_json(indent=2)
    assert saved.isascii()
    assert AnalysisReport.model_validate_json(saved.encode("ascii")) == report


def test_ascii_ids_keep_their_plain_spelling():
    report = analyze_project(
        _tree("reed"), {"reed": _contract("reed", 2, "count")},
        {"reed": _visible("moss", 2, "count")},
    )
    error, = report.findings
    assert error.description == (
        "component_id mismatch in tests/reed/contract_test_suite.json "
        "(expected 'reed', actual 'moss')"
    )


def test_equivalent_spellings_of_a_planned_name_are_told_apart():
    planned, declared = "caf\u00e9", "cafe\u0301"
    path = f"contracts/{planned}/interface.json"
    report = analyze_project(
        _tree(planned), {planned: _contract(declared, 2, "count", "reset")},
        {planned: _visible(planned, 2, "count")},
    )

    error, = report.findings
    assert error.component_id == planned
    assert error.artifacts == [path]
    assert path in error.description
    assert _declared_ids(error, path) == [planned, declared]
    assert error.description.count(planned) == 1
    assert declared not in error.description


class _RecordingSuite(ContractTestSuite):
    _history: list[int] = PrivateAttr(default_factory=list)
    _lock = PrivateAttr(default_factory=Lock)

    def __copy__(self):
        raise AssertionError("Analysis copied the suite")

    @field_serializer("contract_version")
    def _serialize_version(self, version: int) -> int:
        with self._lock:
            self._history.append(version)
        return version + 1


def test_uses_validated_version_without_copying_or_serializing_the_suite():
    tree = _tree("willow")
    contracts = {"willow": _contract("willow", 4, "count")}
    suite = _RecordingSuite(
        component_id="willow", contract_version=3,
        test_cases=_suite("willow", ["count"]).test_cases,
    )
    suites: dict[str, ContractTestSuite] = {"willow": suite}

    reports = []
    for _ in range(2):
        reports.append(analyze_project(tree, contracts, suites))
        assert suite._history == []
        assert suites["willow"] is suite
        assert suite.contract_version == 3
    for report in reports:
        _assert_version_error(report, "willow", 4, 3)


def test_contract_version_is_read_without_copying_or_serializing_the_contract():
    class LocalContract(ComponentContract):
        _lock = PrivateAttr(default_factory=Lock)

        def __copy__(self):
            raise AssertionError("Analysis copied the contract")

        @field_serializer("version")
        def _serialize_version(self, version: int) -> int:
            raise AssertionError("Analysis serialized the contract")

    contract = LocalContract.model_validate(_contract("willow", 4, "count"), from_attributes=True)
    report = analyze_project(
        _tree("willow"), {"willow": contract}, {"willow": _visible("willow", 3, "count")},
    )
    _assert_version_error(report, "willow", 4, 3)
