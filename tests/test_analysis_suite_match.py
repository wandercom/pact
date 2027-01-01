"""Cross-artifact analysis must match saved suites to the planned contracts."""

from __future__ import annotations

import argparse
import re
from dataclasses import field
from datetime import timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from threading import Lock

import pytest
from pydantic import Base64Bytes, BaseModel, ConfigDict, PrivateAttr, RootModel, model_serializer
from pydantic.dataclasses import dataclass

from pact.analyzer import analyze_project
from pact.cli import cmd_analyze
from pact.project import ProjectManager
from pact.schemas import ComponentContract, ContractTestSuite, FunctionContract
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
    assert f"expected {expected}, got {actual}" in finding.description
    return finding


def test_older_suite_covering_every_function(tmp_project):
    _save_plan(tmp_project, {"fern": (4, 3)})
    _version_error(_analyze(tmp_project), "fern", expected=4, actual=3)


def test_newer_suite_is_also_a_mismatch(tmp_project):
    _save_plan(tmp_project, {"pebble": (2, 5)})
    _version_error(_analyze(tmp_project), "pebble", expected=2, actual=5)


class _TaggedVersion(BaseModel):
    tag: str

    @model_serializer(when_used="json")
    def as_number(self) -> int:
        return int(self.tag.removeprefix("v"))


class _Seconds(RootModel[timedelta]):
    model_config = ConfigDict(ser_json_timedelta="float")


@dataclass
class _Digits:
    digits: list[int] | tuple[int, ...]

    @model_serializer(when_used="json")
    def as_number(self) -> int:
        return int("".join(map(str, self.digits)))


class _Version(Enum):
    CURRENT = "4"
    PADDED = " +0_4.00 "
    ZERO = "-0"
    NEGATIVE = "-2"
    INVALID = "v3"
    EMPTY = ""
    NULL = None
    FRACTION = 4.5
    BYTES = b"4"
    WRAPPED = RootModel[object](RootModel[str](" +0_4.00 "))
    STALE = RootModel[int](3)
    ENCODED = RootModel[Base64Bytes](b"4444")
    TAGGED = _TaggedVersion(tag="v4")
    SECONDS = _Seconds(timedelta(seconds=4))
    DIGITS = _Digits([0, 4])
    NESTED = RootModel[object](_Digits((4,)))


def _analyze_python_versions(expected: object, actual: object) -> AnalysisReport:
    """Build a partial Fern suite through the Python API, before any JSON round trip."""
    contract = _contract("fern", functions=[
        FunctionContract(name="count", description="Read total", inputs=[], output_type="int"),
        FunctionContract(name="reset", description="Clear total", inputs=[], output_type="None"),
    ])
    suite = _suite("fern", functions=["count"])
    contracts = {
        "root": _contract("root", deps=["fern"]),
        "fern": ComponentContract.model_validate({**contract.model_dump(), "version": expected}),
    }
    suites = {
        "root": _suite("root"),
        "fern": ContractTestSuite.model_validate({
            **suite.model_dump(), "contract_version": actual,
        }),
    }
    contract_version = contracts["fern"].version
    suite_version = suites["fern"].contract_version
    report = analyze_project(_tree("root", "fern"), contracts, suites)
    assert contracts["fern"].version is contract_version
    assert suites["fern"].contract_version is suite_version
    return report


@pytest.mark.parametrize("expected, actual", [
    (4, 4),
    (4, Enum("V", {"FOUR": 4}).FOUR),
    (4, Enum("V", {"FOUR": RootModel[int](4)}).FOUR),
    (4, _Version.CURRENT),
    (4, _Version.BYTES),
    (_Version.CURRENT, 4),
    (_Version.WRAPPED, 4),
    (_Version.ENCODED, 4444),
    (4, _Version.TAGGED),
    (4, _Version.SECONDS),
    (4, _Version.DIGITS),
    (_Version.NESTED, 4),
    (_Version.PADDED, _Version.CURRENT),
    (0, _Version.ZERO),
    (_Version.NEGATIVE, -2),
])
def test_matching_python_suite_version_keeps_function_gap(expected, actual):
    report = _analyze_python_versions(expected, actual)
    assert report.errors == []
    gaps = [f for f in report.warnings if f.category == FindingCategory.coverage_gap]
    assert [f.description for f in gaps] == ["Function 'reset' in 'Fern' has no test cases"]


@pytest.mark.parametrize("expected, actual, message", [
    (4, 3, "expected 4, got 3"),
    (4, _Version.STALE, "expected 4, got 3"),
    (3, _Version.TAGGED, "expected 3, got 4"),
    (4, _Version.INVALID, "expected 4, got 'v3'"),
    (_Version.INVALID, 4, "expected 'v3', got 4"),
    (4, _Version.EMPTY, "expected 4, got ''"),
    (4, _Version.NULL, "expected 4, got None"),
    (4, _Version.FRACTION, "expected 4, got 4.5"),
])
def test_mismatched_python_suite_version_reports_actual_value(expected, actual, message):
    report = _analyze_python_versions(expected, actual)
    finding = _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert message in finding.description
    assert all(f.category != FindingCategory.coverage_gap for f in report.findings)


def test_version_mismatch_preserves_digits_beyond_python_string_limit():
    report = _analyze_python_versions(10**4500, -(10**4500))
    finding = _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    digits = "1" + "0" * 4500
    assert f"expected {digits}, got -{digits}" in finding.description


def test_malformed_enum_payload_with_an_oversized_integer_is_reported():
    class Version(Enum):
        INVALID = [10**4500]
        OTHER = [10**4500 + 1]

    report = _analyze_python_versions(4, Version.INVALID)
    finding = _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert "expected 4, got " in finding.description
    assert all(f.category != FindingCategory.coverage_gap for f in report.findings)

    # The fallback text for two unprintable lists cannot establish equality.
    report = _analyze_python_versions(Version.OTHER, Version.INVALID)
    _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert all(f.category != FindingCategory.coverage_gap for f in report.findings)


@pytest.mark.parametrize("left, right", [
    ({"major": 4, "minor": 1}, {"minor": 1, "major": 4}),
    (Decimal("4.25"), Decimal("4.250")),
    (Decimal("4.5"), 4.5),
    (2.0**64, 2**64),
    (bytearray(b"4"), 4),
    (Path("4"), 4),
])
def test_equal_enum_payloads_do_not_depend_on_display_text(left, right):
    class ContractVersion(Enum):
        CURRENT = left

    class SuiteVersion(Enum):
        CURRENT = right

    report = _analyze_python_versions(ContractVersion.CURRENT, SuiteVersion.CURRENT)
    assert report.errors == []
    gaps = [f for f in report.warnings if f.category == FindingCategory.coverage_gap]
    assert [f.description for f in gaps] == ["Function 'reset' in 'Fern' has no test cases"]


def test_incomparable_enum_payloads_do_not_get_coverage():
    class Version(Enum):
        INVALID = Decimal("sNaN")

    report = _analyze_python_versions(Version.INVALID, Version.INVALID)
    finding = _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert "sNaN" in finding.description
    assert all(f.category != FindingCategory.coverage_gap for f in report.findings)


def test_analysis_does_not_consume_an_enum_payload():
    class Version(Enum):
        INVALID = iter([4, 5])

    report = _analyze_python_versions(4, Version.INVALID)
    _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert list(Version.INVALID.value) == [4, 5]


def test_analysis_does_not_consume_an_iterator_inside_a_root_model():
    versions = iter([4, 5])
    wrapped = Enum("V", {"INVALID": RootModel[object](versions)}).INVALID
    report = _analyze_python_versions(4, wrapped)
    _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert list(versions) == [4, 5]


@pytest.mark.parametrize("include_in_repr", [False, True])
def test_unset_dataclass_field_does_not_interrupt_analysis(include_in_repr):
    @dataclass
    class Incomplete:
        number: int
        detail: str = field(init=False, repr=include_in_repr)

    wrapped = Enum("V", {"INVALID": Incomplete(3)}).INVALID
    report = _analyze_python_versions(4, wrapped)
    _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert not hasattr(wrapped.value, "detail")


def test_version_serializer_sees_its_declared_enum_and_ignores_private_state():
    class Version(RootModel[_Version]):
        @model_serializer(when_used="json")
        def as_number(self) -> int:
            return self.root.value.root

    class LocalVersion(_TaggedVersion):
        _lock = PrivateAttr(default_factory=Lock)

    class AliasedVersion(RootModel[int]):
        @model_serializer(when_used="json")
        def as_number(self, info) -> int:
            return self.root + 1 if info.by_alias else self.root

    for model in (Version(_Version.STALE), LocalVersion(tag="v3"), AliasedVersion(3)):
        wrapped = Enum("V", {"THREE": model}).THREE
        report = _analyze_python_versions(3, wrapped)
        assert report.errors == []
        gaps = [f for f in report.warnings if f.category == FindingCategory.coverage_gap]
        assert [f.description for f in gaps] == ["Function 'reset' in 'Fern' has no test cases"]


def test_version_serializer_preserves_unset_fields_and_private_state():
    class Version(BaseModel):
        number: int = 4
        _history: list[int] = PrivateAttr(default_factory=list)

        @model_serializer(when_used="json")
        def as_number(self) -> int:
            self._history.append(self.number)
            return self.number if "number" in self.model_fields_set else 3

    for model, expected in ((Version(), 3), (Version(number=4), 4)):
        wrapped = Enum("V", {"CURRENT": model}).CURRENT
        report = _analyze_python_versions(expected, wrapped)
        assert report.errors == []
        assert model._history == []


def test_repeated_model_references_do_not_hide_a_serializable_version():
    class Revision(_TaggedVersion):
        history: list[object]

    revision = Revision(tag="v4", history=[])
    revision.history.extend([revision, revision])
    wrapped = Enum("V", {"FOUR": revision}).FOUR
    report = _analyze_python_versions(4, wrapped)
    assert report.findings == _analyze_python_versions(4, 4).findings
    assert len(revision.history) == 2
    assert all(entry is revision for entry in revision.history)


def test_serializing_a_nested_enum_cannot_change_the_next_analysis():
    class Version(RootModel[int]):
        @model_serializer(when_used="json")
        def as_number(self) -> int:
            number = self.root
            self.root += 1
            return number

    member = Enum("V", {"FOUR": Version(4)}).FOUR
    nested = Enum("Outer", {"FOUR": RootModel[object](member)}).FOUR
    first = _analyze_python_versions(4, nested)
    assert first.errors == []
    assert _analyze_python_versions(4, nested).findings == first.findings
    assert member.value.root == 4


def test_failed_version_serialization_leaves_the_model_intact():
    class BrokenVersion(RootModel[int]):
        @model_serializer(when_used="json")
        def as_number(self) -> int:
            self.root = 0
            raise ValueError("Cannot encode version")

    wrapped = Enum("V", {"INVALID": BrokenVersion(3)}).INVALID
    report = _analyze_python_versions(4, wrapped)
    finding = _mismatch(report, "fern", "tests/fern/contract_test_suite.json")
    assert "3" in finding.description
    assert wrapped.value.root == 3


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
    assert "expected 'reed', got 'moss'" in finding.description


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
    assert "expected 'clay', got 'sand'" in finding.description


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
