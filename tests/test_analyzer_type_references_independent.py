"""Cross-component input references in saved projects."""

from __future__ import annotations

from pathlib import Path

import pytest

from pact.adopt import build_decomposition_tree
from pact.analyzer import analyze_project
from pact.contracts import auto_stub_undefined_types, validate_all_contracts
from pact.drift import build_dependency_graph_from_contracts, select_affected_tests
from pact.project import ProjectManager
from pact.schemas import ComponentContract, TestResults, TypeSpec
from pact.schemas_tasks import AnalysisReport, FindingCategory
from pact.schemas_testgen import CodebaseAnalysis, ExtractedFunction, SourceFile
from tests.test_analyzer import _contract, _suite, _tree


def _drawing_contracts(owner: str) -> dict[str, ComponentContract]:
    contracts = {
        "root": _contract("root", deps=["ridge", "valley"]),
        "ridge": _contract("ridge", deps=[owner]),
        "valley": _contract("valley", deps=[owner]),
        owner: _contract(owner, types=["Outline"]),
    }
    contracts[owner].functions[0].output_type = "Outline"
    for cid, name, output in (("ridge", "draw", "str"), ("valley", "measure", "int")):
        fn = contracts[cid].functions[0]
        fn.name = name
        fn.inputs[0].type_ref = f"{owner}.Outline"
        fn.output_type = output
    return contracts


@pytest.fixture
def contracts() -> dict[str, ComponentContract]:
    return _drawing_contracts("shell")


def _analyze(
    tmp_path: Path,
    contracts: dict[str, ComponentContract],
    *,
    validate: bool = False,
) -> AnalysisReport:
    project = ProjectManager(tmp_path)
    tree = _tree(*contracts, root_children=contracts["root"].dependencies)
    if "ridge" in contracts:
        provider, = contracts["ridge"].dependencies
        tree.nodes["ridge"].children = [provider]
        tree.nodes[provider].parent_id = "ridge"
        tree.nodes[provider].depth = 2
    for cid, contract in contracts.items():
        contract.description = "Draws and measures the outline of a ridge in a landscape."
        tree.nodes[cid].test_results = TestResults(total=1, passed=1, failed=0, errors=0)
        project.save_contract(contract)
        project.save_test_suite(_suite(cid, [contract.functions[0].name]))
    project.save_tree(tree)

    reopened = ProjectManager(tmp_path)
    saved = reopened.load_tree()
    assert saved is not None
    fresh = reopened.load_all_contracts()
    suites = reopened.load_all_test_suites()
    assert fresh == contracts
    if validate:
        result = validate_all_contracts(saved, fresh, suites)
        assert result.passed
        assert result.details == []

    report = analyze_project(saved, fresh, suites)
    for snapshot in (saved, reopened.load_tree()):
        assert snapshot is not None
        for cid, node in tree.nodes.items():
            assert snapshot.nodes[cid].test_results == node.test_results
    return report


def _assert_clean(report: AnalysisReport):
    assert report.findings == []
    assert report.summary == "0 error(s), 0 warning(s), 0 info(s)"


def _assert_missing(report: AnalysisReport, ref: str, consumers: set[str]):
    assert len(report.findings) == len(consumers)
    assert {f.component_id for f in report.findings} == consumers
    for finding in report.findings:
        assert finding.category == FindingCategory.consistency
        assert ref in finding.description
        assert "unknown component" not in finding.description.lower()


def test_missing_export_reported_for_each_consumer(tmp_path, contracts):
    for cid in ("ridge", "valley"):
        contracts[cid].functions[0].inputs[0].type_ref = "shell.Outlinex"
    _assert_missing(_analyze(tmp_path, contracts), "shell.Outlinex", {"ridge", "valley"})


def test_removed_and_restored_export(tmp_path, contracts):
    _assert_clean(_analyze(tmp_path, contracts))
    outline = contracts["shell"].types.pop()
    contracts["shell"].functions[0].output_type = "float"
    _assert_missing(_analyze(tmp_path, contracts), "shell.Outline", {"ridge", "valley"})
    contracts["shell"].types.append(outline)
    contracts["shell"].functions[0].output_type = outline.name
    _assert_clean(_analyze(tmp_path, contracts))


def test_saved_dependencies_select_transitive_tests(tmp_path, contracts):
    contracts["ridge"].functions[0].inputs[0].type_ref = "shell.Outlinex"
    report = _analyze(tmp_path, contracts)
    graph = build_dependency_graph_from_contracts(tmp_path / "contracts")
    assert select_affected_tests(["shell"], graph) == ["ridge", "root", "shell", "valley"]
    _assert_missing(report, "shell.Outlinex", {"ridge"})


@pytest.mark.parametrize("ref", [
    "shell.Outline",
    "shell.Outline | list[str]",
    "shell.Outline | tuple[str, ...]",
    "shell.Outline | (tuple[str, ...] | list[str])",
    'shell.Outline | list["shell.Outline"]',
    'shell.Outline | Literal["shell.Outlinex"]',
    'shell.Outline | Annotated[str, "shell.Outlinex"]',
])
def test_valid_input(tmp_path, contracts, ref):
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    _assert_clean(_analyze(tmp_path, contracts))


@pytest.mark.parametrize("ref", ["shell.Outline | list[str]", "shell.Outlinex | list[str]"])
def test_union_with_auto_stubbed_provider(tmp_path, contracts, ref):
    contracts["shell"].functions[0].inputs[0].type_ref = "Outline | list[str]"
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    for cid, contract in contracts.items():
        contracts[cid], _ = auto_stub_undefined_types(contract)
    if ref == "shell.Outline | list[str]":
        _assert_clean(_analyze(tmp_path, contracts, validate=True))
    else:
        _assert_missing(_analyze(tmp_path, contracts), "shell.Outlinex", {"ridge"})


def test_union_with_bracket_in_export(tmp_path, contracts):
    contracts["shell"].types.append(TypeSpec(name="Outline[", kind="struct"))
    contracts["ridge"].functions[0].inputs[0].type_ref = "shell.Outline[ | list[str]"
    _assert_clean(_analyze(tmp_path, contracts))


@pytest.mark.parametrize("ref", [
    "shell.Outline | (tuple[str, ...] | shell.Outlinex)",
    'shell.Outline | list["shell.Outlinex"]',
    'shell.Outline | Annotated["shell.Outlinex", "label"]',
    "shell.Outline | list[dict[str, shell.Outlinex]]",
])
def test_missing_nested_export(tmp_path, contracts, ref):
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    _assert_missing(_analyze(tmp_path, contracts), "shell.Outlinex", {"ridge"})


@pytest.mark.parametrize("name", ["v2.Outline", "v_2.(draft)[id]_Outline"])
def test_entire_suffix_is_the_export_name(tmp_path, contracts, name):
    contracts["shell"].types.append(TypeSpec(name=name, kind="struct"))
    contracts["ridge"].functions[0].inputs[0].type_ref = f"shell.{name}"
    for cid, contract in contracts.items():
        contracts[cid], _ = auto_stub_undefined_types(contract)
    _assert_clean(_analyze(tmp_path, contracts, validate=True))


@pytest.mark.parametrize("ref", [
    "shell.v2.Outline",
    "shell.(draft)_[id].Outline",
    "shell.Outlinex | list[str]",
    "shell.Outlinex | tuple[str, ...]",
])
def test_missing_name_is_not_reduced_to_a_valid_export(tmp_path, contracts, ref):
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    expected = "shell.Outlinex" if "|" in ref else ref
    _assert_missing(_analyze(tmp_path, contracts), expected, {"ridge"})


def _adopted_contracts(owner: str) -> dict[str, ComponentContract]:
    contracts = _drawing_contracts(owner)
    del contracts["valley"]
    contracts["root"].dependencies = ["ridge"]
    return contracts


@pytest.fixture(params=[
    ("app/(admin)/shell.ts", "app_(admin)_shell"),
    ("app/[id]/shell.ts", "app_[id]_shell"),
    ("legacy,shell.ts", "legacy,shell"),
])
def owner(request, tmp_path):
    path, expected = request.param
    analysis = CodebaseAnalysis(
        root_path=str(tmp_path),
        language="typescript",
        source_files=[SourceFile(path=path, functions=[ExtractedFunction(name="draw")])],
    )
    leaf, = build_decomposition_tree(analysis).leaves()
    assert leaf.component_id == expected
    return leaf.component_id


def test_adopted_component_id(tmp_path, owner):
    contracts = _adopted_contracts(owner)
    for cid, contract in contracts.items():
        contracts[cid], _ = auto_stub_undefined_types(contract)
    _assert_clean(_analyze(tmp_path, contracts, validate=True))


def test_unknown_adopted_owner_keeps_full_name(tmp_path, contracts, owner):
    ref = f"{owner}.Outline"
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    finding, = _analyze(tmp_path, contracts).findings
    assert finding.category == FindingCategory.consistency
    assert finding.component_id == "ridge"
    assert f"'{ref}'" in finding.description
    assert "unknown component" in finding.description.lower()


def test_missing_export_on_adopted_component(tmp_path, owner):
    contracts = _adopted_contracts(owner)
    ref = f"{owner}.Outlinex"
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    _assert_missing(_analyze(tmp_path, contracts), ref, {"ridge"})


@pytest.fixture
def versions():
    contracts = {
        "root": _contract("root", deps=["shell", "shell.v2"]),
        "shell": _contract("shell", types=["Legacy"]),
        "shell.v2": _contract("shell.v2", types=["Outline"]),
    }
    contracts["shell"].functions[0].output_type = "Legacy"
    contracts["shell.v2"].functions[0].output_type = "Outline"
    contracts["root"].functions[0].inputs[0].type_ref = "shell.v2.Outline"
    contracts["root"], _ = auto_stub_undefined_types(contracts["root"])
    return contracts


def test_longest_component_prefix(tmp_path, versions):
    _assert_clean(_analyze(tmp_path, versions))


def test_missing_export_cannot_fall_back_to_shorter_owner(tmp_path, versions):
    versions["shell"].types.append(TypeSpec(name="v2.Outline", kind="struct"))
    versions["shell.v2"].types[0].name = "Other"
    versions["shell.v2"].functions[0].output_type = "Other"
    _assert_missing(_analyze(tmp_path, versions), "shell.v2.Outline", {"root"})


def test_unknown_reference_is_not_shortened(tmp_path, contracts):
    ref = "shellfish.(admin)_[id].Outline"
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    finding, = _analyze(tmp_path, contracts).findings
    assert finding.category == FindingCategory.consistency
    assert finding.component_id == "ridge"
    assert "unknown component" in finding.description.lower()
    assert ref in finding.description
    assert "'shellfish'" not in finding.suggestion
    assert "'shellfish.(admin)_[id]'" not in finding.suggestion


@pytest.mark.parametrize("ref", ["app_[id]_shell.Outline[v2]", "app_[id]_shell.Outline"])
def test_unknown_bracketed_component(tmp_path, contracts, ref):
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    for cid, contract in contracts.items():
        contracts[cid], _ = auto_stub_undefined_types(contract)
    finding, = _analyze(tmp_path, contracts, validate=True).findings
    assert finding.category == FindingCategory.consistency
    assert finding.component_id == "ridge"
    assert f"'{ref}'" in finding.description
    assert "unknown component" in finding.description.lower()
