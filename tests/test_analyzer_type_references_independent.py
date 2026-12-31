"""Cross-component input references in saved and reopened Pact projects."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pact.adopt import build_decomposition_tree
from pact.analyzer import analyze_project
from pact.codebase_analyzer import analyze_codebase
from pact.contracts import auto_stub_undefined_types, validate_all_contracts
from pact.drift import build_dependency_graph_from_contracts, select_affected_tests
from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    FieldSpec,
    FunctionContract,
    TestCase,
    TestResults,
    TypeSpec,
)
from pact.schemas_tasks import AnalysisReport, FindingCategory, FindingSeverity


def _tree(children: dict[str, list[str]]) -> DecompositionTree:
    nodes = {}
    for cid, deps in children.items():
        parent = next((key for key, ids in children.items() if cid in ids), "")
        nodes[cid] = DecompositionNode(
            component_id=cid, name=cid.title(), description=f"{cid} component",
            children=deps, parent_id=parent, depth=nodes[parent].depth + 1 if parent else 0,
        )
    return DecompositionTree(root_id="root", nodes=nodes)


class _Project:
    def __init__(self, path: Path, tree: DecompositionTree):
        self.path = path
        self.tree = tree
        self.contracts: dict[str, ComponentContract] = {}
        project = ProjectManager(path)
        # Distinct signatures keep duplication findings out of the report.
        outputs = ("bool", "int", "str", "float", "bytes")
        for index, (cid, node) in enumerate(tree.nodes.items()):
            node.test_results = TestResults(
                total=1, passed=1, failed=0, errors=0, timestamp="2026-01-01T00:00:00Z",
            )
            fn = FunctionContract(
                name=f"draw_{index}", description="Draw the supplied shape",
                inputs=[FieldSpec(name="shape", type_ref="str")],
                output_type=outputs[index],
            )
            self.contracts[cid] = ComponentContract(
                component_id=cid, name=node.name, dependencies=node.children,
                description="Draw a single shape on the canvas using the supplied coordinates.",
                functions=[fn],
            )
            project.save_test_suite(ContractTestSuite(
                component_id=cid, contract_version=1,
                test_cases=[TestCase(
                    id="t0", description="Draw a square", function=fn.name, category="happy_path",
                )],
            ))
        project.save_tree(tree)
        self.suites = project.load_all_test_suites()
        assert self.suites.keys() == tree.nodes.keys()

    def exports(self, cid: str, *names: str):
        self.contracts[cid].types = [TypeSpec(name=name, kind="struct") for name in names]

    def input(self, cid: str, expression: str):
        self.contracts[cid].functions[0].inputs[0].type_ref = expression

    def stub(self):
        for cid, contract in self.contracts.items():
            self.contracts[cid], _ = auto_stub_undefined_types(contract)

    def analyze(self, validate: bool = False) -> AnalysisReport:
        project = ProjectManager(self.path)
        for contract in self.contracts.values():
            project.save_contract(contract)

        reopened = ProjectManager(self.path)
        tree = reopened.load_tree()
        assert tree is not None
        assert tree == self.tree
        contracts = reopened.load_all_contracts()
        suites = reopened.load_all_test_suites()
        assert contracts == self.contracts
        assert suites == self.suites
        if validate:
            result = validate_all_contracts(tree, contracts, suites)
            assert result.passed, result.details
        report = analyze_project(tree, contracts, suites)
        assert tree == self.tree == reopened.load_tree()
        assert suites == self.suites == reopened.load_all_test_suites()
        return report

    def check_missing(self, report: AnalysisReport, owner: str, name: str, *consumers: str):
        assert sorted(f.component_id for f in report.findings) == sorted(consumers)
        for finding in report.findings:
            assert finding.category == FindingCategory.consistency
            assert finding.severity == FindingSeverity.warning
            description = finding.description
            assert self.contracts[finding.component_id].functions[0].name in description
            reference = f"{owner}.{name}"
            assert re.search(rf"{re.escape(reference)}(?![\w\]])", description)
            assert f"reference '{reference}'" in description
            assert f"missing type '{name}'" in description
            assert "unknown component" not in description.lower()
            assert "type" in description.lower()
            assert "|" not in description
            if "." in owner or "." in name:
                assert re.search(rf"(?<![\w.]){re.escape(owner)}(?![\w.])", description)


@pytest.fixture
def project(tmp_path) -> _Project:
    project = _Project(tmp_path, _tree({"root": ["ridge"], "ridge": ["shell"], "shell": []}))
    project.exports("shell", "Outline")
    return project


@pytest.fixture
def shared(tmp_path) -> _Project:
    project = _Project(tmp_path, _tree({
        "root": ["ridge", "valley"], "ridge": ["shell"], "valley": [], "shell": [],
    }))
    project.contracts["valley"].dependencies = ["shell"]
    project.exports("shell", "Outline")
    for cid in ("ridge", "valley"):
        project.input(cid, "shell.Outline")
    return project


def test_both_consumers_change_and_restore_inputs(shared):
    assert shared.analyze().findings == []
    for cid in ("ridge", "valley"):
        shared.input(cid, "shell.Outlinex")
    report = shared.analyze()
    for cid in ("ridge", "valley"):
        shared.input(cid, "shell.Outline")
    assert shared.analyze().findings == []
    shared.check_missing(report, "shell", "Outlinex", "ridge", "valley")


def test_removing_and_restoring_shared_export(shared):
    assert shared.analyze().findings == []
    shared.exports("shell")
    report = shared.analyze()
    graph = build_dependency_graph_from_contracts(shared.path / "contracts")
    assert select_affected_tests(["shell"], graph) == ["ridge", "root", "shell", "valley"]
    shared.exports("shell", "Outline")
    assert shared.analyze().findings == []
    shared.check_missing(report, "shell", "Outline", "ridge", "valley")


def test_unused_bracket_export_does_not_change_boundaries(project):
    reports = []
    for names in (("Outline", "Outline]"), ("Outline",)):
        project.exports("shell", *names)
        project.input("ridge", "shell.Outline | list[shell.Outline] | str")
        valid = project.analyze()
        assert valid.findings == []
        project.input("ridge", "shell.Outline | list[shell.Outlinex] | str")
        reports.append((valid, project.analyze()))
    for before, after in zip(*reports):
        assert before.findings == after.findings
        assert before.summary == after.summary
    project.check_missing(reports[0][1], "shell", "Outlinex", "ridge")


def test_union_after_bracket_export(project):
    project.exports("shell", "Outline", "Outline]")
    project.input("ridge", "shell.Outline | list[shell.Outline] | shell.Outlinex")
    project.check_missing(project.analyze(), "shell", "Outlinex", "ridge")


@pytest.mark.parametrize("source, owner", [
    (" shell.ts", " shell"),
    ("app/(admin)/shell.ts", "app_(admin)_shell"),
    ("app/[id]/shell.ts", "app_[id]_shell"),
    ("legacy's.ts", "legacy's"),
    ("legacy,shell.ts", "legacy,shell"),
])
def test_adopted_component(tmp_path, source, owner):
    path = tmp_path / source
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("export function draw(): number { return 1; }\n")
    tree = build_decomposition_tree(analyze_codebase(tmp_path, language="typescript"))
    assert tree.nodes[owner].component_id == owner
    project = _Project(tmp_path, tree)
    if owner not in project.contracts["root"].dependencies:
        project.contracts["root"].dependencies.append(owner)
    project.exports(owner, "Outline")
    project.input("root", f"{owner}.Outline")
    assert project.analyze().findings == []
    project.input("root", f"{owner}.Outlinex")
    project.check_missing(project.analyze(), owner, "Outlinex", "root")
    project.input("root", f"list[{owner}.Outline]")
    assert project.analyze().findings == []
    project.input("root", f"list[{owner}.Outlinex]")
    project.check_missing(project.analyze(), owner, "Outlinex", "root")


@pytest.mark.parametrize("name", ["Outline", "Outlinex"])
def test_closing_bracket_in_adopted_owner(tmp_path, name):
    (tmp_path / "part]shell.ts").write_text("export function draw(): number { return 1; }\n")
    tree = build_decomposition_tree(analyze_codebase(tmp_path, language="typescript"))
    owner = "part]shell"
    assert tree.nodes[owner].component_id == owner
    project = _Project(tmp_path, tree)
    if owner not in project.contracts["root"].dependencies:
        project.contracts["root"].dependencies.append(owner)
    project.exports(owner, "Outline")
    project.input("root", "part]shell.Outline")
    assert project.analyze().findings == []

    project.input("root", f"part]shell.Outline | list[part]shell.{name}]")
    report = project.analyze()
    if name == "Outline":
        assert report.findings == []
    else:
        project.check_missing(report, owner, name, "root")


def test_deeply_grouped_second_reference(project):
    prefix = "shell.Outline | " + "(" * 1050
    suffix = ")" * 1050
    project.input("ridge", prefix + "shell.Outline" + suffix)
    assert project.analyze().findings == []
    project.input("ridge", prefix + "shell.Outlinex" + suffix)
    project.check_missing(project.analyze(), "shell", "Outlinex", "ridge")


@pytest.mark.parametrize("container", ["list[str]", "tuple[str, ...]"])
def test_union_with_builtin_container(project, container):
    project.input("ridge", f"shell.Outline | {container}")
    assert project.analyze().findings == []
    project.input("ridge", f"shell.Outlinex | {container}")
    project.check_missing(project.analyze(), "shell", "Outlinex", "ridge")


def test_generated_export_cannot_consume_union_separator(project):
    project.input("shell", "Outline | list[str]")
    project.input("ridge", "shell.Outline | list[str]")
    project.stub()
    assert "Outline | list" in {t.name for t in project.contracts["shell"].types}
    assert project.analyze(validate=True).findings == []
    project.input("ridge", "shell.Outlinex | list[str]")
    project.stub()
    project.check_missing(project.analyze(), "shell", "Outlinex", "ridge")


@pytest.mark.parametrize("name", ["v2.Outline", "v_2.(draft)[id]_Outline"])
def test_complete_export_name(project, name):
    project.exports("shell", name)
    project.input("ridge", f"shell.{name}")
    project.stub()
    assert project.analyze().findings == []
    project.exports("shell")
    project.check_missing(project.analyze(), "shell", name, "ridge")


def test_longest_owner_cannot_fall_back(tmp_path):
    project = _Project(tmp_path, _tree({
        "root": ["shell", "shell.v2"], "shell": [], "shell.v2": [],
    }))
    project.exports("shell", "Legacy")
    project.exports("shell.v2", "Outline")
    project.input("root", "shell.v2.Outline")
    project.stub()
    assert project.analyze().findings == []
    project.exports("shell.v2")
    project.exports("shell", "Legacy", "v2.Outline")
    project.check_missing(project.analyze(), "shell.v2", "Outline", "root")


@pytest.mark.parametrize("reference", ["legacy,shell.Outline", "shellfish.(admin)_[id].Outline"])
def test_unknown_component_keeps_whole_reference(project, reference):
    project.input("ridge", reference)
    finding, = project.analyze().findings
    assert finding.component_id == "ridge"
    assert finding.category == FindingCategory.consistency
    assert finding.severity == FindingSeverity.warning
    assert project.contracts["ridge"].functions[0].name in finding.description
    assert "unknown component" in finding.description.lower()
    assert reference in finding.description
    assert reference in finding.suggestion


@pytest.mark.parametrize("nested", [
    "(tuple[str, ...] | shell.Outline)",
    'list["shell.Outline"]',
    "list[dict[str, shell.Outline]]",
    'list["dict[str, shell.Outline]"]',
    'list["shell.Outline | str"]',
    'Annotated["shell.Outline", "label"]',
])
def test_nested_second_reference(project, nested):
    expression = f"shell.Outline | {nested}"
    project.input("ridge", expression)
    assert project.analyze().findings == []
    project.input("ridge", "shell.Outline | " + nested.replace("Outline", "Outlinex"))
    project.check_missing(project.analyze(), "shell", "Outlinex", "ridge")


@pytest.mark.parametrize("value", ['Literal["shell.Outlinex"]', 'Annotated[str, "shell.Outlinex"]'])
def test_non_type_arguments_are_ignored(project, value):
    project.input("ridge", f"shell.Outline | {value}")
    assert project.analyze().findings == []


@pytest.mark.parametrize("expression, reference", [
    ("list[legacy,shell.Outline]", "legacy,shell.Outline"),
    ('" shell.Outline"', " shell.Outline"),
])
def test_unknown_owner_inside_expression(project, expression, reference):
    project.input("ridge", expression)
    finding, = project.analyze().findings
    assert "unknown component" in finding.description
    assert f"'{reference}'" in finding.description
    assert f"'{reference}'" in finding.suggestion


@pytest.mark.parametrize("expression, name, prefix", [
    ("shell.v2.(draft)[id]", "v2.(draft)[id]", "v2.(draft)"),
    ('"shell.Outline "', "Outline ", "Outline"),
])
def test_export_prefix_is_insufficient(project, expression, name, prefix):
    project.input("ridge", expression)
    project.exports("shell", prefix)
    project.check_missing(project.analyze(), "shell", name, "ridge")
    project.exports("shell", name)
    assert project.analyze().findings == []


def test_repeated_reference_warns_once_per_function(project):
    project.input("ridge", "shell.Outlinex | list[shell.Outlinex]")
    project.check_missing(project.analyze(), "shell", "Outlinex", "ridge")


@pytest.mark.parametrize("expression", [
    'shell.Outline | list["shell.Outline",]',
    'shell.Outline | list["shell.Outline"]',
])
def test_optional_trailing_comma_in_list(project, expression):
    project.input("ridge", expression)
    project.stub()
    assert project.analyze(validate=True).findings == []


def test_trailing_comma_cannot_match_export(project):
    project.exports("shell", "Outline", "Outlinex,")
    project.input("ridge", "shell.Outline | list[shell.Outlinex, ]")
    project.check_missing(project.analyze(), "shell", "Outlinex", "ridge")
