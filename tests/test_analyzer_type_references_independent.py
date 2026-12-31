"""Cross-component input references in saved and reopened Pact projects."""

from __future__ import annotations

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


def _draw(ref, name="draw_1", output="str"):
    return FunctionContract(
        name=name, description="Draw the supplied shape on the canvas.",
        inputs=[FieldSpec(name="shape", type_ref=ref)], output_type=output,
    )


def _contracts(owner="shell", consumer="ridge"):
    return {
        cid: ComponentContract(
            component_id=cid, name=cid.title(),
            description="Draws the supplied shape on a canvas with a fixed scale.",
            dependencies=[owner] if cid == consumer else [],
            functions=[_draw(f"{owner}.Outline")] if cid == consumer else [],
            types=[TypeSpec(name="Outline", kind="struct")] if cid == owner else [],
        )
        for cid in (consumer, owner)
    }


@pytest.fixture
def contracts():
    return _contracts()


def _analyze(tmp_path: Path, contracts, root="ridge", validate=False) -> AnalysisReport:
    project = ProjectManager(tmp_path)
    nodes = {}
    suites = {}
    for cid, contract in contracts.items():
        project.save_contract(contract)
        parent = "" if cid == root else root
        if cid == "shell" and root == "root" and "ridge" in contracts:
            parent = "ridge"
        nodes[cid] = DecompositionNode(
            component_id=cid, name=contract.name, description=contract.description,
            parent_id=parent, depth=0 if not parent else 1 if parent == root else 2,
            test_results=TestResults(total=1, passed=1, failed=0, errors=0),
        )
        suites[cid] = ContractTestSuite(
            component_id=cid, contract_version=contract.version,
            test_cases=[
                TestCase(id=f"{cid}_case", description="Draw an outline",
                         function=fn.name, category="happy_path")
                for fn in contract.functions
            ],
        )
        project.save_test_suite(suites[cid])
    for cid, node in nodes.items():
        if node.parent_id:
            nodes[node.parent_id].children.append(cid)
    tree = DecompositionTree(root_id=root, nodes=nodes)
    project.save_tree(tree)

    reopened = ProjectManager(tmp_path)
    saved = reopened.load_tree()
    loaded = reopened.load_all_contracts()
    tests = reopened.load_all_test_suites()
    assert saved == tree
    assert loaded == contracts
    assert tests == suites
    if validate:
        gate = validate_all_contracts(saved, loaded, tests)
        assert gate.passed, gate.details
    report = analyze_project(saved, loaded, tests)
    assert saved == tree
    assert reopened.load_tree() == tree
    assert reopened.load_all_test_suites() == suites
    return report


def _missing(report, name="Outlinex", owner="shell", consumers=("ridge",)):
    assert sorted(f.component_id for f in report.findings) == sorted(consumers)
    for finding in report.findings:
        assert finding.category == FindingCategory.consistency
        assert finding.severity == FindingSeverity.warning
        message = finding.description
        assert "unknown component" not in message.lower()
        assert ("draw_2" if finding.component_id == "valley" else "draw_1") in message
        assert f"'{owner}.{name}'" in message
        assert f"'{name}'" in message
        assert f"'{owner}'" in message
        assert "|" not in message


@pytest.mark.parametrize("edit", ["inputs", "export"])
def test_shared_provider_edits(tmp_path, contracts, edit):
    contracts["root"] = ComponentContract(
        component_id="root", name="Root", dependencies=["ridge", "valley"],
        description="Combines the ridge and valley drawings into one landscape image.",
    )
    contracts["valley"] = _contracts(consumer="valley")["valley"]
    contracts["valley"].functions = [_draw("shell.Outline", "draw_2", "int")]
    consumers = ("ridge", "valley")

    def analyze():
        report = _analyze(tmp_path, contracts, root="root")
        graph = build_dependency_graph_from_contracts(tmp_path / "contracts")
        assert select_affected_tests(["shell"], graph) == ["ridge", "root", "shell", "valley"]
        return report

    assert analyze().findings == []
    if edit == "inputs":
        for cid in consumers:
            contracts[cid].functions[0].inputs[0].type_ref = "shell.Outlinex"
        _missing(analyze(), consumers=consumers)
        for cid in consumers:
            contracts[cid].functions[0].inputs[0].type_ref = "shell.Outline"
    else:
        outline = contracts["shell"].types.pop()
        _missing(analyze(), "Outline", consumers=consumers)
        contracts["shell"].types.append(outline)
    assert analyze().findings == []


@pytest.mark.parametrize("expression", [
    "shell.Outline | list[shell.Outlinex] | str",
    "shell.Outline | list[shell.Outline] | shell.Outlinex",
])
def test_unused_bracket_export(tmp_path, contracts, expression):
    field = contracts["ridge"].functions[0].inputs[0]
    results = []
    for names in (["Outline", "Outline]"], ["Outline"]):
        contracts["shell"].types = [TypeSpec(name=n, kind="struct") for n in names]
        field.type_ref = expression.replace("Outlinex", "Outline")
        assert _analyze(tmp_path, contracts).findings == []
        field.type_ref = expression
        report = _analyze(tmp_path, contracts)
        _missing(report)
        results.append(report.findings)
    assert results[0] == results[1]


@pytest.mark.parametrize("expression", [
    "shell.Outlinex | list[str]",
    "shell.Outlinex | tuple[str, ...]",
    "shell.Outline | (tuple[str, ...] | shell.Outlinex)",
    'shell.Outline | list["shell.Outlinex"]',
    "shell.Outline | list[dict[str, shell.Outlinex]]",
    'shell.Outline | Annotated["shell.Outlinex", "label"]',
    pytest.param("shell.Outline | " + "(" * 1050 + "shell.Outlinex" + ")" * 1050,
                 id="deeply-grouped"),
])
def test_expression_reference(tmp_path, contracts, expression):
    field = contracts["ridge"].functions[0].inputs[0]
    field.type_ref = expression.replace("Outlinex", "Outline")
    assert _analyze(tmp_path, contracts).findings == []
    field.type_ref = expression
    _missing(_analyze(tmp_path, contracts))


@pytest.mark.parametrize("value", [
    'Literal["shell.Outlinex"]',
    'Annotated[str, "shell.Outlinex"]',
    'Literal["end] | shell.Outlinex | [start"]',
    'Literal[r"end] | shell.Outlinex | [start"]',
    "Literal[R'end] | shell.Outlinex | [start']",
])
def test_values_are_not_references(tmp_path, contracts, value):
    contracts["shell"].functions = [_draw("Outline", "render", "int")]
    contracts["ridge"].functions[0].inputs[0].type_ref = f"shell.Outline | {value}"
    _stub(contracts)
    assert _analyze(tmp_path, contracts, validate=True).findings == []


def _stub(contracts):
    for cid, contract in contracts.items():
        contracts[cid], _ = auto_stub_undefined_types(contract)


def test_generated_union_export(tmp_path, contracts):
    contracts["shell"].functions = [_draw("Outline | list[str]")]
    contracts["ridge"].functions[0].inputs[0].type_ref = "shell.Outline | list[str]"
    _stub(contracts)
    assert "Outline | list" in {t.name for t in contracts["shell"].types}
    assert _analyze(tmp_path, contracts, validate=True).findings == []
    contracts["ridge"].functions[0].inputs[0].type_ref = "shell.Outlinex | list[str]"
    _missing(_analyze(tmp_path, contracts))


@pytest.mark.parametrize("name", ["v2.Outline", "v_2.(draft)[id]_Outline"])
def test_complete_export_name(tmp_path, contracts, name):
    contracts["shell"].types = [TypeSpec(name=name, kind="struct")]
    contracts["ridge"].functions[0].inputs[0].type_ref = f"shell.{name}"
    _stub(contracts)
    assert _analyze(tmp_path, contracts).findings == []
    contracts["shell"].types.clear()
    _missing(_analyze(tmp_path, contracts), name)


def test_longest_owner(tmp_path):
    contracts = _contracts("shell.v2", "root")
    contracts["shell"] = _contracts()["shell"]
    contracts["shell"].types[0].name = "Legacy"
    contracts["root"].dependencies.append("shell")
    _stub(contracts)
    assert _analyze(tmp_path, contracts, root="root").findings == []
    contracts["shell.v2"].types.clear()
    contracts["shell"].types.append(TypeSpec(name="v2.Outline", kind="struct"))
    _missing(_analyze(tmp_path, contracts, root="root"), "Outline", "shell.v2", ("root",))


@pytest.mark.parametrize("path, owner", [
    (" shell.ts", " shell"),
    ("app/(admin)/shell.ts", "app_(admin)_shell"),
    ("app/[id]/shell.ts", "app_[id]_shell"),
    ("legacy,shell.ts", "legacy,shell"),
])
def test_adopted_owner(tmp_path, path, owner):
    source = tmp_path / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("export function draw(): number { return 1; }\n")
    tree = build_decomposition_tree(analyze_codebase(tmp_path, language="typescript"))
    assert tree.nodes[owner].component_id == owner
    contracts = _contracts(tree.nodes[owner].component_id)
    assert _analyze(tmp_path, contracts).findings == []
    contracts["ridge"].functions[0].inputs[0].type_ref = f"{owner}.Outlinex"
    _missing(_analyze(tmp_path, contracts), owner=owner)


@pytest.mark.parametrize("ref", ["legacy,shell.Outline", "shellfish.(admin)_[id].Outline"])
def test_unknown_owner(tmp_path, contracts, ref):
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    finding, = _analyze(tmp_path, contracts).findings
    assert finding.component_id == "ridge"
    assert finding.category == FindingCategory.consistency
    assert finding.severity == FindingSeverity.warning
    assert "draw_1" in finding.description
    assert "unknown component" in finding.description.lower()
    assert ref in finding.description
    assert ref in finding.suggestion


@pytest.mark.parametrize("wrapper", ["list", "Optional", "collections.abc.Sequence"])
def test_comma_in_single_argument(tmp_path, contracts, wrapper):
    ref = "legacy,shell.Outline"
    contracts["ridge"].functions[0].inputs[0].type_ref = f"{wrapper}[{ref}]"
    finding, = _analyze(tmp_path, contracts).findings
    assert finding.component_id == "ridge"
    assert "unknown component" in finding.description.lower()
    assert f"'{ref}'" in finding.description
    assert f"'{ref}'" in finding.suggestion


@pytest.mark.parametrize("expression, name", [
    ("shell.Draft'sOutline | shell.Outline", "Draft'sOutline"),
    ("list[shell.Draft]]", "Draft]"),
    ("list[list[shell.Draft]]]", "Draft]"),
    ("dict[list[shell.Draft]], str]", "Draft]"),
    ('list["shell.Draft "]', "Draft "),
    ("list[r'shell.Draft ']", "Draft "),
])
def test_exact_name_in_expression(tmp_path, contracts, expression, name):
    field = contracts["ridge"].functions[0].inputs[0]
    field.type_ref = expression
    contracts["shell"].types.append(TypeSpec(name=name, kind="struct"))
    assert _analyze(tmp_path, contracts).findings == []
    field.type_ref = expression + " | shell.Outlinex"
    _missing(_analyze(tmp_path, contracts))
    field.type_ref = expression
    contracts["shell"].types[-1].name = "Draft"
    _missing(_analyze(tmp_path, contracts), name)


@pytest.mark.parametrize("expression", [
    "collections.abc.Sequence[shell.Outline]",
    "collections.abc.Mapping[str, list[shell.Outline]]",
])
def test_qualified_container(tmp_path, contracts, expression):
    field = contracts["ridge"].functions[0].inputs[0]
    field.type_ref = expression
    assert _analyze(tmp_path, contracts).findings == []
    field.type_ref = field.type_ref.replace("Outline", "Outlinex")
    _missing(_analyze(tmp_path, contracts))


@pytest.mark.parametrize("module", ["typing", "typing_extensions"])
def test_wrapper_and_component_share_module_name(tmp_path, module):
    contracts = _contracts(module)
    field = contracts["ridge"].functions[0].inputs[0]
    literal = f'{module}.Literal["{module}.Outlinex"]'
    field.type_ref = literal
    assert _analyze(tmp_path, contracts).findings == []
    field.type_ref = f'{literal} | {module}.Annotated[{module}.Outlinex, "label"]'
    _missing(_analyze(tmp_path, contracts), owner=module)
    field.type_ref = f"{module}.Custom[id]"
    _missing(_analyze(tmp_path, contracts), "Custom[id]", module)
