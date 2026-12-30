"""Regression tests for qualified input references after reopening a project."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from pact.analyzer import analyze_project
from pact.contracts import auto_stub_undefined_types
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


EXPORTS = {"shell": "Outline", "ridge": "Crest", "coil": "Loop", "tray": "Assembly"}
DEPENDENCIES = {
    "shell": [],
    "ridge": ["shell"],
    "coil": ["shell"],
    "tray": ["ridge", "coil"],
}
EDGES = [("ridge", 0), ("coil", 0), ("tray", 0), ("tray", 1)]
AFFECTED = {
    "shell": ["coil", "ridge", "shell", "tray"],
    "ridge": ["ridge", "tray"],
    "coil": ["coil", "tray"],
    "tray": ["tray"],
}


@pytest.fixture
def tmp_project(tmp_path: Path) -> ProjectManager:
    pm = ProjectManager(tmp_path / "test-project")
    pm.init()
    nodes = {}
    for count, (cid, output) in enumerate(EXPORTS.items(), start=1):
        deps = DEPENDENCIES[cid]
        name = f"build_{cid}"
        description = f"Build the {cid} geometry from the supplied dimensions and return its final shape."
        contract = ComponentContract(
            component_id=cid, name=cid.title(), description=description,
            dependencies=deps, types=[TypeSpec(name=output, kind="struct")],
            functions=[FunctionContract(
                name=name, description=description, output_type=output,
                inputs=[FieldSpec(name=dep, type_ref=f"{dep}.{EXPORTS[dep]}") for dep in deps],
            )],
        )
        pm.save_contract(contract)
        pm.save_test_suite(ContractTestSuite(
            component_id=cid, contract_version=contract.version,
            test_cases=[
                TestCase(id=f"t{i}", description=f"Build {cid} shape {i}",
                         function=name, category="happy_path")
                for i in range(count)
            ],
        ))
        # The tree has one parent per node. Both branches depend on shell.
        parent = {"tray": "", "ridge": "tray", "coil": "tray", "shell": "ridge"}[cid]
        nodes[cid] = DecompositionNode(
            component_id=cid, name=cid.title(), description=description,
            depth={"tray": 0, "ridge": 1, "coil": 1, "shell": 2}[cid],
            parent_id=parent, children=deps if cid != "coil" else [],
            implementation_status="tested",
            test_results=TestResults(total=count, passed=count, failed=0, errors=0),
        )
    pm.save_tree(DecompositionTree(root_id="tray", nodes=nodes))
    assert _analyze_saved(pm).findings == []
    return pm


def _unresolved(directory: Path) -> set[str]:
    """Resolve inputs directly against declarations in the saved interfaces."""
    documents = {
        path.parent.name: json.loads(path.read_text())
        for path in directory.glob("*/interface.json")
    }
    assert documents.keys() == EXPORTS.keys()
    declared = {
        f"{cid}.{spec['name']}"
        for cid, document in documents.items()
        for spec in document["types"]
    }
    return {
        cid
        for cid, document in documents.items()
        for fn in document["functions"]
        for field in fn["inputs"]
        if "." in field["type_ref"] and field["type_ref"] not in declared
    }


def _analyze_saved(pm: ProjectManager) -> AnalysisReport:
    directory = pm.project_dir / "contracts"
    reopened = ProjectManager(pm.project_dir)
    tree = reopened.load_tree()
    assert tree is not None
    contracts = reopened.load_all_contracts()
    suites = reopened.load_all_test_suites()
    report = analyze_project(tree, contracts, suites)

    graph = build_dependency_graph_from_contracts(directory)
    assert graph == DEPENDENCIES
    assert tree.nodes.keys() == suites.keys() == contracts.keys() == EXPORTS.keys()
    for count, cid in enumerate(EXPORTS, start=1):
        assert select_affected_tests([cid], graph) == AFFECTED[cid]
        assert len(suites[cid].test_cases) == count
        node = tree.nodes[cid]
        assert node.implementation_status == "tested"
        assert node.test_results == TestResults(total=count, passed=count, failed=0, errors=0)

    assert all(f.category == FindingCategory.consistency for f in report.findings)
    return report


def _consumers(pm: ProjectManager) -> set[str]:
    return {f.component_id for f in _analyze_saved(pm).findings}


def _set_input(pm: ProjectManager, cid: str, index: int, ref: str) -> None:
    contract = pm.load_contract(cid)
    assert contract is not None
    contract.functions[0].inputs[index].type_ref = ref
    pm.save_contract(contract)


def _set_export(pm: ProjectManager, name: str) -> None:
    contract = pm.load_contract("shell")
    assert contract is not None
    contract.types[0].name = name
    contract.functions[0].output_type = name
    pm.save_contract(contract)


@pytest.mark.parametrize(("cid", "index"), EDGES)
def test_missing_input_type(tmp_project: ProjectManager, cid: str, index: int):
    dep = DEPENDENCIES[cid][index]
    _set_input(tmp_project, cid, index, f"{dep}.{EXPORTS[dep]}x")
    assert _consumers(tmp_project) == {cid}


@pytest.mark.parametrize(("ref", "expected"), [
    ("shell.Outline | list[str]", set()),
    ("shell.Outline | tuple[str, ...]", set()),
    ("shell.Outlinex | tuple[str, ...]", {"ridge"}),
    ("list[shell.Outlinex]", {"ridge"}),
    ("list[str] | list[shell.Outlinex]", {"ridge"}),
    ("list[" * 1100 + "str" + "]" * 1100, set()),
])
def test_compound_input(tmp_project: ProjectManager, ref: str, expected: set[str]):
    _set_input(tmp_project, "ridge", 0, ref)
    assert _consumers(tmp_project) == expected


@pytest.mark.parametrize(("ref", "expected"), [
    ("shell.v2.Outline", set()),
    ("shell.v2.Outlinex", {"ridge"}),
])
def test_dotted_type_name(tmp_project: ProjectManager, ref: str, expected: set[str]):
    contracts = tmp_project.load_all_contracts()
    contracts["shell"].types.append(TypeSpec(name="v2.Outline", kind="struct"))
    contracts["ridge"].functions[0].inputs[0].type_ref = ref
    for contract in contracts.values():
        updated, _ = auto_stub_undefined_types(contract)
        tmp_project.save_contract(updated)

    assert _unresolved(tmp_project.project_dir / "contracts") == expected
    assert _consumers(tmp_project) == expected


@pytest.mark.parametrize("ref", ["shell.v2.Outline", "shell.Legacy", "shell.v2.Outlinex"])
def test_dotted_component_id(tmp_path: Path, ref: str):
    pm = ProjectManager(tmp_path / "test-project")
    pm.init()
    nodes = {}
    for cid, output in [("shell", "Legacy"), ("shell.v2", "Outline"), ("root", "Result")]:
        deps = ["shell", "shell.v2"] if cid == "root" else []
        description = f"Build the {cid} geometry from the supplied dimensions and return its final shape."
        name = "do_work" if deps else f"build_{output.lower()}"
        contract = ComponentContract(
            component_id=cid, name=cid.title(), description=description,
            dependencies=deps, types=[TypeSpec(name=output, kind="struct")],
            functions=[FunctionContract(
                name=name, description=description, output_type=output,
                inputs=[FieldSpec(name="x", type_ref=ref)] if deps else [],
            )],
        )
        if cid == "root":
            contract, _ = auto_stub_undefined_types(contract)
        pm.save_contract(contract)
        pm.save_test_suite(ContractTestSuite(
            component_id=cid, contract_version=contract.version,
            test_cases=[TestCase(id="t0", description=description,
                                 function=name, category="happy_path")],
        ))
        nodes[cid] = DecompositionNode(
            component_id=cid, name=cid.title(), description=description,
            depth=0 if deps else 1, parent_id="" if deps else "root", children=deps,
        )
    pm.save_tree(DecompositionTree(root_id="root", nodes=nodes))

    reopened = ProjectManager(pm.project_dir)
    tree = reopened.load_tree()
    assert tree is not None
    report = analyze_project(tree, reopened.load_all_contracts(), reopened.load_all_test_suites())
    if ref == "shell.v2.Outlinex":
        assert [(f.component_id, f.category, f.suggestion) for f in report.findings] == [
            ("root", FindingCategory.consistency, "Ensure component 'shell.v2' defines type 'Outlinex'"),
        ]
    else:
        assert report.findings == []


def test_missing_component(tmp_project: ProjectManager):
    _set_input(tmp_project, "ridge", 0, "absent.Outline")
    report = _analyze_saved(tmp_project)
    assert [(f.component_id, f.severity) for f in report.findings] == [
        ("ridge", FindingSeverity.warning),
    ]


def test_rename_and_restore_shared_type(tmp_project: ProjectManager):
    _set_export(tmp_project, "Contour")
    renamed = _consumers(tmp_project)
    _set_export(tmp_project, "Outline")
    restored = _consumers(tmp_project)
    assert renamed == {"ridge", "coil"}
    assert restored == set()


@pytest.mark.parametrize("seed", range(10))
def test_reference_sequence(tmp_project: ProjectManager, seed: int):
    rng = random.Random(seed)
    mismatches = []
    for step in range(50):
        action = rng.choices(
            ["typo", "missing_component", "repair", "rename", "restore"],
            weights=[4, 1, 4, 2, 2],
        )[0]
        if action in ("rename", "restore"):
            _set_export(tmp_project, "Contour" if action == "rename" else "Outline")
        else:
            cid, index = rng.choice(EDGES)
            dep = DEPENDENCIES[cid][index]
            provider = tmp_project.load_contract(dep)
            assert provider is not None
            name = provider.types[0].name
            if action == "typo":
                name += "x"
            elif action == "missing_component":
                dep = "absent"
            _set_input(tmp_project, cid, index, f"{dep}.{name}")
        expected = _unresolved(tmp_project.project_dir / "contracts")
        actual = _consumers(tmp_project)
        if actual != expected:
            mismatches.append((step, action, expected, actual))

    assert mismatches == []
