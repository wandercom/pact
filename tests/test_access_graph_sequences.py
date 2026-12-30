"""Access graph regressions across saved contract and suite edits."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from pact.access_graph import generate_access_graph, save_access_graph
from pact.contracts import validate_all_contracts
from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    FunctionContract,
    TestCase,
)

SCENES = ("rise", "fall")
CHILDREN = [*SCENES, "paper_moon"]
EXPECTED_EDGES = {
    ("show", "rise"),
    ("show", "fall"),
    ("show", "paper_moon"),
    ("rise", "paper_moon"),
    ("fall", "paper_moon"),
}


def _suite(cid: str) -> ContractTestSuite:
    return ContractTestSuite(
        component_id=cid,
        contract_version=1,
        test_cases=[TestCase(
            id=f"cue_{cid}", description="Check the stage cue",
            function="cue", category="happy_path",
            assertions=[f"cue() == '{cid}'"],
        )],
        generated_code=f"def test_cue():\n    assert cue() == '{cid}'\n",
    )


@pytest.fixture
def show(tmp_path: Path) -> ProjectManager:
    return _make_show(tmp_path, CHILDREN, "paper_moon")


def _make_show(tmp_path: Path, children: list[str], prop: str) -> ProjectManager:
    pm = ProjectManager(tmp_path / "show")
    pm.init()
    tree = DecompositionTree(root_id="show")
    for cid in ["show", *children]:
        node = DecompositionNode(
            component_id=cid, name=cid.title(), description=f"Stage cue for {cid}",
            children=children if cid == "show" else [],
            parent_id="" if cid == "show" else "show",
            depth=0 if cid == "show" else 1,
        )
        tree.nodes[cid] = node
        pm.save_contract(ComponentContract(
            component_id=cid, name=node.name, description=node.description,
            functions=[FunctionContract(
                name="cue", description="Return the stage cue", inputs=[], output_type="str",
            )],
            dependencies=[prop] if cid in SCENES else node.children,
        ))
        pm.save_test_suite(_suite(cid))
    pm.save_tree(tree)
    return pm


def _edit(pm: ProjectManager, scene: str, spelling: str):
    contract = pm.load_contract(scene)
    assert contract is not None
    contract.dependencies = [spelling]
    pm.save_contract(contract)


def _interrupt(pm: ProjectManager, scene: str):
    path = pm.project_dir / "tests" / scene / "contract_test_suite.json"
    path.write_text('{"component_id":')


def _check(pm: ProjectManager, interrupted: set[str]):
    tree = pm.load_tree()
    assert tree is not None
    suites = pm.load_all_test_suites()
    assert set(suites) == set(tree.nodes) - interrupted
    result = validate_all_contracts(tree, pm.load_all_contracts(), suites, pm.project_dir)
    assert result.passed == (not interrupted), result.details
    errors = [detail for detail in result.details if not detail.startswith("[warning]")]
    assert sorted(errors) == sorted(f"Component '{cid}' missing test suite" for cid in interrupted)

    graph = generate_access_graph(pm)
    save_access_graph(pm, graph)
    saved = json.loads((pm.project_dir / "access_graph.json").read_text())
    assert saved["project"] == "show"
    assert sorted(entry["id"] for entry in saved["components"]) == sorted(["show", *CHILDREN])
    for entry in saved["components"]:
        cid = entry["id"]
        contract = pm.project_dir / "contracts" / cid / "interface.json"
        suite = pm.project_dir / "tests" / cid / "contract_test_suite.json"
        assert entry["contract_hash"] == hashlib.sha256(contract.read_bytes()).hexdigest()
        assert entry["test_hash"] == hashlib.sha256(suite.read_bytes()).hexdigest()

    for summary in (graph, saved):
        edges = summary["edges"]
        assert {(edge["from"], edge["to"]) for edge in edges} == EXPECTED_EDGES
        assert len(edges) == 5


@pytest.mark.parametrize("spelling", ["PAPER_MOON", "moon_paper"])
def test_rise_dependency_alias(show: ProjectManager, spelling: str):
    _check(show, set())
    _edit(show, "rise", spelling)
    _check(show, set())


@pytest.mark.parametrize("dependencies", [
    ["paper_moon"],
    ["paper_moon", "PAPER_MOON"],
    ["paper_moon", "moon_paper"],
])
def test_one_edge_per_resolved_target(show: ProjectManager, dependencies: list[str]):
    contract = show.load_contract("rise")
    assert contract is not None
    contract.dependencies = dependencies
    show.save_contract(contract)
    _check(show, set())


@pytest.mark.parametrize("spelling, count", [
    ("moon_light_paper", 6),
    ("light_paper_moon", 7),
])
def test_ambiguous_transposition_after_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str, count: int,
):
    first, second = "paper_moon_light", "light_paper_moon"
    children = [first, second, *SCENES]
    pm = _make_show(tmp_path, children, first)
    rise = pm.load_contract("rise")
    assert rise is not None
    rise.dependencies = [first, spelling]
    pm.save_contract(rise)

    tree = pm.load_tree()
    assert tree is not None
    loaded = pm.load_all_contracts()
    contracts = {cid: loaded[cid] for cid in tree.topological_order()}
    result = validate_all_contracts(tree, contracts, pm.load_all_test_suites(), pm.project_dir)
    assert result.passed, result.details

    # Simulate directory iteration returning the second prop first.
    monkeypatch.setattr(pm, "load_all_contracts", lambda: {second: loaded[second], **loaded})
    graph = generate_access_graph(pm)
    save_access_graph(pm, graph)
    saved = json.loads((pm.project_dir / "access_graph.json").read_text())
    expected = {("show", cid) for cid in children}
    expected.update({("rise", first), ("fall", first)})
    if spelling == second:
        expected.add(("rise", second))
    for summary in (graph, saved):
        assert {(edge["from"], edge["to"]) for edge in summary["edges"]} == expected
        assert len(summary["edges"]) == count


@pytest.mark.parametrize("spelling, target", [
    ("moon_light_paper", "paper_moon_light"),
    ("light_paper_moon", "light_paper_moon"),
])
def test_alias_matches_validation_during_tree_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    spelling: str, target: str,
):
    first, second = "paper_moon_light", "light_paper_moon"
    pm = _make_show(tmp_path, [first, second, *SCENES], first)
    _edit(pm, "rise", spelling)
    tree = pm.load_tree()
    assert tree is not None
    loaded = pm.load_all_contracts()
    monkeypatch.setattr(pm, "load_all_contracts", lambda: {second: loaded[second], **loaded})
    result = validate_all_contracts(
        tree, pm.load_all_contracts(), pm.load_all_test_suites(), pm.project_dir,
    )
    assert result.passed, result.details
    messages = caplog.messages
    contents = pm.tree_path.read_text()
    before = generate_access_graph(pm)
    with pm.tree_path.open("w") as writer:
        during = generate_access_graph(pm)
        writer.write(contents)
    for graph in (before, during, generate_access_graph(pm)):
        assert [edge["to"] for edge in graph["edges"] if edge["from"] == "rise"] == [target]
    if spelling != target:
        assert f"Normalized dependency '{spelling}' -> '{target}' (word transposition)" in messages


@pytest.mark.parametrize("dependencies", [
    ["paper_moon"],
    ["paper_moon", "stage.clock"],
])
def test_graph_during_tree_write(show: ProjectManager, dependencies: list[str]):
    rise = show.load_contract("rise")
    assert rise is not None
    rise.dependencies = dependencies
    show.save_contract(rise)
    _check(show, set())

    # Pause at the truncation window of save_tree's write_text.
    contents = show.tree_path.read_text()
    with show.tree_path.open("w") as writer:
        edges = generate_access_graph(show)["edges"]
        assert {(edge["from"], edge["to"]) for edge in edges} == EXPECTED_EDGES
        assert len(edges) == 5
        writer.write(contents)
    _check(show, set())


def test_interrupted_suite_replacement(show: ProjectManager):
    _edit(show, "rise", "PAPER_MOON")
    _interrupt(show, "rise")
    _check(show, {"rise"})
    show.save_test_suite(_suite("rise"))
    _check(show, set())


@pytest.mark.parametrize("seed", range(10))
def test_access_graph_sequence(show: ProjectManager, seed: int):
    rng = random.Random(seed)
    interrupted: set[str] = set()
    _check(show, interrupted)
    for _ in range(50):
        action = rng.choices(
            ["edit", "retry", "interrupt", "replace", "regenerate"],
            weights=[40, 15, 10, 20, 15],
        )[0]
        scene = rng.choice(SCENES)
        if action == "edit":
            _edit(show, scene, rng.choice(["paper_moon", "PAPER_MOON", "moon_paper"]))
        elif action == "retry":
            contract = show.load_contract(scene)
            assert contract is not None
            show.save_contract(contract)
        elif action == "interrupt":
            _interrupt(show, scene)
            interrupted.add(scene)
        elif action == "replace":
            show.save_test_suite(_suite(scene))
            interrupted.discard(scene)
        # Regeneration alone also exercises retries without any new writes.
        _check(show, interrupted)
