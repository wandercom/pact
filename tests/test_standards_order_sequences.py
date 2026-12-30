"""Regression tests for traversal-independent shared struct summaries."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import ValidationError

from pact.contracts import validate_type_references
from pact.interface_stub import render_stub
from pact.project import ProjectManager
from pact.schemas import ComponentContract, FieldSpec, TypeSpec
from pact.standards import GlobalStandards, collect_standards, render_standards_brief


_ORDERS = {"east": ("tile", "depth"), "west": ("depth", "tile")}
_TYPES = {"tile": "str", "depth": "int"}


def _make_contract(component_id: str, depth: int = 0) -> ComponentContract:
    fields = [
        FieldSpec(name="tile", type_ref="str"),
        FieldSpec(name="depth", type_ref="int", required=False, default=str(depth)),
    ]
    if component_id == "west":
        fields.reverse()
    return ComponentContract(
        component_id=component_id,
        name=component_id.title(),
        description=f"Test contract for {component_id}",
        types=[TypeSpec(name="Cell", kind="struct", fields=fields)],
    )


@pytest.fixture
def tmp_project(tmp_path: Path) -> ProjectManager:
    pm = ProjectManager(tmp_path / "test-project")
    pm.init()
    for component_id in _ORDERS:
        pm.save_contract(_make_contract(component_id))
    return pm


def _check_cell(contract: ComponentContract, component_id: str, depth: int, stub: str):
    order = _ORDERS[component_id]
    assert contract.component_id == component_id
    (cell,) = contract.types
    assert (cell.name, cell.kind) == ("Cell", "struct")
    assert [(f.name, f.type_ref, f.required, f.default) for f in cell.fields] == [
        (name, _TYPES[name], name == "tile", str(depth) if name == "depth" else "")
        for name in order
    ]
    declarations = {
        "tile": "tile: str # required",
        "depth": f"depth: int = {depth} # optional",
    }
    lines = stub.splitlines()
    start = lines.index("class Cell:") + 1
    assert [" ".join(line.split()) for line in lines[start:] if line.startswith("    ")] == [
        declarations[name] for name in order
    ]


def _reopen(pm: ProjectManager, depths: dict[str, int]) -> dict[str, ComponentContract]:
    reader = ProjectManager(pm.project_dir)
    contracts = {}
    for key, depth in depths.items():
        contract = reader.load_contract(key)
        assert contract is not None
        stub = (pm.project_dir / "contracts" / key / "interface.py").read_text()
        _check_cell(contract, key, depth, stub)
        contracts[key] = contract
    return contracts


def _snapshot(
    contracts: dict[str, ComponentContract],
    depths: dict[str, int],
    pm: ProjectManager | None = None,
):
    standards = collect_standards(contracts)
    for key, contract in contracts.items():
        _check_cell(contract, key, depths[key], render_stub(contract))

    # Either display order is valid, but both fields must survive exactly once.
    summaries = {
        "struct(" + ", ".join(f"{name}: {_TYPES[name]}" for name in order) + ")"
        for order in _ORDERS.values()
    }
    assert set(standards.shared_types) == {"Cell"}
    summary = standards.shared_types["Cell"]
    assert summary in summaries
    brief = render_standards_brief(standards)
    assert f"- `Cell`: {summary}" in brief.splitlines()
    if pm is None:
        return standards.shared_types, brief

    pm.standards_path.write_text(json.dumps(standards.to_dict()))
    saved = GlobalStandards.from_dict(json.loads(pm.standards_path.read_text()))
    assert saved.shared_types == standards.shared_types
    assert render_standards_brief(saved) == brief
    return saved.shared_types, brief


def test_one_reversal(tmp_project: ProjectManager):
    depths = {"east": 0, "west": 0}
    contracts = _reopen(tmp_project, depths)
    before = _snapshot(contracts, depths, tmp_project)
    after = _snapshot(dict(reversed(contracts.items())), depths, tmp_project)
    assert after == before


@pytest.mark.parametrize("west_type", ["str", " str"])
def test_tile_type_whitespace_reversal(tmp_project: ProjectManager, west_type: str):
    west = _make_contract("west")
    west.types[0].fields[1].type_ref = west_type
    tmp_project.save_contract(west)
    reader = ProjectManager(tmp_project.project_dir)
    contracts = {}
    for key in _ORDERS:
        contract = reader.load_contract(key)
        assert contract is not None
        contracts[key] = contract

    snapshots = []
    for order in (contracts, dict(reversed(contracts.items()))):
        standards = collect_standards(order)
        tmp_project.standards_path.write_text(json.dumps(standards.to_dict()))
        saved = GlobalStandards.from_dict(json.loads(tmp_project.standards_path.read_text()))
        snapshots.append((saved.shared_types, render_standards_brief(saved)))

    assert snapshots[0] == snapshots[1]
    shared_types, brief = snapshots[0]
    assert shared_types == {"Cell": "struct(depth: int, tile: str)"}
    assert "- `Cell`: struct(depth: int, tile: str)" in brief.splitlines()
    assert contracts["west"].types[0].fields[1].type_ref == west_type


@pytest.mark.parametrize("west_type", ["dict[str, int]", "dict[str,int]"])
def test_generic_tile_reversal(tmp_project: ProjectManager, west_type: str):
    east = _make_contract("east")
    west = _make_contract("west")
    east.types[0].fields[0].type_ref = "dict[str, int]"
    west.types[0].fields[1].type_ref = west_type
    contracts = {"east": east, "west": west}
    summary = "struct(depth: int, tile: dict[str, int])"
    briefs = []
    for order in (contracts, dict(reversed(contracts.items()))):
        standards = collect_standards(order)
        tmp_project.standards_path.write_text(json.dumps(standards.to_dict()))
        saved = GlobalStandards.from_dict(json.loads(tmp_project.standards_path.read_text()))
        assert saved.shared_types == {"Cell": summary}
        briefs.append(render_standards_brief(saved))

    assert briefs[0] == briefs[1]
    assert f"- `Cell`: {summary}" in briefs[0].splitlines()
    assert west.types[0].fields[1].type_ref == west_type


@pytest.mark.parametrize("name", ["ℝ", "R"])
def test_generic_reference_spelling(name: str):
    contracts = {key: _make_contract(key) for key in _ORDERS}
    for key, contract in contracts.items():
        tile = contract.types[0].fields[_ORDERS[key].index("tile")]
        tile.type_ref = f"list[{name}]"
        contract.types.append(
            TypeSpec(name=name, kind="struct", fields=[FieldSpec(name="value", type_ref="float")])
        )
        assert validate_type_references(contract) == []

    summary = f"struct(depth: int, tile: list[{name}])"
    for order in (contracts, dict(reversed(contracts.items()))):
        standards = collect_standards(order)
        assert standards.shared_types == {"Cell": summary, name: "struct(value: float)"}
        assert f"- `Cell`: {summary}" in render_standards_brief(standards).splitlines()
        for contract in order.values():
            stub = render_stub(contract)
            assert f"class {name}:" in stub
            assert f"tile: list[{name}]" in stub


@pytest.mark.parametrize("second_type", ["str", " str"])
def test_repeated_field_reversal(tmp_project: ProjectManager, second_type: str):
    reader = ProjectManager(tmp_project.project_dir)
    contracts = {}
    for key in _ORDERS:
        contract = _make_contract(key)
        contract.types[0].fields.insert(1, FieldSpec(name="tile", type_ref=second_type))
        tmp_project.save_contract(contract)
        reopened = reader.load_contract(key)
        assert reopened is not None
        assert reopened.types == contract.types
        contracts[key] = reopened

    forward = collect_standards(contracts)
    backward = collect_standards(dict(reversed(contracts.items())))
    summary = f"struct(depth: int, tile: {second_type}, tile: str)"
    assert forward.shared_types == backward.shared_types == {"Cell": summary}
    brief = render_standards_brief(forward)
    assert f"- `Cell`: {summary}" in brief.splitlines()
    assert render_standards_brief(backward) == brief


def test_change_one_default_and_reopen(tmp_project: ProjectManager):
    tmp_project.save_contract(_make_contract("west", 1))
    depths = {"east": 0, "west": 1}
    contracts = _reopen(tmp_project, depths)
    assert _snapshot(contracts, depths) == _snapshot(dict(reversed(contracts.items())), depths)


def _reject_staged(contract: ComponentContract):
    staged = contract.model_dump()
    del staged["types"][0]["fields"][0]["type_ref"]
    with pytest.raises(ValidationError) as exc:
        ComponentContract.model_validate(staged)
    assert exc.value.errors()[0]["loc"] == ("types", 0, "fields", 0, "type_ref")


def test_rejected_stage_preserves_saved_cells(tmp_project: ProjectManager):
    depths = {"east": 0, "west": 0}
    contracts = _reopen(tmp_project, depths)
    before = _snapshot(contracts, depths, tmp_project)
    _reject_staged(contracts["east"])
    assert _snapshot(_reopen(tmp_project, depths), depths) == before


def test_concurrent_opposite_reads(tmp_project: ProjectManager):
    barrier = Barrier(2)

    def read(order):
        depths = dict.fromkeys(order, 0)
        barrier.wait(timeout=5)
        return _snapshot(_reopen(tmp_project, depths), depths)

    with ThreadPoolExecutor(max_workers=2) as pool:
        forward = pool.submit(read, tuple(_ORDERS))
        backward = pool.submit(read, tuple(reversed(_ORDERS)))
        assert forward.result() == backward.result()


@pytest.mark.parametrize("seed", range(10))
def test_order_sequence(tmp_project: ProjectManager, seed: int):
    rng = random.Random(seed)
    depths = {"east": 0, "west": 0}
    contracts = _reopen(tmp_project, depths)
    expected = _snapshot(contracts, depths, tmp_project)
    actions = rng.choices(
        ["reverse", "save", "reopen", "reject", "toggle"],
        weights=[4, 3, 2, 1, 2],
        k=50,
    )
    differences = []
    for step, action in enumerate(actions):
        key = rng.choice(tuple(_ORDERS))
        if action == "reverse":
            depths = dict(reversed(depths.items()))
        elif action == "save":
            tmp_project.save_contract(contracts[key])
            tmp_project.save_contract(contracts[key])
        elif action == "reject":
            _reject_staged(contracts[key])
        elif action == "toggle":
            depths[key] = 1 - depths[key]
            tmp_project.save_contract(_make_contract(key, depths[key]))

        contracts = _reopen(tmp_project, depths)
        actual = _snapshot(contracts, depths, tmp_project)
        if actual != expected:
            differences.append((step, action, actual))
    assert not differences, (seed, expected, differences[:1])
