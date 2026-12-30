"""Regression tests for duplicate type ownership across contract edits."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    FieldSpec,
    TypeSpec,
)
from pact.schemas_tasks import AnalysisReport, FindingCategory, FindingSeverity
from pact.analyzer import analyze_project


@pytest.fixture
def contracts() -> dict[str, ComponentContract]:
    contracts = {}
    for cid, name in (("sketch", "Sketch"), ("calendar", "Slot")):
        fields = [
            FieldSpec(name="wall", type_ref="str"),
            FieldSpec(name="slot", type_ref="int", required=False, default="0"),
        ]
        if cid == "calendar":
            fields.reverse()
        contracts[cid] = ComponentContract(
            component_id=cid,
            name=cid.title(),
            description="Defines the fields used to place a sketch on a calendar wall.",
            types=[TypeSpec(name=name, kind="struct", fields=fields)],
            dependencies=["calendar"] if cid == "sketch" else [],
        )
    return contracts


def _analyze(tmp_path: Path, contracts: dict[str, ComponentContract]) -> AnalysisReport:
    tree = DecompositionTree(root_id="sketch", nodes={
        "sketch": DecompositionNode(
            component_id="sketch", name="Sketch", description="Sketch component",
            children=["calendar"],
        ),
        "calendar": DecompositionNode(
            component_id="calendar", name="Calendar", description="Calendar component",
            depth=1, parent_id="sketch",
        ),
    })
    suites = {
        cid: ContractTestSuite(component_id=cid, contract_version=1)
        for cid in contracts
    }
    paths = {}
    for cid, contract in contracts.items():
        path = tmp_path / "contracts" / cid / "interface.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contract.model_dump_json())
        paths[cid] = path

    report = analyze_project(tree, contracts, suites)
    fresh = {
        cid: ComponentContract.model_validate_json(path.read_text())
        for cid, path in paths.items()
    }
    assert fresh == contracts
    repeated = analyze_project(tree, fresh, suites)
    assert repeated.findings == report.findings
    assert repeated.summary == report.summary
    return report


def _assert_ownership(report: AnalysisReport, contracts: dict[str, ComponentContract]):
    owners_by_type: dict[str, set[str]] = {}
    for cid, contract in contracts.items():
        for spec in contract.types:
            owners_by_type.setdefault(spec.name, set()).add(cid)
    remaining = {
        name: sorted(owners) for name, owners in owners_by_type.items() if len(owners) > 1
    }
    count = len(remaining)
    assert len(report.findings) == count
    for index, finding in enumerate(report.findings, 1):
        assert finding.id == f"F{index:03d}"
        assert finding.category == FindingCategory.duplication
        assert finding.severity == FindingSeverity.warning
        message, owners = finding.description.split(": ")
        name = message.split("'")[1]
        assert message == f"Type '{name}' is defined in multiple contracts"
        assert name in remaining
        expected = remaining.pop(name)
        assert sorted(owners.split(", ")) == expected
        assert sorted(finding.artifacts) == [
            f"contracts/{cid}/interface.json" for cid in expected
        ]
    assert not remaining
    assert report.summary == f"0 error(s), {count} warning(s), 0 info(s)"


def test_repeated_type_in_one_contract(tmp_path, contracts):
    _assert_ownership(_analyze(tmp_path, contracts), contracts)
    types = contracts["sketch"].types
    types.append(types[0].model_copy(deep=True))
    _assert_ownership(_analyze(tmp_path, contracts), contracts)


def test_repeated_type_shared_by_two_contracts(tmp_path, contracts):
    types = contracts["sketch"].types
    types.append(types[0].model_copy(deep=True))
    local = _analyze(tmp_path, contracts)

    contracts["calendar"].types[0].name = "Sketch"
    _assert_ownership(_analyze(tmp_path, contracts), contracts)
    assert local.findings == []


@pytest.mark.parametrize("seed", range(10))
def test_type_ownership_sequence(tmp_path, contracts, seed):
    rng = random.Random(seed)
    actions = ("duplicate", "rename", "remove", "reorder", "optional", "default")
    for step in range(50):
        cid = rng.choice(list(contracts))
        types = contracts[cid].types
        weights = (4, 4, 3 if len(types) > 1 else 0, 2, 2, 2)
        action = rng.choices(actions, weights=weights)[0]
        spec = rng.choice(types)
        if action == "duplicate":
            types.append(spec.model_copy(deep=True))
        elif action == "rename":
            spec.name = "Slot" if spec.name == "Sketch" else "Sketch"
        elif action == "remove":
            types.remove(spec)
        elif action == "reorder":
            spec.fields.reverse()
        elif action == "optional":
            field = rng.choice(spec.fields)
            field.required = not field.required
        else:
            slot = next(field for field in spec.fields if field.name == "slot")
            slot.default = str(step + 1)

        _assert_ownership(_analyze(tmp_path, contracts), contracts)
