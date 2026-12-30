"""Regression tests for stable checklist IDs in a changing catalog."""

from __future__ import annotations

import random

import pytest

from pact.checklist_gen import generate_checklist, render_checklist_markdown
from pact.project import ProjectManager
from pact.schemas_tasks import RequirementsChecklist
from tests.test_checklist_gen import _contract, _tree
from tests.test_project import tmp_project as tmp_project


def _write_contract(project: ProjectManager, cid: str, dependency: bool = False):
    contract = _contract(
        cid, invariants=["labels unique"], deps=["tile"] if dependency else [],
    )
    path = project.contract_dir(cid) / "interface.json"
    path.write_text(contract.model_dump_json())
    return path


@pytest.fixture
def catalog(tmp_project: ProjectManager) -> ProjectManager:
    _write_contract(tmp_project, "tile")
    _write_contract(tmp_project, "tiles")
    return tmp_project


def _snapshot(project, order, dependency=False, valid=True):
    tree = _tree("root", *sorted(order))
    tree.nodes = {cid: tree.nodes[cid] for cid in ["root", *order]}
    project.save_tree(tree)
    loaded = project.load_tree()
    assert loaded is not None
    assert list(loaded.nodes) == ["root", *order]
    assert loaded.nodes["root"].children == sorted(order)

    contracts = project.load_all_contracts()
    assert set(contracts) == ({"tile", "tiles"} if valid else {"tile"})
    checklist = generate_checklist(loaded, contracts, {}, "catalog")
    project.save_checklist(checklist)
    restored = project.load_checklist()
    assert isinstance(restored, RequirementsChecklist)
    assert restored == checklist

    expected = {
        (
            cid,
            f"Is invariant measurable for '{cid.title()}': labels unique?",
            f"contracts/{cid}/interface.json",
        )
        for cid in order if cid in contracts
    }
    if dependency and valid and "tiles" in order:
        expected.add((
            "tiles", "Is dependency 'tile' from 'Tiles' bidirectionally declared?", "",
        ))

    mapping = {
        item.id: (item.component_id, item.question, item.reference)
        for item in restored.items
    }
    assert len(mapping) == len(restored.items) == len(expected)
    assert set(mapping.values()) == expected
    markdown = render_checklist_markdown(restored)
    lines = [line for line in markdown.splitlines() if line.lstrip().startswith("- ")]
    for item_id, (cid, question, reference) in mapping.items():
        line = f"- [ ] {item_id} [{cid}] {question}"
        index = lines.index(line)
        if reference:
            assert lines[index + 1] == f"  - Ref: {reference}"
            lines.pop(index + 1)
        lines.pop(index)
    assert not lines
    return mapping


def test_reversing_component_descriptions_preserves_ids(catalog):
    original = _snapshot(catalog, ["tile", "tiles"])
    assert {key: row[0] for key, row in original.items()} == {
        "C001": "tile", "C002": "tiles",
    }
    assert _snapshot(catalog, ["tiles", "tile"]) == original


def test_dependency_removal_and_component_restoration(catalog):
    order = ["tile", "tiles"]
    original = _snapshot(catalog, order)
    _write_contract(catalog, "tiles", dependency=True)
    _snapshot(catalog, order, dependency=True)
    _write_contract(catalog, "tiles")
    assert _snapshot(catalog, order) == original
    _snapshot(catalog, ["tile"])
    assert _snapshot(catalog, order) == original
    assert _snapshot(catalog, order) == original


def test_malformed_contract(catalog):
    order = ["tile", "tiles"]
    original = _snapshot(catalog, order)
    path = _write_contract(catalog, "tiles", dependency=True)
    _snapshot(catalog, order, dependency=True)
    path.write_text('{"invariants": false}')
    _snapshot(catalog, order, valid=False)
    _write_contract(catalog, "tiles")
    assert _snapshot(catalog, order) == original


def test_interrupted_contract_write(catalog):
    order = ["tile", "tiles"]
    original = _snapshot(catalog, order)
    path = catalog.contract_dir("tiles") / "interface.json"
    path.write_text(path.read_text()[:-1])
    _snapshot(catalog, order, valid=False)
    _write_contract(catalog, "tiles")
    assert _snapshot(catalog, order) == original


@pytest.mark.parametrize("seed", range(10))
def test_catalog_sequences(catalog, seed):
    rng = random.Random(seed)
    order = ["tile", "tiles"]
    dependency = False
    valid = True
    path = catalog.contract_dir("tiles") / "interface.json"
    seen = {}
    comparisons = []
    for step in range(50):
        action = rng.choices(
            ["reverse", "toggle_component", "toggle_dependency", "regenerate",
             "malformed", "interrupt", "restore"],
            weights=[6, 3, 4, 4, 1, 1, 3],
        )[0]
        if action == "reverse":
            order.reverse()
        elif action == "toggle_component":
            if "tiles" in order:
                order.remove("tiles")
            else:
                order.append("tiles")
        elif action in ("toggle_dependency", "restore"):
            if action == "toggle_dependency":
                dependency = not dependency
            _write_contract(catalog, "tiles", dependency)
            valid = True
        elif action in ("malformed", "interrupt"):
            path.write_text("[]" if action == "malformed" else '{"component_id":')
            valid = False

        current = _snapshot(catalog, order, dependency, valid)
        equivalent = _snapshot(catalog, order[::-1], dependency, valid)
        state = (frozenset(order), dependency, valid)
        previous = seen.setdefault(state, current)
        comparisons.append((step, action, current, equivalent, previous))

    # Exercise the entire sequence even when an early reversal changes IDs.
    for step, action, current, equivalent, previous in comparisons:
        assert current == equivalent == previous, (seed, step, action)
