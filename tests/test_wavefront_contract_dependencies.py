"""Contract readiness for explicitly registered wavefront dependencies."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from pact.wavefront import WavefrontScheduler
from tests.test_contracts import _make_contract
from tests.test_wavefront import _make_tree


def _scheduler(*leaves: str, max_concurrent: int = 10) -> WavefrontScheduler:
    specs = [("root", "", list(leaves))]
    specs.extend((cid, "root", []) for cid in leaves)
    return WavefrontScheduler(_make_tree(specs), max_concurrent=max_concurrent)


def test_dependent_contract_waits_while_independent_work_starts():
    ws = _scheduler("mix", "paint", "label")
    ws.set_dependencies("paint", ["mix"])

    assert set(ws.compute_ready_set()) == {
        ("mix", "contract"), ("label", "contract"), ("root", "contract"),
    }

    ws.advance("mix", "contract")
    assert set(ws.compute_ready_set()) == {
        ("paint", "contract"), ("label", "contract"), ("mix", "test"),
        ("root", "contract"),
    }


@pytest.mark.parametrize(("first", "second"), [("mix", "dry"), ("dry", "mix")])
def test_contract_waits_for_all_prerequisite_contracts(first, second):
    ws = _scheduler("mix", "dry", "finish")
    ws.set_dependencies("finish", ["mix", "dry"])

    ws.advance(first, "contract")
    assert set(ws.compute_ready_set()) == {
        (first, "test"), (second, "contract"), ("root", "contract"),
    }

    ws.advance(second, "contract")
    assert set(ws.compute_ready_set()) == {
        ("finish", "contract"), ("mix", "test"), ("dry", "test"),
        ("root", "contract"),
    }


def test_contract_chain_releases_one_step_at_a_time():
    ws = _scheduler("mix", "paint", "label")
    ws.set_dependencies("paint", ["mix"])
    ws.set_dependencies("label", ["paint"])

    ws.advance("mix", "contract")
    assert set(ws.compute_ready_set()) == {
        ("paint", "contract"), ("mix", "test"), ("root", "contract"),
    }

    ws.advance("paint", "contract")
    assert set(ws.compute_ready_set()) == {
        ("label", "contract"), ("paint", "test"), ("mix", "test"),
        ("root", "contract"),
    }

    ws.advance("mix", "test")
    ws.advance("paint", "test")
    assert set(ws.compute_ready_set()) == {
        ("label", "contract"), ("mix", "implement"), ("root", "contract"),
    }

    ws.advance("mix", "implement")
    assert ("paint", "implement") in ws.compute_ready_set()


def test_blocked_contract_does_not_consume_concurrency_slot():
    ws = _scheduler("alpha", "zinc", max_concurrent=1)
    ws.set_dependencies("alpha", ["zinc"])

    assert ws.compute_ready_set() == [("zinc", "contract")]


def test_dependency_registered_after_ready_query_blocks_contract():
    ws = _scheduler("stamp", "carve")
    assert set(ws.compute_ready_set()) == {
        ("stamp", "contract"), ("carve", "contract"), ("root", "contract"),
    }

    ws.set_dependencies("stamp", ["carve"])
    assert set(ws.compute_ready_set()) == {
        ("carve", "contract"), ("root", "contract"),
    }

    ws.advance("carve", "contract")
    assert set(ws.compute_ready_set()) == {
        ("stamp", "contract"), ("carve", "test"), ("root", "contract"),
    }


def test_parent_contract_waits_only_for_registered_dependencies_in_tree():
    ws = _scheduler("mix", "label")
    ws.set_dependencies("root", ["pigments.catalog", "mix"])

    assert set(ws.compute_ready_set()) == {("mix", "contract"), ("label", "contract")}
    ws.advance("mix", "contract")
    assert ("root", "contract") in ws.compute_ready_set()

    ws.advance("mix", "test")
    assert ("root", "contract") in ws.compute_ready_set()
    ws.advance("mix", "implement")
    assert ("root", "contract") in ws.compute_ready_set()


def _paint_chain() -> WavefrontScheduler:
    ws = _scheduler("paint", "mix", max_concurrent=1)
    ws.set_dependencies("root", ["paint"])
    ws.set_dependencies("paint", ["mix"])
    return ws


def test_contract_completion_between_ready_queries():
    ws = _paint_chain()
    assert ws.compute_ready_set() == [("mix", "contract")]
    ws.advance("mix", "contract")
    assert ws.compute_ready_set() == [("paint", "contract")]


def _ready_during_update(monkeypatch, ws, target, update, *args):
    """Run an update between selecting the target's next phase and checking it."""
    original = ws._next_phase

    def update_after_selection(state):
        phase = original(state)
        if state.component_id == target:
            worker.submit(update, *args).result(timeout=5)
        return phase

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(ws, "_next_phase", update_after_selection)
        return ws.compute_ready_set()


@pytest.mark.parametrize("with_contract", [False, True])
def test_contract_completion_during_ready_query(monkeypatch, with_contract):
    ws = _paint_chain()
    if with_contract:
        ws.tree.nodes["mix"].contract = _make_contract("mix")
    ready = _ready_during_update(monkeypatch, ws, "mix", ws.advance, "mix", "contract")

    # Either ordering is valid, but neither leaves the scheduler idle.
    assert ready in ([("mix", "contract")], [("paint", "contract")])
    assert not ws.is_complete()
    assert ws.compute_ready_set() == [("paint", "contract")]


def test_shared_dependency_edit_during_ready_query(monkeypatch):
    ws = _scheduler("paint", "label", "mix")
    deps = ["mix"]
    ws.set_dependencies("paint", deps)
    ws.set_dependencies("label", deps)
    before = [("mix", "contract"), ("root", "contract")]
    after = [
        ("label", "contract"), ("mix", "contract"), ("paint", "contract"),
        ("root", "contract"),
    ]

    assert ws.compute_ready_set() == before
    ready = _ready_during_update(monkeypatch, ws, "label", deps.clear)
    assert ready in (before, after)
    assert ws.compute_ready_set() == after


@pytest.mark.parametrize("deps", [["mix", "mix"], ("mix", "mix")])
def test_repeated_dependency_releases_contract_once(deps):
    ws = _scheduler("paint", "mix")
    ws.set_dependencies("paint", deps)
    assert ws.compute_ready_set() == [("mix", "contract"), ("root", "contract")]

    ws.advance("mix", "contract")
    assert ws.compute_ready_set() == [
        ("paint", "contract"), ("mix", "test"), ("root", "contract"),
    ]
