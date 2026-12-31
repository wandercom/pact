"""Contract readiness for explicitly registered wavefront dependencies."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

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


def _ready_during_state_copy(monkeypatch, ws, target, update):
    def update_once(state, **changes):
        snapshot = replace(state, **changes)
        if state.component_id == target:
            patch.setattr("pact.wavefront.replace", replace)
            update()
        return snapshot

    with monkeypatch.context() as patch:
        patch.setattr("pact.wavefront.replace", update_once)
        return ws.compute_ready_set()


@pytest.mark.parametrize(("zinc_implemented", "expected"), [
    (True, "alpha"), (False, "zinc"),
])
@pytest.mark.parametrize("in_place", [False, True])
def test_dependency_registered_before_test_completion_during_state_copy(
    monkeypatch, zinc_implemented, expected, in_place,
):
    ws = _scheduler("alpha", "zinc", max_concurrent=1)
    alpha = _make_contract("alpha", dependencies=["zinc"])
    ws.tree.nodes["alpha"].contract = alpha
    ws.tree.nodes["zinc"].contract = _make_contract("zinc")
    deps = []
    if in_place:
        ws.set_dependencies("alpha", deps)
    ws.advance("alpha", "contract")
    ws.advance("zinc", "contract")
    ws.advance("zinc", "test")
    if zinc_implemented:
        ws.advance("zinc", "implement")
    assert ws.compute_ready_set() == [("alpha", "test")]

    def finish_tests():
        if in_place:
            deps.extend(alpha.dependencies)
        else:
            ws.set_dependencies("alpha", alpha.dependencies)
        ws.advance("alpha", "test")

    ready = _ready_during_state_copy(monkeypatch, ws, "root", finish_tests)
    assert ready == [(expected, "implement")]
    assert ws.compute_ready_set() == [(expected, "implement")]


def test_contract_revision_during_state_copy_keeps_implementation_blocked(monkeypatch):
    ws = _scheduler("alpha", "zinc", max_concurrent=1)
    alpha = _make_contract("alpha", dependencies=["zinc"])
    ws.tree.nodes["alpha"].contract = alpha
    ws.set_dependencies("alpha", alpha.dependencies)
    for cid in ("alpha", "zinc"):
        ws.advance(cid, "contract")
        ws.advance(cid, "test")
    assert ws.compute_ready_set() == [("zinc", "implement")]

    def revise_then_implement():
        alpha.version += 1
        ws.advance("alpha", "contract")
        ws.advance("zinc", "implement")

    ready = _ready_during_state_copy(monkeypatch, ws, "alpha", revise_then_implement)
    # Alpha's old tests were invalidated before zinc finished implementing.
    assert ready in ([("zinc", "implement")], [("alpha", "test")])
    assert ws.compute_ready_set() == [("alpha", "test")]


def test_equivalent_registration_on_every_copy_allows_progress(monkeypatch):
    ws = _scheduler("alpha", "zinc", max_concurrent=1)
    alpha = _make_contract("alpha", dependencies=["zinc"])
    ws.set_dependencies("alpha", alpha.dependencies)
    registrations = []

    def refresh(state, **changes):
        snapshot = replace(state, **changes)
        if state.component_id == "alpha":
            # Bound the callback so a retry loop fails instead of hanging the suite.
            if len(registrations) == 3:
                pytest.fail("Equivalent registrations keep restarting the ready query")
            registrations.append(alpha.dependencies.copy())
            ws.set_dependencies("alpha", registrations[-1])
        return snapshot

    with monkeypatch.context() as patch:
        patch.setattr("pact.wavefront.replace", refresh)
        assert ws.compute_ready_set() == [("zinc", "contract")]

    registrations[-1].clear()
    assert ws.compute_ready_set() == [("alpha", "contract")]


def _paint_and_mix():
    ws = _scheduler("paint", "mix", max_concurrent=1)
    root = _make_contract("root", dependencies=["paint", "mix"])
    paint = _make_contract("paint", dependencies=["mix"])
    mix = _make_contract("mix")
    for contract in (root, paint, mix):
        ws.tree.nodes[contract.component_id].contract = contract
        ws.set_dependencies(contract.component_id, contract.dependencies)
    return ws, paint, mix


def test_dependency_reversal_between_ready_queries():
    ws, paint, mix = _paint_and_mix()
    assert ws.compute_ready_set() == [("mix", "contract")]
    paint.dependencies.clear()
    assert ws.compute_ready_set() == [("mix", "contract")]
    mix.dependencies.append("paint")
    assert ws.compute_ready_set() == [("paint", "contract")]


@pytest.mark.parametrize("during", ["list_copy", "state_copy"])
@pytest.mark.parametrize("reregister", [None, "paint", "mix"])
def test_dependency_reversal_during_ready_query(monkeypatch, during, reregister):
    ws, paint, mix = _paint_and_mix()

    def reverse_dependency():
        paint.dependencies.clear()
        mix.dependencies.append("paint")

    def update():
        # Registration can reenter the scheduler. Ordinary in-place edits can
        # also come from another thread without taking the scheduler's lock.
        if reregister == "paint":
            paint.dependencies = []
            ws.set_dependencies("paint", paint.dependencies)
            mix.dependencies.append("paint")
        elif reregister == "mix":
            paint.dependencies.clear()
            mix.dependencies = ["paint"]
            ws.set_dependencies("mix", mix.dependencies)
        else:
            worker.submit(reverse_dependency).result(timeout=5)

    def copy_dependencies(deps):
        snapshot = list(deps)
        if deps is paint.dependencies and snapshot:
            update()
        return snapshot

    def update_after_paint(state, **changes):
        snapshot = replace(state, **changes)
        if state.component_id == "paint" and paint.dependencies:
            update()
        return snapshot

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        if during == "list_copy":
            patch.setattr("pact.wavefront.list", copy_dependencies, raising=False)
        else:
            patch.setattr("pact.wavefront.replace", update_after_paint)
        ready = ws.compute_ready_set()

    # All three graphs have a ready leaf. Only a mix of the two lists blocks both.
    assert ready in ([("mix", "contract")], [("paint", "contract")])
    assert not ws.is_complete()
    assert ws.compute_ready_set() == [("paint", "contract")]


@pytest.mark.parametrize("deps", [["mix", "mix"], ("mix", "mix")])
def test_repeated_dependency_releases_contract_once(deps):
    ws = _scheduler("paint", "mix")
    ws.set_dependencies("paint", deps)
    assert ws.compute_ready_set() == [("mix", "contract"), ("root", "contract")]

    ws.advance("mix", "contract")
    assert ws.compute_ready_set() == [
        ("paint", "contract"), ("mix", "test"), ("root", "contract"),
    ]
