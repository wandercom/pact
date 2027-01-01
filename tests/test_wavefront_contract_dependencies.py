"""Contract readiness for explicitly registered wavefront dependencies."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from pact.schemas import ComponentContract, DecompositionTree
from pact.wavefront import WavefrontScheduler
from tests.test_contracts import _make_contract
from tests.test_wavefront import _make_tree


def _tree(root: str, leaves: list[str]) -> DecompositionTree:
    return _make_tree([(root, "", leaves)] + [(cid, root, []) for cid in leaves])


def test_dependent_contract_runs_alongside_prerequisite_tests():
    tree = _tree("tray", ["tag", "glaze", "clay"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("glaze", ["clay"])

    assert ws.compute_ready_set() == [
        ("clay", "contract"), ("tag", "contract"), ("tray", "contract"),
    ]

    ws.advance("clay", "contract")
    assert ws.compute_ready_set() == [
        ("glaze", "contract"),
        ("tag", "contract"),
        ("clay", "test"),
        ("tray", "contract"),
    ]


def test_contract_waits_for_all_prerequisites():
    tree = _tree("root", ["bind", "print", "fold"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("bind", ["fold", "print"])

    ws.advance("fold", "contract")
    assert ws.compute_ready_set() == [
        ("print", "contract"), ("fold", "test"), ("root", "contract"),
    ]

    ws.advance("print", "contract")
    assert ws.compute_ready_set() == [
        ("bind", "contract"),
        ("fold", "test"),
        ("print", "test"),
        ("root", "contract"),
    ]


def test_contract_chain_releases_one_leaf_at_a_time():
    tree = _tree("root", ["ship", "pack", "cut"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("ship", ["pack"])
    ws.set_dependencies("pack", ["cut"])

    assert ws.compute_ready_set() == [("cut", "contract"), ("root", "contract")]

    ws.advance("cut", "contract")
    assert ws.compute_ready_set() == [
        ("pack", "contract"), ("cut", "test"), ("root", "contract"),
    ]

    ws.advance("pack", "contract")
    assert ws.compute_ready_set() == [
        ("ship", "contract"),
        ("cut", "test"),
        ("pack", "test"),
        ("root", "contract"),
    ]

    # Pack can finish its tests, but its implementation still waits for cut.
    ws.advance("pack", "test")
    assert ws.compute_ready_set() == [
        ("ship", "contract"), ("cut", "test"), ("root", "contract"),
    ]


def test_blocked_contract_does_not_take_the_only_slot():
    tree = _tree("root", ["amber", "zinc"])
    ws = WavefrontScheduler(tree, max_concurrent=1)
    ws.set_dependencies("amber", ["zinc"])

    assert ws.compute_ready_set() == [("zinc", "contract")]
    ws.advance("zinc", "contract")
    assert ws.compute_ready_set() == [("amber", "contract")]


def _ready_during_update(monkeypatch, ws, before_id, update):
    """Run an update just before the scan selects this component's next phase."""
    next_phase = ws._next_phase

    def interleave(state):
        if state.component_id == before_id:
            worker.submit(update).result(timeout=5)
        return next_phase(state)

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(ws, "_next_phase", interleave)
        return ws.compute_ready_set()


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("registered", [False, True])
def test_contract_completion_during_ready_scan(monkeypatch, registered, attached):
    tree = _tree("root", ["glaze", "clay"])
    if attached:
        tree.nodes["clay"].contract = ComponentContract(
            component_id="clay", name="clay", description="Clay",
        )
    ws = WavefrontScheduler(tree, max_concurrent=1)
    if registered:
        ws.set_dependencies("glaze", ["clay"])

    before = [("clay", "contract")]
    after = [("glaze", "contract")]
    assert ws.compute_ready_set() == before
    # Glaze has already been considered when the other thread finishes clay.
    during = _ready_during_update(
        monkeypatch, ws, "clay", lambda: ws.advance("clay", "contract"),
    )
    assert ws.compute_ready_set() == after
    assert during in (before, after)


def test_dependency_added_after_completion_during_ready_scan(monkeypatch):
    ws = WavefrontScheduler(_tree("root", ["amber", "zinc"]), max_concurrent=1)
    deps: list[str] = []
    ws.set_dependencies("amber", deps)

    def finish_and_link():
        ws.advance("zinc", "contract")
        deps.append("zinc")

    expected = [("amber", "contract")]
    assert ws.compute_ready_set() == expected
    assert _ready_during_update(monkeypatch, ws, "amber", finish_and_link) == expected
    assert deps == ["zinc"]
    assert ws.compute_ready_set() == expected


@pytest.mark.parametrize("in_place", [False, True])
def test_shared_dependencies_cleared_during_ready_scan(monkeypatch, in_place):
    ws = WavefrontScheduler(_tree("root", ["amber", "beech", "clay"]), max_concurrent=1)
    deps = ["clay"]
    ws.set_dependencies("amber", deps)
    ws.set_dependencies("beech", deps)

    def clear_dependencies():
        if in_place:
            deps.clear()
        else:
            ws.set_dependencies("amber", [])
            ws.set_dependencies("beech", [])

    before = [("clay", "contract")]
    after = [("amber", "contract")]
    assert ws.compute_ready_set() == before
    during = _ready_during_update(monkeypatch, ws, "beech", clear_dependencies)
    assert ws.compute_ready_set() == after
    assert during in (before, after)


def _blocked_leaves():
    ws = WavefrontScheduler(_tree("root", ["amber", "beech", "clay"]), max_concurrent=1)
    amber = _make_contract("amber", dependencies=["clay"]).dependencies
    beech = _make_contract("beech", dependencies=["clay"]).dependencies
    assert amber is not beech
    ws.set_dependencies("amber", amber)
    ws.set_dependencies("beech", beech)
    return ws, amber, beech


def _ready_during_snapshot(monkeypatch, ws, update):
    """Run the caller's edit after each component's lists have been copied."""
    def interleave(state, **changes):
        snapshot = replace(state, **changes)
        worker.submit(update, state.component_id).result(timeout=5)
        return snapshot

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr("pact.wavefront.replace", interleave)
        return ws.compute_ready_set()


@pytest.mark.parametrize(("clear_amber", "restore_once"), [
    (False, False), (True, False), (True, True),
])
def test_distinct_dependencies_cleared_during_snapshot(
    monkeypatch, clear_amber, restore_once,
):
    ws, amber, beech = _blocked_leaves()

    def edit(cid):
        nonlocal restore_once
        if cid == "amber" and beech:
            if clear_amber:
                amber.clear()
            beech.clear()
        elif cid == "beech" and restore_once:
            # Restore in reverse order so beech still cannot win.
            beech.append("clay")
            amber.append("clay")
            restore_once = False

    before = [("clay", "contract")]
    after = [("amber" if clear_amber else "beech", "contract")]
    assert ws.compute_ready_set() == before
    during = _ready_during_snapshot(monkeypatch, ws, edit)
    assert beech == []
    assert ws.compute_ready_set() == after
    # When amber clears first, beech never outranks it, even between clears.
    assert during in (before, after)


def test_slot_added_before_dependency_clears_during_snapshot(monkeypatch):
    ws, _, beech = _blocked_leaves()

    def add_slot_and_clear(cid):
        if cid == "amber":
            ws.max_concurrent = 2
            beech.clear()

    before = [("clay", "contract")]
    between = [("clay", "contract"), ("root", "contract")]
    after = [("beech", "contract"), ("clay", "contract")]
    assert ws.compute_ready_set() == before
    during = _ready_during_snapshot(monkeypatch, ws, add_slot_and_clear)
    assert ws.compute_ready_set() == after
    assert during in (before, between, after)


@pytest.mark.parametrize("phase", ["implement", "contract"])
@pytest.mark.parametrize(("blocked_slots", "restore_again", "expected_ids"), [
    (1, False, ["clay"]),
    (2, False, ["clay", "dye"]),  # Only this control has room for dye.
    (1, True, ["beech", "clay"]),
])
def test_slot_limit_restored_during_dependency_snapshot(
    monkeypatch, phase, blocked_slots, restore_again, expected_ids,
):
    leaves = ["beech", "clay", "dye"]
    ws = WavefrontScheduler(_tree("root", leaves), max_concurrent=2)
    deps = _make_contract("beech").dependencies
    ws.set_dependencies("beech", deps)
    if phase == "implement":
        for cid in leaves:
            ws.advance(cid, "contract")
            ws.advance(cid, "test")

    def block_beech():
        ws.max_concurrent = blocked_slots
        deps.append("clay")

    def restore():
        deps.clear()
        ws.max_concurrent = 2

    restored = reblocked = False

    def interleave(state, **changes):
        nonlocal restored
        # Block beech only while its dependencies are being copied.
        if not restored and state.component_id == "root":
            worker.submit(block_beech).result(timeout=5)
        elif not restored and state.component_id == "beech":
            worker.submit(restore).result(timeout=5)
            restored = True
        return replace(state, **changes)

    def read_limit(scheduler, name):
        nonlocal reblocked
        reading_limit = name in ("max_concurrent", "_slot_limit")
        # Optionally restore the same number just before the final check.
        if reading_limit and reblocked and restore_again and deps:
            worker.submit(restore).result(timeout=5)
        value = object.__getattribute__(scheduler, name)
        # Block beech again just after the query reads the restored limit.
        if reading_limit and restored and not reblocked:
            worker.submit(block_beech).result(timeout=5)
            reblocked = True
        return value

    assert ws.compute_ready_set() == [("beech", phase), ("clay", phase)]
    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr("pact.wavefront.replace", interleave)
        patch.setattr(WavefrontScheduler, "__getattribute__", read_limit)
        during = ws.compute_ready_set()

    assert restored and reblocked
    assert deps == ([] if restore_again else ["clay"])
    assert ws.max_concurrent == (2 if restore_again else blocked_slots)
    expected = [(cid, phase) for cid in expected_ids]
    assert during == expected
    assert ws.compute_ready_set() == expected


def test_child_list_registered_as_dependencies_during_ready_scan(monkeypatch):
    tree = _make_tree([
        ("root", "", ["album", "label"]),
        ("album", "root", ["cover", "page"]),
        ("cover", "album", []),
        ("page", "album", []),
        ("label", "root", []),
    ])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    deps = ws.states["album"].children
    ws.set_dependencies("label", deps)
    for phase in ("contract", "test", "implement"):
        ws.advance("cover", phase)
        ws.advance("album", phase)

    before = [("page", "contract"), ("root", "contract")]
    after = [("label", "contract"), *before, ("album", "integrate")]
    assert ws.compute_ready_set() == before
    # Removing page releases both label's contract and album's integration.
    during = _ready_during_update(monkeypatch, ws, "album", lambda: deps.remove("page"))
    assert ws.compute_ready_set() == after
    assert during in (before, after)


def test_registering_dependency_changes_the_next_ready_set():
    tree = _tree("root", ["carve", "stamp"])
    # Only set_dependencies registers the edge with the scheduler.
    tree.nodes["stamp"].contract = ComponentContract(
        component_id="stamp", name="stamp", description="Stamp", dependencies=["carve"],
    )
    ws = WavefrontScheduler(tree, max_concurrent=10)
    assert ws.compute_ready_set() == [
        ("carve", "contract"), ("stamp", "contract"), ("root", "contract"),
    ]

    ws.set_dependencies("stamp", ["carve"])
    assert ws.compute_ready_set() == [("carve", "contract"), ("root", "contract")]

    ws.advance("carve", "contract")
    assert ws.compute_ready_set() == [
        ("stamp", "contract"), ("carve", "test"), ("root", "contract"),
    ]


def test_parent_contract_waits_only_for_registered_dependencies_in_tree():
    tree = _tree("album", ["cover", "page"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("album", ["ink", "cover"])

    assert ws.compute_ready_set() == [("cover", "contract"), ("page", "contract")]

    ws.advance("cover", "contract")
    assert ws.compute_ready_set() == [
        ("page", "contract"), ("cover", "test"), ("album", "contract"),
    ]


def test_attached_contract_does_not_count_as_completion():
    tree = _tree("root", ["label", "paper", "dye"])
    tree.nodes["dye"].contract = ComponentContract(
        component_id="dye", name="dye", description="Dye",
    )
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("label", ["dye", "paper"])
    for phase in ("contract", "test", "implement"):
        ws.advance("paper", phase)

    assert ws.compute_ready_set() == [("dye", "contract"), ("root", "contract")]

    ws.advance("dye", "contract")
    assert ws.compute_ready_set() == [
        ("label", "contract"), ("dye", "test"), ("root", "contract"),
    ]

    # Replaying dye's contract must not requeue its tests or block label.
    ws.advance("dye", "test")
    ws.advance("dye", "contract")
    assert ws.compute_ready_set() == [
        ("label", "contract"), ("dye", "implement"), ("root", "contract"),
    ]


def test_parent_prerequisite_satisfies_dependents_in_every_later_phase():
    tree = _make_tree([
        ("root", "", ["album", "label"]),
        ("album", "root", ["page"]),
        ("page", "album", []),
        ("label", "root", []),
    ])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("label", ["album"])
    assert ("label", "contract") not in ws.compute_ready_set()

    for phase in ("contract", "test", "implement"):
        assert ("album", phase) in ws.compute_ready_set()
        ws.advance("album", phase)
        assert ("label", "contract") in ws.compute_ready_set()

    assert ("album", "integrate") not in ws.compute_ready_set()
    for phase in ("contract", "test", "implement"):
        ws.advance("page", phase)

    for phase in ("integrate", "complete"):
        assert ("album", phase) in ws.compute_ready_set()
        ws.advance("album", phase)
        assert ("label", "contract") in ws.compute_ready_set()
