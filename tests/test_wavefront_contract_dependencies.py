"""Contract readiness for dependencies registered with the wavefront scheduler."""
import pytest

from pact.schemas import ComponentContract
from pact.wavefront import WavefrontScheduler
from tests.test_wavefront import _make_tree


def _leaves(*ids, max_concurrent=10):
    tree = _make_tree([(cid, "", []) for cid in ids])
    return WavefrontScheduler(tree, max_concurrent=max_concurrent)


def test_recorded_contract_unblocks_leaf_alongside_prerequisite_tests():
    tree = _make_tree([
        ("tray", "", ["clay", "glaze", "tag"]),
        ("clay", "tray", []),
        ("glaze", "tray", []),
        ("tag", "tray", []),
    ])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("glaze", ["clay"])
    assert ws.compute_ready_set() == [
        ("clay", "contract"), ("tag", "contract"), ("tray", "contract"),
    ]

    assert tree.nodes["clay"].contract is None
    ws.advance("clay", "contract")
    assert ws.compute_ready_set() == [
        ("glaze", "contract"), ("tag", "contract"),
        ("clay", "test"), ("tray", "contract"),
    ]


@pytest.mark.parametrize("deps", [["fold", "print"], ["print", "fold"]])
def test_contract_waits_for_all_prerequisites(deps):
    ws = _leaves("bind", "fold", "print")
    ws.set_dependencies("bind", deps)
    ws.advance("fold", "contract")
    assert ws.compute_ready_set() == [("print", "contract"), ("fold", "test")]

    ws.advance("print", "contract")
    assert ws.compute_ready_set() == [
        ("bind", "contract"), ("fold", "test"), ("print", "test"),
    ]


def test_dependency_chain_orders_contracts_and_allows_parallel_tests():
    ws = _leaves("ship", "pack", "cut")
    ws.set_dependencies("ship", ["pack"])
    ws.set_dependencies("pack", ["cut"])
    assert ws.compute_ready_set() == [("cut", "contract")]

    ws.advance("cut", "contract")
    assert ws.compute_ready_set() == [("pack", "contract"), ("cut", "test")]

    ws.advance("pack", "contract")
    assert ws.compute_ready_set() == [
        ("ship", "contract"), ("cut", "test"), ("pack", "test"),
    ]

    ws.advance("ship", "contract")
    assert ws.compute_ready_set() == [
        ("cut", "test"), ("pack", "test"), ("ship", "test"),
    ]
    for cid in ("cut", "pack", "ship"):
        ws.advance(cid, "test")
    ws.advance("cut", "contract")  # Replaying completion preserves test progress.
    assert ws.compute_ready_set() == [("cut", "implement")]
    ws.advance("cut", "implement")
    assert ws.compute_ready_set() == [("pack", "implement")]
    ws.advance("pack", "implement")
    assert ws.compute_ready_set() == [("ship", "implement")]


def test_blocked_contract_does_not_take_the_only_slot():
    ws = _leaves("amber", "zinc", max_concurrent=1)
    ws.set_dependencies("amber", ["zinc"])
    assert ws.compute_ready_set() == [("zinc", "contract")]

    ws.advance("zinc", "contract")
    assert ws.compute_ready_set() == [("amber", "contract")]


def test_registering_and_clearing_dependencies_updates_pending_contracts():
    ws = _leaves("carve", "stamp")
    both = [("carve", "contract"), ("stamp", "contract")]
    assert ws.compute_ready_set() == both

    ws.set_dependencies("stamp", ["carve"])
    assert ws.compute_ready_set() == [("carve", "contract")]

    ws.set_dependencies("stamp", [])
    assert ws.compute_ready_set() == both


@pytest.mark.parametrize("deps", [["cover", "ink"], ["ink", "cover"]])
def test_parent_contract_ignores_missing_id_and_unregistered_child(deps):
    tree = _make_tree([
        ("album", "", ["cover", "page"]),
        ("cover", "album", []),
        ("page", "album", []),
    ])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("album", deps)
    assert ws.compute_ready_set() == [("cover", "contract"), ("page", "contract")]

    ws.advance("cover", "contract")
    assert ws.compute_ready_set() == [
        ("page", "contract"), ("cover", "test"), ("album", "contract"),
    ]


def test_attached_contract_does_not_count_until_completion_is_recorded():
    ws = _leaves("label", "paper", "dye")
    ws.set_dependencies("label", ["paper", "dye"])
    for phase in ("contract", "test", "implement"):
        ws.advance("paper", phase)
    ws.tree.nodes["dye"].contract = ComponentContract(
        component_id="dye", name="dye", description="Mix dye",
    )
    assert ws.compute_ready_set() == [("dye", "contract")]

    ws.advance("dye", "contract")
    assert ws.compute_ready_set() == [("label", "contract"), ("dye", "test")]


def _crate(max_concurrent):
    tree = _make_tree([
        ("crate", "", ["agate", "tray"]),
        ("agate", "crate", []),
        ("tray", "crate", ["zinc", "amber"]),
        ("zinc", "tray", []),
        ("amber", "tray", []),
    ])
    ws = WavefrontScheduler(tree, max_concurrent=max_concurrent)
    ws.set_dependencies("agate", ["tray"])
    return ws


def test_later_parent_phases_keep_dependent_contract_ready():
    ws = _crate(max_concurrent=10)
    assert ("agate", "contract") not in ws.compute_ready_set()

    for phase in ("contract", "test", "implement"):
        ws.advance("tray", phase)
        assert ("agate", "contract") in ws.compute_ready_set()
    assert ("tray", "integrate") not in ws.compute_ready_set()

    for cid in ("zinc", "amber"):
        for phase in ("contract", "test", "implement"):
            ws.advance(cid, phase)
        if cid == "zinc":
            assert ("tray", "integrate") not in ws.compute_ready_set()
    assert ("tray", "integrate") in ws.compute_ready_set()
    ws.advance("tray", "integrate")
    assert ("agate", "contract") in ws.compute_ready_set()


@pytest.mark.parametrize("phase", ["contract", "implement"])
def test_completion_and_new_dependency_during_ready_query(monkeypatch, phase):
    ws = _crate(max_concurrent=1)
    if phase == "implement":
        for cid in ("zinc", "amber"):
            ws.advance(cid, "contract")
            ws.advance(cid, "test")

    zinc = ws.states["zinc"]
    amber = ws.states["amber"]
    state_type = type(zinc)
    original = state_type.__getattribute__
    read_zinc = False
    calls = 0

    # Amber wins the slot both before and after the callback. A stale zinc
    # phase paired with amber's new dependency would give the slot to zinc.
    def finish_before_amber(self, name):
        nonlocal read_zinc, calls
        if self is zinc and name == "current_phase":
            read_zinc = True
        elif self is amber and read_zinc and not calls:
            calls += 1
            ws.advance("zinc", phase)
            ws.set_dependencies("amber", ["zinc"])
        return original(self, name)

    monkeypatch.setattr(state_type, "__getattribute__", finish_before_amber)
    ready = ws.compute_ready_set()
    assert calls == 1
    assert ready == [("amber", phase)]
