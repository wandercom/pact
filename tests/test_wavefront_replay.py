"""Regression tests for replaying wavefront completions."""
import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from pact.contracts import validate_contract_incremental
from pact.decomposer import _enforce_type_registry
from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract, FieldSpec, FunctionContract, TypeRegistry, TypeSpec,
)
from pact.wavefront import ComponentPhase, ComponentState, WavefrontScheduler
from tests.test_wavefront import _make_tree


DEPS = {"stops": [], "times": ["stops"], "display": ["times"]}
LINKED = ("times", "display")
START = [
    ("stops", "contract"), ("stops", "test"), ("stops", "implement"),
    ("times", "contract"), ("display", "contract"),
]
TESTS = [("times", "test"), ("display", "test")]
IMPLEMENT = [("times", "implement"), ("display", "implement")]
REPLAY = [("times", "contract"), ("display", "contract")]


def _departure(field):
    return TypeSpec(
        name="Departure", kind="struct", owner_component="times",
        fields=[FieldSpec(name=field, type_ref="int")],
    )


def _contract(cid, field="minute"):
    inputs = []
    if cid == "display":
        inputs = [FieldSpec(name="trip", type_ref="Departure")]
    return ComponentContract(
        component_id=cid, name=cid, description=f"Timetable {cid}",
        version=2, dependencies=list(DEPS[cid]),
        types=[_departure(field)] if cid in LINKED else [],
        functions=[FunctionContract(
            name=cid, description=f"Get {cid}", inputs=inputs,
            output_type="Departure" if cid == "times" else "str",
        )],
    )


def _record(ws, events):
    # Replacement events carry the contract as it was at that point in the log.
    for cid, phase, *payload in events:
        if payload:
            ws.tree.nodes[cid].contract = ComponentContract.model_validate_json(payload[0])
        ws.advance(cid, phase)


def _load(events, field="minute"):
    tree = _make_tree([(cid, "", []) for cid in DEPS])
    for cid in DEPS:
        tree.nodes[cid].contract = _contract(cid, field)
    ws = WavefrontScheduler(tree)
    for cid, deps in DEPS.items():
        ws.set_dependencies(cid, list(deps))
    _record(ws, events)
    return ws


def _check(ws, times, display, ready):
    assert {cid: s.dependencies for cid, s in ws.states.items()} == DEPS
    assert {cid: s.current_phase for cid, s in ws.states.items()} == {
        "stops": "complete", "times": times, "display": display,
    }
    assert ws.compute_ready_set() == ready
    assert ws.is_complete() == (times == display == "complete")


def _check_reloads(ws, events, times, display, ready, field="minute"):
    _check(ws, times, display, ready)
    for _ in range(2):
        _check(_load(events, field), times, display, ready)


def test_replay_after_times_test():
    events = START + [("times", "test"), ("times", "contract")]
    _check_reloads(_load(events), events, "test", "contract", [
        ("display", "test"), ("times", "implement"),
    ])


def test_replay_preserves_dependency_gate():
    ws = _load(START + TESTS)
    ws.advance("times", "contract")
    _check(ws, "test", "test", IMPLEMENT[:1])
    ws.advance("times", "implement")
    _check(ws, "complete", "test", IMPLEMENT[1:])


@pytest.mark.parametrize("cid", LINKED)
def test_replay_after_completion(cid):
    ws = _load(START + TESTS + IMPLEMENT)
    ws.advance(cid, "contract")
    _check(ws, "complete", "complete", [])


def test_replacement_without_version(tmp_path):
    project = ProjectManager(tmp_path)
    events = START + TESTS
    ws = _load(events)
    existing = {"stops": ws.tree.nodes["stops"].contract}
    for cid in LINKED:
        replacement = _contract(cid, "departure")
        path = project.save_contract(replacement)
        path.write_text(replacement.model_dump_json(exclude={"version"}))
        loaded = project.load_contract(cid)
        assert loaded is not None
        assert loaded.version == 1
        assert loaded.types == [_departure("departure")]
        assert validate_contract_incremental(loaded, existing) == []
        existing[cid] = loaded
        ws.tree.nodes[cid].contract = loaded
        ws.advance(cid, "contract")
        events.append((cid, "contract", path.read_text()))

    _check(ws, "contract", "contract", list(reversed(TESTS)))
    _record(ws, TESTS + REPLAY)
    _check_reloads(ws, events + TESTS + REPLAY, "test", "test", IMPLEMENT[:1])


def _reconcile(ws, field):
    registry = TypeRegistry(types=[_departure(field)])
    for cid in LINKED:
        node = ws.tree.nodes[cid]
        node.contract = _enforce_type_registry(node.contract, registry)
        assert node.contract.version == 2
        assert node.contract.types == registry.types
        ws.advance(cid, "contract")


def test_identical_registry_replay():
    ws = _load(START + TESTS + IMPLEMENT)
    _reconcile(ws, "minute")
    _check(ws, "complete", "complete", [])


def test_same_version_registry_correction():
    ws = _load(START + TESTS + IMPLEMENT)
    _reconcile(ws, "minute")
    _reconcile(ws, "departure")
    _check(ws, "contract", "contract", list(reversed(TESTS)))
    _record(ws, TESTS)
    _check(ws, "test", "test", IMPLEMENT[:1])
    _record(ws, REPLAY)
    _check(ws, "test", "test", IMPLEMENT[:1])
    ws.advance("times", "implement")
    _record(ws, REPLAY)
    _check(ws, "complete", "test", IMPLEMENT[1:])


def test_in_place_revision_and_equal_copies(tmp_path):
    project = ProjectManager(tmp_path)
    ws = _load(START + TESTS + IMPLEMENT)
    for cid in LINKED:
        contract = ws.tree.nodes[cid].contract
        contract.version += 1
        contract.types[0].fields[0].name = "departure"
        project.save_contract(contract)
        ws.advance(cid, "contract")
    _check(ws, "contract", "contract", list(reversed(TESTS)))
    _record(ws, TESTS)
    for cid in LINKED:
        node = ws.tree.nodes[cid]
        loaded = project.load_contract(cid)
        assert loaded == node.contract
        assert loaded is not node.contract
        node.contract = loaded
        ws.advance(cid, "contract")
    _check(ws, "test", "test", IMPLEMENT[:1])


@pytest.mark.parametrize("version", [0, -1, 3, 10**20])
def test_version_alone_invalidates_only_its_component(version):
    ws = _load(START + TESTS + IMPLEMENT)
    ws.tree.nodes["times"].contract.version = version
    ws.advance("times", "contract")
    _check(ws, "contract", "complete", [("times", "test")])


def test_nested_edit_without_version_change():
    ws = _load(START + TESTS + IMPLEMENT)
    ws.tree.nodes["display"].contract.functions[0].inputs[0].description = "Next trip"
    ws.advance("display", "contract")
    _check(ws, "complete", "contract", [("display", "test")])


def _interrupt_after_publication(monkeypatch, ws, phase):
    original = ComponentState.__setattr__

    class Interrupted(Exception):
        pass

    def interrupt(state, name, value):
        original(state, name, value)
        if state is ws.states["times"]:
            raise Interrupted

    class InterruptPublication(dict):
        def __setitem__(self, key, state):
            super().__setitem__(key, state)
            if key == "times":
                raise Interrupted

    # Interrupt the first visible write, including a direct jump to complete.
    ws.states = InterruptPublication(ws.states)
    with monkeypatch.context() as patch:
        patch.setattr(ComponentState, "__setattr__", interrupt)
        with pytest.raises(Interrupted):
            ws.advance("times", phase)
    ws.states = dict(ws.states)


def test_interrupted_contract_then_rollback(monkeypatch):
    ws = _load(START + TESTS + IMPLEMENT)
    node = ws.tree.nodes["times"]
    original = node.contract
    node.contract = _contract("times", "departure")
    _interrupt_after_publication(monkeypatch, ws, "contract")
    _check(ws, "contract", "complete", [("times", "test")])

    # Finish the replacement, then restore the original at the same version.
    ws.advance("times", "test")
    ws.advance("times", "implement")
    _check(ws, "complete", "complete", [])
    node.contract = original
    ws.advance("times", "contract")
    _check(ws, "contract", "complete", [("times", "test")])


def test_interrupted_leaf_retry(monkeypatch):
    events = START + TESTS + [("times", "implement")]
    ws = _load(START + TESTS)
    _interrupt_after_publication(monkeypatch, ws, "implement")
    assert ws.states["times"].current_phase in (
        ComponentPhase.IMPLEMENT, ComponentPhase.COMPLETE,
    )
    ws.advance("times", "implement")
    _check(ws, "complete", "test", IMPLEMENT[1:])
    earlier = [("times", "test"), ("times", "contract")]
    _record(ws, earlier)
    _check_reloads(ws, events + earlier, "complete", "test", IMPLEMENT[1:])


def test_leaf_ignores_integration_without_contract_object():
    ws = WavefrontScheduler(_make_tree([("only", "", [])]))
    for phase in ("contract", "test", "integrate"):
        ws.advance("only", phase)
    assert ws.states["only"].current_phase == ComponentPhase.TEST
    assert ws.compute_ready_set() == [("only", "implement")]
    for phase in ("implement", "implement", "contract"):
        ws.advance("only", phase)
        assert ws.is_complete()
        assert ws.compute_ready_set() == []


def test_parent_preserves_integration():
    ws = WavefrontScheduler(_make_tree([
        ("board", "", ["only"]), ("only", "board", []),
    ]))
    for cid in ("only", "board"):
        for phase in ("contract", "test", "implement"):
            ws.advance(cid, phase)
    assert ws.compute_ready_set() == [("board", "integrate")]
    ws.advance("board", "integrate")
    for _ in range(2):
        ws.advance("board", "implement")
        assert ws.states["board"].current_phase == ComponentPhase.INTEGRATE
        assert ws.compute_ready_set() == [("board", "complete")]


@pytest.mark.parametrize("phase", ["TEST", "testing", "", None])
def test_invalid_phase_after_completion(phase):
    ws = _load(START + TESTS + IMPLEMENT)
    with pytest.raises(ValueError):
        ws.advance("times", phase)
    _check(ws, "complete", "complete", [])


def test_unknown_component_ignored_before_validation():
    ws = _load(START)
    ws.advance("missing", "invalid")
    _check(ws, "contract", "contract", list(reversed(TESTS)))


def test_replay_respects_ready_limit():
    ws = _load(START)
    ws.max_concurrent = 1
    ws.advance("times", "test")
    ws.advance("times", "contract")
    assert ws.compute_ready_set() == [("display", "test")]
    ws.advance("display", "test")
    assert ws.compute_ready_set() == IMPLEMENT[:1]


def test_concurrent_dependency_update(monkeypatch):
    tree = _make_tree([("stops", "", []), ("times", "", [])])
    tree.nodes["times"].contract = _contract("times")
    ws = WavefrontScheduler(tree)
    updated = False
    original = ComponentState.__setattr__

    def interleave():
        nonlocal updated
        setter = pool.submit(ws.set_dependencies, "times", ["stops"])
        setter.result(timeout=5)
        assert ws.states["times"].current_phase == ComponentPhase.PENDING
        assert ws.states["times"].dependencies == ["stops"]
        updated = True

    def update(state, name, value):
        if name != "dependencies" and state is ws.states["times"]:
            interleave()
        original(state, name, value)

    class InterleavedStates(dict):
        def __setitem__(self, key, state):
            if key == "times":
                # Let the setter run after construction but before publication.
                interleave()
            super().__setitem__(key, state)

    with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:
        patch.setattr(ComponentState, "__setattr__", update)
        ws.states = InterleavedStates(ws.states)
        ws.advance("times", "contract")
        assert updated
    ws.states = dict(ws.states)
    ws.advance("times", "test")
    assert ws.states["times"].dependencies == ["stops"]
    assert ws.compute_ready_set() == [("stops", "contract")]


@pytest.mark.parametrize("seed", range(10))
def test_weighted_replay(seed):
    rng = random.Random(seed)
    finished = set()
    for step in range(50):
        if not step or len(finished) == 4:
            events = START.copy()
            ws = _load(events, "departure")
            finished.clear()
            ready = list(reversed(TESTS))

        if step == 0:
            action = rng.choice(ready)
        elif step == 1:
            action = (events[-1][0], "contract")
        else:
            choices = ready + REPLAY
            weights = {"test": 4, "implement": 3, "contract": 2}
            action = rng.choices(choices, weights=[weights[p] for _, p in choices])[0]
        events.append(action)
        ws.advance(*action)
        if action[1] != "contract":
            finished.add(action)

        def phase(cid):
            if (cid, "implement") in finished:
                return "complete"
            return "test" if (cid, "test") in finished else "contract"

        ready = [test for test in reversed(TESTS) if test not in finished]
        for cid in LINKED:
            if phase(cid) == "test" and (cid == "times" or phase("times") == "complete"):
                ready.append((cid, "implement"))
        _check_reloads(ws, events, phase("times"), phase("display"), ready, "departure")
