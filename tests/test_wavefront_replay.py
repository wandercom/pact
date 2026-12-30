"""Replay phase completions within a revised timetable contract."""
import random
import sys

import pytest

from pact.decomposer import _enforce_type_registry
from pact.schemas import ComponentContract, FieldSpec, FunctionContract, TypeRegistry, TypeSpec
from pact.wavefront import WavefrontScheduler
from tests.test_wavefront import _make_tree


DEPENDENCIES = {"stops": [], "times": ["stops"], "display": ["times"]}
INITIAL = [
    ("stops", "contract"),
    ("stops", "test"),
    ("stops", "implement"),
    ("times", "contract"),
    ("display", "contract"),
]


def _load(events, *, revised=True):
    tree = _make_tree([(cid, "", []) for cid in DEPENDENCIES])
    ws = WavefrontScheduler(tree)
    for cid, deps in DEPENDENCIES.items():
        contract = ComponentContract(
            component_id=cid, name=cid, description=f"Timetable {cid}",
            dependencies=list(deps),
        )
        if cid in ("times", "display"):
            # Revise the producer's output and the consumer's input together.
            row = TypeSpec(
                name="Departure", kind="struct",
                fields=[FieldSpec(name="minute", type_ref="int")],
            )
            contract.types = [row]
            if revised:
                contract.version += 1
                row.fields[0].name = "departure"
        tree.nodes[cid].contract = contract
        ws.set_dependencies(cid, contract.dependencies)
    for cid, phase in events:
        ws.advance(cid, phase)
    return ws


def _check(ws, events):
    # A duplicate adds no new information to the set of finished work.
    finished = set(events)
    phases = {}
    ready = []
    for cid, deps in DEPENDENCIES.items():
        assert ws.states[cid].dependencies == deps
        if (cid, "implement") in finished:
            phases[cid] = "complete"
        elif (cid, "test") in finished:
            phases[cid] = "test"
            if all((dep, "implement") in finished for dep in deps):
                ready.append((cid, "implement"))
        else:
            phases[cid] = "contract"
            ready.append((cid, "test"))

    assert {cid: s.current_phase for cid, s in ws.states.items()} == phases
    assert sorted(ws.compute_ready_set()) == sorted(ready)
    return ready


def _record(ws, events, action):
    ws.advance(*action)
    events.append(action)
    ready = _check(ws, events)
    for _ in range(2):
        ws = _load(events)
        _check(ws, events)
    return ready


@pytest.mark.parametrize("revise", [False, True])
def test_contract_after_completed_timetable(revise):
    ws = _load([], revised=False)
    for cid in DEPENDENCIES:
        for phase in ("contract", "test", "implement"):
            ws.advance(cid, phase)
    assert ws.is_complete()

    if revise:
        for cid in ("times", "display"):
            contract = ws.tree.nodes[cid].contract
            contract.version += 1
            contract.types[0].fields[0].name = "departure"

    ws.advance("times", "contract")
    ws.advance("display", "contract")
    assert ws.states["stops"].current_phase == "complete"
    if revise:
        assert not ws.is_complete()
        assert ws.compute_ready_set() == [("display", "test"), ("times", "test")]
    else:
        assert ws.is_complete()
        assert ws.compute_ready_set() == []


@pytest.mark.parametrize("field", ["minute", "departure"])
def test_registry_correction_at_same_version(field):
    ws = _load([], revised=False)
    nodes = ws.tree.nodes
    nodes["times"].contract.functions = [FunctionContract(
        name="lookup", description="Find departure", inputs=[], output_type="Departure",
    )]
    nodes["display"].contract.functions = [FunctionContract(
        name="render", description="Format departure",
        inputs=[FieldSpec(name="row", type_ref="Departure")], output_type="str",
    )]
    for cid in DEPENDENCIES:
        for phase in ("contract", "test", "implement"):
            ws.advance(cid, phase)
    assert ws.is_complete()

    registry = TypeRegistry(types=[TypeSpec(
        name="Departure", kind="struct",
        fields=[FieldSpec(name=field, type_ref="int")],
    )])
    for cid in ("times", "display"):
        original = nodes[cid].contract
        corrected = _enforce_type_registry(original, registry)
        assert corrected.version == original.version
        assert corrected.types == registry.types
        nodes[cid].contract = corrected
        ws.advance(cid, "contract")

    if field == "minute":
        assert ws.is_complete()
        assert ws.compute_ready_set() == []
        return

    assert not ws.is_complete()
    assert ws.states["stops"].current_phase == "complete"
    assert ws.compute_ready_set() == [("display", "test"), ("times", "test")]
    ws.advance("display", "test")
    ws.advance("times", "test")
    assert ws.compute_ready_set() == [("times", "implement")]
    ws.advance("times", "implement")
    assert ws.compute_ready_set() == [("display", "implement")]


def test_duplicate_contract_after_test():
    events = INITIAL.copy()
    ws = _load(events)
    _record(ws, events, ("times", "test"))
    _record(ws, events, ("times", "contract"))
    assert ("times", "implement") in ws.compute_ready_set()
    assert ("times", "test") not in ws.compute_ready_set()


def test_duplicate_contract_after_paired_tests():
    events = INITIAL.copy()
    ws = _load(events)
    _record(ws, events, ("times", "test"))
    _record(ws, events, ("display", "test"))
    _record(ws, events, ("times", "contract"))
    assert ws.compute_ready_set() == [("times", "implement")]
    _record(ws, events, ("times", "implement"))
    assert ws.compute_ready_set() == [("display", "implement")]


@pytest.mark.parametrize("early_integration", [False, True])
def test_leaf_test_after_early_integration(early_integration):
    events = INITIAL.copy()
    if early_integration:
        events.append(("times", "integrate"))
    events.extend([("times", "test"), ("display", "test")])

    # Initial load and two replays must all keep display blocked.
    for _ in range(3):
        ws = _load(events)
        assert ws.states["times"].current_phase == "test"
        assert ws.compute_ready_set() == [("times", "implement")]
        assert not ws.is_complete()


def test_leaf_implementation_after_out_of_order_integration():
    ws = WavefrontScheduler(_make_tree([("only", "", [])]))
    for phase in ("contract", "test", "integrate", "implement", "implement"):
        ws.advance("only", phase)
        if phase == "implement":
            assert ws.states["only"].current_phase == "complete"
            assert ws.compute_ready_set() == []
            assert ws.is_complete()


def test_parent_implementation_replay_preserves_integration():
    ws = WavefrontScheduler(_make_tree([
        ("root", "", ["child"]),
        ("child", "root", []),
    ]))
    ws.advance("child", "implement")
    for phase in ("contract", "test", "integrate", "implement", "implement"):
        ws.advance("root", phase)
        if phase == "implement":
            assert ws.states["root"].current_phase == "integrate"
            assert not ws.is_complete()


@pytest.mark.parametrize("interrupted", [False, True])
def test_retry_leaf_implementation(interrupted):
    events = INITIAL + [("times", "test"), ("display", "test")]
    ws = _load(events)
    action = ("times", "implement")

    def interrupt_after_assignment(frame, event, arg):
        if frame.f_code is not WavefrontScheduler.advance.__code__:
            return None
        if event == "line" and ws.states["times"].current_phase == "implement":
            raise KeyboardInterrupt
        return interrupt_after_assignment

    if interrupted:
        previous = sys.gettrace()
        try:
            with pytest.raises(KeyboardInterrupt):
                sys.settrace(interrupt_after_assignment)
                ws.advance(*action)
        finally:
            sys.settrace(previous)
    else:
        ws.advance(*action)

    _record(ws, events, action)
    assert ws.states["times"].current_phase == "complete"
    assert ws.compute_ready_set() == [("display", "implement")]


@pytest.mark.parametrize("seed", range(10))
def test_weighted_replay(seed):
    rng = random.Random(seed)
    events = INITIAL.copy()
    ws = _load(events)
    ready = _check(ws, events)
    for _ in range(50):
        if not ready:
            # Start another independent timetable when both leaves finish.
            events = INITIAL.copy()
            ws = _load(events)
            ready = _check(ws, events)

        actions = list(ready)
        weights = [5 if phase == "test" else 2 for _, phase in ready]
        for cid in ("times", "display"):
            if (cid, "implement") not in events:
                actions.append((cid, "contract"))
                weights.append(3)
        action = rng.choices(actions, weights=weights)[0]
        ready = _record(ws, events, action)
