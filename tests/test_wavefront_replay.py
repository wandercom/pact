"""Contract revisions and completion replay in the wavefront scheduler."""
import random
from datetime import date

import pytest

from pact.boundary_register import load_register_entries, verify_entries
from pact.contracts import validate_contract_incremental
from pact.decomposer import _enforce_type_registry
from pact.project import ProjectManager
from pact.schemas import ComponentContract, FieldSpec, FunctionContract, TypeRegistry, TypeSpec
from pact.wavefront import ComponentPhase, WavefrontScheduler
from tests.test_boundary_register import _contract as _api_contract
from tests.test_boundary_register import _equal_entry, _write_register
from tests.test_wavefront import _make_tree


DEPS = {"stops": [], "times": ["stops"], "display": ["times"]}
LINKED = ("times", "display")
TESTS = [("display", "test"), ("times", "test")]
TIMES = [("times", "implement")]
DISPLAY = [("display", "implement")]


def _departure(field):
    return TypeSpec(
        name="Departure", kind="struct", owner_component="times",
        fields=[FieldSpec(name=field, type_ref="int")],
    )


def _contract(cid, field, version):
    inputs = {
        "stops": [],
        "times": [FieldSpec(name="stop", type_ref="str")],
        "display": [FieldSpec(name="item", type_ref="Departure")],
    }
    return ComponentContract(
        component_id=cid, name=cid, description=f"Timetable {cid}", version=version,
        dependencies=DEPS[cid].copy(),
        types=[_departure(field)] if cid in LINKED else [],
        functions=[FunctionContract(
            name=cid, description=f"Get {cid}", inputs=inputs[cid],
            output_type="Departure" if cid == "times" else "str",
        )],
    )


def _record(ws, log, cid, phase):
    # Capture the value at the time of the event, before any in-place edits.
    snapshot = None
    if phase == "contract":
        snapshot = ws.tree.nodes[cid].contract.model_dump_json()
    log.append((cid, phase, snapshot))
    ws.advance(cid, phase)


def _both(ws, log, phase):
    for cid in LINKED:
        _record(ws, log, cid, phase)


def _timetable(field="minute", version=2):
    tree = _make_tree([(cid, "", []) for cid in DEPS])
    for cid, node in tree.nodes.items():
        node.contract = _contract(cid, field, version)
    ws = WavefrontScheduler(tree)
    for cid, node in tree.nodes.items():
        ws.set_dependencies(cid, node.contract.dependencies.copy())
    log = []
    for phase in ("contract", "test", "implement"):
        _record(ws, log, "stops", phase)
    _both(ws, log, "contract")
    return ws, log


def _reload(log):
    tree = _make_tree([(cid, "", []) for cid in DEPS])
    ws = WavefrontScheduler(tree)
    for cid, phase, snapshot in log:
        if snapshot is not None:
            contract = ComponentContract.model_validate_json(snapshot)
            tree.nodes[cid].contract = contract
            ws.set_dependencies(cid, contract.dependencies.copy())
        ws.advance(cid, phase)
    return ws


def _check(ws, times, display, ready):
    expected = {"stops": "complete", "times": times, "display": display}
    assert {cid: s.dependencies for cid, s in ws.states.items()} == DEPS
    assert {cid: s.current_phase for cid, s in ws.states.items()} == expected
    assert ws.compute_ready_set() == ready
    assert ws.is_complete() == (times == display == "complete")


def _check_reloads(ws, log, times, display, ready):
    _check(ws, times, display, ready)
    for _ in range(2):
        _check(_reload(log), times, display, ready)


def test_contract_replay_preserves_test_and_ready_order():
    ws, log = _timetable()
    _record(ws, log, "times", "test")
    _record(ws, log, "times", "contract")
    _check_reloads(ws, log, "test", "contract", [("display", "test"), *TIMES])
    ws.max_concurrent = 1
    assert ws.compute_ready_set() == [("display", "test")]


def test_replay_preserves_dependency_gate_and_completed_leaves():
    ws, log = _timetable()
    _both(ws, log, "test")
    _record(ws, log, "times", "contract")
    _check(ws, "test", "test", TIMES)
    _record(ws, log, "times", "implement")
    _check(ws, "complete", "test", DISPLAY)
    _record(ws, log, "display", "implement")
    for cid in LINKED:
        _record(ws, log, cid, "contract")
        _check(ws, "complete", "complete", [])


def test_omitted_version_replaces_version_two(tmp_path):
    ws, log = _timetable()
    _both(ws, log, "test")
    project = ProjectManager(tmp_path)
    existing = {cid: node.contract for cid, node in ws.tree.nodes.items()}
    for cid in LINKED:
        assert existing[cid].version == 2
        replacement = _contract(cid, "departure", 1)
        path = project.save_contract(replacement)
        path.write_text(replacement.model_dump_json(exclude={"version"}))
        loaded = project.load_contract(cid)
        assert loaded == replacement
        assert loaded.version == 1
        assert validate_contract_incremental(loaded, existing) == []
        existing[cid] = loaded
        ws.tree.nodes[cid].contract = loaded
        _record(ws, log, cid, "contract")
    _check(ws, "contract", "contract", TESTS)
    _both(ws, log, "test")
    _both(ws, log, "contract")
    _check_reloads(ws, log, "test", "test", TIMES)


def _apply_registry(ws, log, field):
    registry = TypeRegistry(types=[_departure(field)])
    for cid in LINKED:
        node = ws.tree.nodes[cid]
        node.contract = _enforce_type_registry(node.contract, registry)
        assert node.contract == _contract(cid, field, 2)
        _record(ws, log, cid, "contract")


def test_registry_replay_and_same_version_correction():
    ws, log = _timetable()
    _both(ws, log, "test")
    _both(ws, log, "implement")
    _check(ws, "complete", "complete", [])
    _apply_registry(ws, log, "minute")
    _check(ws, "complete", "complete", [])
    _apply_registry(ws, log, "departure")
    _check(ws, "contract", "contract", TESTS)
    _both(ws, log, "test")
    _both(ws, log, "contract")
    _check(ws, "test", "test", TIMES)
    _record(ws, log, "times", "implement")
    _both(ws, log, "contract")
    _check(ws, "complete", "test", DISPLAY)


def test_in_place_revision_then_independently_loaded_copies(tmp_path):
    ws, log = _timetable()
    _both(ws, log, "test")
    _both(ws, log, "implement")
    _check(ws, "complete", "complete", [])
    for cid in LINKED:
        contract = ws.tree.nodes[cid].contract
        contract.version += 1
        contract.types[0].fields[0].name = "departure"
    _both(ws, log, "contract")
    _check(ws, "contract", "contract", TESTS)
    _both(ws, log, "test")
    project = ProjectManager(tmp_path)
    for cid in LINKED:
        node = ws.tree.nodes[cid]
        project.save_contract(node.contract)
        copy = project.load_contract(cid)
        assert copy == node.contract and copy is not node.contract
        node.contract = copy
    _both(ws, log, "contract")
    _check(ws, "test", "test", TIMES)


@pytest.mark.parametrize("change", ["version", "nested"])
def test_only_changed_component_reopens(change):
    ws, log = _timetable()
    _both(ws, log, "test")
    contract = ws.tree.nodes["display"].contract
    if change == "version":
        contract.version += 1
    else:
        contract.functions[0].inputs[0].description = "Departure to show"
    _record(ws, log, "display", "contract")
    _check(ws, "test", "contract", [("display", "test"), *TIMES])


def test_retry_interrupted_contract_replacement(monkeypatch):
    ws, log = _timetable()
    _both(ws, log, "test")
    _both(ws, log, "implement")
    ws.tree.nodes["times"].contract = _contract("times", "departure", 2)
    state_type = type(ws.states["times"])
    original = state_type.__setattr__

    class Interrupted(Exception):
        pass

    def interrupt_after_snapshot(self, name, value):
        original(self, name, value)
        if name == "contract_snapshot":
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(state_type, "__setattr__", interrupt_after_snapshot)
        with pytest.raises(Interrupted):
            _record(ws, log, "times", "contract")
    _record(ws, log, "times", "contract")
    _check_reloads(ws, log, "contract", "complete", [("times", "test")])


@pytest.mark.parametrize(("metadata", "replacement"), [
    ({429: "retry", "default": "stop"}, {"default": "stop", 429: "retry"}),
    ({"default": "stop"}, {"default": "stop"}),
    ({429: "retry"}, {"429": "retry"}),
    ({"day": date(2026, 1, 2)}, {"day": "2026-01-02"}),
])
def test_yaml_metadata_replay(tmp_path, metadata, replacement):
    entry = _equal_entry(tmp_path)

    def load(value):
        _write_register(tmp_path, [{**entry, "metadata": value}])
        contract = _api_contract(boundary_identifiers=load_register_entries(tmp_path))
        assert len(contract.boundary_identifiers) == 1
        assert validate_contract_incremental(contract, {}) == []
        assert verify_entries(contract.boundary_identifiers, tmp_path) == []
        return contract

    ws = WavefrontScheduler(_make_tree([("api", "", [])]))
    node = ws.tree.nodes["api"]
    node.contract = load(metadata)
    ws.advance("api", "contract")
    assert ws.compute_ready_set() == [("api", "test")]
    ws.advance("api", "test")
    revised = load(replacement)
    assert (revised == node.contract) == (metadata == replacement)
    node.contract = revised
    ws.advance("api", "contract")
    expected = "implement" if metadata == replacement else "test"
    assert ws.compute_ready_set() == [("api", expected)]


def test_overlapping_contract_replay(monkeypatch):
    ws = WavefrontScheduler(_make_tree([("api", "", [])]))
    node = ws.tree.nodes["api"]
    node.contract = _api_contract(version=1)
    ws.advance("api", "contract")
    node.contract = _api_contract(version=2)
    original = ComponentContract.model_dump

    def finish_during_snapshot(self, *args, **kwargs):
        monkeypatch.setattr(ComponentContract, "model_dump", original)
        ws.advance("api", "contract")
        ws.advance("api", "test")
        assert ws.compute_ready_set() == [("api", "implement")]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ComponentContract, "model_dump", finish_during_snapshot)
    ws.advance("api", "contract")
    assert ws.compute_ready_set() == [("api", "implement")]


def test_equivalent_numbers_in_boundary_metadata_preserve_progress():
    ws, log = _timetable()
    node = ws.tree.nodes["times"]
    data = node.contract.model_dump()
    data["boundary_identifiers"] = [{"id": "departure", "metadata": {"limits": [1]}}]
    node.contract = ComponentContract.model_validate(data)
    _record(ws, log, "times", "contract")
    _both(ws, log, "test")
    data["boundary_identifiers"][0]["metadata"]["limits"] = [1.0]
    replay = ComponentContract.model_validate(data)
    assert replay == node.contract
    node.contract = replay
    _record(ws, log, "times", "contract")
    _check_reloads(ws, log, "test", "test", TIMES)


@pytest.mark.parametrize("limit", ["1e309", "null"])
def test_boundary_limit_replay(tmp_path, limit):
    project = ProjectManager(tmp_path)
    entry = _equal_entry(tmp_path)
    entry["metadata"] = {"limit": None}
    contract = ComponentContract(
        component_id="api", name="api", description="Log API", version=1,
        boundary_identifiers=[entry],
    )
    path = project.save_contract(contract)
    ws = WavefrontScheduler(_make_tree([("api", "", [])]))
    node = ws.tree.nodes["api"]
    node.contract = contract
    for phase in ("contract", "test", "implement"):
        ws.advance("api", phase)
    assert ws.is_complete()

    path.write_text(contract.model_dump_json().replace('"limit":null', f'"limit":{limit}'))
    loaded = project.load_contract("api")
    assert loaded is not None
    assert verify_entries(loaded.boundary_identifiers, tmp_path) == []
    assert (loaded == contract) == (limit == "null")
    node.contract = loaded
    ws.advance("api", "contract")
    if limit == "null":
        assert ws.is_complete()
        assert ws.compute_ready_set() == []
    else:
        assert ws.states["api"].current_phase == ComponentPhase.CONTRACT
        assert not ws.is_complete()
        assert ws.compute_ready_set() == [("api", "test")]


def test_retry_interrupted_leaf_implementation(monkeypatch):
    ws, log = _timetable()
    _both(ws, log, "test")
    state = ws.states["times"]
    original = type(state).__setattr__

    class Interrupted(Exception):
        pass

    def interrupt_after_write(self, name, value):
        original(self, name, value)
        if self is state and name == "current_phase":
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(type(state), "__setattr__", interrupt_after_write)
        with pytest.raises(Interrupted):
            _record(ws, log, "times", "implement")
    assert state.current_phase in (ComponentPhase.IMPLEMENT, ComponentPhase.COMPLETE)
    _record(ws, log, "times", "implement")
    _check(ws, "complete", "test", DISPLAY)
    for phase in ("test", "contract"):
        _record(ws, log, "times", phase)
        _check_reloads(ws, log, "complete", "test", DISPLAY)


def test_leaf_integration_does_not_displace_implementation():
    ws = WavefrontScheduler(_make_tree([("only", "", [])]))
    for phase in ("contract", "test", "integrate"):
        ws.advance("only", phase)
    assert ws.states["only"].current_phase == ComponentPhase.TEST
    assert ws.compute_ready_set() == [("only", "implement")]
    for phase in ("implement", "implement", "contract"):
        ws.advance("only", phase)
        assert ws.is_complete()
        assert ws.compute_ready_set() == []


def test_parent_implementation_replay_preserves_integration():
    ws = WavefrontScheduler(_make_tree([
        ("board", "", ["only"]),
        ("only", "board", []),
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


def test_invalid_phase_still_raises_after_completion():
    ws, _ = _timetable()
    with pytest.raises(ValueError):
        ws.advance("stops", "invalid")


def test_unknown_component_is_ignored():
    ws, _ = _timetable()
    ws.advance("missing", "contract")
    _check(ws, "contract", "contract", TESTS)


def _expected(tested, implemented):
    phases = {}
    ready = []
    for cid in sorted(LINKED):
        if cid in implemented:
            phases[cid] = "complete"
        elif cid in tested:
            phases[cid] = "test"
        else:
            phases[cid] = "contract"
            ready.append((cid, "test"))
    for cid in sorted(tested - implemented):
        if implemented.issuperset(DEPS[cid]):
            ready.append((cid, "implement"))
    return phases["times"], phases["display"], ready


@pytest.mark.parametrize("seed", range(10))
def test_weighted_replay(seed):
    rng = random.Random(seed)
    weights = {"test": 4, "implement": 3, "contract": 1}
    duplicates = [(cid, "contract") for cid in LINKED]
    ready = []
    for step in range(50):
        if not ready:
            ws, log = _timetable("departure", 3)
            tested = set()
            implemented = {"stops"}
            ready = TESTS
        if step == 0:
            cid, phase = rng.choice(ready)
        elif step == 1:
            cid, phase = next(iter(tested)), "contract"
        else:
            actions = ready + duplicates
            cid, phase = rng.choices(actions, weights=[weights[p] for _, p in actions])[0]
        _record(ws, log, cid, phase)
        if phase == "test":
            tested.add(cid)
        elif phase == "implement":
            implemented.add(cid)
        times, display, ready = _expected(tested, implemented)
        _check_reloads(ws, log, times, display, ready)
