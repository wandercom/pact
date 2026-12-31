"""Regression sequences for last-passing baselines and dependent suites."""
import json
import os
import random
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import pytest

from pact.drift import (
    ArtifactBaseline,
    build_dependency_graph_from_contracts,
    capture_baseline,
    detect_changed_components,
    detect_drift,
    load_baseline,
    select_affected_tests,
)
from tests.test_drift import _setup_component


CLEAN = ([], [])
DIRTY = (["meter"], ["display", "meter"])


def _interface(root, cid, deps=(), version=1):
    path = root / "contracts" / cid / "interface.json"
    path.write_text(json.dumps({
        "component_id": cid,
        "dependencies": list(deps),
        "version": version,
    }))


def _reading(root, cid, value):
    (root / "src" / cid / "reading.py").write_text(f"reading = {value}\n")


def _component(root, cid, deps=(), value=0):
    _setup_component(root, cid)
    (root / "src" / cid / "main.py").unlink()
    _interface(root, cid, deps)
    _reading(root, cid, value)


def _saved(root, cid="meter"):
    return root / ".pact" / "baselines" / f"{cid}.json"


def _pair(root, cid="meter", dependency=None, passed=True):
    _component(root, cid)
    _component(root, "display", [dependency or cid])
    capture_baseline("display", root)
    return capture_baseline(cid, root, test_passed=passed)


def _selection(root):
    changed = detect_changed_components(root)
    graph = build_dependency_graph_from_contracts(root / "contracts")
    return changed, select_affected_tests(changed, graph)


@pytest.mark.parametrize("edit", ["tests", "remove", "truncate", "together"])
def test_change_then_recapture(tmp_path, edit):
    baseline = _pair(tmp_path)
    if edit in ("tests", "together"):
        (tmp_path / "tests/meter/contract_test.py").write_text("def test_two(): pass")
    if edit == "remove":
        (tmp_path / "contracts/meter/interface.json").unlink()
    if edit == "truncate":
        _saved(tmp_path).write_bytes(b"{")
    if edit == "together":
        _interface(tmp_path, "meter", version=2)
        _reading(tmp_path, "meter", 1)
    if edit in ("tests", "together"):
        assert detect_drift(baseline, tmp_path) == []
    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN


@pytest.mark.parametrize("name", [
    "contracts/meter/interface.json",
    "tests/meter/contract_test.py",
    "src/meter/reading.py",
])
def test_missing_and_empty_are_distinct(tmp_path, name):
    _pair(tmp_path)
    path = tmp_path / name
    path.unlink()
    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN
    path.write_bytes(b"")
    assert _selection(tmp_path) == DIRTY


def test_missing_implementation_directory(tmp_path):
    _pair(tmp_path)
    directory = tmp_path / "src/meter"
    (directory / "reading.py").unlink()
    directory.rmdir()
    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN
    directory.mkdir()
    _reading(tmp_path, "meter", 0)
    assert _selection(tmp_path) == DIRTY


def test_linked_implementation_tracks_target_bytes(tmp_path):
    _pair(tmp_path)
    path = tmp_path / "src/meter/reading.py"
    target = tmp_path / "reading.py"
    path.rename(target)
    path.symlink_to(target)
    assert _selection(tmp_path) == CLEAN
    target.write_text("reading = -1\n")
    assert _selection(tmp_path) == DIRTY


def test_failed_rerun_preserves_last_pass(tmp_path):
    _pair(tmp_path)
    saved = _saved(tmp_path).read_bytes()
    _reading(tmp_path, "meter", 1)
    attempt = capture_baseline("meter", tmp_path, test_passed=False)
    assert attempt.test_passed is False
    assert _saved(tmp_path).read_bytes() == saved
    assert _selection(tmp_path) == DIRTY
    _reading(tmp_path, "meter", 0)
    assert _selection(tmp_path) == CLEAN
    _reading(tmp_path, "meter", 1)
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN


@pytest.mark.parametrize("links", [True, False])
def test_first_failure_survives_contract_directory_removal(tmp_path, monkeypatch, links):
    def unavailable(*args, **kwargs):
        raise OSError("Hard links unavailable")

    if not links:
        monkeypatch.setattr(os, "link", unavailable)
    assert _pair(tmp_path, passed=False).test_passed is False
    assert _selection(tmp_path) == DIRTY
    directory = tmp_path / "contracts/meter"
    (directory / "interface.json").unlink()
    directory.rmdir()
    _reading(tmp_path, "meter", 1)
    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN


@pytest.mark.parametrize("unusable", ["failed", "truncated"])
def test_unusable_baseline_without_live_contract(tmp_path, unusable):
    _pair(tmp_path, passed=unusable != "failed")
    if unusable == "truncated":
        _saved(tmp_path).write_bytes(b"{")
    directory = tmp_path / "contracts/meter"
    (directory / "interface.json").unlink()
    directory.rmdir()
    assert _selection(tmp_path) == DIRTY


def _rename(root, old, new):
    for folder in ("contracts", "src"):
        intermediate = root / folder / "moving"
        (root / folder / old).rename(intermediate)
        intermediate.rename(root / folder / new)
    _interface(root, new)
    _reading(root, new, 1)


class _FoldedPath(type(Path())):
    """Resolve existing case variants on lookup while retaining directory spelling."""

    def __truediv__(self, part):
        path = super().__truediv__(part)
        names = ("Meter", "meter", "Meter.json", "meter.json")
        if path.name in names and path.parent.is_dir():
            for entry in path.parent.iterdir():
                if entry.name.lower() == path.name.lower():
                    return entry
        return path


def test_case_rename_and_later_edit(tmp_path):
    _pair(tmp_path, "Meter")
    _rename(tmp_path, "Meter", "meter")
    root = _FoldedPath(tmp_path)
    assert _selection(root) == DIRTY
    capture_baseline("meter", root, test_passed=False)
    assert _selection(root) == DIRTY
    capture_baseline("meter", root)
    assert _selection(root) == CLEAN
    _reading(root, "meter", 2)
    assert _selection(root) == DIRTY


@pytest.mark.parametrize("cid, dependency", [("meter", "Meter"), ("meter_water", "water_meter")])
def test_later_edit_with_old_dependency_spelling(tmp_path, cid, dependency):
    _pair(tmp_path, cid, dependency)
    _reading(tmp_path, cid, 2)
    assert _selection(tmp_path) == ([cid], sorted(["display", cid]))


@pytest.mark.parametrize("cid, dependency", [("meter", ".//meter"), ("./meter", "meter")])
def test_relative_chain(tmp_path, cid, dependency):
    _pair(tmp_path, cid, dependency)
    _component(tmp_path, "panel", ["./display"])
    capture_baseline("panel", tmp_path)
    _reading(tmp_path, "meter", 1)
    assert _selection(tmp_path) == ([cid], sorted([cid, "display", "panel"]))


def test_cycle_returns_each_suite_once():
    graph = {"meter": ["panel"], "display": ["meter", ".//meter"], "panel": ["./display"]}
    assert select_affected_tests(["./meter", "./meter"], graph) == [
        "./meter", "display", "panel",
    ]


@pytest.mark.parametrize("first, second", [("Meter", "meter"), ("water_meter", "meter_water")])
def test_exact_matches_stay_distinct(tmp_path, first, second):
    graph = {first: [], second: [], "display": [first], "panel": [second]}
    assert select_affected_tests([first], graph) == sorted([first, "display"])
    assert select_affected_tests([second], graph) == sorted([second, "panel"])
    _pair(tmp_path, first)
    if not (tmp_path / "contracts" / second).exists():
        # Both directory entries can coexist on this filesystem.
        _component(tmp_path, second)
        capture_baseline(second, tmp_path)
        _reading(tmp_path, second, 1)
        assert _selection(tmp_path) == ([second], [second])
        _reading(tmp_path, first, 2)
        assert _selection(tmp_path) == (
            sorted([first, second]), sorted([first, second, "display"]),
        )


@pytest.mark.parametrize("invalid", [[None, 7], [False], [{}], [[]], [0, -1, 10**30]])
def test_disk_graph_ignores_non_strings(tmp_path, invalid):
    _pair(tmp_path)
    _interface(tmp_path, "display", [*invalid, "meter"])
    capture_baseline("display", tmp_path)
    graph = build_dependency_graph_from_contracts(tmp_path / "contracts")
    assert graph == {"meter": [], "display": ["meter"]}
    _reading(tmp_path, "meter", 1)
    assert _selection(tmp_path) == DIRTY


def test_successful_replacement_keeps_mode(tmp_path):
    _pair(tmp_path)
    path = _saved(tmp_path)
    path.chmod(0o640)
    _reading(tmp_path, "meter", 1)
    capture_baseline("meter", tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert _selection(tmp_path) == CLEAN


def test_interrupted_publication_and_retry(tmp_path, monkeypatch):
    _pair(tmp_path)
    path = _saved(tmp_path)
    path.chmod(0o640)
    original = path.read_bytes()
    entries = set(path.parent.iterdir())
    _reading(tmp_path, "meter", 1)

    def interrupt(src, dst, *args, **kwargs):
        assert Path(dst) == path
        assert Path(src).stat().st_size > 0
        raise OSError("Publication interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        patch.setattr(os, "rename", interrupt)
        with pytest.raises(OSError, match="Publication interrupted"):
            capture_baseline("meter", tmp_path)
    assert path.read_bytes() == original
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert set(path.parent.iterdir()) == entries
    result = capture_baseline("meter", tmp_path)
    assert load_baseline("meter", tmp_path) == result
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert _selection(tmp_path) == CLEAN


def _overlap(root, monkeypatch, cid, passed, during):
    """Hold the first capture just after hashing while another finishes."""
    hashed = Event()
    resume = Event()
    original = ArtifactBaseline.from_component

    def pause(component_id, project_dir):
        record = original(component_id, project_dir)
        if component_id == cid and not hashed.is_set():
            hashed.set()
            resume.wait()
        return record

    monkeypatch.setattr(ArtifactBaseline, "from_component", staticmethod(pause))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(capture_baseline, cid, root, test_passed=passed)
        pending.add_done_callback(lambda future: hashed.set())
        try:
            hashed.wait()
            if pending.done():
                pending.result()
                pytest.fail("Capture finished without pausing after hashing")
            success = during()
        finally:
            resume.set()
        return pending.result(), success


def test_success_during_failed_first_capture(tmp_path, monkeypatch):
    _component(tmp_path, "meter")

    def succeed():
        _reading(tmp_path, "meter", 1)
        return capture_baseline("meter", tmp_path)

    failed, success = _overlap(tmp_path, monkeypatch, "meter", False, succeed)
    assert failed.test_passed is False
    assert success.test_passed is True
    assert load_baseline("meter", tmp_path) == success
    assert _selection(tmp_path) == CLEAN


def test_reused_name_during_renamed_capture(tmp_path, monkeypatch):
    old, new = "water_meter", "meter_water"
    _pair(tmp_path, old)
    _rename(tmp_path, old, new)

    def recreate():
        _component(tmp_path, old, value=2)
        return capture_baseline(old, tmp_path)

    renamed, recreated = _overlap(tmp_path, monkeypatch, new, True, recreate)
    assert renamed.test_passed and recreated.test_passed
    assert load_baseline(old, tmp_path) == recreated
    assert load_baseline(new, tmp_path) == renamed
    assert _selection(tmp_path) == CLEAN
    capture_baseline(new, tmp_path)
    assert load_baseline(old, tmp_path) == recreated
    assert _selection(tmp_path) == CLEAN


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("seed", range(10))
def test_weighted_sequences(tmp_path, seed):
    _pair(tmp_path)
    contract = tmp_path / "contracts/meter/interface.json"
    tests = tmp_path / "tests/meter/contract_test.py"
    reading = tmp_path / "src/meter/reading.py"

    def artifacts():
        return tuple(p.read_bytes() if p.exists() else None for p in (contract, tests, reading))

    def read_together(barrier):
        barrier.wait()
        return _selection(tmp_path)

    reference = artifacts()
    actions = random.Random(seed).choices(
        ["contract", "tests", "impl", "remove", "truncate", "fail", "pass"],
        weights=[3, 4, 3, 2, 1, 2, 4],
        k=50,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        for step, action in enumerate(actions, start=1):
            if action == "contract":
                _interface(tmp_path, "meter", version=step + 1)
            elif action == "tests":
                tests.write_text(f"def test_{step}(): pass\n")
            elif action == "impl":
                _reading(tmp_path, "meter", step)
            elif action == "remove":
                contract.unlink(missing_ok=True)
            elif action == "truncate":
                _saved(tmp_path).write_bytes(b"{")
                reference = None
            elif action == "fail":
                capture_baseline("meter", tmp_path, test_passed=False)
            else:
                capture_baseline("meter", tmp_path)
                reference = artifacts()

            expected = CLEAN if artifacts() == reference else DIRTY
            before = _files(tmp_path)
            assert _selection(tmp_path) == expected, (step, action)
            assert _selection(tmp_path) == expected, (step, action)
            barrier = Barrier(2)
            readers = [pool.submit(read_together, barrier) for _ in range(2)]
            for reader in readers:
                assert reader.result() == expected, (step, action)
            assert _files(tmp_path) == before, (step, action)
