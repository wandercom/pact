"""Regression tests for reruns across edits, failures and recaptures."""

from __future__ import annotations

import errno
import json
import os
import random
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from pact.drift import (
    build_dependency_graph_from_contracts,
    capture_baseline,
    detect_changed_components,
    detect_drift,
    load_baseline,
    select_affected_tests,
)
from tests.test_drift import _setup_component


def _component(root, cid, dependencies=()):
    _setup_component(root, cid)
    interface = root / "contracts" / cid / "interface.json"
    interface.write_text(json.dumps({
        "component_id": cid, "dependencies": dependencies,
    }))
    reading = root / "src" / cid / "main.py"
    reading = reading.rename(reading.with_name("reading.py"))
    reading.write_text("reading = 0\n")


def _pair(root, cid="meter", dependency="meter", first_pass=True):
    _component(root, cid)
    _component(root, "display", [dependency])
    capture_baseline("display", root)
    return capture_baseline(cid, root, test_passed=first_pass)


def _saved(root):
    return root / ".pact" / "baselines" / "meter.json"


def _artifacts(root):
    return (
        root / "contracts" / "meter" / "interface.json",
        root / "tests" / "meter" / "contract_test.py",
        root / "src" / "meter" / "reading.py",
    )


def _selection(root):
    changed = detect_changed_components(root)
    graph = build_dependency_graph_from_contracts(root / "contracts")
    return changed, select_affected_tests(changed, graph)


DIRTY = (["meter"], ["display", "meter"])
CLEAN = ([], [])


@pytest.mark.parametrize("edit", ["tests", "remove", "truncate", "together"])
def test_edit_then_recapture(tmp_path, edit):
    baseline = _pair(tmp_path)
    interface, tests, reading = _artifacts(tmp_path)
    if edit == "remove":
        interface.unlink()
    elif edit == "truncate":
        _saved(tmp_path).write_bytes(b"{")
    else:
        tests.write_text("def test_reading(): assert True\n")
        if edit == "together":
            interface.write_text('{"component_id": "meter", "version": 2}')
            reading.write_text("reading = 1\n")
        assert detect_drift(baseline, tmp_path) == []

    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN


@pytest.mark.parametrize("index", [0, 1, 2], ids=["contract", "tests", "implementation"])
def test_missing_artifact_then_reappearance(tmp_path, index):
    _pair(tmp_path)
    path = _artifacts(tmp_path)[index]
    original = path.read_bytes()
    path.unlink()
    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN
    path.write_bytes(original)
    assert _selection(tmp_path) == DIRTY


def test_failed_rerun_preserves_last_pass(tmp_path):
    _pair(tmp_path)
    saved = _saved(tmp_path).read_bytes()
    reading = _artifacts(tmp_path)[2]
    reading.write_text("reading = 1\n")
    attempt = capture_baseline("meter", tmp_path, test_passed=False)
    assert attempt.test_passed is False
    assert _saved(tmp_path).read_bytes() == saved
    assert _selection(tmp_path) == DIRTY
    reading.write_text("reading = 0\n")
    assert _selection(tmp_path) == CLEAN
    reading.write_text("reading = 1\n")
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN


@pytest.mark.parametrize("links", [True, False])
def test_first_failure_survives_contract_directory_loss(tmp_path, monkeypatch, links):
    def unavailable(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "hard links unavailable")

    if not links:
        monkeypatch.setattr(os, "link", unavailable)
    assert _pair(tmp_path, first_pass=False).test_passed is False
    assert _selection(tmp_path) == DIRTY
    interface, _, reading = _artifacts(tmp_path)
    interface.unlink()
    interface.parent.rmdir()
    reading.write_text("reading = 1\n")
    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN


@pytest.mark.parametrize("links", [True, False])
@pytest.mark.parametrize("remove_contract", [False, True])
def test_retry_with_distinct_test_suites(tmp_path, monkeypatch, links, remove_contract):
    def unavailable(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "hard links unavailable")

    if not links:
        monkeypatch.setattr(os, "link", unavailable)
    old, other = "water_meter", "meter_water"
    _component(tmp_path, old)
    _component(tmp_path, other)
    _component(tmp_path, "display", [old])
    for cid in (old, "display"):
        source = tmp_path / "src" / cid
        (source / "reading.py").unlink()
        source.rmdir()
    capture_baseline(other, tmp_path)
    saved = _saved(tmp_path).with_name("meter_water.json")
    before = saved.read_bytes()
    capture_baseline("display", tmp_path)
    assert not capture_baseline(old, tmp_path, test_passed=False).test_passed
    if remove_contract:
        directory = tmp_path / "contracts" / old
        (directory / "interface.json").unlink()
        directory.rmdir()
    assert _selection(tmp_path) == ([old], ["display", old])
    (tmp_path / "src" / other / "reading.py").write_text("reading = 1\n")
    assert capture_baseline(old, tmp_path, True).component_id == old
    assert saved.read_bytes() == before
    assert _selection(tmp_path) == ([other], [other])


def test_case_rename_then_another_edit(tmp_path, monkeypatch):
    _pair(tmp_path, "Meter", "Meter")
    for folder in ("contracts", "src"):
        parent = tmp_path / folder
        (parent / "Meter").rename(parent / "moving").rename(parent / "meter")

    # On Linux, give both spellings the same existing files as on macOS.
    if not _saved(tmp_path).exists():
        join = Path.__truediv__
        aliases = {
            tmp_path / "contracts" / "Meter": tmp_path / "contracts" / "meter",
            tmp_path / "src" / "Meter": tmp_path / "src" / "meter",
            tmp_path / "tests" / "meter": tmp_path / "tests" / "Meter",
            _saved(tmp_path): _saved(tmp_path).with_name("Meter.json"),
        }

        def case_insensitive(parent, name):
            path = join(parent, name)
            return aliases.get(path, path)

        monkeypatch.setattr(Path, "__truediv__", case_insensitive)

    interface, _, reading = _artifacts(tmp_path)
    interface.write_text('{"component_id": "meter", "dependencies": []}')
    reading.write_text("reading = 1\n")
    assert _selection(tmp_path) == DIRTY
    assert not capture_baseline("meter", tmp_path, test_passed=False).test_passed
    assert _selection(tmp_path) == DIRTY
    capture_baseline("meter", tmp_path)
    assert _selection(tmp_path) == CLEAN
    reading.write_text("reading = 2\n")
    assert _selection(tmp_path) == DIRTY


@pytest.mark.parametrize("cid, dependency", [("meter", ".//meter"), ("./meter", "meter")])
def test_relative_dependencies(tmp_path, cid, dependency):
    _pair(tmp_path, cid, dependency)
    _component(tmp_path, "panel", ["./display"])
    capture_baseline("panel", tmp_path)
    assert _selection(tmp_path) == CLEAN
    _artifacts(tmp_path)[2].write_text("reading = 1\n")
    assert _selection(tmp_path) == ([cid], sorted([cid, "display", "panel"]))


def test_alias_cycle_and_repeated_edges():
    graph = {
        "meter": ["panel"],
        "display": ["meter", "./meter", "meter"],
        "panel": ["./display", "display"],
    }
    assert select_affected_tests(["./meter"], graph) == ["./meter", "display", "panel"]


def test_exact_case_distinguishes_components(tmp_path):
    _pair(tmp_path)
    # Use separate roots for the two graph inputs if the volume folds case.
    upper = tmp_path
    if (tmp_path / "contracts" / "Meter").exists():
        upper = tmp_path / "upper"
    _component(upper, "Meter")
    _component(upper, "panel", ["Meter"])
    capture_baseline("Meter", upper)
    capture_baseline("panel", upper)
    assert _selection(tmp_path) == CLEAN
    _artifacts(tmp_path)[2].write_text("reading = 1\n")
    assert _selection(tmp_path) == DIRTY
    graph = build_dependency_graph_from_contracts(tmp_path / "contracts")
    graph.update(build_dependency_graph_from_contracts(upper / "contracts"))
    assert select_affected_tests(["Meter"], graph) == ["Meter", "panel"]
    assert select_affected_tests(["meter"], graph) == ["display", "meter"]
    assert select_affected_tests(["Meter", "meter"], graph) == [
        "Meter", "display", "meter", "panel",
    ]


def test_old_dependency_spelling_after_lowercase_pass(tmp_path):
    _pair(tmp_path, dependency="Meter")
    _artifacts(tmp_path)[2].write_text("reading = 2\n")
    assert _selection(tmp_path) == DIRTY


def test_invalid_snapshot_without_contract_directory(tmp_path):
    _pair(tmp_path)
    _saved(tmp_path).write_bytes(b"{")
    interface = _artifacts(tmp_path)[0]
    interface.unlink()
    interface.parent.rmdir()
    assert _selection(tmp_path) == DIRTY


def test_non_string_dependencies(tmp_path):
    _component(tmp_path, "meter")
    _component(tmp_path, "display", [None, 7, "meter"])
    for cid in ("meter", "display"):
        capture_baseline(cid, tmp_path)
    graph = build_dependency_graph_from_contracts(tmp_path / "contracts")
    assert graph == {"meter": [], "display": ["meter"]}
    _artifacts(tmp_path)[2].write_text("reading = 1\n")
    assert _selection(tmp_path) == DIRTY


def test_successful_replacement_preserves_mode(tmp_path):
    _pair(tmp_path)
    path = _saved(tmp_path)
    path.chmod(0o640)
    _artifacts(tmp_path)[2].write_text("reading = 1\n")
    capture_baseline("meter", tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert _selection(tmp_path) == CLEAN


def test_interrupted_replacement_and_retry(tmp_path, monkeypatch):
    _pair(tmp_path)
    path = _saved(tmp_path)
    path.chmod(0o640)
    previous = path.read_bytes()
    files = set(path.parent.iterdir())
    _artifacts(tmp_path)[2].write_text("reading = 1\n")
    pending = []

    def interrupt(src, dst, *args, **kwargs):
        assert Path(dst) == path
        pending.append(Path(src).read_bytes())
        raise OSError(errno.EIO, "interrupted publication")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        patch.setattr(os, "rename", interrupt)
        with pytest.raises(OSError):
            capture_baseline("meter", tmp_path)

    assert pending and pending[0]
    assert path.read_bytes() == previous
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert set(path.parent.iterdir()) == files
    retry = capture_baseline("meter", tmp_path)
    assert load_baseline("meter", tmp_path) == retry
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert _selection(tmp_path) == CLEAN


def test_success_during_failed_first_capture(tmp_path, monkeypatch):
    _component(tmp_path, "meter")
    path = _saved(tmp_path)
    successes = []

    def publish_success():
        # Restore the real operations before entering capture a second time.
        patch.undo()
        _artifacts(tmp_path)[2].write_text("reading = 1\n")
        successes.append(capture_baseline("meter", tmp_path))

    def before_publish(operation):
        def wrapped(src, dst, *args, **kwargs):
            if Path(dst) == path:
                publish_success()
            return operation(src, dst, *args, **kwargs)
        return wrapped

    write_text = Path.write_text

    def direct_write(target, *args, **kwargs):
        if target == path:
            publish_success()
        return write_text(target, *args, **kwargs)

    with monkeypatch.context() as patch:
        for name in ("link", "replace", "rename"):
            patch.setattr(os, name, before_publish(getattr(os, name)))
        patch.setattr(Path, "write_text", direct_write)
        attempt = capture_baseline("meter", tmp_path, test_passed=False)

    assert not attempt.test_passed
    assert len(successes) == 1
    assert successes[0].test_passed
    assert load_baseline("meter", tmp_path) == successes[0]
    assert _selection(tmp_path) == CLEAN


def _contents(paths):
    return tuple(path.read_bytes() if path.exists() else None for path in paths)


@pytest.mark.parametrize("seed", range(10))
def test_weighted_edits_and_readers(tmp_path, seed):
    _pair(tmp_path)
    rng = random.Random(seed)
    paths = _artifacts(tmp_path)
    interface, tests, reading = paths
    last_pass = _contents(paths)
    actions = rng.choices(
        ["contract", "tests", "implementation", "remove", "truncate", "fail", "pass"],
        weights=[3, 4, 3, 2, 1, 2, 4],
        k=50,
    )

    def read_together():
        barrier.wait()
        return _selection(tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for step, action in enumerate(actions, start=1):
            if action == "contract":
                interface.write_text(json.dumps({
                    "component_id": "meter", "version": step + 1,
                }))
            elif action == "tests":
                tests.write_text(f"def test_reading_{step}(): pass\n")
            elif action == "implementation":
                reading.write_text(f"reading = {step}\n")
            elif action == "remove":
                interface.unlink(missing_ok=True)
            elif action == "truncate":
                _saved(tmp_path).write_bytes(b"{")
                last_pass = None
            elif action == "fail":
                assert not capture_baseline("meter", tmp_path, test_passed=False).test_passed
            else:
                capture_baseline("meter", tmp_path)
                last_pass = _contents(paths)

            expected = CLEAN if last_pass == _contents(paths) else DIRTY
            files = sorted(p for p in tmp_path.rglob("*") if p.is_file())
            before = _contents(files)
            for _ in range(2):
                assert _selection(tmp_path) == expected, (seed, step, action)
            barrier = Barrier(2)
            readers = [pool.submit(read_together) for _ in range(2)]
            for reader in readers:
                assert reader.result() == expected, (seed, step, action)
            assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == files
            assert _contents(files) == before


def test_ambiguous_dependency_reports_both_matches():
    graph = {"Meter": [], "meter": [], "display": ["METER"]}
    with pytest.raises(ValueError, match="METER.*Meter.*meter"):
        select_affected_tests(["meter"], graph)


def _rename_component(root, old, new):
    for folder in ("contracts", "src", "tests"):
        parent = root / folder
        (parent / old).rename(parent / "moving").rename(parent / new)
    interface = root / "contracts" / new / "interface.json"
    interface.write_text(json.dumps({"component_id": new}))


def test_recapture_frees_old_name_for_distinct_component(tmp_path):
    # Transposed words exercise distinct paths even on case-folding volumes.
    old, new = "water_meter", "meter_water"
    _component(tmp_path, old)
    capture_baseline(old, tmp_path)
    directory = _saved(tmp_path).parent
    (directory / f"{old}.json").chmod(0o640)
    _rename_component(tmp_path, old, new)
    saved = capture_baseline(new, tmp_path)
    assert not (directory / f"{old}.json").exists()
    assert stat.S_IMODE((directory / f"{new}.json").stat().st_mode) == 0o640
    _component(tmp_path, old)
    capture_baseline(old, tmp_path)
    assert load_baseline(new, tmp_path) == saved
    assert _selection(tmp_path) == CLEAN


@pytest.mark.parametrize("links", [True, False])
def test_first_failure_overlaps_renamed_success(tmp_path, monkeypatch, links):
    old, new = "water_meter", "meter_water"
    _component(tmp_path, old)
    link = os.link
    successes = []

    def rename_and_pass(src, dst):
        _rename_component(tmp_path, old, new)
        successes.append(capture_baseline(new, tmp_path))
        if not links:
            raise OSError(errno.EOPNOTSUPP, "hard links unavailable")
        return link(src, dst)

    monkeypatch.setattr(os, "link", rename_and_pass)
    assert not capture_baseline(old, tmp_path, test_passed=False).test_passed
    assert len(successes) == 1
    assert load_baseline(new, tmp_path) == successes[0]
    assert _selection(tmp_path) == CLEAN


def test_clean_component_without_contract_still_matches_exact_dependency(tmp_path):
    _pair(tmp_path, "water_meter", "water_meter")
    _component(tmp_path, "meter_water")
    capture_baseline("meter_water", tmp_path)
    directory = tmp_path / "contracts" / "water_meter"
    (directory / "interface.json").unlink()
    directory.rmdir()
    capture_baseline("water_meter", tmp_path)
    (tmp_path / "src" / "meter_water" / "reading.py").write_text("reading = 1\n")
    assert _selection(tmp_path) == (["meter_water"], ["meter_water"])


def test_snapshot_encoding_across_locales(tmp_path, monkeypatch):
    cid = "café"
    _component(tmp_path, cid)
    saved = capture_baseline(cid, tmp_path)
    read_text = Path.read_text

    def local_read(path, encoding=None, **kwargs):
        return read_text(path, encoding=encoding or "cp1252", **kwargs)

    monkeypatch.setattr(Path, "read_text", local_read)
    assert load_baseline(cid, tmp_path) == saved
    path = _saved(tmp_path).with_name(f"{cid}.json")
    path.write_bytes(saved.model_dump_json().encode("cp1252"))
    assert load_baseline(cid, tmp_path) == saved


@pytest.mark.parametrize("overlap", [False, True])
def test_reused_name_survives_rename_publication(tmp_path, monkeypatch, overlap):
    old, new = "water_meter", "meter_water"
    _pair(tmp_path, old, old)
    _rename_component(tmp_path, old, new)
    directory = _saved(tmp_path).parent
    path = directory / f"{old}.json"
    replace = os.replace
    records = []

    def reuse_name():
        _component(tmp_path, old)
        (tmp_path / "src" / old / "reading.py").write_text("reading = 2\n")
        saved = capture_baseline(old, tmp_path)
        assert saved.test_passed
        assert load_baseline(old, tmp_path) == saved
        records.append(path.read_bytes())
        assert _selection(tmp_path) == CLEAN

    def publish(src, dst):
        replace(src, dst)
        if overlap and dst == directory / f"{new}.json":
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(reuse_name).result()

    monkeypatch.setattr(os, "replace", publish)
    renamed = capture_baseline(new, tmp_path)
    if not overlap:
        reuse_name()
    assert len(records) == 1
    assert path.exists() and path.read_bytes() == records[0]
    assert load_baseline(new, tmp_path) == renamed
    assert _selection(tmp_path) == CLEAN


def test_retry_after_interrupted_rename_publication(tmp_path, monkeypatch):
    old, new = "water_meter", "meter_water"
    _pair(tmp_path, old, old)
    _rename_component(tmp_path, old, new)
    replace = os.replace

    def interrupt(src, dst):
        replace(src, dst)
        raise OSError(errno.EIO, "interrupted after publication")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError):
            capture_baseline(new, tmp_path)
    capture_baseline(new, tmp_path)
    assert _selection(tmp_path) == CLEAN


def test_nested_baseline_round_trip(tmp_path):
    cid = "group/meter"
    _component(tmp_path, cid)
    directory = _saved(tmp_path).parent / "group"
    directory.mkdir()
    saved = capture_baseline(cid, tmp_path)
    assert (directory / "meter.json").is_file()
    assert load_baseline(cid, tmp_path) == saved
    assert _selection(tmp_path) == CLEAN
