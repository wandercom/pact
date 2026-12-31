"""Comparison and publication of current, competitive and archived implementations."""

from __future__ import annotations

import argparse
import builtins
import difflib
import errno
import io
import json
import os
import random
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pytest

from pact.cli import cmd_diff
from pact.project import ProjectManager
from pact.schemas import TestResults


@pytest.fixture
def tmp_project(tmp_path: Path) -> ProjectManager:
    # Attempt storage creates its directories on demand. Full init also writes
    # a non-ASCII .gitattributes template using the host's default encoding.
    return ProjectManager(tmp_path / "test-project")


@pytest.fixture
def same_second():
    with patch("pact.project.datetime") as clock:
        clock.now.return_value = datetime(2025, 6, 7, 8, 9, 10)
        yield


def _write(root: Path, name: str, data: bytes) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }


def _diff(project: ProjectManager) -> str:
    args = argparse.Namespace(project_dir=str(project.project_dir), component_id="unit")
    output = io.StringIO()
    with redirect_stdout(output):
        cmd_diff(args)
    return output.getvalue()


def _lines(output: str) -> list[str]:
    # Only the source list has display indentation. Within a diff, even a
    # single space can represent a blank context line.
    header, _, diff = output.partition("=" * 60 + "\n")
    lines = [line.removeprefix("  ") for line in header.splitlines() if line]
    lines.extend(line for line in diff.splitlines() if line)
    return lines


class TestImplementationSources:
    def test_linked_sources_are_excluded(self, tmp_project: ProjectManager):
        current = tmp_project.impl_src_dir("unit")
        other = tmp_project.impl_src_dir("other")
        target = _write(other, "other.py", b"unrelated")
        (current / "linked").symlink_to(other, target_is_directory=True)
        assert "No implementations found" in _diff(tmp_project)
        assert tmp_project.archive_current_impl("unit", "links only") is None

        _write(current, "a.py", b"live")
        assert _lines(_diff(tmp_project)) == ["Only one implementation found: current", "a.py"]
        key = tmp_project.archive_current_impl("unit", "rebuild")
        assert key is not None
        archived = tmp_project.attempt_src_dir("unit", key)
        assert list(archived.iterdir()) == [archived / "a.py"]
        assert (archived / "a.py").read_bytes() == b"live"
        assert target.read_bytes() == b"unrelated"

    def test_file_link_alone_is_not_an_implementation(self, tmp_project: ProjectManager):
        current = tmp_project.impl_src_dir("unit")
        target = _write(tmp_project.impl_src_dir("other"), "other.py", b"unrelated")
        (current / "alias.py").symlink_to(target)
        assert "No implementations found" in _diff(tmp_project)
        assert tmp_project.archive_current_impl("unit", "links only") is None

    def test_linked_source_root(self, tmp_project: ProjectManager):
        other = tmp_project.impl_src_dir("other")
        target = _write(other, "other.py", b"unrelated")
        (other.parent / "unit").symlink_to(other, target_is_directory=True)
        assert "No implementations found" in _diff(tmp_project)
        assert tmp_project.archive_current_impl("unit", "linked source") is None
        assert target.read_bytes() == b"unrelated"

    def test_deleted_last_nested_file(self, tmp_project: ProjectManager):
        src = tmp_project.impl_src_dir("unit")
        _write(src, "lib/inner/a.py", b"x").unlink()
        assert "No implementations found" in _diff(tmp_project)

    def test_archive_empty_directories(self, tmp_project: ProjectManager):
        src = tmp_project.impl_src_dir("unit")
        _write(src, "lib/inner/a.py", b"x").unlink()
        tmp_project.save_impl_metadata("unit", {"files": ["lib/inner/a.py"]})
        assert tmp_project.archive_current_impl("unit", "rebuild") is None
        assert tmp_project.list_attempts("unit") == []

    def test_empty_saved_tree_and_zero_byte_current(self, tmp_project: ProjectManager):
        saved = tmp_project.attempt_src_dir("unit", "abcd1234")
        _write(saved, "lib/inner/a.py", b"x").unlink()
        tmp_project.save_attempt_metadata("unit", "abcd1234", {"files": ["lib/inner/a.py"]})
        _write(tmp_project.impl_src_dir("unit"), "b.py", b"")
        assert _lines(_diff(tmp_project)) == ["Only one implementation found: current", "b.py"]
        assert [a["attempt_id"] for a in tmp_project.list_attempts("unit")] == ["abcd1234"]

    @pytest.mark.parametrize("codec, expected", [
        ("utf-8", ["[binary] a.py"]),
        ("cp1251", [
            "--- current/a.py", "+++ abcd1234 (competitive)/a.py",
            "@@ -1 +1 @@", "-live+\u044f",
        ]),
    ])
    def test_undecodable_content(self, tmp_project: ProjectManager, monkeypatch, codec, expected):
        current = _write(tmp_project.impl_src_dir("unit"), "a.py", b"live")
        saved = _write(tmp_project.attempt_src_dir("unit", "abcd1234"), "a.py", b"\xff")
        real_open = io.open

        # 0xff is valid CP1251. Control the default for these two text reads
        # without changing the process locale or replacing the real decoder.
        def open_source(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
            if file in (current, saved) and mode == "r" and encoding in (None, "locale"):
                encoding = codec
            return real_open(file, mode, buffering, encoding, *args, **kwargs)

        monkeypatch.setattr(io, "open", open_source)
        assert _lines(_diff(tmp_project)) == [
            "Available implementations for unit:",
            "[0] current",
            "[1] abcd1234 (competitive)",
            "Diff: current vs abcd1234 (competitive)",
            *expected,
        ]


def _save_current(project: ProjectManager, name: str, data: bytes, number: int):
    _write(project.impl_src_dir("unit"), name, data)
    project.save_impl_metadata("unit", {"attempt": number, "files": [name]})
    project.save_test_results("unit", TestResults(total=number, passed=number))


def _archive(project: ProjectManager, reason: str) -> str:
    src = project.impl_src_dir("unit")
    attempt_id = project.archive_current_impl("unit", reason)
    assert attempt_id is not None and attempt_id.startswith("archived_")
    assert not any(src.iterdir())
    return attempt_id


def _check_archives(project: ProjectManager, first: str, second: str, second_file: str):
    assert first != second
    attempts = project.list_attempts("unit")
    assert [a["attempt_id"] for a in attempts] == sorted([first, second])
    for number, (key, name, reason) in enumerate([
        (first, "a.py", "first"), (second, second_file, "second"),
    ], start=1):
        attempt = next(a for a in attempts if a["attempt_id"] == key)
        assert attempt["type"] == "archived"
        assert attempt["reason"] == reason
        assert attempt["archived_at"]
        root = Path(attempt["path"])
        assert _files(root / "src") == {name: reason.encode()}
        assert json.loads((root / "original_metadata.json").read_text()) == {
            "attempt": number, "files": [name],
        }
        results = TestResults.model_validate_json((root / "original_test_results.json").read_text())
        assert results == TestResults(total=number, passed=number)


@pytest.mark.usefixtures("same_second")
class TestArchivePublication:
    @pytest.mark.parametrize("hard_link", [False, True])
    def test_archive_both_names_once(self, tmp_project: ProjectManager, hard_link):
        src = tmp_project.impl_src_dir("unit")
        data = b"x = 1\n"
        _write(src, "a.py", data)
        if hard_link:
            os.link(src / "a.py", src / "b.py")
        else:
            _write(src, "b.py", data)

        key = tmp_project.archive_current_impl("unit", "rebuild")
        assert key is not None
        assert _files(tmp_project.attempt_src_dir("unit", key)) == {
            "a.py": data, "b.py": data,
        }
        remaining = list(src.iterdir())
        retry = tmp_project.archive_current_impl("unit", "rebuild")
        assert remaining == []
        assert retry is None
        assert [a["attempt_id"] for a in tmp_project.list_attempts("unit")] == [key]

    def test_nested_hard_links_leave_other_component_intact(self, tmp_project: ProjectManager):
        src = tmp_project.impl_src_dir("unit")
        other = _write(tmp_project.impl_src_dir("other"), "outside.py", b"")
        (src / "lib").mkdir()
        names = ["a.py", "lib/b.py", "lib/C.py"]
        for name in names:
            os.link(other, src / name)

        key = _archive(tmp_project, "rebuild")
        assert _files(tmp_project.attempt_src_dir("unit", key)) == dict.fromkeys(names, b"")
        assert other.read_bytes() == b""

    def test_edit_remaining_hard_link(self, tmp_project: ProjectManager, monkeypatch):
        src = tmp_project.impl_src_dir("unit")
        first = _write(src, "a.py", b"old")
        os.link(first, src / "b.py")
        unlink = Path.unlink
        edited = []

        def edit_after_unlink(path, *args, **kwargs):
            result = unlink(path, *args, **kwargs)
            if not edited and path.parent == src.parent and path.name.startswith(".pact-"):
                remaining = next(src.iterdir())
                info = remaining.stat()
                remaining.write_bytes(b"new")
                os.utime(remaining, ns=(info.st_atime_ns, info.st_mtime_ns))
                edited.append(remaining.name)
            return result

        monkeypatch.setattr(Path, "unlink", edit_after_unlink)
        key = tmp_project.archive_current_impl("unit", "rebuild")
        assert key is not None
        assert _files(tmp_project.attempt_src_dir("unit", key)) == {
            "a.py": b"old", "b.py": b"old",
        }
        assert len(edited) == 1
        assert _files(src) == {edited[0]: b"new"}

    @pytest.mark.parametrize("trigger", ["publication", "cleanup"])
    def test_live_edit(self, tmp_project: ProjectManager, monkeypatch, trigger):
        current = tmp_project.impl_src_dir("unit")
        original = _write(current, "lib/a.py", b"initial")
        _write(current, "b.py", b"unchanged")
        rename = Path.rename

        def publish(path, target):
            if trigger == "cleanup" and path == original:
                original.write_bytes(b"updated")
            result = rename(path, target)
            if result.parent.name == "attempts":
                if trigger == "publication":
                    original.write_bytes(b"updated")
                _write(current, "lib/new.py", b"new")
            return result

        monkeypatch.setattr(Path, "rename", publish)
        key = tmp_project.archive_current_impl("unit", "rebuild")
        assert key is not None
        assert _files(tmp_project.attempt_src_dir("unit", key)) == {
            "lib/a.py": b"initial", "b.py": b"unchanged",
        }
        assert _files(current) == {"lib/a.py": b"updated", "lib/new.py": b"new"}

    def test_repeated_clock(self, tmp_project: ProjectManager):
        _save_current(tmp_project, "a.py", b"first", 1)
        first = _archive(tmp_project, "first")
        _save_current(tmp_project, "lib/b.py", b"second", 2)
        second = _archive(tmp_project, "second")
        _check_archives(tmp_project, first, second, "lib/b.py")

    @pytest.mark.parametrize("interrupted", ["src", "metadata.json", "test_results.json"])
    def test_interrupted_copy_and_retry(self, tmp_project: ProjectManager, interrupted):
        _save_current(tmp_project, "a.py", b"first", 1)
        first = _archive(tmp_project, "first")
        _save_current(tmp_project, "b.py", b"second", 2)
        current = tmp_project.impl_src_dir("unit")
        original = tmp_project.attempt_dir("unit", first)

        def snapshot():
            return tmp_project.list_attempts("unit"), _files(original), _files(current)

        before = snapshot()
        assert [a["attempt_id"] for a in before[0]] == [first]
        assert before[1]["src/a.py"] == b"first"
        assert before[2] == {"b.py": b"second"}
        during = []

        copy = shutil.copytree if interrupted == "src" else shutil.copy2
        target = current if interrupted == "src" else tmp_project.impl_dir("unit") / interrupted

        def interrupt(src, dst, *args, **kwargs):
            if Path(src) != target:
                return copy(src, dst, *args, **kwargs)
            if interrupted == "src":
                _write(Path(dst), "b.py", b"sec")
            else:
                Path(dst).write_bytes(Path(src).read_bytes()[:3])
            during.append(snapshot())
            raise OSError("interrupted copy")

        with patch.object(shutil, copy.__name__, interrupt):
            with pytest.raises(OSError, match="interrupted copy"):
                tmp_project.archive_current_impl("unit", "second")
        assert during == [before]
        assert snapshot() == before
        second = _archive(tmp_project, "second")
        _check_archives(tmp_project, first, second, "b.py")


# Hook the filesystem boundary used by both pathlib and os.walk. A callback
# runs synchronously before the real operation, including in a retry.
def _intercept(monkeypatch, operations, callback):
    def wrap(original):
        def call(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)):
                callback(Path(path))
            return original(path, *args, **kwargs)
        return call

    for module, name in operations:
        monkeypatch.setattr(module, name, wrap(getattr(module, name)))


_SCAN = [(os, "scandir"), (os, "listdir")]
_OPEN = [(io, "open"), (builtins, "open")]


def _failed_diff(project: ProjectManager) -> str:
    """A diagnostic may reach the CLI caller as an exception or as output."""
    args = argparse.Namespace(project_dir=str(project.project_dir), component_id="unit")
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        try:
            cmd_diff(args)
        except (OSError, RuntimeError, SystemExit) as exc:
            print(exc)
    report = output.getvalue()
    assert "Only one implementation" not in report
    assert "[binary]" not in report
    return report


class TestDiffCollection:
    def test_directory_replaced_only_during_open(self, tmp_project: ProjectManager, monkeypatch):
        current = tmp_project.impl_src_dir("unit")
        saved = tmp_project.attempt_src_dir("unit", "abcd1234")
        original = _write(current, "lib/a.py", b"live\n")
        _write(saved, "lib/a.py", b"saved\n")
        replacement = tmp_project.impl_src_dir("other")
        _write(replacement, "a.py", b"wrong\n")
        parked = replacement.parent / "parked"
        real_open = io.open
        swapped = False

        def swap(path, *args, **kwargs):
            nonlocal swapped
            if path != original or swapped:
                return real_open(path, *args, **kwargs)
            swapped = True
            original.parent.rename(parked)
            replacement.rename(original.parent)
            try:
                return real_open(path, *args, **kwargs)
            finally:
                original.parent.rename(replacement)
                parked.rename(original.parent)

        monkeypatch.setattr(io, "open", swap)
        report = _diff(tmp_project)
        assert swapped
        assert "wrong" not in report
        assert _lines(report)[-2:] == ["-live", "+saved"]

    def test_empty_folder_vanishes_before_stat(self, tmp_project: ProjectManager, monkeypatch):
        _write(tmp_project.impl_src_dir("unit"), "a.py", b"new\n")
        saved = tmp_project.attempt_src_dir("unit", "abcd1234")
        _write(saved, "a.py", b"old\n")
        scandir = os.scandir
        removed = []

        def scan(path):
            if path != saved:
                return scandir(path)
            empty = saved / "empty"
            empty.mkdir()
            with scandir(path) as entries:
                listing = list(entries)
            empty.rmdir()
            removed.append(empty)
            result = MagicMock()
            result.__enter__.return_value = result
            result.__iter__.return_value = iter(listing)
            return result

        monkeypatch.setattr(os, "scandir", scan)
        report = _diff(tmp_project)
        assert removed
        assert _lines(report)[-2:] == ["-new", "+old"]

    def test_unselected_attempt_edits(self, tmp_project: ProjectManager, monkeypatch):
        _write(tmp_project.impl_src_dir("unit"), "a.py", b"new\n")
        _write(tmp_project.attempt_src_dir("unit", "abcd1234"), "a.py", b"old\n")
        third = tmp_project.attempt_src_dir("unit", "ffff1234")
        active = _write(third, "a.py", b"")

        def edit(path):
            if path == third:
                with active.open("ab") as stream:
                    stream.write(b"x")

        _intercept(monkeypatch, _SCAN, edit)
        report = _diff(tmp_project)
        assert active.read_bytes()
        assert "[2] ffff1234 (competitive)" in report
        assert _lines(report)[-2:] == ["-new", "+old"]

    def test_unselected_attempt_becomes_empty(self, tmp_project: ProjectManager, monkeypatch):
        current = _write(tmp_project.impl_src_dir("unit"), "a.py", b"new\n")
        _write(tmp_project.attempt_src_dir("unit", "abcd1234"), "a.py", b"old\n")
        third = _write(tmp_project.attempt_src_dir("unit", "ffff1234"), "a.py", b"")

        def remove(path):
            if path == current:
                third.unlink(missing_ok=True)

        _intercept(monkeypatch, _OPEN, remove)
        report = _diff(tmp_project)
        assert not third.exists()
        assert "ffff1234" not in report
        assert _lines(report)[-2:] == ["-new", "+old"]

    def test_hunk_whitespace(self, tmp_project: ProjectManager):
        trees = {
            "current": {"a.py": b"def f():\n    x = 1\n\n    return x  \n"},
            "abcd1234": {"a.py": b"def f():\n    x = 2\n\n    return x  \n"},
        }
        _write(tmp_project.impl_src_dir("unit"), "a.py", trees["current"]["a.py"])
        _write(tmp_project.attempt_src_dir("unit", "abcd1234"), "a.py", trees["abcd1234"]["a.py"])
        _check_state(tmp_project, trees)

    @pytest.mark.parametrize("trigger", ["saved_scan", "current_open"])
    def test_rename(self, tmp_project: ProjectManager, monkeypatch, trigger):
        current = tmp_project.impl_src_dir("unit")
        saved = tmp_project.attempt_src_dir("unit", "abcd1234")
        old = _write(current, "a.py", b"x = 1\n")
        _write(saved, "a.py", b"x = 1\n")
        target = saved if trigger == "saved_scan" else old
        moved = False

        def rename(path):
            nonlocal moved
            if path == target and not moved:
                moved = True
                worker.submit(old.rename, current / "b.py").result()

        with ThreadPoolExecutor(max_workers=1) as worker:
            _intercept(monkeypatch, _SCAN if trigger == "saved_scan" else _OPEN, rename)
            report = _diff(tmp_project)
        assert moved
        assert _lines(report) == [
            "Available implementations for unit:",
            "[0] current",
            "[1] abcd1234 (competitive)",
            "Diff: current vs abcd1234 (competitive)",
            "+++ a.py (only in abcd1234 (competitive))",
            "--- b.py (only in current)",
        ]

    @pytest.mark.parametrize("denied", ["directory", "nested_directory", "file"])
    def test_permission_failure(self, tmp_project: ProjectManager, monkeypatch, denied):
        name = "lib/a.py" if denied == "nested_directory" else "a.py"
        _write(tmp_project.impl_src_dir("unit"), name, b"live")
        saved = tmp_project.attempt_src_dir("unit", "attempt_1")
        file = _write(saved, name, b"old")
        target = file if denied == "file" else file.parent
        blocked = []

        def deny(path):
            if path == target:
                blocked.append(path)
                raise PermissionError(errno.EACCES, "Permission denied", str(path))

        _intercept(monkeypatch, _OPEN if denied == "file" else _SCAN, deny)
        report = _failed_diff(tmp_project)
        assert blocked
        assert "permission denied" in report.lower() or "EACCES" in report

    @pytest.mark.parametrize("earlier_empty", [True, False])
    def test_empty_folder_vanishes_before_descent(
        self, tmp_project: ProjectManager, monkeypatch, earlier_empty,
    ):
        _write(tmp_project.impl_src_dir("unit"), "a.py", b"new\n")
        if earlier_empty:
            empty = tmp_project.attempt_src_dir("unit", "00000001")
            (empty / "lib/inner").mkdir(parents=True)
        saved = tmp_project.attempt_src_dir("unit", "abcd1234")
        _write(saved, "a.py", b"old\n")
        _write(saved, "lib/b.py", b"").unlink()
        removed = False

        def remove(path):
            nonlocal removed
            if path == saved / "lib" and not removed:
                path.rmdir()
                removed = True

        _intercept(monkeypatch, _SCAN, remove)
        report = _diff(tmp_project)
        assert removed
        assert "00000001" not in report
        assert "Diff: current vs abcd1234 (competitive)" in report
        assert _lines(report)[-2:] == ["-new", "+old"]

    def test_last_file_vanishes_before_open(self, tmp_project: ProjectManager, monkeypatch):
        _write(tmp_project.impl_src_dir("unit"), "a.py", b"new\n")
        old = _write(tmp_project.attempt_src_dir("unit", "00000001"), "a.py", b"old\n")
        _write(tmp_project.attempt_src_dir("unit", "abcd1234"), "a.py", b"next\n")

        def remove(path):
            if path == old:
                path.unlink(missing_ok=True)

        _intercept(monkeypatch, _OPEN, remove)
        report = _diff(tmp_project)
        assert not old.exists()
        assert "00000001" not in report
        assert "[binary]" not in report
        assert report.count("Diff:") == 1
        assert "Diff: current vs abcd1234 (competitive)" in report
        assert _lines(report)[-2:] == ["-new", "+next"]

    def test_persistent_moves(self, tmp_project: ProjectManager, monkeypatch):
        current = tmp_project.impl_src_dir("unit")
        saved = tmp_project.attempt_src_dir("unit", "abcd1234")
        _write(current, "a.py", b"new\n")
        _write(saved, "a.py", b"old\n")
        _write(saved, "b.py", b"old\n")
        moves = []

        def move(path):
            if path.parent == current and path.exists():
                if len(moves) >= 100:
                    pytest.fail("comparison kept retrying an unstable source")
                moves.append(path)
                path.rename(current / ("b.py" if path.name == "a.py" else "a.py"))

        _intercept(monkeypatch, _OPEN, move)
        report = _failed_diff(tmp_project)
        assert len(moves) > 1
        assert "Diff:" not in report
        assert any(word in report.lower() for word in (
            "changed", "unstable", "disappeared", "no such file", "retry", "could not",
        ))


# Only files exist in the model. A saved tree is a snapshot, and an archive
# ID is an opaque, fresh key (its clock suffix is not part of the oracle).
Trees = dict[str, dict[str, bytes]]
Action = tuple[str, ...]


def _expected_diff(trees: Trees) -> list[str]:
    sources = []
    for key in ["current", *sorted(trees.keys() - {"current"})]:
        if trees[key]:
            kind = "archived" if key.startswith("archived_") else "competitive"
            label = "current" if key == "current" else f"{key} ({kind})"
            sources.append((label, trees[key]))

    if not sources:
        return ["No implementations found for component: unit"]
    if len(sources) == 1:
        label, files = sources[0]
        return [f"Only one implementation found: {label}", *sorted(files)]

    lines = ["Available implementations for unit:"]
    lines.extend(f"[{i}] {label}" for i, (label, _) in enumerate(sources))
    (left, a), (right, b) = sources[:2]
    lines.append(f"Diff: {left} vs {right}")
    for name in sorted(a.keys() | b.keys()):
        if name not in b:
            lines.append(f"--- {name} (only in {left})")
        elif name not in a:
            lines.append(f"+++ {name} (only in {right})")
        else:
            diff = difflib.unified_diff(
                a[name].decode().splitlines(keepends=True),
                b[name].decode().splitlines(keepends=True),
                fromfile=f"{left}/{name}", tofile=f"{right}/{name}",
            )
            lines.extend(line.rstrip("\n") for line in diff)
    return lines


def _check_state(project: ProjectManager, trees: Trees):
    attempts = project.list_attempts("unit")
    keys = sorted(trees.keys() - {"current"})
    assert [a["attempt_id"] for a in attempts] == keys
    assert _files(project.project_dir / "src/unit") == trees["current"]
    for attempt in attempts:
        key = attempt["attempt_id"]
        root = project.project_dir / ".pact/implementations/unit/attempts" / key
        assert Path(attempt["path"]) == root
        assert _files(root / "src") == trees[key]

    actual = _lines(_diff(project))
    if not any(trees.values()) and keys and actual == ["No implementation sources found."]:
        return  # Existing alternate message when all saved sources are empty.
    expected = _expected_diff(trees)
    for got, want in zip_longest(actual, expected):
        assert got == want, f"diff line: {got!r} instead of {want!r}"


def _step(project: ProjectManager, trees: Trees, action: Action):
    op, key, *args = action
    current = project.impl_src_dir("unit")
    if op == "save":
        assert key not in trees
        shutil.copytree(current, project.attempt_src_dir("unit", key), dirs_exist_ok=True)
        project.save_attempt_metadata("unit", key, {
            "type": "competitive", "files": sorted(trees["current"]),
        })
        trees[key] = trees["current"].copy()
    elif op == "promote":
        assert key in trees
        project.promote_attempt("unit", key)
        trees["current"] = trees[key].copy()
    elif op == "archive":
        new_id = project.archive_current_impl("unit", "rebuild")
        if trees["current"]:
            assert new_id is not None and new_id.startswith("archived_")
            assert new_id not in trees
            trees[new_id] = trees["current"]
            trees["current"] = {}
        else:
            assert new_id is None
    else:
        assert key in trees
        src = current if key == "current" else project.attempt_src_dir("unit", key)
        name = args[0]
        if op == "write":
            data = args[1].encode()
            _write(src, name, data)
            trees[key][name] = data
        elif op == "rename":
            assert name in trees[key]
            dest = src / args[1]
            dest.parent.mkdir(parents=True, exist_ok=True)
            (src / name).rename(dest)
            trees[key][args[1]] = trees[key].pop(name)
        else:
            assert op == "delete" and name in trees[key]
            (src / name).unlink()
            del trees[key][name]
    _check_state(project, trees)


def _actions(rng: random.Random, trees: Trees):
    names = ["a.py", "b.py", "lib/b.py", "lib/inner/a.py", "other/c.py"]
    saved = f"{rng.getrandbits(32):08x}"
    # Guarantee the boundary cases even if the random tail never selects them.
    yield "write", "current", "lib/inner/a.py", f"x = {rng.randrange(100)}\n"
    yield "save", saved
    yield "rename", saved, "lib/inner/a.py", "lib/b.py"
    yield "rename", "current", "lib/inner/a.py", "lib/b.py"
    yield "delete", "current", "lib/b.py"
    yield "promote", saved
    yield "delete", saved, "lib/b.py"
    yield "archive", "current"
    yield "write", saved, "b.py", ""
    yield "promote", saved
    yield "archive", "current"

    for _ in range(39):
        editable = [key for key in trees if not key.startswith("archived_")]
        occupied = [key for key in editable if trees[key]]
        choices = ["write", "write", "save", "promote", "archive"]
        if occupied:
            choices.extend(["rename", "delete"])
        op = rng.choice(choices)
        if op == "save":
            yield op, f"{rng.getrandbits(32):08x}"
        elif op == "promote":
            yield op, rng.choice(editable[1:])
        elif op == "archive":
            yield op, "current"
        elif op == "write":
            data = rng.choice(["", "old\n", "new\n", f"n = {rng.randrange(100)}\n"])
            yield op, rng.choice(editable), rng.choice(names), data
        else:
            key = rng.choice(occupied)
            name = rng.choice(sorted(trees[key]))
            if op == "rename":
                yield op, key, name, rng.choice([n for n in names if n != name])
            else:
                yield op, key, name


def _signature(exc: Exception):
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    detail = str(exc).split("\n", 1)[0] if str(exc).startswith("diff line:") else ""
    return type(exc), frame.filename, frame.lineno, detail


def _reduce(tmp_path: Path, history: list[Action], failure: Exception) -> list[Action]:
    """Replay deletions in fresh projects, retaining the same failing check."""
    def reproduces(candidate):
        with TemporaryDirectory(dir=tmp_path) as directory:
            project = ProjectManager(directory)
            trees: Trees = {"current": {}}
            try:
                for action in candidate:
                    _step(project, trees, action)
            except Exception as exc:
                return _signature(exc) == _signature(failure)
        return False

    size = len(history) // 2
    while size:
        start = 0
        while start + size <= len(history):
            candidate = history[:start] + history[start + size:]
            if reproduces(candidate):
                history = candidate
            else:
                start += 1
        size //= 2
    return history


@pytest.mark.parametrize("seed", range(10))
def test_attempt_history(tmp_project: ProjectManager, same_second, tmp_path: Path, seed: int):
    trees: Trees = {"current": {}}
    history = []
    for action in _actions(random.Random(seed), trees):
        history.append(action)
        try:
            _step(tmp_project, trees, action)
        except Exception as exc:
            reduced = _reduce(tmp_path, history, exc)
            pytest.fail(f"seed={seed}, reduced sequence={reduced!r}\n{exc}")
    assert len(history) == 50
