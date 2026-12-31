"""Adoption copies must leave existing source and competing writers' files intact."""

import builtins
import inspect
import io
import os
import re
import stat
from importlib import import_module
from pathlib import Path

import pytest

from pact.project import ProjectManager


def _paths(tmp_path, name, contents):
    source = tmp_path / f"{name}.py"
    source.write_bytes(contents)
    destination = ProjectManager(tmp_path).impl_src_dir(name) / source.name
    return source, destination


def _copy(source, destination):
    """Call the standalone module's public two-path operation by signature."""
    module = import_module("pact.adoption_copy")
    operations = []
    for name, operation in inspect.getmembers(module, inspect.isfunction):
        if name.startswith("_") or operation.__module__ != module.__name__:
            continue
        try:
            inspect.signature(operation).bind(source, destination)
        except TypeError:
            continue
        operations.append(operation)
    assert len(operations) == 1, operations
    return operations[0](source, destination)


def _reported(result):
    # Match outcome values, not field names such as conflict=False.
    labels = re.findall(
        r"""\b(conflict|already[ _-]present)\b(?!\s*=|['"]\s*:)""", str(result), re.I
    )
    return {label.lower().replace("_", " ").replace("-", " ") for label in labels}


def _metadata(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_mode, info.st_mtime_ns


def _assert_conflict(source, destination):
    before = source.read_bytes()
    entries = {source: _metadata(source)}
    if os.path.lexists(destination):
        entries[destination] = _metadata(destination)
    try:
        result = _copy(source, destination)
    except FileExistsError:
        pass
    else:
        assert _reported(result) == {"conflict"}, result
    assert source.read_bytes() == before
    for path, metadata in entries.items():
        assert _metadata(path) == metadata, path


@pytest.mark.parametrize("existing", [b"blue", b"black"])
def test_different_file_is_preserved(tmp_path, existing):
    source, destination = _paths(tmp_path, "fern", b"green")
    destination.write_bytes(existing)
    # Even matching size and modification time don't imply matching bytes.
    os.utime(source, (1, 1))
    os.utime(destination, (1, 1))

    _assert_conflict(source, destination)
    assert destination.read_bytes() == existing


def test_identical_file_is_already_present_without_rewriting(tmp_path):
    source, destination = _paths(tmp_path, "reed", b"water")
    source.chmod(0o600)
    destination.write_bytes(source.read_bytes())
    destination.chmod(0o640)
    os.utime(destination, (1, 1))
    before = destination.stat()

    result = _copy(source, destination)

    assert _reported(result) == {"already present"}, result
    assert source.read_bytes() == destination.read_bytes() == b"water"
    after = destination.lstat()
    assert os.path.samestat(before, after)
    assert after.st_mtime_ns == before.st_mtime_ns
    assert stat.S_IMODE(after.st_mode) == 0o640


def test_directory_is_not_a_container_for_the_copy(tmp_path):
    source, destination = _paths(tmp_path, "ash", b"grey")
    destination.mkdir()
    existing = destination / "keep.py"
    existing.write_bytes(b"keep")

    _assert_conflict(source, destination)
    assert list(destination.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep"


@pytest.mark.parametrize("contents", [b"green", b"amber"])
def test_symlink_is_a_conflict_even_when_its_target_matches(tmp_path, contents):
    source, destination = _paths(tmp_path, "oak", contents)
    original = destination.parent / "original.py"
    original.write_bytes(b"amber")
    destination.symlink_to(original.name)

    _assert_conflict(source, destination)
    assert destination.is_symlink()
    assert destination.readlink() == Path("original.py")
    assert original.read_bytes() == b"amber"


def test_dangling_symlink_does_not_create_its_target(tmp_path):
    source, destination = _paths(tmp_path, "oak", b"green")
    missing = destination.parent / "missing.py"
    destination.symlink_to(missing.name)

    _assert_conflict(source, destination)
    assert destination.readlink() == Path("missing.py")
    assert not missing.exists()


def test_other_writer_wins_before_publication(tmp_path, monkeypatch):
    source, destination = _paths(tmp_path, "pine", b"second")
    real_open = open
    winner = None

    def write_first(path):
        nonlocal winner
        if winner is None and path in (destination, str(destination), destination.name):
            with real_open(destination, "xb") as stream:
                stream.write(b"first")
            winner = destination.stat()

    def race_on_publish(original):
        def publish(src, dst, *args, **kwargs):
            write_first(dst)
            return original(src, dst, *args, **kwargs)

        return publish

    def race_on_open(original):
        def open_file(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("flags", kwargs.get("mode", "r"))
            if isinstance(mode, int):
                creating = mode & os.O_CREAT
            else:
                creating = any(c in mode for c in "wax")
            if creating:
                write_first(path)
            return original(path, *args, **kwargs)

        return open_file

    # Interleave at the final name, after any existence check, for either
    # staged publication or direct creation. Leave reads and staging alone.
    with monkeypatch.context() as patch:
        for name in ("link", "rename", "replace"):
            patch.setattr(os, name, race_on_publish(getattr(os, name)))
        for module in (builtins, io, os):
            patch.setattr(module, "open", race_on_open(module.open))
        _assert_conflict(source, destination)

    assert winner is not None
    assert os.path.samestat(winner, destination.lstat())
    assert destination.read_bytes() == b"first"


def test_repeat_copy_preserves_local_changes(tmp_path):
    source, destination = _paths(tmp_path, "moss", b"soft")

    result = _copy(source, destination)
    assert not _reported(result), result
    assert stat.S_ISREG(destination.lstat().st_mode)
    assert not destination.samefile(source)
    assert destination.read_bytes() == b"soft"

    destination.write_bytes(b"local changes")
    _assert_conflict(source, destination)
    assert destination.read_bytes() == b"local changes"
    assert source.read_bytes() == b"soft"
