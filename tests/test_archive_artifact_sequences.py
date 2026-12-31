"""Deterministic archive interleavings and project artifact sequences."""

import argparse
import hashlib
import os
import random
from pathlib import Path

import pytest

from pact.archive import (
    archive_artifacts,
    list_archived_sessions,
    load_archived_artifacts,
)
from pact.cli import cmd_clean
from pact.project import ProjectManager
from pact.sync import compute_artifact_manifest


def _snapshot(root):
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _race(tmp_path, monkeypatch, headings, expected, remove_parent=False, occupied=()):
    base = tmp_path / "archive"
    sources = [tmp_path / name for name in ("a", "b")]
    bodies = [f"# {title}\nBody {label}\n".encode() for title, label in zip(headings, "AB")]
    for source, body in zip(sources, bodies):
        source.mkdir()
        (source / "task.md").write_bytes(body)

    # Suspend A immediately before its first available mkdir. Run B through
    # the same boundary and let it finish before resuming A's system call.
    mkdir = os.mkdir
    claims = []
    results = {}

    def interleave(path, *args, **kwargs):
        candidate = Path(path)
        if candidate.parent == base and candidate.name not in occupied and len(claims) < 2:
            claims.append(candidate.name)
            if len(claims) == 1:
                results[1] = archive_artifacts(sources[1], ["task.md"], base)
            elif remove_parent:
                base.rmdir()
        return mkdir(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "mkdir", interleave)
        results[0] = archive_artifacts(sources[0], ["task.md"], base)

    assert claims == expected
    names = set(expected)
    if len(names) == 1:
        names.add("river-10001" if occupied else expected[0] + "-2")
    assert {p.name for p in base.iterdir()} == names.union(occupied)
    assert {directory for directory, _ in results.values()} == {base / name for name in names}
    for i, (directory, moves) in results.items():
        source = sources[i] / "task.md"
        assert moves == [(source, directory / "task.md")]
        assert not source.exists()
        assert _snapshot(directory) == {Path("task.md"): bodies[i]}
        assert load_archived_artifacts(base, directory.name) == {"task.md": bodies[i].decode()}
    if not occupied:
        assert {s["slug"]: (s["path"], s["files"]) for s in list_archived_sessions(base)} == {
            name: (base / name, ["task.md"]) for name in names
        }


@pytest.mark.parametrize("headings, claims", [
    (("Grid", "Grid"), ["grid", "grid"]),
    (("Grid!", "Grid?"), ["grid", "grid"]),
    (("Grid", "Cloud"), ["grid", "cloud"]),
])
def test_overlapping_writers(tmp_path, monkeypatch, headings, claims):
    _race(tmp_path, monkeypatch, headings, claims)


def test_parent_removed_before_claim(tmp_path, monkeypatch):
    _race(tmp_path, monkeypatch, ("River", "River"), ["river", "river"], remove_parent=True)


def test_collision_beyond_numeric_limit(tmp_path, monkeypatch):
    base = tmp_path / "archive"
    base.mkdir()
    occupied = {"river", *(f"river-{i}" for i in range(2, 10000))}
    for name in occupied:
        directory = base / name
        directory.mkdir()
        (directory / "task.md").write_bytes(name.encode())
    _race(tmp_path, monkeypatch, ("River", "River"), ["river-10000"] * 2, occupied=occupied)
    for name in occupied:
        assert _snapshot(base / name) == {Path("task.md"): name.encode()}


SHARED = "# Shared\nBody A\n"


def test_same_source_loser_releases_reservation(tmp_path, monkeypatch):
    import pact.archive as archive

    base = tmp_path / "archive"
    task = tmp_path / "task.md"
    task.write_text(SHARED)
    extract = archive.extract_slug
    winner = []

    def after_heading(path):
        slug = extract(path)
        monkeypatch.setattr(archive, "extract_slug", extract)
        winner.append(archive_artifacts(tmp_path, ["task.md"], base))
        return slug

    monkeypatch.setattr(archive, "extract_slug", after_heading)
    with pytest.raises(FileNotFoundError):
        archive_artifacts(tmp_path, ["task.md"], base)

    shared = base / "shared"
    assert winner == [(shared, [(task, shared / "task.md")])]
    assert not task.exists()
    assert _snapshot(base) == {
        Path("shared"): None,
        Path("shared/task.md"): SHARED.encode(),
    }
    assert archive_artifacts(tmp_path, ["task.md"], base) == (None, [])
    assert load_archived_artifacts(base) == {"task.md": SHARED}


def test_second_move_failure_keeps_first(tmp_path, monkeypatch):
    base = tmp_path / "archive"
    task = tmp_path / "task.md"
    task.write_text(SHARED)
    second = tmp_path / "design.md"
    second.write_text("Design")
    rename = os.rename

    def remove_second(source, dest, *args, **kwargs):
        result = rename(source, dest, *args, **kwargs)
        if Path(source) == task:
            second.unlink()
        return result

    monkeypatch.setattr(os, "rename", remove_second)
    with pytest.raises(FileNotFoundError):
        archive_artifacts(tmp_path, ["task.md", "design.md"], base)
    assert not task.exists()
    assert _snapshot(base / "shared") == {Path("task.md"): SHARED.encode()}
    assert load_archived_artifacts(base) == {"task.md": SHARED}


@pytest.mark.parametrize("reserve", [True, False])
def test_init_preserves_unreadable_latest_session(tmp_path, reserve):
    project = ProjectManager(tmp_path)
    project.task_path.write_text("# Old\n")
    project.archive_existing()
    base = project.archive_dir
    os.utime(base / "old", (1, 1))
    (tmp_path / "brief.md").write_text("# New\n")
    project.task_path.symlink_to("brief.md")
    project.init()
    link = base / "new" / "task.md"
    assert link.is_symlink()
    assert link.readlink() == Path("brief.md")
    assert not link.exists()
    os.utime(base / "new", (2, 2))
    empty = base / "new-2"
    if reserve:
        empty.mkdir()
    assert [s["slug"] for s in list_archived_sessions(base)] == ["new", "old"]
    assert project.load_previous_context() == {}
    if reserve:
        empty.rmdir()
        assert project.load_previous_context() == {}
    assert link.is_symlink()
    assert (base / "old" / "task.md").read_bytes() == b"# Old\n"


@pytest.fixture
def reserved_archive(tmp_path):
    base = tmp_path / "archive"
    shared = base / "shared"
    shared.mkdir(parents=True)
    (shared / "task.md").write_text(SHARED)
    os.utime(shared, (1, 1))
    (base / "shared-2").mkdir()
    return base


def test_latest_ignores_reservation(reserved_archive):
    assert load_archived_artifacts(reserved_archive) == {"task.md": SHARED}


def test_reservation_disappears_after_discovery(reserved_archive, monkeypatch):
    empty = reserved_archive / "shared-2"
    stat = os.stat
    iterdir = Path.iterdir
    removed = []

    def disappear(path, *args, **kwargs):
        result = stat(path, *args, **kwargs)
        if path == empty and not removed:
            empty.rmdir()
            removed.append(path)
        return result

    def inspect(path):
        if path == empty and not removed:
            empty.rmdir()
            removed.append(path)
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", inspect)
    monkeypatch.setattr(os, "stat", disappear)
    assert load_archived_artifacts(reserved_archive) == {"task.md": SHARED}
    assert removed == [empty]


@pytest.mark.parametrize("slug", [None, "shared-2"])
def test_directory_disappears_before_enumeration(reserved_archive, monkeypatch, slug):
    target = reserved_archive / slug if slug else reserved_archive
    iterdir = Path.iterdir
    removed = []

    def disappear(path):
        if path == target and not removed:
            if slug:
                target.rmdir()
            else:
                target.rename(target.with_name("detached"))
            removed.append(path)
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", disappear)
    assert load_archived_artifacts(reserved_archive, slug) == {}
    assert removed == [target]
    if slug:
        assert load_archived_artifacts(reserved_archive, "shared") == {"task.md": SHARED}


STALE = {"dispatch", "daemon.pid", "shutdown"}
ARTIFACTS = ["task.md", "design.md"]


def _clean(root, capsys, action=None):
    capsys.readouterr()
    cmd_clean(argparse.Namespace(
        project_dir=str(root),
        clean_all=False,
        stale=action == "stale",
        attempts=action == "attempts",
    ))
    return capsys.readouterr().out


def _check_reads(project, sessions, capsys):
    root = project.project_dir
    before = _snapshot(root)
    base = project.archive_dir
    listing = list_archived_sessions(base)
    assert [s["slug"] for s in listing] == list(reversed(sessions))
    latest = {}
    for session in listing:
        slug = session["slug"]
        assert session["path"] == base / slug
        assert sorted(session["files"]) == sorted(sessions[slug])
        contents = {name: data.decode() for name, data in sessions[slug].items()}
        assert load_archived_artifacts(base, slug) == contents
        if not latest:
            latest = contents
    assert project.load_previous_context() == latest
    assert compute_artifact_manifest(project) == {
        str(path): hashlib.sha256(data).hexdigest()
        for path, data in before.items()
        if data is not None and not path.name.startswith(".")
    }
    sizes = {
        path.relative_to(".pact"): len(data)
        for path, data in before.items()
        if data is not None and path.is_relative_to(".pact")
    }
    lines = _clean(root, capsys).splitlines()
    assert sorted(line for line in lines if line.startswith("  ")) == sorted(
        f"  {path} ({size:,} bytes)" for path, size in sizes.items()
    )
    assert [line for line in lines if line.startswith("Total:")] == [
        f"Total: {sum(sizes.values()):,} bytes"
    ]
    assert _snapshot(root) == before


def _seed_cleanup_targets(project):
    pact = project.project_dir / ".pact"
    for name in STALE:
        (pact / name).write_bytes(name.encode())
    for component in ("alpha", "beta"):
        attempt = project.attempt_dir(component, "one")
        (attempt / "result").write_bytes(component.encode())
        (attempt.parent.parent / "keep").write_bytes(b"keep")


@pytest.mark.parametrize("seed", range(10))
def test_artifact_sequences(tmp_path, capsys, seed):
    rng = random.Random(seed)
    project = ProjectManager(tmp_path)
    root = project.project_dir
    pact = root / ".pact"
    notes = pact / "notes" / "attempts"
    notes.mkdir(parents=True)
    (notes / "keep").write_bytes(b"x" * 1234)
    (pact / ".hidden").write_bytes(b"hidden")
    (root / "unrelated").write_bytes(b"unrelated")
    _seed_cleanup_targets(project)
    attempts = [Path(".pact/implementations") / c / "attempts" for c in ("alpha", "beta")]
    stale = {Path(".pact") / name for name in STALE}
    pending = {}
    sessions = {}
    actions = ["write", "archive", "write", "archive"] + rng.choices(
        ["archive", "write", "delete", "read", "stale", "attempts"],
        weights=[4, 6, 2, 3, 2, 2],
        k=46,
    )
    for step, action in enumerate(actions):
        before = _snapshot(root)
        if action == "write":
            _seed_cleanup_targets(project)
            title = "Grid" if step < 4 else rng.choice(["Grid", "Cloud", "River"])
            pending["task.md"] = f"# {title}\nBody {seed}-{step} 🌊\n".encode()
            if step == 0 or rng.choice([True, False]):
                pending["design.md"] = f"# Design\nPlan {step}\n".encode()
            for name, data in pending.items():
                (root / name).write_bytes(data)
        elif action == "delete":
            name = rng.choice(ARTIFACTS)
            (root / name).unlink(missing_ok=True)
            pending.pop(name, None)
        elif action == "archive":
            base, moves = archive_artifacts(root, ARTIFACTS, project.archive_dir)
            if pending:
                first = next(name for name in ARTIFACTS if name in pending)
                stem = pending[first].splitlines()[0][2:].decode().lower()
                slug = stem
                number = 2
                while slug in sessions:
                    slug = f"{stem}-{number}"
                    number += 1
                assert base == project.archive_dir / slug
                assert moves == [
                    (root / name, base / name) for name in ARTIFACTS if name in pending
                ]
                sessions[slug] = pending
                pending = {}
                # Give the reader a strict order even on coarse filesystems.
                os.utime(base, (step + 1, step + 1))
            else:
                assert (base, moves) == (None, [])
        elif action in ("stale", "attempts"):
            _clean(root, capsys, action)
            removed = stale if action == "stale" else {
                path for path in before if any(path.is_relative_to(tree) for tree in attempts)
            }
            assert _snapshot(root) == {
                path: data for path, data in before.items() if path not in removed
            }
        else:
            assert action == "read"

        assert {
            name: (root / name).read_bytes() for name in ARTIFACTS if (root / name).exists()
        } == pending
        expected: dict[Path, bytes | None] = {Path(slug): None for slug in sessions}
        for slug, files in sessions.items():
            for name, data in files.items():
                expected[Path(slug) / name] = data
        assert _snapshot(project.archive_dir) == expected
        _check_reads(project, sessions, capsys)
        if action == "read":
            assert _snapshot(root) == before
