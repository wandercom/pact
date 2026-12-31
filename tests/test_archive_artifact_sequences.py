"""Filesystem interleavings and artifact histories for Pact archives."""

import argparse
import fcntl
import hashlib
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from pact.archive import archive_artifacts, list_archived_sessions, load_archived_artifacts
from pact.cli import cmd_clean
from pact.project import ProjectManager
from pact.sync import compute_artifact_manifest


def _snapshot(root):
    return {
        path.relative_to(root): None if path.is_dir() else path.read_bytes()
        for path in root.rglob("*")
    }


def _race(tmp_path, monkeypatch, titles, names, *, collision, remove_parent=False):
    base = tmp_path / "archive"
    if remove_parent:
        base.mkdir()
    sources = [tmp_path / letter / "task.md" for letter in "AB"]
    bodies = [f"# {title}\nBody {letter}\n".encode() for title, letter in zip(titles, "AB")]
    for source, body in zip(sources, bodies):
        source.parent.mkdir()
        source.write_bytes(body)

    # Suspend A at mkdir and run B inside that call. Neither has made its
    # first free candidate when B reaches mkdir, regardless of scheduling.
    mkdir = os.mkdir
    attempts = []
    results = {}

    def claim(path, *args, **kwargs):
        candidate = Path(path)
        if candidate.parent == base and not candidate.exists() and len(attempts) < 2:
            attempts.append(candidate.name)
            if len(attempts) == 1:
                results[1] = archive_artifacts(sources[1].parent, ["task.md"], base)
            elif remove_parent:
                base.rmdir()
        return mkdir(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "mkdir", claim)
        results[0] = archive_artifacts(sources[0].parent, ["task.md"], base)

    if collision:
        assert attempts == [names[0], names[0]]
    else:
        assert attempts == list(names)
        assert results[0][0] == base / names[0]
        assert results[1][0] == base / names[1]
    assert {directory.name for directory, _ in results.values()} == set(names)
    listed = {item["slug"]: item for item in list_archived_sessions(base)}
    for index, (directory, moves) in results.items():
        source = sources[index]
        assert directory.parent == base
        assert moves == [(source, directory / "task.md")]
        assert not source.exists()
        assert _snapshot(directory) == {Path("task.md"): bodies[index]}
        assert listed[directory.name] == {
            "slug": directory.name, "path": directory, "files": ["task.md"],
        }
        assert load_archived_artifacts(base, directory.name) == {"task.md": bodies[index].decode()}


@pytest.mark.parametrize("titles, names, collision", [
    (("Grid", "Grid"), ("grid", "grid-2"), True),
    (("Grid!", "Grid?"), ("grid", "grid-2"), True),
    (("Grid", "Cloud"), ("grid", "cloud"), False),
])
def test_two_writers(tmp_path, monkeypatch, titles, names, collision):
    _race(tmp_path, monkeypatch, titles, names, collision=collision)
    assert {p.name for p in (tmp_path / "archive").iterdir()} == set(names)


def test_parent_removed_before_claim(tmp_path, monkeypatch):
    _race(
        tmp_path, monkeypatch, ("River", "River"), ("river", "river-2"),
        collision=True, remove_parent=True,
    )


def test_numeric_suffix_beyond_limit(tmp_path, monkeypatch):
    base = tmp_path / "archive"
    base.mkdir()
    for number in range(1, 10000):
        directory = base / ("river" if number == 1 else f"river-{number}")
        directory.mkdir()
        (directory / "task.md").write_bytes(str(number).encode())
    before = _snapshot(base)
    names = ("river-10000", "river-10001")
    _race(tmp_path, monkeypatch, ("River", "River"), names, collision=True)
    after = _snapshot(base)
    assert {p: v for p, v in after.items() if p.parts[0] not in names} == before


def test_same_source_loser_removes_reservation(tmp_path, monkeypatch):
    source = tmp_path / "task.md"
    body = b"# Shared\nBody A\n"
    source.write_bytes(body)
    base = tmp_path / "archive"
    read_text = Path.read_text
    reads = []

    def read(path, *args, **kwargs):
        text = read_text(path, *args, **kwargs)
        if path == source:
            reads.append(text)
            if len(reads) == 1:
                assert archive_artifacts(tmp_path, ["task.md"], base) == (
                    base / "shared", [(source, base / "shared/task.md")],
                )
        return text

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", read)
        with pytest.raises(FileNotFoundError):
            archive_artifacts(tmp_path, ["task.md"], base)

    assert reads == [body.decode(), body.decode()]
    assert _snapshot(base) == {Path("shared"): None, Path("shared/task.md"): body}
    assert archive_artifacts(tmp_path, ["task.md"], base) == (None, [])
    assert load_archived_artifacts(base) == {"task.md": body.decode()}


def test_second_move_failure_preserves_first(tmp_path, monkeypatch):
    task = tmp_path / "task.md"
    other = tmp_path / "sops.md"
    task.write_bytes(b"# Shared\nBody A\n")
    other.write_bytes(b"notes")
    rename = os.rename

    def move(source, destination, *args, **kwargs):
        if Path(source) == other:
            assert not task.exists()
            other.unlink()
        return rename(source, destination, *args, **kwargs)

    base = tmp_path / "archive"
    monkeypatch.setattr(os, "rename", move)
    with pytest.raises(FileNotFoundError):
        archive_artifacts(tmp_path, ["task.md", "sops.md"], base)
    assert not task.exists()
    assert _snapshot(base) == {
        Path("shared"): None, Path("shared/task.md"): b"# Shared\nBody A\n",
    }
    assert load_archived_artifacts(base) == {"task.md": "# Shared\nBody A\n"}


def test_moved_relative_link_is_a_session(tmp_path):
    project = ProjectManager(tmp_path)
    base = project.archive_dir
    project.task_path.write_bytes(b"# Old\n")
    project.archive_existing()
    os.utime(base / "old", (1, 1))
    (tmp_path / "brief.md").write_bytes(b"# New\n")
    project.task_path.symlink_to("brief.md")
    project.init()
    link = base / "new/task.md"
    assert link.is_symlink() and link.readlink() == Path("brief.md")
    assert not link.exists()
    os.utime(link.parent, (2, 2))
    empty = base / "new-2"
    empty.mkdir()
    os.utime(empty, (3, 3))
    assert [s["slug"] for s in list_archived_sessions(base)] == ["new", "old"]
    assert project.load_previous_context() == {}
    empty.rmdir()
    assert [s["slug"] for s in list_archived_sessions(base)] == ["new", "old"]
    assert project.load_previous_context() == {}


@pytest.fixture
def unreadable_session(tmp_path):
    base = tmp_path / "archive"
    (base / "old").mkdir(parents=True)
    (base / "old/task.md").write_bytes(b"# Old\n")
    os.utime(base / "old", (1, 1))
    new = base / "new"
    new.mkdir()
    (new / "task.md").write_bytes(b"\xff")
    # Start "new" before "old" so making it latest requires an explicit mtime.
    os.utime(new, (0, 0))
    return new


def test_older_unreadable_session_keeps_latest_context(unreadable_session):
    base = unreadable_session.parent
    assert [s["slug"] for s in list_archived_sessions(base)] == ["old", "new"]
    assert load_archived_artifacts(base) == {"task.md": "# Old\n"}


def test_unreadable_latest_does_not_restore_old_context(unreadable_session):
    base = unreadable_session.parent
    os.utime(unreadable_session, (2, 2))
    assert [s["slug"] for s in list_archived_sessions(base)] == ["new", "old"]
    assert load_archived_artifacts(base) == {}


@pytest.fixture
def reservation(tmp_path):
    base = tmp_path / "archive"
    (base / "shared").mkdir(parents=True)
    (base / "shared/task.md").write_bytes(b"# Shared\nBody A\n")
    os.utime(base / "shared", (1, 1))
    empty = base / "shared-2"
    empty.mkdir()
    os.utime(empty, (2, 2))
    return empty


def test_latest_ignores_empty_reservation(reservation):
    assert load_archived_artifacts(reservation.parent) == {"task.md": "# Shared\nBody A\n"}
    assert reservation.is_dir()


def test_reservation_disappears_after_discovery(reservation, monkeypatch):
    is_dir = Path.is_dir

    def inspect(path):
        result = is_dir(path)
        if path == reservation and result:
            path.rmdir()
        return result

    monkeypatch.setattr(Path, "is_dir", inspect)
    assert load_archived_artifacts(reservation.parent) == {"task.md": "# Shared\nBody A\n"}
    assert not reservation.exists()


def test_explicit_session_disappears_before_enumeration(reservation, monkeypatch):
    iterdir = Path.iterdir

    def enumerate_files(path):
        if path == reservation:
            path.rmdir()
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", enumerate_files)
    base = reservation.parent
    assert load_archived_artifacts(base, "shared-2") == {}
    assert not reservation.exists()
    assert load_archived_artifacts(base, "shared") == {"task.md": "# Shared\nBody A\n"}


def test_populated_session_disappears_during_listing(reservation, monkeypatch):
    base = reservation.parent
    reservation.rmdir()
    other = base / "other"
    other.mkdir()
    (other / "task.md").write_bytes(b"# Other\n")
    iterdir = Path.iterdir

    def enumerate_files(path):
        if path == other and path.exists():
            other.rename(base.parent / "removed")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", enumerate_files)
    assert list_archived_sessions(base) == [
        {"slug": "shared", "path": base / "shared", "files": ["task.md"]},
    ]
    assert not other.exists()


def test_archive_tree_disappears_before_listing(reservation, monkeypatch):
    base = reservation.parent
    iterdir = Path.iterdir

    def enumerate_files(path):
        if path == base:
            base.rename(base.with_name("removed"))
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", enumerate_files)
    assert list_archived_sessions(base) == []
    assert not base.exists()


def _clear_after_archive_child_discovery(project, monkeypatch, archive):
    base = project.archive_dir
    mkdir, scandir, rename = os.mkdir, os.scandir, os.rename
    discovered = threading.Event()
    renamed = threading.Event()
    scanned = threading.Event()
    cleanup = []
    flock = fcntl.flock
    writer = threading.current_thread()

    def lock(fd, operation):
        # A serialized writer can already hold the state lock. In that
        # case let it finish before cleanup acquires the lock.
        if operation == fcntl.LOCK_EX and threading.current_thread() is writer and scanned.is_set():
            # Never block the writer on a cleanup that is waiting for its rename.
            renamed.set()
        if operation == fcntl.LOCK_EX and threading.current_thread() is not writer:
            try:
                return flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                discovered.set()
        return flock(fd, operation)

    @contextmanager
    def scan_archive(fd):
        with scandir(fd) as entries:
            yield entries
        # rmtree has cached its DirEntry objects but hasn't opened the child.
        scanned.set()
        discovered.set()
        renamed.wait()

    def scan(path="."):
        if isinstance(path, int) and os.path.samestat(os.fstat(path), archive_stat):
            return scan_archive(path)
        return scandir(path)

    def clean():
        try:
            project.clear_state()
        finally:
            discovered.set()

    def create(path, *args, **kwargs):
        nonlocal archive_stat
        result = mkdir(path, *args, **kwargs)
        if Path(path).parent == base and not cleanup:
            archive_stat = base.stat()
            cleanup.append(pool.submit(clean))
            discovered.wait()
        return result

    def move(*args, **kwargs):
        result = rename(*args, **kwargs)
        renamed.set()
        return result

    archive_stat = None
    monkeypatch.setattr(fcntl, "flock", lock)
    monkeypatch.setattr(os, "mkdir", create)
    monkeypatch.setattr(os, "scandir", scan)
    monkeypatch.setattr(os, "rename", move)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            moves = archive()
        finally:
            renamed.set()
        cleanup[0].result()
    assert scanned.is_set()
    return moves


def test_clear_state_after_archive_child_discovery(tmp_path, monkeypatch):
    project = ProjectManager(tmp_path)
    project.task_path.write_bytes(b"# Grid\nBody A\n")
    base = project.archive_dir
    moves = _clear_after_archive_child_discovery(project, monkeypatch, project.archive_existing)
    assert moves == [(project.task_path, base / "grid/task.md")]
    assert not base.exists()


def test_clear_state_during_first_move_rollback(tmp_path, monkeypatch):
    project = ProjectManager(tmp_path)
    project.task_path.write_bytes(b"# Grid\nBody A\n")
    rename = os.rename

    def lose_source(source, destination, *args, **kwargs):
        if Path(source) == project.task_path:
            project.task_path.unlink()
        return rename(source, destination, *args, **kwargs)

    def archive():
        with pytest.raises(FileNotFoundError):
            project.archive_existing()

    monkeypatch.setattr(os, "rename", lose_source)
    _clear_after_archive_child_discovery(project, monkeypatch, archive)
    assert not project.archive_dir.exists()


@pytest.mark.parametrize("rollback", [False, True])
def test_cleanup_and_reclaim_during_archive(tmp_path, monkeypatch, rollback):
    project = ProjectManager(tmp_path)
    base = project.archive_dir
    project.task_path.write_bytes(b"# Grid\nBody A\n")
    other = tmp_path / "other/task.md"
    other.parent.mkdir()
    other.write_bytes(b"# Grid\nBody B\n")
    ready = threading.Event()
    finished = threading.Event()
    writer = threading.current_thread()
    mkdir, flock = os.mkdir, fcntl.flock
    cleanup = []

    def lock(fd, operation):
        if operation == fcntl.LOCK_EX and threading.current_thread() is not writer:
            try:
                return flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                # Cleanup is excluded until the first writer finishes.
                ready.set()
        return flock(fd, operation)

    def reclaim():
        try:
            project.clear_state()
            return archive_artifacts(other.parent, ["task.md"], base)
        finally:
            ready.set()

    def create(path, *args, **kwargs):
        result = mkdir(path, *args, **kwargs)
        if Path(path) == base / "grid":
            if threading.current_thread() is writer:
                if rollback:
                    project.task_path.unlink()
                cleanup.append(pool.submit(reclaim))
                ready.wait()
            elif rollback:
                # Leave the replacement empty until the first writer rolls back.
                ready.set()
                finished.wait()
        return result

    monkeypatch.setattr(fcntl, "flock", lock)
    monkeypatch.setattr(os, "mkdir", create)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            if rollback:
                with pytest.raises(FileNotFoundError):
                    project.archive_existing()
            else:
                assert project.archive_existing() == [(project.task_path, base / "grid/task.md")]
        finally:
            finished.set()
        assert cleanup[0].result() == (base / "grid", [(other, base / "grid/task.md")])
    assert not other.exists()
    assert _snapshot(base) == {Path("grid"): None, Path("grid/task.md"): b"# Grid\nBody B\n"}


def test_standalone_move_cannot_follow_reclaimed_name(tmp_path, monkeypatch):
    base = tmp_path / "archive"
    source = tmp_path / "task.md"
    source.write_bytes(b"# Grid\nBody A\n")
    other = tmp_path / "other/task.md"
    other.parent.mkdir()
    other.write_bytes(b"# Grid\nBody B\n")
    rename = os.rename

    def move(path, destination, *args, **kwargs):
        if Path(path) == source:
            (base / "grid").rmdir()
            assert archive_artifacts(other.parent, ["task.md"], base) == (
                base / "grid", [(other, base / "grid/task.md")],
            )
        return rename(path, destination, *args, **kwargs)

    monkeypatch.setattr(os, "rename", move)
    with pytest.raises(FileNotFoundError):
        archive_artifacts(tmp_path, ["task.md"], base)
    assert source.read_bytes() == b"# Grid\nBody A\n"
    assert not other.exists()
    assert _snapshot(base) == {Path("grid"): None, Path("grid/task.md"): b"# Grid\nBody B\n"}


_STALE = ("dispatch", "daemon.pid", "shutdown")
_COMPONENTS = ("alpha", "beta")


def _clean(project, action, capsys):
    capsys.readouterr()
    cmd_clean(argparse.Namespace(
        project_dir=str(project.project_dir), clean_all=False,
        stale=action == "stale", attempts=action == "attempts",
    ))
    return capsys.readouterr().out.splitlines()


def _check_reads(project, sessions, capsys):
    root = project.project_dir
    before = _snapshot(root)
    base = project.archive_dir
    listed = list_archived_sessions(base)
    assert [s["slug"] for s in listed] == list(reversed(sessions))
    for item in listed:
        slug = item["slug"]
        files = sessions[slug]
        assert item["path"] == base / slug
        assert sorted(item["files"]) == sorted(files)
        assert load_archived_artifacts(base, slug) == {
            name: data.decode() for name, data in files.items()
        }
    latest = sessions[next(reversed(sessions))] if sessions else {}
    assert project.load_previous_context() == {name: data.decode() for name, data in latest.items()}
    assert compute_artifact_manifest(project) == {
        str(path): hashlib.sha256(data).hexdigest()
        for path, data in before.items() if data is not None and not path.name.startswith(".")
    }
    preview = _clean(project, "preview", capsys)
    sizes = {
        path.relative_to(".pact"): len(data)
        for path, data in before.items() if data is not None and path.parts[0] == ".pact"
    }
    assert [line for line in preview if line.startswith("  ")] == [
        f"  {path} ({sizes[path]:,} bytes)" for path in sorted(sizes)
    ]
    assert [line for line in preview if line.startswith("Total:")] == [
        f"Total: {sum(sizes.values()):,} bytes"
    ]
    assert _snapshot(root) == before


def _seed_cleanup_files(project):
    for name in _STALE:
        (project.project_dir / ".pact" / name).write_bytes(name.encode())
    for component in _COMPONENTS:
        attempt = project.attempt_dir(component, "run")
        (attempt / "result").write_bytes(component.encode())
        (attempt.parent.parent / "keep").write_bytes(b"keep")


def _check_cleanup(project, action, capsys):
    before = _snapshot(project.project_dir)
    if action == "stale":
        targets = [Path(".pact") / name for name in _STALE]
    else:
        targets = [Path(".pact/implementations") / name / "attempts" for name in _COMPONENTS]
    _clean(project, action, capsys)
    assert _snapshot(project.project_dir) == {
        path: data for path, data in before.items()
        if not any(path.is_relative_to(target) for target in targets)
    }


@pytest.mark.parametrize("seed", range(10))
def test_artifact_sequences(tmp_path, seed, capsys):
    rng = random.Random(seed)
    project = ProjectManager(tmp_path)
    base = project.archive_dir
    keep = tmp_path / ".pact/notes/attempts/keep"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"unrelated" * 150)
    (tmp_path / ".pact/.hidden").write_bytes(b"hidden")
    (tmp_path / "unrelated").write_bytes(b"")
    _seed_cleanup_files(project)
    sources = {}
    sessions = {}
    actions = ["write", "archive", "write", "archive"] + rng.choices(
        ["archive", "write", "delete", "read", "stale", "attempts"],
        weights=[5, 6, 2, 3, 2, 2], k=46,
    )
    assert set(actions) == {"archive", "write", "delete", "read", "stale", "attempts"}
    for step, action in enumerate(actions):
        if action == "write":
            title = "Grid" if step < 4 else rng.choice(["Grid", "River", "Cloud"])
            sources["task.md"] = f"# {title}\nBody {seed} {step} π\n".encode()
            project.task_path.write_bytes(sources["task.md"])
            if rng.randrange(2):
                sources["sops.md"] = f"Notes {step}\n".encode()
                project.sops_path.write_bytes(sources["sops.md"])
            _seed_cleanup_files(project)
        elif action == "delete":
            for name in list(sources):
                (tmp_path / name).unlink()
                del sources[name]
        elif action == "archive":
            expected = []
            if sources:
                title = sources["task.md"].splitlines()[0][2:].decode().lower()
                slug = title
                suffix = 2
                while slug in sessions:
                    slug = f"{title}-{suffix}"
                    suffix += 1
                sessions[slug] = sources.copy()
                expected = [(tmp_path / name, base / slug / name) for name in sources]
            assert project.archive_existing() == expected
            if expected:
                stamp = len(sessions)
                os.utime(expected[0][1].parent, (stamp, stamp))
            sources.clear()
        elif action in ("stale", "attempts"):
            _check_cleanup(project, action, capsys)
        else:
            assert action == "read"

        for path in (project.task_path, project.sops_path):
            if path.name in sources:
                assert path.read_bytes() == sources[path.name]
            else:
                assert not path.exists()
        expected_tree = {Path(slug): None for slug in sessions}
        for slug, files in sessions.items():
            for name, data in files.items():
                expected_tree[Path(slug) / name] = data
        assert _snapshot(base) == expected_tree
        _check_reads(project, sessions, capsys)
