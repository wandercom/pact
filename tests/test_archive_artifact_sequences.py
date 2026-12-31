"""Deterministic archive interleavings and project artifact sequences."""

import argparse
import hashlib
import os
import random
from pathlib import Path

import pytest

import pact.archive as archive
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


def _observe_claim(patch, base, *, before=None, after=None, once=False):
    # Observe the operation that creates the public name, including on the
    # original implementation where mkdir itself created the session.
    owner, attr = (archive, "_claim_dir") if hasattr(archive, "_claim_dir") else (os, "mkdir")
    claim = getattr(owner, attr)

    def observe(path, *args, **kwargs):
        target = base / path if kwargs.get("dir_fd") is not None else Path(path)
        if target.parent != base:
            return claim(path, *args, **kwargs)
        if once:
            patch.setattr(owner, attr, claim)
        if before:
            before(target)
        result = claim(path, *args, **kwargs)
        if after:
            after(target)
        return result

    patch.setattr(owner, attr, observe)


def _race(tmp_path, monkeypatch, headings, expected, remove_parent=False, occupied=()):
    base = tmp_path / "archive"
    sources = [tmp_path / name for name in ("a", "b")]
    bodies = [f"# {title}\nBody {label}\n".encode() for title, label in zip(headings, "AB")]
    for source, body in zip(sources, bodies):
        source.mkdir()
        (source / "task.md").write_bytes(body)

    # Suspend A immediately before its first available claim. Run B through
    # the same boundary and let it finish before resuming A's system call.
    claims = []
    results = {}

    def interleave(candidate):
        if candidate.parent == base and candidate.name not in occupied and len(claims) < 2:
            claims.append(candidate.name)
            if len(claims) == 1:
                results[1] = archive_artifacts(sources[1], ["task.md"], base)
            elif remove_parent:
                base.rmdir()

    with monkeypatch.context() as patch:
        _observe_claim(patch, base, before=interleave)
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


def test_recycled_claim_keeps_both_writers(tmp_path, monkeypatch):
    base = tmp_path / ".pact" / "archive"
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "task.md").write_text(SHARED)
    body = "# Shared\nBody B\n"
    (other / "task.md").write_text(body)
    winner = []

    def recycle(path):
        if path == base / "shared":
            ProjectManager(tmp_path).clear_state()
            winner.append(archive_artifacts(other, ["task.md"], base))

    _observe_claim(monkeypatch, base, after=recycle, once=True)
    result = archive_artifacts(tmp_path, ["task.md"], base)
    first = base / "shared"
    second = base / "shared-2"
    assert winner == [(first, [(other / "task.md", first / "task.md")])]
    assert result == (second, [(tmp_path / "task.md", second / "task.md")])
    assert (first / "task.md").read_text() == body
    assert (second / "task.md").read_text() == SHARED


def test_lost_claim_does_not_adopt_an_empty_replacement(tmp_path, monkeypatch):
    base = tmp_path / "archive"
    shared = base / "shared"
    task = tmp_path / "task.md"
    task.write_text(SHARED)

    def recycle(path):
        if path == shared:
            shared.rmdir()
            base.rmdir()
            shared.mkdir(parents=True)
            task.unlink()

    _observe_claim(monkeypatch, base, after=recycle, once=True)
    with pytest.raises(FileNotFoundError):
        archive_artifacts(tmp_path, ["task.md"], base)
    assert _snapshot(base) == {Path("shared"): None}


@pytest.mark.parametrize("replace", [False, True])
def test_project_first_move_failure_with_intact_parent(tmp_path, monkeypatch, replace):
    project = ProjectManager(tmp_path)
    project.task_path.write_text(SHARED)
    base = project.archive_dir
    shared = base / "shared"
    claims = []

    def lose_source(path):
        if path == shared and not claims:
            claims.append(base.stat())
            if replace:
                shared.rmdir()
                shared.mkdir()
            project.task_path.unlink()

    _observe_claim(monkeypatch, base, after=lose_source, once=True)
    with pytest.raises(FileNotFoundError):
        project.archive_existing()
    assert len(claims) == 1
    assert os.path.samestat(claims[0], base.stat())
    assert _snapshot(base) == ({Path("shared"): None} if replace else {})


def test_writer_retries_instead_of_populating_replacement(tmp_path, monkeypatch):
    project = ProjectManager(tmp_path)
    project.task_path.write_text(SHARED)
    base = project.archive_dir

    def replace(path):
        assert path == base / "shared"
        path.rmdir()
        path.mkdir()

    _observe_claim(monkeypatch, base, after=replace, once=True)
    assert project.archive_existing() == [(project.task_path, base / "shared-2" / "task.md")]
    assert not project.task_path.exists()
    assert _snapshot(base) == {
        Path("shared"): None,
        Path("shared-2"): None,
        Path("shared-2/task.md"): SHARED.encode(),
    }


@pytest.mark.parametrize("kind", ["directory", "file", "link"])
def test_name_occupied_at_publication(tmp_path, monkeypatch, kind):
    base = tmp_path / "archive"
    task = tmp_path / "task.md"
    task.write_text(SHARED)
    shared = base / "shared"
    original = []

    def occupy(path):
        if path == shared and not original:
            if kind == "directory":
                path.mkdir()
            elif kind == "file":
                path.write_bytes(b"taken")
            else:
                path.symlink_to("missing")
            original.append(path.lstat())

    _observe_claim(monkeypatch, base, before=occupy, once=True)
    second = base / "shared-2"
    assert archive_artifacts(tmp_path, ["task.md"], base) == (second, [(task, second / "task.md")])
    assert set(base.iterdir()) == {shared, second}
    assert os.path.samestat(shared.lstat(), original[0])
    if kind == "directory":
        assert list(shared.iterdir()) == []
    elif kind == "file":
        assert shared.read_bytes() == b"taken"
    else:
        assert shared.readlink() == Path("missing")
    assert (second / "task.md").read_text() == SHARED


@pytest.mark.parametrize("replace", [False, True])
def test_publication_error_only_removes_own_directory(tmp_path, monkeypatch, replace):
    base = tmp_path / "archive"
    task = tmp_path / "task.md"
    task.write_text(SHARED)
    replacements = []

    def fail(parent_fd, source, dest):
        assert os.listdir(parent_fd) == [source]
        assert dest == "shared"
        if replace:
            path = base / source
            path.rmdir()
            path.mkdir()
            replacements.append(path)
        raise PermissionError("cannot publish")

    monkeypatch.setattr(archive, "_rename_exclusive", fail)
    with pytest.raises(PermissionError, match="cannot publish"):
        archive_artifacts(tmp_path, ["task.md"], base)
    assert list(base.iterdir()) == replacements
    assert task.read_text() == SHARED


def test_failed_move_preserves_replacement(tmp_path, monkeypatch):
    base = tmp_path / "archive"
    shared = base / "shared"
    task = tmp_path / "task.md"
    task.write_text(SHARED)

    def replace_claim(source, dest, *args, **kwargs):
        shared.rmdir()
        shared.mkdir()
        raise FileNotFoundError("lost source")

    monkeypatch.setattr(os, "rename", replace_claim)
    with pytest.raises(FileNotFoundError, match="lost source"):
        archive_artifacts(tmp_path, ["task.md"], base)
    assert _snapshot(base) == {Path("shared"): None}
    assert task.read_text() == SHARED


def test_parent_disappears_during_recovery(tmp_path, monkeypatch):
    base = tmp_path / "archive"
    (tmp_path / "task.md").write_text(SHARED)
    mkdir = os.mkdir
    events = []

    def remove_parent(path):
        if path == base / "shared" and not events:
            base.rmdir()
            events.append("removed")

    def race(path, *args, **kwargs):
        if path == base and events == ["removed"]:
            mkdir(base)
            try:
                mkdir(path, *args, **kwargs)
            finally:
                base.rmdir()
                events.append("recycled")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", race)
    _observe_claim(monkeypatch, base, before=remove_parent)
    archive_artifacts(tmp_path, ["task.md"], base)
    assert events == ["removed", "recycled"]
    assert (base / "shared" / "task.md").read_text() == SHARED


def test_parent_file_conflict(tmp_path):
    base = tmp_path / "archive"
    base.write_text("occupied")
    (tmp_path / "task.md").write_text(SHARED)
    with pytest.raises(FileExistsError):
        archive_artifacts(tmp_path, ["task.md"], base)
    assert base.read_text() == "occupied"


def test_inaccessible_link_keeps_latest_session(reserved_archive, monkeypatch):
    link = reserved_archive / "shared-2" / "task.md"
    link.symlink_to("private/brief.md")
    stat = os.stat

    def deny_target(path, *args, **kwargs):
        if path == link and kwargs.get("follow_symlinks", True):
            raise PermissionError(path)
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", deny_target)
    sessions = list_archived_sessions(reserved_archive)
    assert [s["slug"] for s in sessions] == ["shared-2", "shared"]
    assert sessions[0]["files"] == []
    assert load_archived_artifacts(reserved_archive) == {}
    assert load_archived_artifacts(reserved_archive, "shared-2") == {}
    assert link.is_symlink()


def test_manifest_uses_separate_audit_root(tmp_path):
    root = tmp_path / "project"
    audit = tmp_path / "audit"
    root.mkdir()
    (root / "task.md").write_bytes(b"project")
    (audit / "contracts").mkdir(parents=True)
    (audit / "contracts" / "task.md").write_bytes(b"audit")
    (audit / ".hidden").write_bytes(b"hidden")
    project = ProjectManager(root, audit_dir=audit)
    before = _snapshot(tmp_path)
    assert compute_artifact_manifest(project) == {
        "contracts/task.md": hashlib.sha256(b"audit").hexdigest(),
    }
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("replace", [False, True])
def test_failed_writer_only_removes_own_claim(tmp_path, monkeypatch, replace):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    base = tmp_path / "archive"
    shared = base / "shared"
    task = tmp_path / "task.md"
    task.write_text(SHARED)
    other = tmp_path / "other"
    other.mkdir()
    body = "# Shared\nBody B\n"
    (other / "task.md").write_text(body)
    claims = []
    ready = Event()
    resume = Event()

    def interleave(path):
        if path != shared:
            return
        if not claims:
            claims.append("A")
            if replace:
                shared.rmdir()
                future = pool.submit(archive_artifacts, other, ["task.md"], base)
                writers.append(future)
                future.add_done_callback(lambda _: ready.set())
                ready.wait()
            task.unlink()
        else:
            claims.append("B")
            ready.set()
            resume.wait()

    writers = []
    _observe_claim(monkeypatch, base, after=interleave)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with pytest.raises(FileNotFoundError):
                archive_artifacts(tmp_path, ["task.md"], base)
            assert _snapshot(base) == ({Path("shared"): None} if replace else {})
        finally:
            resume.set()
        if replace:
            assert writers[0].result() == (shared, [(other / "task.md", shared / "task.md")])
            assert (shared / "task.md").read_text() == body
            assert claims == ["A", "B"]
        else:
            assert claims == ["A"]


def test_concurrent_state_lock_creation_retries_claim(tmp_path, monkeypatch):
    project = ProjectManager(tmp_path)
    project.task_path.write_text(SHARED)
    base = project.archive_dir
    lock = base.parent / ".state.lock"
    original = os.open
    attempts = []

    def race(path, *args, **kwargs):
        if path == lock.name and kwargs.get("dir_fd") is not None:
            attempts.append(path)
            if len(attempts) == 1:
                # A concurrent creator won while this open reported ENOENT.
                lock.touch()
                raise FileNotFoundError(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", race)
    assert project.archive_existing() == [(project.task_path, base / "shared" / "task.md")]
    assert attempts == [lock.name, lock.name]
    assert _snapshot(base) == {
        Path("shared"): None,
        Path("shared/task.md"): SHARED.encode(),
    }


@pytest.mark.parametrize("fifo", [False, True])
def test_init_with_existing_state_lock(tmp_path, fifo):
    project = ProjectManager(tmp_path)
    lock = tmp_path / ".pact" / ".state.lock"
    lock.parent.mkdir()
    if fifo:
        os.mkfifo(lock)
    else:
        lock.touch()
    project.task_path.write_text("# Grid\nBody A\n")
    project.init()
    assert _snapshot(project.archive_dir) == {
        Path("grid"): None,
        Path("grid/task.md"): b"# Grid\nBody A\n",
    }
