"""Successful moves must preserve every body, even when writers select the same slug."""

from argparse import Namespace
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from os import utime
from pathlib import Path
from random import Random
from threading import Barrier, Event, local
from unittest.mock import patch

from pact.archive import archive_artifacts, list_archived_sessions, load_archived_artifacts


def _snapshot(root):
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _check_sessions(base, expected):
    sessions = list_archived_sessions(base)
    assert len(sessions) == len(expected)
    assert {entry["path"] for entry in sessions} == set(expected)
    for entry in sessions:
        path = entry["path"]
        assert entry["slug"] == path.name
        assert sorted(entry["files"]) == sorted(expected[path])
        loaded = load_archived_artifacts(base, path.name)
        assert {name: text.encode() for name, text in loaded.items()} == expected[path]


def _clean(root, mode):
    from pact.cli import cmd_clean

    output = StringIO()
    with redirect_stdout(output):
        cmd_clean(Namespace(project_dir=root, clean_all=False,
                            stale=mode == "stale", attempts=mode == "attempts"))
    return output.getvalue().splitlines()


def _check_inventory(root, base, expected):
    from pact.project import ProjectManager
    from pact.sync import compute_artifact_manifest

    before = _snapshot(root)
    files = {path: data for path, data in before.items() if data is not None}
    _check_sessions(base, expected)
    assert compute_artifact_manifest(ProjectManager(root)) == {
        str(path): sha256(data).hexdigest()
        for path, data in files.items() if not path.name.startswith(".")
    }
    sizes = {
        path.relative_to(".pact"): len(data)
        for path, data in files.items() if path.parts[0] == ".pact"
    }
    preview = _clean(root, "preview")
    assert sorted(line for line in preview if line.startswith("  ")) == sorted(
        f"  {path} ({size:,} bytes)" for path, size in sizes.items()
    )
    assert f"Total: {sum(sizes.values()):,} bytes" in preview
    assert _snapshot(root) == before
    return before


def pytest_generate_tests(metafunc):
    if "seed" in metafunc.fixturenames:
        metafunc.parametrize("seed", range(10))


def test_artifact_sequence(tmp_path, seed):
    rng = Random(seed)
    base = tmp_path / ".pact/archive"
    base.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    expected = {}
    stale = [Path(".pact") / name for name in ("dispatch", "daemon.pid", "shutdown")]
    attempts = [Path(".pact/implementations") / cid / "attempts" for cid in ("a", "b")]
    for name in (
        ".hidden", "dispatch", ".pact/implementations/a/keep", ".pact/keep",
        ".pact/notes/attempts/keep",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")

    actions = rng.choices(
        ["archive", "write", "delete", "stale", "attempts", "read"],
        weights=[4, 5, 2, 2, 2, 1], k=50,
    )
    for step, action in enumerate(actions):
        body = f"# Grid\n{seed}-{step} café\n".encode()
        if action == "archive":
            (work / "task.md").write_bytes(body)
            names = ["task.md", "design.md"]
            originals = {n: (work / n).read_bytes() for n in names if (work / n).exists()}
            session, moves = archive_artifacts(work, names, base)
            assert session is not None and session.parent == base and session not in expected
            assert sorted(moves) == sorted((work / n, session / n) for n in originals)
            for source, dest in moves:
                assert not source.exists()
                assert dest.read_bytes() == originals[source.name]
            expected[session] = originals
        elif action in ("write", "delete"):
            target = tmp_path / rng.choice([
                *stale, *(p / "nested/result" for p in attempts),
                Path("work/design.md"), Path(".pact/.note"),
            ])
            if action == "write":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
            else:
                target.unlink(missing_ok=True)
        elif action in ("stale", "attempts"):
            paths = stale if action == "stale" else [p / "nested/result" for p in attempts]
            for path in paths:
                (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / path).write_bytes(body)
        else:
            before = _snapshot(tmp_path)
            assert load_archived_artifacts(base, "absent") == {}
            assert _snapshot(tmp_path) == before
        before = _check_inventory(tmp_path, base, expected)
        # Alternate scopes so the other class of artifacts must survive.
        mode, targets = ("stale", stale) if step % 2 else ("attempts", attempts)
        _clean(tmp_path, mode)
        assert _snapshot(tmp_path) == {
            p: data for p, data in before.items()
            if not any(p.is_relative_to(target) for target in targets)
        }, (seed, step, action, mode)


def _archive_pair(tmp_path, second_heading):
    base = tmp_path / "archive"
    originals = {}
    for name, heading in (("a", "Grid"), ("b", second_heading)):
        source = tmp_path / name / "task.md"
        source.parent.mkdir()
        originals[source] = f"# {heading}\nBody {name}\n".encode()
        source.write_bytes(originals[source])

    barrier = Barrier(2, timeout=5)
    worker = local()
    mkdir = Path.mkdir

    def synchronized_mkdir(path, *args, **kwargs):
        # Only block the first attempt per writer so a collision retry can proceed.
        if path.parent == base and not getattr(worker, "waited", False):
            worker.waited = True
            barrier.wait()
        return mkdir(path, *args, **kwargs)

    with patch.object(Path, "mkdir", synchronized_mkdir), ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(archive_artifacts, source.parent, ["task.md"], base)
            for source in originals
        ]
        results = [future.result() for future in futures]
    return base, originals, results


def test_concurrent_distinct_slugs(tmp_path):
    base, originals, results = _archive_pair(tmp_path, "Cloud")
    assert [session for session, _ in results] == [base / "grid", base / "cloud"]
    assert [moves[0][1].read_bytes() for _, moves in results] == list(originals.values())


def test_concurrent_slug_suffix(tmp_path):
    base, _, results = _archive_pair(tmp_path, "Grid")
    assert {session for session, _ in results} == {base / "grid", base / "grid-2"}


def test_concurrent_same_heading(tmp_path):
    base, originals, results = _archive_pair(tmp_path, "Grid")

    destinations = []
    for source, (session, moves) in zip(originals, results, strict=True):
        assert session is not None and session.parent == base
        assert moves == [(source, session / "task.md")]
        assert not source.exists()
        destinations.append(session / "task.md")

    saved = [dest.read_bytes() for dest in destinations]
    assert len(set(destinations)) == 2, (destinations, saved, originals)
    assert saved == list(originals.values())
    _check_sessions(base, {
        dest.parent: {"task.md": body}
        for dest, body in zip(destinations, originals.values(), strict=True)
    })


def test_partial_archive_preserves_moved_file(tmp_path):
    base = tmp_path / ".pact/archive"
    body = b"# Shared\nBody A\n"
    (tmp_path / "task.md").write_bytes(body)
    try:
        archive_artifacts(tmp_path, ["task.md", "task.md"], base)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("The second move should fail")
    _check_sessions(base, {base / "shared": {"task.md": body}})


def test_concurrent_same_source(tmp_path):
    base = tmp_path / ".pact/archive"
    source = tmp_path / "task.md"
    body = "# Shared\nBody A\n"
    source.write_text(body)
    args = (tmp_path, ["task.md"], base, ["task.md", "pact.yaml"])
    barrier = Barrier(2, timeout=5)
    finished = Event()
    worker = local()
    mkdir = Path.mkdir

    def synchronized_mkdir(path, *args, **kwargs):
        if path == base / "shared":
            barrier.wait()
            if getattr(worker, "second", False):
                assert finished.wait(timeout=5)
        return mkdir(path, *args, **kwargs)

    def second_writer():
        worker.second = True
        return archive_artifacts(*args)

    with patch.object(Path, "mkdir", synchronized_mkdir), ThreadPoolExecutor(1) as pool:
        second = pool.submit(second_writer)
        try:
            session, moves = archive_artifacts(*args)
        finally:
            finished.set()
        assert isinstance(second.exception(), FileNotFoundError)

    assert session == base / "shared"
    assert moves == [(source, session / "task.md")]
    assert archive_artifacts(*args) == (None, [])
    _check_sessions(base, {session: {"task.md": body.encode()}})
    assert load_archived_artifacts(base) == {"task.md": body}


def test_archive_after_parent_cleanup(tmp_path):
    base = tmp_path / ".pact/archive"
    body = b"# Shared\nBody A\n"
    (tmp_path / "task.md").write_bytes(body)
    mkdir = Path.mkdir

    cleaned = False

    def cleanup_before_claim(path, *args, **kwargs):
        nonlocal cleaned
        if path == base / "shared" and not cleaned:
            base.rmdir()
            cleaned = True
        return mkdir(path, *args, **kwargs)

    with patch.object(Path, "mkdir", cleanup_before_claim):
        archive_artifacts(tmp_path, ["task.md"], base)
    assert cleaned
    _check_sessions(base, {base / "shared": {"task.md": body}})


def test_load_during_failed_archive_cleanup(tmp_path):
    base = tmp_path / ".pact/archive"
    body = "# Shared\nBody A\n"
    (tmp_path / "task.md").write_text(body)
    args = (tmp_path, ["task.md"], base, ["task.md", "pact.yaml"])
    barrier = Barrier(2, timeout=5)
    resume = Event()
    rename = Path.rename
    iterdir = Path.iterdir

    def synchronized_rename(path, dest):
        barrier.wait()
        if dest.parent == base / "shared-2":
            assert resume.wait(timeout=5)
        return rename(path, dest)

    def finish_after_enumeration(path):
        yield from iterdir(path)
        if path == base:
            assert (base / "shared-2").is_dir()
            resume.set()
            assert isinstance(loser.exception(timeout=5), FileNotFoundError)

    with patch.object(Path, "rename", synchronized_rename), ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(archive_artifacts, *args) for _ in range(2)]
        try:
            done, pending = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
            assert done.pop().result()[0] == base / "shared"
            loser = pending.pop()
            with patch.object(Path, "iterdir", finish_after_enumeration):
                assert load_archived_artifacts(base) == {"task.md": body}
        finally:
            resume.set()


def test_load_explicit_slug_during_failed_claim_removal(tmp_path):
    base = tmp_path / ".pact/archive"
    claim = base / "shared-2"
    claim.mkdir(parents=True)
    body = "# Shared\nBody A\n"
    (tmp_path / "task.md").write_text(body)
    archive_artifacts(tmp_path, ["task.md"], base)
    iterdir = Path.iterdir

    def remove_before_enumeration(path):
        if path == claim:
            path.rmdir()
        return iterdir(path)

    with patch.object(Path, "iterdir", remove_before_enumeration):
        assert load_archived_artifacts(base, "shared-2") == {}
        assert not claim.exists()
        assert load_archived_artifacts(base, "shared") == {"task.md": body}


def test_load_completed_suffix(tmp_path):
    base = tmp_path / ".pact/archive"
    for body in ("# Shared\nBody A\n", "# Shared\nBody B\n"):
        (tmp_path / "task.md").write_text(body)
        archive_artifacts(tmp_path, ["task.md"], base, ["task.md", "pact.yaml"])
    assert load_archived_artifacts(base, "shared-2") == {"task.md": "# Shared\nBody B\n"}


def test_load_latest_before_failed_claim_removal(tmp_path):
    base = tmp_path / ".pact/archive"
    body = "# Shared\nBody A\n"
    (tmp_path / "task.md").write_text(body)
    args = (tmp_path, ["task.md"], base, ["task.md", "pact.yaml"])
    ready = Event()
    finished = Event()
    claimed = Event()
    resume = Event()
    mkdir = Path.mkdir
    rename = Path.rename

    def pause_before_claim(path, *args, **kwargs):
        if path == base / "shared" and not ready.is_set():
            ready.set()
            assert finished.wait(timeout=5)
        return mkdir(path, *args, **kwargs)

    def pause_before_move(path, dest):
        if dest.parent == base / "shared-2":
            claimed.set()
            assert resume.wait(timeout=5)
        return rename(path, dest)

    def finish_after_selection(parent):
        sessions = list_archived_sessions(parent)
        resume.set()
        assert isinstance(loser.exception(timeout=5), FileNotFoundError)
        return sessions

    with (
        patch.object(Path, "mkdir", pause_before_claim),
        patch.object(Path, "rename", pause_before_move),
        ThreadPoolExecutor(1) as pool,
    ):
        loser = pool.submit(archive_artifacts, *args)
        try:
            assert ready.wait(timeout=5)
            assert archive_artifacts(*args)[0] == base / "shared"
            utime(base / "shared", (1, 1))
            finished.set()
            assert claimed.wait(timeout=5)
            with patch("pact.archive.list_archived_sessions", finish_after_selection):
                assert load_archived_artifacts(base) == {"task.md": body}
        finally:
            finished.set()
            resume.set()


def test_load_latest_completed_suffix(tmp_path):
    base = tmp_path / ".pact/archive"
    for body in ("# Shared\nBody A\n", "# Shared\nBody B\n"):
        (tmp_path / "task.md").write_text(body)
        archive_artifacts(tmp_path, ["task.md"], base, ["task.md", "pact.yaml"])
    utime(base / "shared", (1, 1))
    assert load_archived_artifacts(base) == {"task.md": "# Shared\nBody B\n"}
