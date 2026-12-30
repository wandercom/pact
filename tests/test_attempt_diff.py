"""Compare current and saved attempts against an independent model of their files."""

from __future__ import annotations

import argparse
import os
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from itertools import count
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import pytest

from pact.cli import cmd_diff
from pact.project import ProjectManager

COMPONENT = "unit"
PATHS = ("a.py", "b.py", "lib/a.py", "lib/b.py", "new name.py")
WEIGHTS = {
    "write": 16,
    "save": 14,
    "rename": 14,
    "delete": 13,
    "promote": 8,
    "archive": 9,
    "interrupt": 5,
    "unknown": 5,
    "repeat": 6,
    "parallel_read": 5,
    "parallel_save": 5,
}
Action = tuple[str, int, int]


def generate(seed: int) -> list[Action]:
    rng = random.Random(seed)
    return [
        (rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0], i, rng.randrange(10000))
        for i in range(50)
    ]


def compare(root: Path, component: str = COMPONENT) -> str:
    with redirect_stdout(StringIO()) as output:
        cmd_diff(argparse.Namespace(project_dir=str(root), component_id=component))
    return output.getvalue()


def expected(trees: dict[str, dict[str, str]], metadata: dict) -> str:
    """Independent oracle for single-line files, including empty files."""
    sources = {}
    for key in ["current", *sorted(metadata)]:
        if trees[key]:
            kind = metadata.get(key, {}).get("type", "competitive")
            label = key if key == "current" else f"{key} ({kind})"
            sources[label] = trees[key]
    if not sources:
        if metadata:
            return "No implementation sources found.\n"
        return f"No implementations found for component: {COMPONENT}\n"
    if len(sources) == 1:
        label = next(iter(sources))
        return f"Only one implementation found: {label}\n" + "".join(
            f"  {name}\n" for name in sorted(sources[label], key=Path)
        )

    left, right = list(sources)[:2]
    a, b = sources[left], sources[right]
    lines = [f"Available implementations for {COMPONENT}:"]
    lines.extend(f"  [{i}] {label}" for i, label in enumerate(sources))
    lines.extend(["", f"Diff: {left} vs {right}", "=" * 60])
    for name in sorted(a.keys() | b.keys(), key=Path):
        if name not in b:
            lines.extend(["", f"--- {name} (only in {left})"])
        elif name not in a:
            lines.extend(["", f"+++ {name} (only in {right})"])
        elif a[name] != b[name]:
            old, new = a[name], b[name]
            lines.extend(["", f"--- {left}/{name}", f"+++ {right}/{name}"])
            lines.append(f"@@ -{'1' if old else '0,0'} +{'1' if new else '0,0'} @@")
            if old:
                lines.append("-" + old.rstrip("\n"))
            if new:
                lines.append("+" + new.rstrip("\n"))
    return "\n".join(lines) + "\n"


class Model:
    def __init__(self, root: Path):
        self.root = root
        self.project = ProjectManager(root)
        self.project.init()
        self.trees = {"current": {}}
        self.metadata = {}
        self.attempts = root / ".pact" / "implementations" / COMPONENT / "attempts"

    def source(self, key):
        if key == "current":
            return self.root / "src" / COMPONENT
        return self.attempts / key / "src"

    def step(self, action: Action, pool: ThreadPoolExecutor):
        op, number, token = action
        project = self.project
        name = PATHS[token % len(PATHS)]
        content = ("x = 1\n", "x = 2\n", "", "x = 3\n")[token // len(PATHS) % 4]
        key = f"attempt_{number:02}"
        current = self.trees["current"]
        output = None
        listing = None

        def save(target):
            src = project.attempt_src_dir(COMPONENT, target)
            path = src / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(content)
            if op != "interrupt":
                project.save_attempt_metadata(COMPONENT, target, self.metadata[target])

        if op == "write":
            path = project.impl_src_dir(COMPONENT) / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(content)
            current[name] = content
        elif op in ("save", "interrupt", "parallel_save"):
            targets = [key, key + "_b"] if op == "parallel_save" else [key]
            for target in targets:
                self.trees[target] = {name: content}
                self.metadata[target] = {} if op == "interrupt" else {
                    "type": "competitive", "files": [name],
                }
            if len(targets) == 2:
                list(pool.map(save, targets))
            else:
                save(key)
        elif op in ("rename", "delete"):
            files = [(k, f) for k, tree in self.trees.items() for f in tree]
            if files:
                target, old = files[token % len(files)]
                path = self.source(target) / old
                if op == "rename":
                    dest = name
                    if old == dest:
                        dest = str(Path(old).with_name("moved.py"))
                    new_path = self.source(target) / dest
                    new_path.parent.mkdir(exist_ok=True)
                    path.replace(new_path)
                    self.trees[target][dest] = self.trees[target].pop(old)
                else:
                    path.unlink()
                    del self.trees[target][old]
        elif op == "promote" and self.metadata:
            target = sorted(self.metadata)[token % len(self.metadata)]
            project.promote_attempt(COMPONENT, target)
            self.trees["current"] = self.trees[target].copy()
        elif op == "archive":
            archive = project.archive_current_impl(COMPONENT, "rebuild")
            if not current:
                assert archive is None, ("empty archive", archive)
            else:
                assert archive and archive.startswith("archived_")
                assert archive not in self.metadata, ("reused archive", archive)
                self.trees[archive] = current.copy()
                self.metadata[archive] = {"type": "archived", "reason": "rebuild"}
                current.clear()
        elif op == "unknown":
            assert compare(self.root, "absent") == "No implementations found for component: absent\n"
        elif op == "repeat":
            output = compare(self.root)
            assert compare(self.root) == output
        elif op == "parallel_read":
            pending = pool.submit(project.list_attempts, COMPONENT)
            output = compare(self.root)
            listing = pending.result()

        if output is None:
            output = compare(self.root)
        if listing is None:
            listing = project.list_attempts(COMPONENT)
        assert [a["attempt_id"] for a in listing] == sorted(self.metadata)
        for row in listing:
            target = row["attempt_id"]
            assert Path(row["path"]) == self.attempts / target
            assert self.metadata[target].items() <= row.items()
        for target, tree in self.trees.items():
            src = self.source(target)
            actual = {
                str(p.relative_to(src)): p.read_bytes()
                for p in src.rglob("*") if p.is_file()
            }
            assert actual == {p: data.encode() for p, data in tree.items()}, (target, actual, tree)
        assert output == expected(self.trees, self.metadata)


@pytest.fixture
def same_second():
    # Keep distinct instants so IDs with subsecond precision work too.
    start = datetime(2025, 1, 2, 3, 4, 5)
    ticks = count()
    with patch("pact.project.datetime", wraps=datetime) as clock:
        clock.now.side_effect = lambda: start + timedelta(microseconds=next(ticks))
        yield


def replay(root: Path, actions: list[Action], pool: ThreadPoolExecutor):
    model = Model(root)
    for action in actions:
        model.step(action, pool)


@pytest.mark.parametrize(("seed", "indices"), [
    pytest.param(0, (3, 14), id="rename-saved-file"),
    pytest.param(0, (3, 4, 6, 32), id="delete-one-current-file"),
    pytest.param(3, (21, 33), id="empty-current"),
    pytest.param(0, (45, 49), id="empty-attempt"),
    pytest.param(9, (8, 11), id="empty-attempt-beside-populated"),
    pytest.param(4, (31, 38, 40, 44), id="two-archives-same-second"),
])
def test_reduced_attempt_diff(tmp_path: Path, same_second, seed, indices):
    plan = generate(seed)
    actions = [plan[i] for i in indices]
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            replay(tmp_path, actions, pool)
        except Exception as exc:
            exc.add_note(f"seed={seed}, reduced actions={actions}")
            raise


def test_archive_ignores_empty_nested_directory(tmp_path: Path):
    project = ProjectManager(tmp_path)
    project.init()
    nested = project.impl_src_dir(COMPONENT) / "lib" / "inner"
    nested.mkdir(parents=True)
    assert project.archive_current_impl(COMPONENT, "rebuild") is None
    assert project.list_attempts(COMPONENT) == []


def failure_site(exc: Exception):
    """Keep reductions from substituting an unrelated failing check."""
    tb = exc.__traceback__
    assert tb is not None
    while tb.tb_next:
        tb = tb.tb_next
    return type(exc), tb.tb_frame.f_code, tb.tb_lineno


def reduce_actions(tmp_path, actions, error, pool):
    failure = failure_site(error)
    # Greedily remove chunks, finishing with individual actions.
    size = len(actions) // 2
    trial = count()
    while size:
        i = 0
        while i + size <= len(actions):
            candidate = actions[:i] + actions[i + size:]
            try:
                replay(tmp_path / str(next(trial)), candidate, pool)
            except Exception as exc:
                if failure_site(exc) == failure:
                    error = exc
                    actions = candidate
                    continue
            i += size
        size //= 2
    return actions, error


def test_seeded_attempt_diffs(tmp_path: Path, same_second):
    started = monotonic()
    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in range(10):
            root = tmp_path / str(seed)
            model = Model(root / "initial")
            history = []
            for action in generate(seed):
                history.append(action)
                try:
                    model.step(action, pool)
                except Exception as exc:
                    trial = root / str(action[1])
                    short, error = reduce_actions(trial, history, exc, pool)
                    failures.append(f"seed={seed}, reduced actions={short}: {error}")
                    history = []
                    model = Model(trial / "restart")
    elapsed = monotonic() - started
    assert not failures, "\n".join(failures)
    assert elapsed < 30, f"500 actions took {elapsed:.2f}s"


@pytest.mark.parametrize("readable", [True, False])
def test_diff_saved_directory_access(tmp_path: Path, readable: bool):
    model = Model(tmp_path)
    current = model.project.impl_src_dir(COMPONENT)
    saved = model.project.attempt_src_dir(COMPONENT, "attempt_1")
    (current / "a.py").write_text("live")
    (saved / "a.py").write_text("old")
    scandir = os.scandir

    def scan(path):
        if not readable and not isinstance(path, int) and Path(path) == saved:
            raise PermissionError("cannot list src")
        return scandir(path)

    with patch("os.scandir", scan):
        if readable:
            output = compare(tmp_path)
            assert "Diff: current vs attempt_1 (competitive)" in output
            assert "-live+old" in output
        else:
            with pytest.raises(PermissionError, match="cannot list src"):
                compare(tmp_path)


@pytest.mark.parametrize("remove", [False, True], ids=["kept", "removed"])
def test_diff_empty_directory_during_walk(tmp_path: Path, remove: bool):
    model = Model(tmp_path)
    current = model.project.impl_src_dir(COMPONENT)
    saved = model.project.attempt_src_dir(COMPONENT, "abcd1234")
    (current / "a.py").write_text("new\n")
    (saved / "a.py").write_text("old\n")
    lib = saved / "lib"
    lib.mkdir()
    (lib / "b.py").write_text("deleted\n")
    (lib / "b.py").unlink()
    scandir = os.scandir

    def scan(path):
        if remove and not isinstance(path, int) and Path(path) == lib:
            pool.submit(lib.rmdir).result()
        return scandir(path)

    with ThreadPoolExecutor(max_workers=1) as pool, patch("os.scandir", scan):
        output = compare(tmp_path)
    assert lib.exists() == (not remove)
    assert output == expected(
        {"current": {"a.py": "new\n"}, "abcd1234": {"a.py": "old\n"}},
        {"abcd1234": {}},
    )


def test_archive_linked_directory(tmp_path: Path):
    model = Model(tmp_path)
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "a.py").write_text("original")
    src = model.project.impl_src_dir(COMPONENT)
    (src / "lib").symlink_to(shared, target_is_directory=True)

    archive = model.project.archive_current_impl(COMPONENT, "rebuild")
    assert archive is not None
    (shared / "a.py").write_text("changed")
    assert (model.source(archive) / "lib" / "a.py").read_text() == "original"


def test_archive_unreadable_directory(tmp_path: Path):
    model = Model(tmp_path)
    nested = model.project.impl_src_dir(COMPONENT) / "lib"
    nested.mkdir()
    (nested / "a.py").write_text("original")
    scandir = os.scandir

    def scan(path):
        if not isinstance(path, int) and Path(path) == nested:
            raise PermissionError("unreadable directory")
        return scandir(path)

    with patch("os.scandir", scan), pytest.raises(OSError, match="unreadable directory"):
        model.project.archive_current_impl(COMPONENT, "rebuild")
    assert model.project.list_attempts(COMPONENT) == []
    assert (nested / "a.py").read_text() == "original"


def test_failed_retry_never_publishes_partial_archive(tmp_path: Path, same_second):
    model = Model(tmp_path)
    project = model.project
    src = project.impl_src_dir(COMPONENT)
    (src / "a.py").write_text("first")
    first = project.archive_current_impl(COMPONENT, "rebuild")
    assert first is not None
    before = project.list_attempts(COMPONENT)
    (src / "b.py").write_text("second")

    def fail_copy(source, destination, **kwargs):
        destination.mkdir()
        (destination / "b.py").write_text("partial")
        assert project.list_attempts(COMPONENT) == before
        raise OSError("copy failed")

    with patch("pact.project.shutil.copytree", fail_copy), pytest.raises(OSError, match="copy failed"):
        project.archive_current_impl(COMPONENT, "rebuild")
    assert project.list_attempts(COMPONENT) == before
    assert (model.source(first) / "a.py").read_text() == "first"
    assert (src / "b.py").read_text() == "second"


def test_reduction_reports_replayed_error(tmp_path: Path):
    actions = [("write", 0, 0), ("write", 1, 1)]

    def fail(root, sequence, pool):
        raise ValueError(PATHS[sequence[0][2]])

    with ThreadPoolExecutor(max_workers=2) as pool, patch(f"{__name__}.replay", fail):
        with pytest.raises(ValueError, match="a.py") as original:
            fail(tmp_path, actions, pool)
        short, error = reduce_actions(tmp_path, actions, original.value, pool)
    assert short == actions[1:]
    assert str(error) == "b.py"
