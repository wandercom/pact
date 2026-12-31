"""Visible contract tests follow current audit paths across moves and retries."""

from __future__ import annotations

import argparse
import asyncio
import builtins
import io
import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

import pytest

from pact.project import ProjectManager
from pact.schemas import ContractTestSuite, TestCase
from pact.schemas_testgen import CodebaseAnalysis, SecurityAuditReport, TestGenPlan
from pact.sync import sync_visible_tests
from pact.test_gen import _write_output
from pact.test_harness import select_test_files


SOURCE = "contract_test.py"
META = "contract_test_suite.json"
LOCAL = b"def test_local(): pass\n"


def _project(tmp_path, language="python", generated=False, audit_dir=None):
    code = tmp_path / "code"
    audit = code / ".pact/test-gen" if generated else audit_dir or tmp_path / "audit"
    local = code / "tests/local/test_local.py"
    local.parent.mkdir(parents=True)
    local.write_bytes(LOCAL)
    (code / "pact.yaml").write_text(f"language: {language}\naudit_dir: {audit}\n")
    return ProjectManager(code, audit_dir=audit)


@pytest.fixture
def project(tmp_path):
    return _project(tmp_path)


def _save(project, cid, version=1):
    project.save_test_suite(ContractTestSuite(
        component_id=cid, contract_version=version,
        generated_code=f"def test_current(): assert {version} > 0\n",
    ))


def _hidden(project, cid):
    return project.save_goodhart_suite(ContractTestSuite(
        component_id=cid, contract_version=99,
        generated_code=f"def test_private_source_{cid}(): pass\n",
        test_cases=[TestCase(
            id="hidden", description=f"private_metadata_{cid}",
            function="sample", category="edge_case",
        )],
    )).parent


def _snapshot(root):
    return {
        p.relative_to(root): (
            p.readlink() if p.is_symlink() else p.read_bytes() if p.is_file() else None
        )
        for p in root.rglob("*")
    }


def _preserved(project, before):
    assert _snapshot(project.audit_root) == before
    assert (project.project_dir / "tests/local/test_local.py").read_bytes() == LOCAL
    for path in project.project_dir.rglob("*"):
        if project.audit_root in path.parents:
            continue
        assert not path.is_symlink()
        assert not path.name.lower().startswith("goodhart_test")
        if path.is_file():
            data = path.read_bytes()
            assert b"private_source_" not in data
            assert b"private_metadata_" not in data


def _copies(project, visible):
    for cid, names in visible.items():
        for name in names:
            original = project.audit_root / "tests" / cid / name
            assert (project.project_dir / "tests" / cid / name).read_bytes() == original.read_bytes()


def _sync(project, visible, *skipped):
    before = _snapshot(project.audit_root)
    result = sync_visible_tests(project)
    _preserved(project, before)
    _copies(project, visible)
    assert result == {**dict.fromkeys(visible, "synced"), **dict.fromkeys(skipped, "skipped")}


@pytest.mark.parametrize("name", ["goodhart", "parked"])
def test_moved_hidden_suite(project, name):
    _save(project, "one")
    _hidden(project, "one").rename(project.audit_root / "tests" / name)
    for _ in range(2):
        _sync(project, {"one": [SOURCE, META]}, name)


def _case_insensitive_lookup(monkeypatch, roots):
    """Keep real directory entries but resolve the Python filename like APFS."""
    def wrap(operation):
        def lookup(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                file = Path(path)
                if file.name.lower() == SOURCE and file.parent.parent in roots:
                    try:
                        for name in os.listdir(file.parent):
                            if name.lower() == SOURCE:
                                path = file.with_name(name)
                                break
                    except FileNotFoundError:
                        pass
            return operation(path, *args, **kwargs)
        return lookup

    for module, name in [(os, "stat"), (os, "lstat"), (io, "open"), (builtins, "open")]:
        monkeypatch.setattr(module, name, wrap(getattr(module, name)))
    for name in ("listxattr", "getxattr"):
        if hasattr(os, name):
            monkeypatch.setattr(os, name, wrap(getattr(os, name)))


def test_writer_updates_case_variant_across_rename(project, monkeypatch):
    root = project.audit_root / "tests"
    _save(project, "one")
    source = project.test_code_path("one")
    if not source.with_name("Contract_Test.py").exists():
        _case_insensitive_lookup(monkeypatch, {root, project.project_dir / "tests"})

    def check(cid, version, *skipped):
        _sync(project, {cid: [SOURCE, META]}, *skipped)
        selected = select_test_files(cid, project.project_dir)
        assert selected == [project.dev_test_code_path(cid)]
        assert selected[0].read_text() == f"def test_current(): assert {version} > 0\n"
        assert json.loads(selected[0].with_name(META).read_text())["contract_version"] == version

    check("one", 1)
    source.rename(source.with_name("Contract_Test.py"))
    _save(project, "one", 2)
    assert {p.name for p in source.parent.iterdir()} == {"Contract_Test.py", META}
    _hidden(project, "one").rename(root / "parked")
    for _ in range(2):
        check("one", 2, "parked")
    (root / "one").rename(root / "two")
    _save(project, "two", 3)
    for _ in range(2):
        check("two", 3, "parked")


def test_goodhart_is_a_component_even_when_empty(project):
    root = project.audit_root / "tests"
    _save(project, "goodhart")
    _hidden(project, "goodhart")
    _hidden(project, "other").rename(root / "overflow")
    _sync(project, {"goodhart": [SOURCE, META]}, "other", "overflow")
    for name in [SOURCE, META]:
        (root / "goodhart" / name).unlink()
    for _ in range(2):
        _sync(project, {}, "goodhart", "other", "overflow")


@pytest.mark.parametrize("length,long_audit", [(512, False), (1020, False), (1020, True)])
def test_rust_sync_near_path_limit(tmp_path, length, long_audit):
    root = tmp_path
    remaining = length - len(os.fsencode(root / "code/tests/one/contract_test.rs"))
    while remaining > 200:
        root = root / ("a" * 149)
        remaining -= 150
    root = root / ("b" * (remaining - 1))
    project = _project(root, "rust", audit_dir=None if long_audit else tmp_path / "audit")
    source = project.audit_root / "tests/one/contract_test.rs"
    source.parent.mkdir(parents=True)
    data = b"#[test]\nfn one() {}\n"
    source.write_bytes(data)
    target = project.project_dir / "tests/one/contract_test.rs"
    assert len(os.fsencode(target)) == length

    copy = shutil.copy2

    def limited_copy(src, dst):
        # Exercise the macOS path limit on hosts with a larger PATH_MAX.
        assert len(os.fsencode(dst)) < 1024
        return copy(src, dst)

    with patch.object(shutil, "copy2", limited_copy):
        for _ in range(2):
            _sync(project, {"one": ["contract_test.rs"]})
            selected = select_test_files("one", project.project_dir, language="rust")
            assert [path.read_bytes() for path in selected] == [data]


def test_rust_source_only_after_rename(tmp_path):
    project = _project(tmp_path, "rust")
    root = project.audit_root / "tests"
    (root / "one").mkdir(parents=True)
    (root / "one/contract_test.rs").write_bytes(b"#[test]\r\nfn one() {}\r\n")
    (root / "one").rename(root / "two")
    _hidden(project, "other").rename(root / "parked")
    for _ in range(2):
        _sync(project, {"two": ["contract_test.rs"]}, "other", "parked")
        assert select_test_files("two", project.project_dir, language="rust") == [
            project.project_dir / "tests/two/contract_test.rs",
        ]


@pytest.mark.parametrize("source,metadata", [
    ("contract_test.ts", "test_suite.json"),
    ("contract_test.test.ts", META),
])
def test_typescript_sync_command(tmp_path, capsys, source, metadata):
    from pact.cli import cmd_sync

    project = _project(tmp_path, "typescript", generated=True)
    suite = ContractTestSuite(
        component_id="one", contract_version=1, test_language="typescript",
        generated_code="test('sample', () => expect(1).toBe(1));\n",
    )
    if source == "contract_test.ts":
        _write_output(
            project.audit_root, CodebaseAnalysis(root_path=str(project.project_dir), language="typescript"),
            TestGenPlan(), SecurityAuditReport(), {}, {"one": suite},
        )
    else:
        project.save_test_suite(suite)
    root = project.audit_root / "tests"
    _hidden(project, "one").rename(root / "parked")
    (root / "one").rename(root / "two")
    before = _snapshot(project.audit_root)
    for _ in range(2):
        asyncio.run(cmd_sync(argparse.Namespace(project_dir=str(project.project_dir))))
        output = capsys.readouterr().out
        assert [line.strip() for line in output.splitlines() if line.strip()] == [
            "parked: skipped", "two: synced", "Synced 1 component(s)",
        ]
        _copies(project, {"two": [source, metadata]})
        _preserved(project, before)


def test_metadata_restored_until_removed(project):
    root = project.audit_root / "tests"
    _save(project, "one")
    _hidden(project, "one").rename(root / "parked")
    for _ in range(2):
        _sync(project, {"one": [SOURCE, META]}, "parked")
    two = (root / "one").rename(root / "two")
    for _ in range(2):
        _sync(project, {"two": [SOURCE, META]}, "parked")
    (two / SOURCE).unlink()
    for _ in range(2):
        _sync(project, {"two": [META]}, "parked")
    (project.project_dir / "tests/two" / META).unlink()
    for _ in range(2):
        _sync(project, {"two": [META]}, "parked")
    (two / META).unlink()
    for _ in range(2):
        _sync(project, {}, "two", "parked")
    two.rmdir()
    for _ in range(2):
        _sync(project, {}, "parked")


@pytest.mark.parametrize("name", [SOURCE, META])
def test_visible_path_linked_to_hidden_file(project, name):
    hidden = _hidden(project, "one")
    target = "goodhart_test.py" if name == SOURCE else "goodhart_test_suite.json"
    (hidden.parent / name).symlink_to(hidden / target)
    _sync(project, {}, "one")


def test_writer_updates_shared_visible_source(project):
    visible = {"one": [SOURCE, META], "two": [SOURCE, META]}

    def save(version):
        for cid in visible:
            project.save_test_suite(ContractTestSuite(
                component_id=cid, contract_version=version,
                generated_code=f"def test_sample(): assert {version} > 0\n",
            ))

    save(1)
    _sync(project, visible)
    second = project.test_code_path("two")
    second.unlink()
    second.hardlink_to(project.test_code_path("one"))
    save(2)
    for _ in range(2):
        _sync(project, visible)
        for cid in visible:
            selected = select_test_files(cid, project.project_dir)
            assert selected == [project.dev_test_code_path(cid)]
            assert selected[0].read_text() == "def test_sample(): assert 2 > 0\n"
            assert json.loads(selected[0].with_name(META).read_text())["contract_version"] == 2


def test_shared_visible_paths_with_hidden_link(project):
    hidden = _hidden(project, "one")
    for cid in ("one", "two"):
        folder = project.audit_root / "tests" / cid
        folder.mkdir(exist_ok=True)
        (folder / SOURCE).hardlink_to(hidden / "goodhart_test.py")
    _sync(project, {}, "one", "two")


def test_hard_linked_hidden_suite(project):
    hidden = _hidden(project, "one")
    (hidden.parent / SOURCE).hardlink_to(hidden / "goodhart_test.py")
    (hidden.parent / META).hardlink_to(hidden / "goodhart_test_suite.json")
    _save(project, "control")
    _sync(project, {"control": [SOURCE, META]}, "one")


def test_linked_component_cannot_expose_hidden_content(project):
    hidden = _hidden(project, "one")
    (hidden / "goodhart_test.py").rename(hidden / SOURCE)
    (hidden.parent.parent / "alias").symlink_to(hidden, target_is_directory=True)
    before = _snapshot(project.audit_root)
    result = sync_visible_tests(project)
    _preserved(project, before)
    assert result.get("alias") != "synced"
    assert not (project.project_dir / "tests/alias" / SOURCE).exists()


def test_ignore_unrelated_and_nested_files_in_visible_component(project):
    _save(project, "one")
    folder = project.test_code_path("one").parent
    (folder / "notes.json").write_text("{}")
    (folder / "contract_test.py.bak").write_text("backup")
    (folder / "archive").mkdir()
    (folder / "archive" / SOURCE).write_text("old")
    _sync(project, {"one": [SOURCE, META]})
    assert {p.name for p in project.dev_test_code_path("one").parent.iterdir()} == {SOURCE, META}


def _overlap(project, expected):
    before = _snapshot(project.audit_root)
    overlapped = Event()
    transfers = Barrier(2, action=overlapped.set)
    copy = shutil.copy2

    def hold_copy(src, dst, *args, **kwargs):
        result = copy(src, dst, *args, **kwargs)
        if Path(src).name == SOURCE:
            transfers.wait()
        return result

    def run():
        try:
            return sync_visible_tests(project)
        finally:
            if not overlapped.is_set():
                transfers.abort()

    with patch.object(shutil, "copy2", hold_copy), ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(run) for _ in range(2)]
    assert overlapped.is_set()
    _preserved(project, before)
    _copies(project, expected)
    for call in calls:
        assert call.result() == {cid: "synced" for cid in expected} | {"parked": "skipped"}


def _interrupt(project, cid):
    before = _snapshot(project.audit_root)
    copy = shutil.copy2
    local = project.dev_test_code_path(cid).parent

    def partial_copy(src, dst, *args, **kwargs):
        Path(dst).write_bytes(Path(src).read_bytes()[:1])
        assert not (local / Path(src).name).exists()
        raise InterruptedError("interrupted during visible copy")

    with patch.object(shutil, "copy2", partial_copy), pytest.raises(
        InterruptedError, match="interrupted during visible copy",
    ):
        sync_visible_tests(project)
    _preserved(project, before)
    assert not any(local.rglob("*"))

    def interrupt(src, dst, *args, **kwargs):
        result = copy(src, dst, *args, **kwargs)
        if Path(src).parent.name == cid and Path(src).name in (SOURCE, META):
            assert Path(result).read_bytes() == Path(src).read_bytes()
            assert not list(local.rglob("*_test.py"))
            raise InterruptedError("interrupted after first visible copy")
        return result

    with patch.object(shutil, "copy2", interrupt), pytest.raises(
        InterruptedError, match="interrupted after first visible copy",
    ):
        sync_visible_tests(project)
    _preserved(project, before)
    # A staged copy may be cleaned up before any file becomes visible.
    copied = [p.name for p in local.glob("*") if p.is_file()]
    _copies(project, {cid: copied})


@pytest.mark.parametrize("seed", range(10))
def test_sync_trace(project, seed):
    rng = random.Random(seed)
    root = project.audit_root / "tests"
    cid = "one"
    parked = root / "parked"
    _save(project, cid)
    _hidden(project, cid).rename(parked)
    _sync(project, {cid: [SOURCE, META]}, "parked")

    actions = [
        "save", "rename", "delete_source", "delete_component", "archive",
        "restore", "park", "remove_local", "interrupt", "overlap",
    ]
    for block in range(5):
        rng.shuffle(actions)
        for index, action in enumerate(actions):
            version = 2 + block * len(actions) + index
            folder = root / cid
            local = project.project_dir / "tests" / cid
            if not folder.exists() or action in (
                "save", "delete_source", "archive", "interrupt", "overlap",
            ):
                _save(project, cid, version)
            if action == "rename":
                cid = f"renamed_{version}"
                folder = folder.rename(root / cid)
            elif action == "delete_source":
                (folder / SOURCE).unlink()
            elif action == "delete_component":
                shutil.rmtree(folder)
            elif action == "archive":
                archive = folder / "archive"
                archive.mkdir(exist_ok=True)
                for name in [SOURCE, META]:
                    (folder / name).replace(archive / name)
            elif action == "restore" and parked.exists():
                parked.rename(folder / "goodhart")
            elif action in ("park", "interrupt", "overlap") and not parked.exists():
                _hidden(project, cid).rename(parked)
            if action in ("remove_local", "interrupt", "overlap") and local.exists():
                shutil.rmtree(local)

            names = [name for name in [SOURCE, META] if (folder / name).is_file()]
            visible = {cid: names} if names else {}
            skipped = ["parked"] if parked.exists() else []
            if folder.exists() and not names:
                skipped.append(cid)
            if action == "interrupt":
                _interrupt(project, cid)
            elif action == "overlap":
                _overlap(project, visible)
            for _ in range(2):
                _sync(project, visible, *skipped)
                assert not (project.project_dir / "tests" / cid / "archive").exists()
