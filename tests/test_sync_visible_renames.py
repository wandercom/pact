"""Visible test sync across component moves and deletions."""

from __future__ import annotations

import argparse
import asyncio
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from pact.cli import cmd_sync
from pact.project import ProjectManager
from pact.schemas import ContractTestSuite
from pact.schemas_testgen import CodebaseAnalysis, TestGenPlan
from pact.sync import sync_visible_tests
from pact.test_gen import _write_output


ODDS = {
    "save": 12,
    "hidden": 6,
    "rename": 10,
    "delete_code": 8,
    "delete_component": 7,
    "archive": 6,
    "evict": 5,
    "park": 5,
    "restore": 4,
    "single_tree": 4,
    "sync": 15,
    "repeat": 6,
    "overlap": 6,
    "interrupt": 6,
}


def _snapshot(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _suite(cid: str, version: int, kind: str) -> ContractTestSuite:
    return ContractTestSuite(
        component_id=cid,
        contract_version=version,
        generated_code=f"def test_{kind}_{version}(): pass\n",
    )


def _project(root: Path) -> ProjectManager:
    project = ProjectManager(root / "code", audit_dir=root / "audit")
    project.init()
    local = project.project_dir / "tests" / "local"
    local.mkdir()
    (local / "test_local.py").write_bytes(b"def test_local(): pass\n")
    project.save_test_suite(_suite("control", 1, "control"))
    project.save_test_suite(_suite("one", 1, "visible"))
    project.save_goodhart_suite(_suite("one", 1, "private"))
    return project


@pytest.fixture
def parked_project(tmp_path: Path) -> ProjectManager:
    project = _project(tmp_path)
    hidden = project.goodhart_test_code_path("one").parent
    hidden.rename(project.audit_root / "tests" / hidden.name)
    return project


@pytest.mark.parametrize("filename", ["goodhart_test.py", "goodhart_test_suite.json"])
def test_parked_file_stays_in_audit(parked_project: ProjectManager, filename: str):
    source = parked_project.audit_root / "tests" / "goodhart" / filename
    original = source.read_bytes()
    sync_visible_tests(parked_project)
    files = _snapshot(parked_project.project_dir)
    assert source.read_bytes() == original
    assert original not in files.values()
    assert all(path.name != filename for path in files)


def test_parked_suite_is_never_reported_synced(parked_project: ProjectManager):
    result = sync_visible_tests(parked_project)
    assert result.get("goodhart", "skipped") == "skipped"


@pytest.mark.parametrize("language, filename, data", [
    ("python", "contract_test.py", b"def test_one(): pass\n"),
    ("rust", "contract_test.rs", b"#[test] fn one() {}\n"),
])
def test_source_only_rename(tmp_path: Path, language: str, filename: str, data: bytes):
    project = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit")
    project.init()
    project.config_path.write_text(f"language: {language}\n")
    audit = project.audit_root / "tests"
    (audit / "one").mkdir()
    (audit / "one" / filename).write_bytes(data)
    (audit / "one").rename(audit / "two")

    assert sync_visible_tests(project) == {"two": "synced"}
    assert (project.project_dir / "tests" / "two" / filename).read_bytes() == data


@pytest.mark.parametrize("generated", [False, True], ids=["standard", "test-gen"])
def test_cmd_sync_after_typescript_rename(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], generated: bool,
):
    audit = tmp_path / ".pact" / "test-gen"
    project = ProjectManager(tmp_path, audit_dir=audit)
    project.init()
    project.config_path.write_text(f"audit_dir: {audit}\nlanguage: typescript\n")
    suite = ContractTestSuite(
        component_id="one",
        contract_version=1,
        test_language="typescript",
        generated_code='test("ok", () => expect(1).toBe(1));\n',
    )
    if generated:
        analysis = CodebaseAnalysis(root_path=str(tmp_path), language="typescript")
        _write_output(audit, analysis, TestGenPlan(), analysis.security, {}, {"one": suite})
    else:
        project.save_test_suite(suite)

    source = audit / "tests" / "two"
    (audit / "tests" / "one").rename(source)
    expected = _snapshot(source)
    for _ in range(2):
        asyncio.run(cmd_sync(argparse.Namespace(project_dir=str(tmp_path))))
        output = capsys.readouterr().out
        assert "two: synced" in output
        assert "Synced 1 component(s)" in output
        assert _snapshot(tmp_path / "tests" / "two") == expected
        assert _snapshot(source) == expected


@pytest.mark.parametrize("cid", ["one", "goodhart"])
def test_component_after_visible_suite_deletion(tmp_path: Path, cid: str):
    project = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit")
    project.init()
    metadata = project.save_test_suite(_suite(cid, 1, "visible"))
    project.save_goodhart_suite(_suite(cid, 1, "private"))
    assert sync_visible_tests(project) == {cid: "synced"}
    project.test_code_path(cid).unlink()
    metadata.unlink()

    for _ in range(2):
        assert sync_visible_tests(project) == {cid: "skipped"}
        assert not (project.project_dir / "tests" / cid / "goodhart").exists()


def test_repeated_sync_after_rename_and_deletions(tmp_path: Path):
    project = _project(tmp_path)
    audit = project.audit_root / "tests"
    code = project.project_dir / "tests"
    local = _snapshot(code)

    def check(expected: dict[str, str]):
        source = _snapshot(audit)
        for _ in range(2):
            assert sync_visible_tests(project) == expected
            assert _snapshot(audit) == source
            current = _snapshot(code)
            assert local.items() <= current.items()
            for path, data in source.items():
                if len(path.parts) == 2:
                    assert current[path] == data

    check({"control": "synced", "one": "synced"})
    (audit / "one").rename(audit / "two")
    check({"control": "synced", "two": "synced"})
    project.test_code_path("two").unlink()
    (code / "two" / "contract_test_suite.json").unlink()
    check({"control": "synced", "two": "synced"})
    (audit / "two" / "contract_test_suite.json").unlink()
    check({"control": "synced", "two": "skipped"})
    shutil.rmtree(audit / "two")
    check({"control": "synced"})


def _interrupt(project: ProjectManager):
    copy = shutil.copy2

    def interrupted(src: Path, dest: Path):
        copy(src, dest)
        raise InterruptedError("stopped after one file")

    with patch("pact.sync.shutil.copy2", interrupted):
        with pytest.raises(InterruptedError, match="stopped after one file"):
            sync_visible_tests(project)


def test_interrupted_sync_preserves_inputs(tmp_path: Path):
    project = _project(tmp_path)
    source = _snapshot(project.audit_root / "tests")
    code = project.project_dir / "tests"
    before = _snapshot(code)
    _interrupt(project)
    assert _snapshot(project.audit_root / "tests") == source
    current = _snapshot(code)
    assert before.items() <= current.items()
    assert all(data == before.get(p) or data == source.get(p) for p, data in current.items())
    assert all(b"test_private_" not in data for data in current.values())


def _sync(project: ProjectManager, action: str) -> list[dict[str, str]]:
    if action == "interrupt":
        _interrupt(project)
        return []
    if action == "overlap":
        barrier = Barrier(2)

        def worker() -> dict[str, str]:
            barrier.wait(timeout=5)
            return sync_visible_tests(project)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker) for _ in range(2)]
            return [future.result() for future in futures]

    return [sync_visible_tests(project)]


def _exercise(project: ProjectManager, seed: int) -> list[tuple[int, int, str]]:
    audit = project.audit_root / "tests"
    code = project.project_dir / "tests"
    parked = audit / "goodhart"
    cid = "one"
    previous = _snapshot(code)
    leaks = []
    actions = random.Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
    for step, action in enumerate(actions, 1):
        component = audit / cid
        hidden = component / "goodhart"
        test = project.test_code_path(cid)
        if action == "save":
            project.save_test_suite(_suite(cid, step + 1, "visible"))
        elif action == "hidden":
            project.save_goodhart_suite(_suite(cid, step + 1, "private"))
        elif action == "rename" and component.exists():
            cid = "two" if cid == "one" else "one"
            component.rename(audit / cid)
        elif action == "delete_code":
            test.unlink(missing_ok=True)
        elif action == "delete_component" and component.exists():
            shutil.rmtree(component)
        elif action == "archive" and test.exists():
            (component / "archive").mkdir(exist_ok=True)
            test.replace(component / "archive" / test.name)
        elif action == "evict":
            path = test.relative_to(audit)
            (code / path).unlink(missing_ok=True)
            previous.pop(path, None)
        elif action == "park" and hidden.exists() and not parked.exists():
            hidden.rename(parked)
        elif action == "restore" and parked.exists() and component.exists() and not hidden.exists():
            parked.rename(hidden)
        elif action == "single_tree":
            assert sync_visible_tests(ProjectManager(project.project_dir)) == {}

        if action not in {"sync", "repeat", "overlap", "interrupt"}:
            assert _snapshot(code) == previous, (seed, step, action)
            continue

        source = _snapshot(audit)
        visible = {
            p: data for p, data in source.items()
            if len(p.parts) == 2 and p.parent.name != "goodhart"
            and p.name in {"contract_test.py", "contract_test_suite.json"}
        }
        active = {p.parent.name for p in visible}
        expected = {
            d.name: "synced" if d.name in active else "skipped"
            for d in audit.iterdir() if d.is_dir() and d != parked
        }
        for _ in range(2 if action == "repeat" else 1):
            results = _sync(project, action)
            assert _snapshot(audit) == source, (seed, step)
            current = _snapshot(code)
            assert current[Path("local/test_local.py")] == b"def test_local(): pass\n"
            for result in results:
                if result.get("goodhart", "skipped") != "skipped":
                    leaks.append((seed, step, "status"))
                assert {k: v for k, v in result.items() if k != "goodhart"} == expected
                assert visible.items() <= current.items(), (seed, step)
            # Old outputs may remain. Only current visible files can supply new bytes.
            for path, data in current.items():
                if b"test_private_" in data:
                    leaks.append((seed, step, str(path)))
                else:
                    assert data in (previous.get(path), visible.get(path)), (seed, step, path)
            previous = current
    return leaks


def test_ten_seeds_of_fifty_actions(tmp_path: Path):
    start = time.monotonic()
    leaks = []
    for seed in range(10):
        leaks.extend(_exercise(_project(tmp_path / str(seed)), seed))
    assert time.monotonic() - start < 30
    assert not leaks, leaks[:5]
