"""Visible contract tests across audit moves, partial copies and retries."""

from __future__ import annotations

import asyncio
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock, patch

import pytest

from pact import cli
from pact.agents.test_author import generate_emission_compliance_test
from pact.project import ProjectManager
from pact.schemas import ComponentContract, ContractTestSuite, TestCase
from pact.schemas_testgen import ToolIndex
from pact.sync import sync_visible_tests
from pact.test_gen import run_test_gen
from pact.test_harness import EvalTier, select_test_files


SOURCE = "contract_test.py"
METADATA = "contract_test_suite.json"
PYTHON_FILES = (SOURCE, METADATA)
LOCAL = b"def test_local(): assert True\n"
RUST = b"#[test]\r\nfn one() { assert_eq!(1, 1); }\r\n"
TYPESCRIPT = 'test("sample", () => { expect(1).toBe(1); });\n'


def _project(root: Path) -> ProjectManager:
    project = ProjectManager(root / "code", audit_dir=root / "audit")
    local = project.project_dir / "tests" / "local" / "test_local.py"
    local.parent.mkdir(parents=True)
    local.write_bytes(LOCAL)
    return project


@pytest.fixture
def project(tmp_path: Path) -> ProjectManager:
    return _project(tmp_path)


def _suite(cid, version=1):
    return ContractTestSuite(
        component_id=cid, contract_version=version,
        generated_code=f"def test_sample(): assert {version} > 0\n",
    )


def _save_hidden(project, cid):
    code = f"def test_hidden_source_{cid}(): pass\n"
    if project.language == "typescript":
        code = f'test("hidden_source_{cid}", () => {{}});\n'
    elif project.language == "rust":
        code = f"#[test]\nfn hidden_source_{cid}() {{}}\n"
    suite = ContractTestSuite(
        component_id=cid, contract_version=1, test_language=project.language,
        test_cases=[TestCase(
            id=f"hidden_metadata_{cid}", description="Private case",
            function="sample", category="invariant",
        )],
        generated_code=code,
    )
    return project.save_goodhart_suite(suite).parent


def _snapshot(root: Path) -> dict[Path, bytes | Path | None]:
    contents: dict[Path, bytes | Path | None] = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            contents[path] = path.readlink()
        else:
            contents[path] = path.read_bytes() if path.is_file() else None
    return contents


def _check_isolation(project, before):
    assert _snapshot(project.audit_root) == before
    local = project.project_dir / "tests" / "local" / "test_local.py"
    assert local.read_bytes() == LOCAL
    for path in project.project_dir.rglob("*"):
        # The CLI can use the in-project .pact/test-gen tree as its audit repo.
        if path.is_relative_to(project.audit_root):
            continue
        assert not path.is_symlink(), path
        assert path.name.casefold() not in {
            "goodhart_test.py", "goodhart_test.test.ts", "goodhart_test_suite.json",
            "goodhart_test.rs",
        }
        if path.is_file():
            data = path.read_bytes()
            assert b"hidden_source_" not in data, path
            assert b"hidden_metadata_" not in data, path


def _check_copies(project, expected):
    for cid, names in expected.items():
        for name in names:
            original = project.audit_root / "tests" / cid / name
            copy = project.project_dir / "tests" / cid / name
            assert copy.read_bytes() == original.read_bytes(), copy


def _statuses(expected):
    return {cid: "synced" if names else "skipped" for cid, names in expected.items()}


def _sync(project, expected, *, overlap=False):
    before = _snapshot(project.audit_root)
    if overlap:
        gate = Barrier(2)

        def sync_together():
            gate.wait()
            return sync_visible_tests(project)

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(sync_together) for _ in range(2)]
            results = [job.result() for job in jobs]
    else:
        results = [sync_visible_tests(project)]

    _check_isolation(project, before)
    _check_copies(project, expected)
    for result in results:
        assert result == _statuses(expected)


def _check_version(project, cid, version):
    selected = select_test_files(cid, project.project_dir, EvalTier.STANDARD)
    assert selected == [project.dev_test_code_path(cid)]
    assert selected[0].read_text() == _suite(cid, version).generated_code
    saved = ProjectManager(project.project_dir).load_test_suite(cid)
    assert saved is not None
    assert saved.contract_version == version


@pytest.mark.parametrize("destination", ["goodhart", "parked"])
def test_moved_hidden_suite_stays_private(project, destination):
    project.save_test_suite(_suite("one"))
    _save_hidden(project, "one").rename(project.audit_root / "tests" / destination)
    for _ in range(2):
        _sync(project, {"one": PYTHON_FILES, destination: ()})


@pytest.mark.parametrize("missing", ["goodhart_test.py", "goodhart_test_suite.json"])
def test_moved_hidden_file_without_companion(project, missing):
    hidden = _save_hidden(project, "one")
    (hidden / missing).unlink()
    hidden.rename(project.audit_root / "tests" / "parked")
    _sync(project, {"one": (), "parked": ()})


def _rename_case(project, monkeypatch, path, spelling):
    renamed = path.rename(path.with_name(spelling))
    if path.exists():
        assert path.samefile(renamed)
        return renamed

    # Keep directory listings and Path.name case-preserving. Only filesystem
    # lookups of this pair of spellings share the existing file.
    root = project.audit_root.parent
    aliases = {path.name: spelling, spelling: path.name}
    parent = path.parent.stat()
    fspath = Path.__fspath__
    lstat = os.lstat

    def lookup(path):
        original = fspath(path)
        if path.name in aliases and path.is_relative_to(root) and not os.path.exists(original):
            other = fspath(path.with_name(aliases[path.name]))
            if os.path.exists(other):
                return other
        return original

    def lookup_relative(name, *, dir_fd=None):
        try:
            return lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            # Identify the directory by inode so the alias survives a rename.
            if dir_fd is None or name not in aliases:
                raise
            if not os.path.samestat(os.fstat(dir_fd), parent):
                raise
            return lstat(aliases[name], dir_fd=dir_fd)

    monkeypatch.setattr(Path, "__fspath__", lookup)
    monkeypatch.setattr(os, "lstat", lookup_relative)
    assert path.samefile(renamed)
    return renamed


def test_case_rename_then_save_and_move_component(project, monkeypatch):
    tests = project.audit_root / "tests"
    project.save_test_suite(_suite("one"))
    hidden = _save_hidden(project, "one")
    _sync(project, {"one": PYTHON_FILES})
    _check_version(project, "one", 1)

    renamed = _rename_case(project, monkeypatch, project.test_code_path("one"), "Contract_Test.py")
    project.save_test_suite(_suite("one", 2))
    hidden.rename(tests / "parked")
    for cid, version in [("one", 2), ("two", 3)]:
        if cid == "two":
            (tests / "one").rename(tests / "two")
            project.save_test_suite(_suite(cid, version))
        assert (tests / cid / renamed.name).read_text() == _suite(cid, version).generated_code
        for _ in range(2):
            _sync(project, {cid: PYTHON_FILES, "parked": ()})
            _check_version(project, cid, version)


def test_goodhart_component_loses_visible_files(project):
    tests = project.audit_root / "tests"
    metadata = project.save_test_suite(_suite("goodhart"))
    _save_hidden(project, "goodhart")
    _save_hidden(project, "other").rename(tests / "overflow")
    expected = {"goodhart": PYTHON_FILES, "other": (), "overflow": ()}
    _sync(project, expected)

    project.test_code_path("goodhart").unlink()
    metadata.unlink()
    expected["goodhart"] = ()
    for _ in range(2):
        _sync(project, expected)


def _archive(directory, name="archive"):
    archive = directory / name
    archive.mkdir()
    for filename in PYTHON_FILES:
        (directory / filename).rename(archive / filename)


def test_archived_hard_link_keeps_current_visible_source(project):
    tests = project.audit_root / "tests"
    for cid in ("one", "two"):
        project.save_test_suite(_suite(cid))
    _sync(project, {"one": PYTHON_FILES, "two": PYTHON_FILES})
    _check_version(project, "one", 1)

    first = project.test_code_path("one")
    second = project.test_code_path("two")
    second.unlink()
    second.hardlink_to(first)
    for cid in ("one", "two"):
        project.save_test_suite(_suite(cid, 2))
    _archive(tests / "two")
    assert first.samefile(tests / "two" / "archive" / SOURCE)
    for _ in range(2):
        _sync(project, {"one": PYTHON_FILES, "two": ()})
        _check_version(project, "one", 2)
        assert not (project.project_dir / "tests" / "two" / "archive").exists()


@pytest.mark.parametrize("operation", ["open", "lstat"])
def test_unreadable_archive_only_blocks_unverified_links(project, operation):
    tests = project.audit_root / "tests"
    project.save_test_suite(_suite("one"))
    archive = _save_hidden(project, "one").rename(tests / "one" / "archive")
    source = project.test_code_path("one")
    source.unlink()
    source.hardlink_to(archive / "goodhart_test.py")
    project.save_test_suite(_suite("two"))
    backup = tests / "two" / "backup"
    backup.mkdir()
    (backup / SOURCE).hardlink_to(project.test_code_path("two"))
    project.save_test_suite(_suite("three")).unlink()
    (archive / SOURCE).hardlink_to(project.test_code_path("three"))
    archive_info = archive.stat()
    original = getattr(os, operation)

    def deny_archive(path, *args, **kwargs):
        fd = kwargs.get("dir_fd")
        if fd is not None and (
            path == "archive" or os.path.samestat(os.fstat(fd), archive_info)
        ):
            raise PermissionError("unreadable archive")
        return original(path, *args, **kwargs)

    expected = {"one": (METADATA,), "two": PYTHON_FILES, "three": ()}
    with patch.object(os, operation, deny_archive):
        _sync(project, expected)
    assert not project.dev_test_code_path("one").exists()
    assert not project.dev_test_code_path("three").exists()
    _sync(project, {**expected, "three": (SOURCE,)})


@pytest.mark.parametrize("nested", [False, True])
def test_rust_source_only_after_rename(tmp_path, nested):
    # A supplied TMPDIR can already be deep enough.
    if nested:
        while len(os.fsencode(tmp_path)) < 512:
            tmp_path = tmp_path / ("nested_" * 10)
    project = _project(tmp_path)
    project.config_path.write_text("language: rust\n")
    tests = project.audit_root / "tests"
    (tests / "one").mkdir(parents=True)
    (tests / "one" / "contract_test.rs").write_bytes(RUST)
    (tests / "one").rename(tests / "two")
    _save_hidden(project, "other").rename(tests / "parked")

    for _ in range(2):
        _sync(project, {"two": ("contract_test.rs",), "other": (), "parked": ()})
        selected = select_test_files(
            "two", project.project_dir, EvalTier.STANDARD, language=project.language,
        )
        assert selected == [project.project_dir / "tests" / "two" / "contract_test.rs"]
        assert selected[0].read_bytes() == RUST


@pytest.mark.parametrize("source,metadata", [
    ("contract_test.ts", "test_suite.json"),
    ("contract_test.test.ts", METADATA),
])
def test_typescript_sync_command(project, monkeypatch, capsys, source, metadata):
    root = project.project_dir
    monkeypatch.chdir(root)
    project = ProjectManager(root, audit_dir=root / ".pact" / "test-gen")
    project.config_path.write_text("language: typescript\naudit_dir: .pact/test-gen\n")
    suite = ContractTestSuite(
        component_id="one", contract_version=1, test_language="typescript",
        generated_code=TYPESCRIPT,
    )
    if source == "contract_test.ts":
        (root / "one.ts").write_text("export function sample() { return 1; }\n")
        contract = ComponentContract(component_id="one", name="One", description="Sample")
        with (
            patch("pact.tool_index.build_tool_index", return_value=ToolIndex()),
            patch("pact.test_gen.AgentBase", return_value=AsyncMock()),
            patch("pact.test_gen.reverse_engineer_contract", return_value=contract),
            patch("pact.test_gen.generate_tests_for_contract", return_value=suite),
        ):
            result = asyncio.run(run_test_gen(root, language="typescript"))
        assert result.tests_generated == 1
    else:
        project.save_test_suite(suite)

    tests = project.audit_root / "tests"
    _save_hidden(project, "one")
    two = (tests / "one").rename(tests / "two")
    (two / "goodhart").rename(tests / "parked")
    monkeypatch.setattr(sys, "argv", ["pact", "sync", str(root)])
    for _ in range(2):
        before = _snapshot(project.audit_root)
        cli.main()
        lines = capsys.readouterr().out.splitlines()
        _check_isolation(project, before)
        _check_copies(project, {"two": (source, metadata)})
        assert [line.strip() for line in lines if line.strip()] == [
            "parked: skipped", "two: synced", "Synced 1 component(s)",
        ]


@pytest.mark.parametrize("language", ["python", "typescript"])
def test_exhaustive_selector_keeps_visible_emission_test(project, language):
    project.config_path.write_text(f"language: {language}\n")
    contract = ComponentContract(component_id="one", name="One", description="Sample")
    code = generate_emission_compliance_test(contract, language=language)
    emission = project.save_emission_test("one", code)
    _save_hidden(project, "one").rename(project.audit_root / "tests" / "parked")
    for _ in range(2):
        _sync(project, {"one": (emission.name,), "parked": ()})
        selected = select_test_files(
            "one", project.project_dir, EvalTier.EXHAUSTIVE, language=language,
        )
        assert selected == [project.project_dir / "tests" / "one" / emission.name]
        assert selected[0].read_bytes() == emission.read_bytes()


def test_rename_remove_restore_and_remove_component(project):
    tests = project.audit_root / "tests"
    project.save_test_suite(_suite("one"))
    _save_hidden(project, "one").rename(tests / "parked")

    def twice(expected):
        for _ in range(2):
            _sync(project, {**expected, "parked": ()})

    twice({"one": PYTHON_FILES})
    two = (tests / "one").rename(tests / "two")
    twice({"two": PYTHON_FILES})
    (two / SOURCE).unlink()
    twice({"two": (METADATA,)})
    (project.project_dir / "tests" / "two" / METADATA).unlink()
    twice({"two": (METADATA,)})
    (two / METADATA).unlink()
    twice({"two": ()})
    two.rmdir()
    twice({})


def test_visible_and_hidden_files_in_same_directory(project):
    tests = project.audit_root / "tests"
    parked = _save_hidden(project, "one").rename(tests / "parked")
    project.save_test_suite(_suite("parked"))
    (parked / "contract_test.py.bak").write_bytes(b"old source")
    (parked / "notes.json").write_bytes(b"{}")
    (tests / SOURCE).write_bytes(b"outside a component")
    (tests / "one" / "archive").mkdir()
    (tests / "one" / "archive" / SOURCE).write_bytes(b"archived")
    _sync(project, {"one": (), "parked": PYTHON_FILES})
    copies = project.project_dir / "tests"
    assert {p for p in copies.rglob("*") if p.is_file()} == {
        copies / "local" / "test_local.py", copies / "parked" / SOURCE,
        copies / "parked" / METADATA,
    }
    assert not (copies / SOURCE).exists()
    assert not (copies / "one" / "archive").exists()


def test_unrelated_audit_file_cannot_overwrite_local_test(project):
    directory = project.audit_root / "tests" / "local"
    directory.mkdir(parents=True)
    (directory / "test_local.py").write_bytes(b"unrelated audit file")
    _sync(project, {"local": ()})


@pytest.mark.parametrize("language,name", [
    ("python", SOURCE), ("python", METADATA), ("python", "test_suite.json"),
    ("typescript", "contract_test.ts"), ("typescript", "test_suite.json"),
    ("typescript", "contract_test.test.ts"), ("typescript", METADATA),
    ("rust", "contract_test.rs"),
    ("python", "emission_test.py"), ("typescript", "emission_test.test.ts"),
    ("rust", "emission_test.rs"),
])
@pytest.mark.parametrize("uppercase", [False, True])
def test_single_visible_file_without_companion(project, monkeypatch, language, name, uppercase):
    project.config_path.write_text(f"language: {language}\n")
    directory = project.audit_root / "tests" / "one"
    directory.mkdir(parents=True)
    suite = _suite("one")
    suite.test_language = language
    if language == "typescript":
        suite.generated_code = TYPESCRIPT
    elif language == "rust":
        suite.generated_code = RUST.decode()
    data = suite.model_dump_json() if name.endswith(".json") else suite.generated_code
    (directory / name).write_text(data)
    if uppercase:
        _rename_case(project, monkeypatch, directory / name, name.upper())
    _sync(project, {"one": (name,)})
    copies = project.project_dir / "tests" / "one"
    names = [p.name for p in copies.iterdir()]
    assert [filename.casefold() for filename in names] == [name]
    if not uppercase:
        assert names == [name]


@pytest.mark.parametrize("version", [0, -1, 2**64])
def test_metadata_without_generated_code(project, version):
    project.save_test_suite(ContractTestSuite(component_id="one", contract_version=version))
    _sync(project, {"one": (METADATA,)})


def test_empty_visible_file_replaces_old_bytes(project):
    project.save_test_suite(_suite("one"))
    _sync(project, {"one": PYTHON_FILES})
    project.test_code_path("one").write_bytes(b"")
    _sync(project, {"one": PYTHON_FILES})


def test_a_different_spelling_must_resolve_on_this_volume(project):
    directory = project.audit_root / "tests" / "one"
    directory.mkdir(parents=True)
    variant = directory / "CONTRACT_TEST.PY"
    variant.write_text(_suite("one").generated_code)
    visible = project.test_code_path("one").exists()
    _sync(project, {"one": (SOURCE,) if visible else ()})
    if not visible:
        assert not (project.project_dir / "tests" / "one" / variant.name).exists()


@pytest.mark.parametrize("name,hidden", [
    (SOURCE, "goodhart_test.py"), (METADATA, "goodhart_test_suite.json"),
])
@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_link_to_hidden_file_does_not_hide_visible_sibling(project, name, hidden, link):
    tests = project.audit_root / "tests"
    project.save_test_suite(_suite("one"))
    parked = _save_hidden(project, "one").rename(tests / "parked")
    path = tests / "one" / name
    path.unlink()
    if link == "symlink":
        path.symlink_to(parked / hidden)
    else:
        path.hardlink_to(parked / hidden)
    sibling = METADATA if name == SOURCE else SOURCE
    _sync(project, {"one": (sibling,), "parked": ()})
    assert not (project.project_dir / "tests" / "one" / name).exists()


def test_dangling_source_link_after_hidden_move(project):
    hidden = _save_hidden(project, "one")
    project.test_code_path("one").symlink_to(project.goodhart_test_code_path("one"))
    hidden.rename(project.audit_root / "tests" / "parked")
    _sync(project, {"one": (), "parked": ()})


def test_only_contract_path_links_to_nested_hidden_source(project):
    _save_hidden(project, "one")
    project.test_code_path("one").symlink_to(project.goodhart_test_code_path("one"))
    _sync(project, {"one": ()})
    assert not project.dev_test_code_path("one").exists()


def test_component_link_cannot_expose_nested_files(project):
    tests = project.audit_root / "tests"
    hidden = _save_hidden(project, "one")
    project.save_test_suite(_suite("one"))
    project.test_code_path("one").rename(hidden / SOURCE)
    (tests / "alias").symlink_to(hidden, target_is_directory=True)
    before = _snapshot(project.audit_root)
    result = sync_visible_tests(project)
    _check_isolation(project, before)
    _check_copies(project, {"one": (METADATA,)})
    assert result["one"] == "synced"
    assert result.get("alias", "skipped") == "skipped"
    assert not (project.project_dir / "tests" / "alias" / SOURCE).exists()


def test_directory_in_place_of_source_is_not_copied(project):
    source = project.test_code_path("one")
    source.mkdir(parents=True)
    (source / SOURCE).write_bytes(b"nested")
    _sync(project, {"one": ()})
    assert not project.dev_test_code_path("one").exists()


def test_named_pipe_in_place_of_source_is_not_copied(project):
    source = project.test_code_path("one")
    source.parent.mkdir(parents=True)
    os.mkfifo(source)
    _sync(project, {"one": ()})
    assert not project.dev_test_code_path("one").exists()


def test_no_audit_repo_leaves_local_suite_alone(project):
    local = ProjectManager(project.project_dir)
    local.save_test_suite(_suite("one"))
    before = _snapshot(local.project_dir)
    assert sync_visible_tests(local) == {}
    assert _snapshot(local.project_dir) == before


def test_missing_audit_tests_after_sync(project):
    project.save_test_suite(_suite("one"))
    _sync(project, {"one": PYTHON_FILES})
    (project.audit_root / "tests").rename(project.audit_root / "archive")
    _sync(project, {})


def _interrupt(project, expected, filename):
    source = project.audit_root / "tests" / "stable" / filename
    target = project.project_dir / "tests" / "stable"
    data = source.read_bytes()
    previous = (target / filename).read_bytes()
    entries = set(target.iterdir())
    before = _snapshot(project.audit_root)
    copy2 = shutil.copy2

    def copy_half(src, dst, *, follow_symlinks=True):
        if Path(src) != source:
            return copy2(src, dst, follow_symlinks=follow_symlinks)
        Path(dst).write_bytes(data[:len(data) // 2])
        raise OSError("interrupted during copy")

    with patch.object(shutil, "copy2", copy_half):
        with pytest.raises(OSError, match="interrupted during copy"):
            sync_visible_tests(project)
    _check_isolation(project, before)
    _check_copies(project, {**expected, "stable": ()})
    assert (target / filename).read_bytes() == previous
    assert set(target.iterdir()) == entries
    _sync(project, expected)

    # Also retry a pre-existing partial copy with a local file in the way.
    (target / filename).write_bytes(data[:len(data) // 2])
    partial = target.rename(target.with_name("partial"))
    pending = _snapshot(partial)
    target.write_bytes(LOCAL)
    before = _snapshot(project.audit_root)
    try:
        result = sync_visible_tests(project)
    except (FileExistsError, NotADirectoryError):
        # A failed filesystem operation has no status map.
        pass
    else:
        assert result == _statuses({**expected, "stable": ()})
    _check_isolation(project, before)
    _check_copies(project, {**expected, "stable": ()})
    assert target.read_bytes() == LOCAL
    assert _snapshot(partial) == pending
    target.unlink()
    partial.rename(target)


@pytest.mark.parametrize("filename", PYTHON_FILES)
def test_retry_interrupted_copy(project, filename):
    project.save_test_suite(_suite("one"))
    project.save_test_suite(_suite("stable"))
    expected = {"one": PYTHON_FILES, "stable": PYTHON_FILES}
    _sync(project, expected)
    project.save_test_suite(_suite("stable", 2))
    _interrupt(project, expected, filename)
    _sync(project, expected)
    _check_version(project, "stable", 2)


@pytest.mark.parametrize("seed", range(10))
def test_sync_across_audit_edits(project, seed):
    rng = random.Random(seed)
    actions = [
        "save", "rename", "source", "remove", "archive",
        "move", "discard", "repeat", "interrupt", "overlap",
    ] * 5
    rng.shuffle(actions)
    tests = project.audit_root / "tests"
    hidden = _save_hidden(project, "stable")
    parked = tests / "parked"
    project.save_test_suite(_suite("stable"))
    project.save_test_suite(_suite("one"))
    active = tests / "one"
    expected: dict[str, tuple[str, ...]] = {"stable": PYTHON_FILES, "one": PYTHON_FILES}
    _sync(project, expected)

    seen = set()
    for step, action in enumerate(actions, 1):
        # Recreate a missing input when the drawn edit needs one.
        if action in ("source", "archive") and expected.get(active.name) != PYTHON_FILES:
            action = "save"
        if action in ("rename", "remove") and active.name not in expected:
            action = "save"

        if action == "save":
            project.save_test_suite(_suite(active.name, step + 1))
            expected[active.name] = PYTHON_FILES
        elif action == "rename":
            new = "two" if active.name == "one" else "one"
            expected[new] = expected.pop(active.name)
            active = active.rename(tests / new)
        elif action == "source":
            (active / SOURCE).unlink()
            expected[active.name] = (METADATA,)
        elif action == "remove":
            shutil.rmtree(active)
            del expected[active.name]
        elif action == "archive":
            _archive(active, f"archive_{step}")
            expected[active.name] = ()
        elif action == "move":
            if "parked" in expected:
                parked.rename(hidden)
                del expected["parked"]
            else:
                hidden.rename(parked)
                expected["parked"] = ()
        elif action == "discard":
            (project.project_dir / "tests" / "stable" / rng.choice(PYTHON_FILES)).unlink()
        elif action == "interrupt":
            project.save_test_suite(_suite("stable", step + 1))
            _interrupt(project, expected, rng.choice(PYTHON_FILES))
        elif action == "repeat":
            _sync(project, expected)
        elif action == "overlap":
            project.save_test_suite(_suite("stable", step + 1))

        _sync(project, expected, overlap=action == "overlap")
        seen.add(action)
    assert seen == set(actions)
    assert "parked" in expected
