"""Certification inventories cover planned source and canonical test executables."""

from __future__ import annotations

import hashlib
import inspect
import io
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic_core import to_jsonable_python

from pact.project import ProjectManager
from pact.schemas import ContractTestSuite
from tests.test_attempt_diff import _write
from tests.test_sync_visible_renames import _snapshot


CORE = b"# coding: latin-1\r\nshade = 'caf\xe9'\r\n"
VISIBLE = b"def test_count():\n    assert len('gold') == 4\n"
GOODHART = b"def test_sample():\n    assert 'blue'.isalpha()\n"


def _code(cid, name, data):
    return cid, "code", "implementation", f"src/{cid}/{name}", data


def _visible(cid, data=VISIBLE, ext=".py"):
    return cid, "audit", "visible", f"tests/{cid}/contract_test{ext}", data


def _goodhart(cid, data=GOODHART, ext=".py"):
    return cid, "audit", "goodhart", f"tests/{cid}/goodhart/goodhart_test{ext}", data


def _kind(label):
    if label == "contract_test":
        return "visible"
    if label in ("visible_test", "goodhart_test"):
        return label.removesuffix("_test")
    return label


def _inventory(project, planned):
    # Only the module and the two inputs are specified for this standalone API.
    module = import_module("pact.certification_files")
    helpers = [
        func for name, func in inspect.getmembers(module, inspect.isfunction)
        if not name.startswith("_") and func.__module__ == module.__name__
        and len(inspect.signature(func).parameters) == 2
    ]
    assert len(helpers) == 1, helpers
    collect, = helpers
    roots = {project.project_dir, project.audit_root}
    before = {root: _snapshot(root) for root in roots}
    result = to_jsonable_python(collect(project, planned))
    assert {root: _snapshot(root) for root in roots} == before

    # Compare the contents independently of record class and collection order.
    files, missing = result.values() if isinstance(result, dict) else result
    if isinstance(missing, dict):
        missing = [(cid, kind) for cid, kinds in missing.items() for kind in kinds]
    pairs = []
    for item in missing:
        if isinstance(item, dict):
            pairs.append((item["component_id"], _kind(item["kind"])))
        else:
            cid, kind = item
            pairs.append((cid, _kind(kind)))
    return files, sorted(pairs)


def _check(project, planned, expected, missing=()):
    files, absent = _inventory(project, planned)
    assert absent == sorted(missing)
    assert len(files) == len(expected)
    for cid, owner, kind, path, data in expected:
        matches = [item for item in files if path in item.values()]
        assert len(matches) == 1, (path, files)
        entry, = matches
        assert entry["component_id"] == cid
        assert entry["owner"] == owner
        assert _kind(entry["kind"]) == kind
        assert hashlib.sha256(data).hexdigest() in entry.values()


def _write_tests(project, cid):
    visible = project.test_code_path(cid)
    goodhart = project.goodhart_test_code_path(cid)
    _write(visible.parent, visible.name, VISIBLE)
    _write(goodhart.parent, goodhart.name, GOODHART)


def test_same_basename_keeps_both_paths_and_move_preserves_digest(tmp_path):
    project = ProjectManager(tmp_path)
    src = project.impl_src_dir("cedar")
    east = _write(src, "east/color.py", b"gold")
    _write(src, "west/color.py", b"ash")
    _write(project.impl_src_dir("elm"), "color.py", b"silver")
    _write_tests(project, "elm")
    west = _code("cedar", "west/color.py", b"ash")
    missing = [("cedar", "visible"), ("cedar", "goodhart")]
    _check(project, ["cedar"], [_code("cedar", "east/color.py", b"gold"), west], missing)

    (src / "north").mkdir()
    east.rename(src / "north/color.py")
    _check(project, ["cedar"], [_code("cedar", "north/color.py", b"gold"), west], missing)


@pytest.fixture
def cedar(tmp_path):
    project = ProjectManager(tmp_path)
    _write(project.impl_src_dir("cedar"), "core.py", CORE)
    project.save_test_suite(ContractTestSuite(
        component_id="cedar", contract_version=1, generated_code=VISIBLE.decode(),
    ))
    project.save_goodhart_suite(ContractTestSuite(
        component_id="cedar", contract_version=1, generated_code=GOODHART.decode(),
    ))
    return project


def _check_cedar(project, visible=VISIBLE, goodhart=GOODHART):
    _check(project, ["cedar"], [
        _code("cedar", "core.py", CORE),
        _visible("cedar", visible),
        _goodhart("cedar", goodhart),
    ])


def test_visible_edit_changes_only_visible_digest(cedar):
    path = cedar.test_code_path("cedar")
    metadata = path.with_name("contract_test_suite.json")
    before = metadata.read_bytes()
    _check_cedar(cedar)

    changed = VISIBLE.replace(b"== 4", b"== 5")
    path.write_bytes(changed)
    _check_cedar(cedar, visible=changed)
    assert metadata.read_bytes() == before


def test_goodhart_edit_changes_only_goodhart_digest(cedar):
    path = cedar.goodhart_test_code_path("cedar")
    metadata = path.with_name("goodhart_test_suite.json")
    before = metadata.read_bytes()
    _check_cedar(cedar)

    changed = GOODHART.replace(b"blue", b"green")
    path.write_bytes(changed)
    _check_cedar(cedar, goodhart=changed)
    assert metadata.read_bytes() == before


def test_typescript_uses_audit_executables_and_code_source(tmp_path):
    project = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit")
    src = project.impl_src_dir("birch")
    project.config_path.write_text("language: typescript\n")
    source = b"export const count = 4;\r\n"
    visible = b"test('count', () => expect(count).toBe(4));\n"
    goodhart = b"test('sample', () => expect(sample).toBe('blue'));\n"
    _write(src, "index.ts", source)
    _write(project.audit_root, "src/birch/index.ts", b"export const count = 0;")
    _write(project.audit_root, "tests/birch/contract_test.test.ts", visible)
    _write(project.audit_root, "tests/birch/goodhart/goodhart_test.test.ts", goodhart)
    synced = project.dev_test_code_path("birch")
    _write(synced.parent, synced.name, visible.replace(b"4", b"5"))

    _check(project, ["birch"], [
        _code("birch", "index.ts", source),
        _visible("birch", visible, ".test.ts"),
        _goodhart("birch", goodhart, ".test.ts"),
    ])


def test_missing_inputs_are_reported_per_planned_component(tmp_path):
    project = ProjectManager(tmp_path)
    _write(project.impl_src_dir("cedar"), "core.py", CORE)
    _write_tests(project, "maple")

    _check(project, ["cedar", "maple"], [
        _code("cedar", "core.py", CORE), _visible("maple"), _goodhart("maple"),
    ], [("cedar", "visible"), ("cedar", "goodhart"), ("maple", "implementation")])
    assert not (tmp_path / "src/maple").exists()


def test_visible_metadata_cannot_replace_missing_executable(cedar):
    cedar.test_code_path("cedar").unlink()
    _check(cedar, ["cedar"], [
        _code("cedar", "core.py", CORE), _goodhart("cedar"),
    ], [("cedar", "visible")])


def test_goodhart_metadata_cannot_replace_missing_executable(cedar):
    cedar.goodhart_test_code_path("cedar").unlink()
    _check(cedar, ["cedar"], [
        _code("cedar", "core.py", CORE), _visible("cedar"),
    ], [("cedar", "goodhart")])


def test_empty_source_directory_is_missing_implementation(cedar):
    (cedar.impl_src_dir("cedar") / "core.py").unlink()
    _check(cedar, ["cedar"], [
        _visible("cedar"), _goodhart("cedar"),
    ], [("cedar", "implementation")])


@pytest.fixture
def maple(tmp_path):
    project = ProjectManager(tmp_path, audit_dir=tmp_path / "src/maple")
    _write_tests(project, "maple")
    return project


@pytest.mark.parametrize("name, data", [
    (".git/HEAD", b"ref: refs/heads/spring\n"),
    (".pytest_cache/v/cache/nodeids", b"[]"),
    (".git/config.py", b"branch = 'spring'"),
    (".pytest_cache/helper.py", b"cached = True"),
    ("contracts/maple/interface.py", b"def sap(): ..."),
])
def test_audit_artifact_alone_is_not_implementation(maple, name, data):
    tests = [_visible("maple"), _goodhart("maple")]
    _check(maple, ["maple"], tests, [("maple", "implementation")])
    _write(maple.audit_root, name, data)
    _check(maple, ["maple"], tests, [("maple", "implementation")])


def test_overlap_keeps_real_source_alongside_audit_artifacts(maple):
    _write(maple.audit_root, ".git/config.py", b"branch = 'spring'")
    _write(maple.audit_root, ".pytest_cache/helper.py", b"cached = True")
    _write(maple.audit_root, "contracts/maple/interface.py", b"def sap(): ...")
    tests = [_visible("maple"), _goodhart("maple")]
    _check(maple, ["maple"], tests, [("maple", "implementation")])

    _write(maple.project_dir, "src/maple/sap.py", b"amber")
    _check(maple, ["maple"], [*tests, _code("maple", "sap.py", b"amber")])


@pytest.mark.parametrize("language, name", [
    ("python", "test_color.py"),
    ("python", "color_test.py"),
    ("python", "tests/helper.py"),
    ("python", "build/color.py"),
    ("typescript", "index.py"),
    ("typescript", "index.d.ts"),
    ("typescript", "index.test.ts"),
    ("typescript", "index.spec.ts"),
    ("typescript", "node_modules/pkg/index.ts"),
    ("javascript", "index.test.js"),
    ("rust", "target/lib.rs"),
])
def test_non_source_alone_cannot_supply_implementation(tmp_path, language, name):
    project = ProjectManager(tmp_path)
    project.config_path.write_text(f"language: {language}\n")
    _write(project.impl_src_dir("birch"), name, b"sample")
    _check(project, ["birch"], [], [
        ("birch", "implementation"), ("birch", "visible"), ("birch", "goodhart"),
    ])


@pytest.mark.parametrize("language, name", [("javascript", "index.js"), ("rust", "lib.rs")])
def test_project_language_selects_source_extension(tmp_path, language, name):
    project = ProjectManager(tmp_path)
    project.config_path.write_text(f"language: {language}\n")
    _write(project.impl_src_dir("birch"), name, b"// birch\r\n")
    _check(project, ["birch"], [_code("birch", name, b"// birch\r\n")], [
        ("birch", "visible"), ("birch", "goodhart"),
    ])


def _guard_reads(guard, *targets):
    # Detect a read even if the resulting digest is later discarded.
    original = io.open

    def guarded(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            assert Path(path).resolve() not in targets
        return original(path, *args, **kwargs)

    guard.setattr(io, "open", guarded)
    guard.setattr("builtins.open", guarded)


def test_external_implementation_link_and_dangling_goodhart_link(tmp_path, monkeypatch):
    project = ProjectManager(tmp_path / "code")
    target = _write(tmp_path, "outside.py", b"outside")
    dangling = tmp_path / "absent.py"
    (project.impl_src_dir("elm") / "core.py").symlink_to(target)
    _write(project.project_dir, "tests/elm/contract_test.py", VISIBLE)
    goodhart = project.goodhart_test_code_path("elm")
    goodhart.parent.mkdir()
    goodhart.symlink_to(dangling)

    with monkeypatch.context() as guard:
        _guard_reads(guard, target, dangling)
        _check(project, ["elm"], [_visible("elm")], [
            ("elm", "implementation"), ("elm", "goodhart"),
        ])
    assert target.read_bytes() == b"outside"
    assert not dangling.exists()


@pytest.mark.parametrize("name, child", [
    ("src", "elm/core.py"),
    ("src/elm", "core.py"),
    ("src/elm/east", "color.py"),
    ("tests", "elm/contract_test.py"),
    ("tests/elm", "contract_test.py"),
    ("tests/elm/goodhart", "goodhart_test.py"),
])
def test_linked_directory_is_not_traversed(tmp_path, monkeypatch, name, child):
    project = ProjectManager(tmp_path / "code")
    outside = tmp_path / "outside"
    _write(outside, child, b"outside")
    link = project.project_dir / name
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)

    with monkeypatch.context() as guard:
        _guard_reads(guard, outside / child)
        _check(project, ["elm"], [], [
            ("elm", "implementation"), ("elm", "visible"), ("elm", "goodhart"),
        ])
    assert (outside / child).read_bytes() == b"outside"


@pytest.mark.parametrize("kind", ["implementation", "visible", "goodhart"])
@pytest.mark.parametrize("replacement", ["directory", "internal_link"])
def test_only_regular_files_count(cedar, kind, replacement):
    entries = [
        _code("cedar", "core.py", CORE), _visible("cedar"), _goodhart("cedar"),
    ]
    paths = {entry[2]: cedar.project_dir / entry[3] for entry in entries}
    path = paths[kind]
    target = path.rename(cedar.project_dir / "copy.py")
    if replacement == "directory":
        path.mkdir()
    else:
        path.symlink_to(target)

    expected = [entry for entry in entries if entry[2] != kind]
    _check(cedar, ["cedar"], expected, [("cedar", kind)])


def test_synced_copy_cannot_replace_missing_audit_executable(tmp_path):
    project = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit")
    _write(project.impl_src_dir("cedar"), "core.py", CORE)
    _write_tests(project, "cedar")
    project.test_code_path("cedar").unlink()
    _write(project.project_dir, "tests/cedar/contract_test.py", VISIBLE)

    _check(project, ["cedar"], [
        _code("cedar", "core.py", CORE), _goodhart("cedar"),
    ], [("cedar", "visible")])


def test_inventory_does_not_run_tests_or_include_emission(cedar):
    cedar.save_emission_test("cedar", "def test_emission(): pass\n")
    marker = b"from pathlib import Path\nPath(__file__).with_suffix('.ran').touch()\n"
    cedar.test_code_path("cedar").write_bytes(marker + VISIBLE)
    cedar.goodhart_test_code_path("cedar").write_bytes(marker + GOODHART)
    with (
        patch("pact.test_harness.run_contract_tests") as runner,
        patch("pact.certification.run_contract_tests") as certification_runner,
    ):
        _check_cedar(cedar, visible=marker + VISIBLE, goodhart=marker + GOODHART)
    runner.assert_not_called()
    certification_runner.assert_not_called()
