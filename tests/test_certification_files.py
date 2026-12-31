"""File evidence for planned components, before it is put into a certificate."""

from __future__ import annotations

import hashlib
import inspect
import re
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from pact.certification_files import build_certification_inventory
from pact.project import ImplementationChanged, ProjectManager
from pact.schemas import ContractTestSuite
from tests.test_archive_artifact_sequences import _snapshot
from tests.test_attempt_diff import _OPEN, _intercept, _write


VISIBLE = 'def test_count():\n    assert len("gold") == 4\n'
HIDDEN = 'def test_sample():\n    assert "blue".isalpha()\n'


def _save_suites(
    project: ProjectManager, cid: str, visible: str = VISIBLE, hidden: str = HIDDEN,
) -> tuple[Path, Path]:
    def suite(code: str) -> ContractTestSuite:
        return ContractTestSuite(
            component_id=cid,
            contract_version=1,
            test_language=project.language,
            generated_code=code,
        )

    return project.save_test_suite(suite(visible)), project.save_goodhart_suite(suite(hidden))


@pytest.fixture
def project(tmp_path: Path) -> ProjectManager:
    project = ProjectManager(tmp_path)
    _write(project.impl_src_dir("cedar"), "east/color.py", b"gold")
    _write(project.impl_src_dir("cedar"), "west/color.py", b"ash")
    _save_suites(project, "cedar")
    return project


def _records(value, parents=()):
    """Keep path-to-digest manifest entries separate, and file record fields together."""
    if isinstance(value, list):
        if value and all(isinstance(item, str) for item in value):
            yield (*parents, *value)
        else:
            for item in value:
                yield from _records(item, parents)
    elif isinstance(value, dict):
        fields = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) or "/" in key:
                yield from _records(item, (*parents, key))
            else:
                fields.extend((key, str(item)))
        if fields:
            yield (*parents, *fields)
    else:
        yield (*parents, str(value))


def _inventory(project: ProjectManager, *component_ids: str):
    from pact import certification_files

    # Only the module and its inputs are specified. Select its public operation
    # by signature without binding the tests to a new function or field name.
    builders = []
    for name, fn in inspect.getmembers(certification_files, inspect.isfunction):
        if name.startswith("_") or fn.__module__ != certification_files.__name__:
            continue
        params = list(inspect.signature(fn).parameters.values())
        if len(params) != 2 or params[1].annotation in (str, "str"):
            continue
        first, second = params
        if first.name == "project" or first.annotation in (ProjectManager, "ProjectManager"):
            builders.append((fn, first.name, second.name))
    assert len(builders) == 1, "Expected one inventory operation taking a project and planned IDs"
    build, project_arg, ids_arg = builders[0]

    before = {root: _snapshot(root) for root in {project.project_dir, project.audit_root}}
    result = build(**{project_arg: project, ids_arg: list(component_ids)})
    data = TypeAdapter(object).dump_python(result, mode="json", fallback=dict)
    records = set(_records(data))
    for root, snapshot in before.items():
        assert _snapshot(root) == snapshot
    return records


def _check_hash(records, path: str, contents: bytes, *, owner: str | None = None):
    matches = {row for row in records if path in row}
    digests = {
        field for row in matches
        for field in row if re.fullmatch("[0-9a-f]{64}", field)
    }
    expected = hashlib.sha256(contents).hexdigest()
    assert digests == {expected}, (path, records)
    if owner is not None:
        assert matches == {(owner, path, expected)}


def test_nested_sources_with_the_same_name_keep_their_own_hashes(project):
    records = _inventory(project, "cedar")

    _check_hash(records, "src/cedar/east/color.py", b"gold")
    _check_hash(records, "src/cedar/west/color.py", b"ash")


def test_moving_source_replaces_the_path_without_changing_the_hash(project):
    before = _inventory(project, "cedar")
    _check_hash(before, "src/cedar/east/color.py", b"gold")
    src = project.impl_src_dir("cedar")
    (src / "north").mkdir()
    (src / "east/color.py").rename(src / "north/color.py")

    after = _inventory(project, "cedar")

    assert all("src/cedar/east/color.py" not in row for row in after), after
    _check_hash(after, "src/cedar/north/color.py", b"gold")
    _check_hash(after, "src/cedar/west/color.py", b"ash")


def test_source_digest_uses_file_bytes(project):
    path = project.project_dir / "src/cedar/east/color.py"
    for data in (b'color = "gold"\r\n', b'color = "gold"\n'):
        path.write_bytes(data)
        _check_hash(_inventory(project, "cedar"), "src/cedar/east/color.py", data)


def test_imported_source_inside_pycache_tracks_edits(tmp_path):
    project = ProjectManager(tmp_path)
    src = project.impl_src_dir("cedar")
    color = b"from palette.__pycache__.sample import shade\n"
    _write(src, "color.py", color)
    _write(src, "palette/__init__.py", b"")
    name = "palette/__pycache__/sample.py"
    gold = b'shade = "gold"\n'
    ash = b'shade = "ash"\n'
    sample = _write(src, name, gold)
    _save_suites(
        project, "cedar",
        "from color import shade\n\ndef test_count():\n    assert len(shade) == 4\n",
        'from color import shade\n\ndef test_sample():\n    assert shade == "gold"\n',
    )

    before = _inventory(project, "cedar")
    sample.write_bytes(ash)
    after = _inventory(project, "cedar")

    _check_hash(before, f"src/cedar/{name}", gold, owner="code")
    _check_hash(after, f"src/cedar/{name}", ash, owner="code")
    for records in (before, after):
        _check_hash(records, "src/cedar/color.py", color, owner="code")
        _check_hash(records, "src/cedar/palette/__init__.py", b"", owner="code")
        assert not any(row[0] == "missing" for row in records)
        assert sum(row[0] == "audit" for row in records) == 2
    assert {row for row in before if row[0] == "audit"} == {
        row for row in after if row[0] == "audit"
    }


def test_bytecode_alone_is_not_an_implementation(project):
    src = project.impl_src_dir("maple")
    _save_suites(project, "maple")
    before = build_certification_inventory(project, ["cedar", "maple"])
    assert before["missing"] == {"maple": ["implementation"]}

    _write(src, "palette/__pycache__/sample.cpython-312.pyc", b"cached")
    _write(src, "sample.pyo", b"optimized")
    _write(src, "other.PYC", b"compiled")

    assert build_certification_inventory(project, ["cedar", "maple"]) == before


def test_source_in_pycache_still_excludes_linked_files_and_directories(project):
    src = project.impl_src_dir("cedar")
    cache = project.impl_src_dir("maple") / "__pycache__"
    cache.mkdir()
    (cache / "alias.py").symlink_to(src / "east/color.py")
    (cache / "subpackage").symlink_to(src / "west", target_is_directory=True)
    _save_suites(project, "maple")

    linked = build_certification_inventory(project, ["maple"])
    assert linked["code"] == {}
    assert linked["missing"] == {"maple": ["implementation"]}

    source = b"export const shade = 'ash';\n"
    _write(cache, "sample.ts", source)
    complete = build_certification_inventory(project, ["maple"])
    assert complete["missing"] == {}
    assert complete["code"] == {
        "src/maple/__pycache__/sample.ts": hashlib.sha256(source).hexdigest(),
    }


def test_empty_gitkeep_does_not_hide_a_missing_implementation(project):
    src = project.impl_src_dir("maple")
    _save_suites(project, "maple")
    _write(src, ".gitkeep", b"")
    incomplete = build_certification_inventory(project, ["cedar", "maple"])

    assert incomplete["missing"] == {"maple": ["implementation"]}
    assert "src/maple/.gitkeep" not in incomplete["code"]

    _write(src, "nested/.GitKeep", b"")
    assert build_certification_inventory(project, ["cedar", "maple"]) == incomplete

    _write(src, "palette/__init__.py", b"")
    complete = build_certification_inventory(project, ["cedar", "maple"])
    assert complete["missing"] == {}
    assert complete["code"]["src/maple/palette/__init__.py"] == hashlib.sha256(b"").hexdigest()

    _write(src, ".gitkeep", b"data")
    _check_hash(_inventory(project, "maple"), "src/maple/.gitkeep", b"data", owner="code")


def test_visible_executable_changes_independently_of_suite_metadata(project):
    path = project.test_code_path("cedar")
    suite = path.with_name("contract_test_suite.json")
    original = suite.read_bytes()
    before = _inventory(project, "cedar")
    _check_hash(before, "tests/cedar/contract_test.py", VISIBLE.encode())

    changed = VISIBLE.replace("== 4", "== 5").encode()
    path.write_bytes(changed)
    after = _inventory(project, "cedar")

    assert suite.read_bytes() == original
    _check_hash(after, "tests/cedar/contract_test.py", changed)
    _check_hash(after, "tests/cedar/goodhart/goodhart_test.py", HIDDEN.encode())


def test_goodhart_executable_changes_independently_of_suite_metadata(project):
    path = project.goodhart_test_code_path("cedar")
    suite = path.with_name("goodhart_test_suite.json")
    original = suite.read_bytes()
    before = _inventory(project, "cedar")
    _check_hash(before, "tests/cedar/goodhart/goodhart_test.py", HIDDEN.encode())

    changed = HIDDEN.replace("blue", "green").encode()
    path.write_bytes(changed)
    after = _inventory(project, "cedar")

    assert suite.read_bytes() == original
    _check_hash(after, "tests/cedar/goodhart/goodhart_test.py", changed)
    _check_hash(after, "tests/cedar/contract_test.py", VISIBLE.encode())


def test_canonical_executables_follow_project_language(project):
    # The previous Python executables still exist after switching languages.
    project.config_path.write_text("language: typescript\n")
    visible = 'test("count", () => expect("gold".length).toBe(4));\n'
    hidden = 'test("sample", () => expect("blue").toHaveLength(4));\n'
    _save_suites(project, "cedar", visible, hidden)

    records = _inventory(project, "cedar")

    _check_hash(records, "tests/cedar/contract_test.test.ts", visible.encode())
    _check_hash(records, "tests/cedar/goodhart/goodhart_test.test.ts", hidden.encode())


def test_rust_executables_track_independent_edits(project):
    # Leave the Python copies in place when switching to the harness's Rust paths.
    project.config_path.write_text("language: rust\n")
    visible = "tests/cedar/contract_test.rs"
    hidden = "tests/cedar/goodhart/goodhart_test.rs"
    count = b'#[test]\nfn count() { assert_eq!("gold".len(), 4); }\n'
    sample = b'#[test]\nfn sample() { assert!(!"blue".is_empty()); }\n'
    contract = _write(project.audit_root, visible, count)
    goodhart = _write(project.audit_root, hidden, sample)

    before = _inventory(project, "cedar")
    _check_hash(before, visible, count, owner="audit")
    _check_hash(before, hidden, sample, owner="audit")
    assert {row[1] for row in before if row[0] == "audit"} == {visible, hidden}

    changed = count.replace(b"4", b"5")
    contract.write_bytes(changed)
    after = _inventory(project, "cedar")
    _check_hash(after, visible, changed, owner="audit")
    _check_hash(after, hidden, sample, owner="audit")

    green = sample.replace(b"blue", b"green")
    goodhart.write_bytes(green)
    final = _inventory(project, "cedar")
    _check_hash(final, visible, changed, owner="audit")
    _check_hash(final, hidden, green, owner="audit")


@pytest.mark.parametrize("language", [
    "[python]", "[rust]", "{name: rust}", "!!set {typescript: null}",
    "null", "TypeScript", "javascript",
])
def test_language_fallback_matches_project_test_paths(project, language):
    project.config_path.write_text(f"language: {language}\n")
    visible = project.test_code_path("cedar").relative_to(project.audit_root)
    hidden = project.goodhart_test_code_path("cedar").relative_to(project.audit_root)

    inventory = build_certification_inventory(project, ["cedar"])

    assert inventory["missing"] == {}
    assert inventory["audit"] == {
        visible.as_posix(): hashlib.sha256(VISIBLE.encode()).hexdigest(),
        hidden.as_posix(): hashlib.sha256(HIDDEN.encode()).hexdigest(),
    }


def test_language_is_read_once_for_all_components(project, monkeypatch):
    config = _write(project.project_dir, "pact.yaml", b"language: python\n")
    replacement = _write(project.project_dir, "next.yaml", b"language: rust\n")
    _save_suites(project, "maple")
    first = project.test_code_path("cedar")
    reads = []

    def switch_language(path):
        if path == config:
            reads.append(path)
        if path == first:
            replacement.replace(config)

    _intercept(monkeypatch, _OPEN, switch_language)
    inventory = build_certification_inventory(project, ["cedar", "maple"])

    assert not replacement.exists()
    assert reads == [config]
    assert set(inventory["audit"]) == {
        "tests/cedar/contract_test.py", "tests/cedar/goodhart/goodhart_test.py",
        "tests/maple/contract_test.py", "tests/maple/goodhart/goodhart_test.py",
    }

    # The next scan sees Rust. Stale Python files cannot satisfy missing Rust suites.
    refreshed = build_certification_inventory(project, ["cedar"])
    assert reads == [config, config]
    assert refreshed["audit"] == {}
    assert set(refreshed["missing"]["cedar"]) == {"visible", "goodhart"}


def test_config_replaced_by_link_on_open_is_rejected(tmp_path, monkeypatch):
    project = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit")
    config = _write(project.project_dir, "pact.yaml", b"language: python\n")
    other = _write(project.audit_root, "pact.yaml", b"language: rust\n")

    def replace_config(path):
        if path == config and not path.is_symlink():
            config.unlink()
            config.symlink_to(other)

    _intercept(monkeypatch, _OPEN, replace_config)
    with pytest.raises(OSError):
        build_certification_inventory(project, ["cedar"])
    assert config.is_symlink()


def test_inventory_rejects_old_source_paths_with_new_test_digests(project, monkeypatch):
    src = project.impl_src_dir("cedar")
    old = src / "east/color.py"
    moved = src / "north/color.py"
    moved.parent.mkdir()
    visible = project.test_code_path("cedar")
    hidden = project.goodhart_test_code_path("cedar")
    green = HIDDEN.replace("blue", "green").encode()

    def update(path):
        if path == visible and old.exists():
            old.rename(moved)
            hidden.write_bytes(green)

    _intercept(monkeypatch, _OPEN, update)
    with pytest.raises(ImplementationChanged):
        build_certification_inventory(project, ["cedar"])

    refreshed = _inventory(project, "cedar")
    _check_hash(refreshed, "src/cedar/north/color.py", b"gold", owner="code")
    _check_hash(refreshed, "tests/cedar/goodhart/goodhart_test.py", green, owner="audit")
    assert all("src/cedar/east/color.py" not in row for row in refreshed)


@pytest.mark.parametrize("name", ["src/cedar/extra.py", "tests/cedar/contract_test.py"])
def test_inventory_rechecks_earlier_components_after_hashing(project, monkeypatch, name):
    _save_suites(project, "maple")
    last = project.goodhart_test_code_path("maple")
    target = project.project_dir / name

    def edit(path):
        if path == last:
            target.write_bytes(b"changed\n")

    _intercept(monkeypatch, _OPEN, edit)
    with pytest.raises(ImplementationChanged):
        build_certification_inventory(project, ["cedar", "maple"])
    assert target.read_bytes() == b"changed\n"


def test_split_roots_use_audit_tests_and_code_implementation(tmp_path):
    project = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit")
    _save_suites(project, "cedar")
    copy = project.dev_test_code_path("cedar")
    copy.parent.mkdir(parents=True)
    copy.write_text(VISIBLE.replace("== 4", "== 5"))
    _write(project.project_dir, "src/cedar/color.py", b"gold")
    _write(project.audit_root, "src/cedar/color.py", b"ash")

    records = _inventory(project, "cedar")

    _check_hash(records, "src/cedar/color.py", b"gold", owner="code")
    _check_hash(records, "tests/cedar/contract_test.py", VISIBLE.encode(), owner="audit")
    _check_hash(records, "tests/cedar/goodhart/goodhart_test.py", HIDDEN.encode(), owner="audit")


def test_only_supplied_components_contribute_files(project):
    _save_suites(project, "maple")
    _write(project.impl_src_dir("maple"), "color.py", b"bronze")

    records = _inventory(project, "cedar")

    _check_hash(records, "src/cedar/east/color.py", b"gold")
    assert all("maple" not in " ".join(row) for row in records), records


def _check_missing(incomplete, restored, *descriptions):
    # Only evidence that disappears after restoring the input can report its absence.
    reports = {" ".join(row).lower() for row in incomplete - restored}
    assert any(
        "maple" in report and any(term in report for term in descriptions)
        for report in reports
    ), reports
    assert all("cedar" not in report for report in reports), reports


@pytest.mark.parametrize("with_suites", [True, False])
def test_missing_planned_implementation_is_reported_without_creating_it(project, with_suites):
    if with_suites:
        _save_suites(project, "maple")
    missing = project.project_dir / "src/maple"
    assert not missing.exists()

    records = _inventory(project, "cedar", "maple")

    assert not missing.exists()
    _check_hash(records, "src/cedar/west/color.py", b"ash")
    _write(missing, "color.py", b"bronze")
    complete = _inventory(project, "cedar", "maple")
    _check_hash(complete, "src/maple/color.py", b"bronze")
    _check_missing(records, complete, "impl", "src/maple")


def test_missing_visible_executable_is_reported_despite_suite_metadata(project):
    visible, _ = _save_suites(project, "maple")
    _write(project.impl_src_dir("maple"), "color.py", b"bronze")
    complete = _inventory(project, "cedar", "maple")
    _check_hash(complete, "tests/maple/contract_test.py", VISIBLE.encode())
    project.test_code_path("maple").unlink()

    records = _inventory(project, "cedar", "maple")

    assert visible.is_file()
    _check_hash(records, "tests/maple/goodhart/goodhart_test.py", HIDDEN.encode())
    _check_missing(records, complete, "visible", "contract_test")


def test_missing_goodhart_executable_is_reported_despite_suite_metadata(project):
    _, hidden = _save_suites(project, "maple")
    _write(project.impl_src_dir("maple"), "color.py", b"bronze")
    complete = _inventory(project, "cedar", "maple")
    _check_hash(complete, "tests/maple/goodhart/goodhart_test.py", HIDDEN.encode())
    project.goodhart_test_code_path("maple").unlink()

    records = _inventory(project, "cedar", "maple")

    assert hidden.is_file()
    _check_hash(records, "tests/maple/contract_test.py", VISIBLE.encode())
    _check_missing(records, complete, "goodhart", "hidden")
