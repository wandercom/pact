"""File evidence for planned components, before it is put into a certificate."""

from __future__ import annotations

import hashlib
import inspect
import re
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from pact.project import ProjectManager
from pact.schemas import ContractTestSuite
from tests.test_archive_artifact_sequences import _snapshot
from tests.test_attempt_diff import _write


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


def _check_hash(records, path: str, contents: bytes):
    digests = {
        field for row in records if path in row
        for field in row if re.fullmatch("[0-9a-f]{64}", field)
    }
    assert digests == {hashlib.sha256(contents).hexdigest()}, (path, records)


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


def test_split_roots_use_audit_tests_and_code_implementation(tmp_path):
    project = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit")
    _save_suites(project, "cedar")
    copy = project.dev_test_code_path("cedar")
    copy.parent.mkdir(parents=True)
    copy.write_text(VISIBLE.replace("== 4", "== 5"))
    _write(project.project_dir, "src/cedar/color.py", b"gold")
    _write(project.audit_root, "src/cedar/color.py", b"ash")

    records = _inventory(project, "cedar")

    _check_hash(records, "src/cedar/color.py", b"gold")
    _check_hash(records, "tests/cedar/contract_test.py", VISIBLE.encode())
    _check_hash(records, "tests/cedar/goodhart/goodhart_test.py", HIDDEN.encode())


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
