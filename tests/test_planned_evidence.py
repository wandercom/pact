"""Check the planned artifacts on disk, independently of test execution."""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from pact.project import ProjectManager
from pact.schemas import DecompositionTree
from pact.sync import sync_visible_tests
from tests.test_external_deps import _make_contract, _make_suite
from tests.test_hierarchy import _make_tree
from tests.test_project import tmp_project as tmp_project
from tests.test_sync_visible_renames import TYPESCRIPT, _project, _save_hidden, _snapshot


KINDS = {
    "contracts": r"\bcontracts?\b(?! tests?\b)|\binterface\.json\b",
    "contract_tests": r"\b(visible|contract tests?)\b",
    "goodhart_tests": r"\b(goodhart|hidden)\b",
}
REASONS = {
    "missing": r"\b(missing|absent|not found)\b",
    "non-file": r"\b(non file|not (a )?(regular )?file|directory)\b",
    "blank": r"\b(blank|empty|whitespace)\b",
}


def _records(value: Any) -> Iterator[str]:
    """Keep each finding together, even when a report also lists present files."""
    if isinstance(value, list):
        for item in value:
            yield from _records(item)
    elif isinstance(value, dict):
        fields = []
        for key, item in value.items():
            if isinstance(item, str) and item:
                fields.append(f"{key}: {item}")
            elif isinstance(item, (list, dict)):
                for record in _records(item):
                    yield f"{key} {record}"
        if fields:
            yield " ".join(fields)
    elif isinstance(value, str):
        yield from value.splitlines()


def _report(project: ProjectManager) -> list[str]:
    # The standalone module has no CLI caller or specified export name.
    module = import_module("pact.planned_evidence")
    checks = []
    for name, fn in inspect.getmembers(module, inspect.isfunction):
        if name.startswith("_") or fn.__module__ != module.__name__:
            continue
        signature = inspect.signature(fn)
        try:
            signature.bind(project)
        except TypeError:
            continue
        annotation = next(iter(signature.parameters.values())).annotation
        if annotation in (ProjectManager, "ProjectManager", inspect.Parameter.empty):
            checks.append(fn)
    assert len(checks) == 1, f"Expected one public project checker, found {checks}"
    check = checks[0]
    roots = {project.project_dir, project.audit_root}
    before = {root: _snapshot(root) for root in roots}
    result = TypeAdapter(Any).dump_python(check(project), mode="json")
    assert {root: _snapshot(root) for root in roots} == before

    # The pytest temporary directory can itself contain the expected diagnosis.
    records = []
    for record in _records(result):
        for root in roots:
            record = record.replace(str(root), "")
        records.append(re.sub(r"[_-]", " ", record.lower()))
    return records


def _gaps(project: ProjectManager) -> list[tuple[str, str, str]]:
    """Compare component, evidence kind and reason within each individual finding."""
    tree = project.load_tree()
    assert tree is not None
    gaps = []
    for record in _report(project):
        reasons = {key for key, pattern in REASONS.items() if re.search(pattern, record)}
        if not reasons:
            continue
        components = tree.nodes.keys() & set(re.findall(r"\w+", record))
        kinds = {key for key, pattern in KINDS.items() if re.search(pattern, record)}
        assert len(components) == len(kinds) == len(reasons) == 1, record
        gaps.append((components.pop(), kinds.pop(), reasons.pop()))
    return sorted(gaps)


def _complete(project: ProjectManager, root: str, *children: str) -> None:
    tree = _make_tree([(root, "", list(children))] + [(cid, root, []) for cid in children])
    project.save_tree(tree)
    for cid, node in tree.nodes.items():
        project.save_contract(_make_contract(cid, deps=node.children))
        project.save_test_suite(_make_suite(cid))
        _save_hidden(project, cid)


def test_missing_parent_contract(tmp_project: ProjectManager):
    tmp_project.save_tree(_make_tree([("loom", "", ["shuttle"]), ("shuttle", "loom", [])]))
    tmp_project.save_contract(_make_contract("shuttle"))
    for cid in ("loom", "shuttle"):
        tmp_project.save_test_suite(_make_suite(cid))
        _save_hidden(tmp_project, cid)

    assert _gaps(tmp_project) == [("loom", "contracts", "missing")]


def test_all_three_gaps_for_a_nested_parent(tmp_project: ProjectManager):
    tmp_project.save_tree(_make_tree([
        ("clock", "", ["gear"]),
        ("gear", "clock", ["tooth"]),
        ("tooth", "gear", []),
    ]))
    for cid in ("clock", "tooth"):
        tmp_project.save_contract(_make_contract(cid, deps=["gear"] if cid == "clock" else []))
        tmp_project.save_test_suite(_make_suite(cid))
        _save_hidden(tmp_project, cid)

    assert _gaps(tmp_project) == [
        ("gear", "contract_tests", "missing"),
        ("gear", "contracts", "missing"),
        ("gear", "goodhart_tests", "missing"),
    ]


def test_visible_suite_metadata_cannot_replace_executable(tmp_project: ProjectManager):
    _complete(tmp_project, "reed")
    tmp_project.test_code_path("reed").unlink()
    assert tmp_project.load_test_suite("reed") is not None

    assert _gaps(tmp_project) == [("reed", "contract_tests", "missing")]


def test_blank_goodhart_test_with_complete_sibling(tmp_project: ProjectManager):
    _complete(tmp_project, "cart", "wheel", "axle")
    tmp_project.goodhart_test_code_path("wheel").write_text(" \t\n  \n")

    assert _gaps(tmp_project) == [("wheel", "goodhart_tests", "blank")]


def test_complementary_suites_leave_two_distinct_gaps(tmp_project: ProjectManager):
    tmp_project.save_tree(_make_tree([("north", "", ["south"]), ("south", "north", [])]))
    tmp_project.save_contract(_make_contract("north", deps=["south"]))
    tmp_project.save_contract(_make_contract("south"))
    tmp_project.save_test_suite(_make_suite("north"))
    _save_hidden(tmp_project, "south")

    assert _gaps(tmp_project) == [
        ("north", "goodhart_tests", "missing"),
        ("south", "contract_tests", "missing"),
    ]


def test_synced_copy_cannot_replace_missing_audit_test(tmp_path: Path):
    project = _project(tmp_path)
    _complete(project, "spool")
    sync_visible_tests(project)
    project.test_code_path("spool").unlink()
    assert project.dev_test_code_path("spool").is_file()

    assert _gaps(project) == [("spool", "contract_tests", "missing")]


def test_complete_audit_evidence_before_sync(tmp_path: Path):
    project = _project(tmp_path)
    _complete(project, "spool")
    assert project.test_code_path("spool").is_file()
    assert not project.dev_test_code_path("spool").exists()

    assert _gaps(project) == []


@pytest.fixture(params=["fresh", "leftover-artifacts"])
def unplanned(tmp_project: ProjectManager, request) -> ProjectManager:
    if request.param == "leftover-artifacts":
        _complete(tmp_project, "orchard")
        tmp_project.tree_path.unlink()
    return tmp_project


def test_missing_tree_reports_no_plan(unplanned: ProjectManager):
    assert unplanned.load_tree() is None
    records = _report(unplanned)
    assert any(
        re.search(r"\b(plan|planned|tree|decomposition)\b", record)
        and re.search(r"\b(missing|absent|no|not found)\b", record)
        for record in records
    ), records


def test_empty_tree_reports_no_planned_components(unplanned: ProjectManager):
    unplanned.save_tree(DecompositionTree(root_id="orchard", nodes={}))
    records = _report(unplanned)
    assert any(
        re.search(r"\b(plan|planned|tree|decomposition|nodes|components)\b", record)
        and re.search(r"\b(empty|no|zero|0)\b", record)
        for record in records
    ), records


@pytest.fixture(params=["contracts", "contract_tests", "goodhart_tests"])
def artifact(tmp_project: ProjectManager, request):
    _complete(tmp_project, "pin")
    path = {
        "contracts": tmp_project.contract_dir("pin") / "interface.json",
        "contract_tests": tmp_project.test_code_path("pin"),
        "goodhart_tests": tmp_project.goodhart_test_code_path("pin"),
    }[request.param]
    return request.param, path


def test_missing_artifact_despite_other_saved_files(tmp_project: ProjectManager, artifact):
    kind, path = artifact
    path.unlink()

    assert _gaps(tmp_project) == [("pin", kind, "missing")]


def test_directory_in_place_of_artifact(tmp_project: ProjectManager, artifact):
    kind, path = artifact
    path.unlink()
    path.mkdir()

    assert _gaps(tmp_project) == [("pin", kind, "non-file")]


@pytest.mark.parametrize("content", ["", " \n\t"], ids=["empty", "whitespace"])
def test_blank_artifact(tmp_project: ProjectManager, artifact, content):
    kind, path = artifact
    path.write_text(content)

    assert _gaps(tmp_project) == [("pin", kind, "blank")]


def test_complete_plan_has_no_evidence_gaps(tmp_project: ProjectManager):
    _complete(tmp_project, "cart", "wheel", "axle")

    assert _gaps(tmp_project) == []


def test_configured_executables_need_no_suite_metadata(tmp_project: ProjectManager):
    tmp_project.config_path.write_text("language: typescript\n")
    tmp_project.save_tree(_make_tree([("lathe", "", [])]))
    tmp_project.save_contract(_make_contract("lathe"))
    for path in (tmp_project.test_code_path("lathe"), tmp_project.goodhart_test_code_path("lathe")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TYPESCRIPT)

    assert _gaps(tmp_project) == []
