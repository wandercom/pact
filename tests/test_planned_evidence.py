"""Check the planned artifacts on disk, independently of test execution."""

from __future__ import annotations

import inspect
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest

from pact.planned_evidence import PlannedEvidenceGap
from pact.project import ProjectManager
from pact.schemas import DecompositionTree
from pact.sync import sync_visible_tests
from pact.test_harness import EvalTier, select_test_files
from tests.test_external_deps import _make_contract, _make_suite
from tests.test_hierarchy import _make_tree
from tests.test_project import tmp_project as tmp_project
from tests.test_sync_visible_renames import (
    RUST, TYPESCRIPT, _project, _rename_case, _save_hidden, _snapshot,
)


def _report(project: ProjectManager) -> list[PlannedEvidenceGap]:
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
    result = check(project)
    assert {root: _snapshot(root) for root in roots} == before
    assert isinstance(result, list)
    assert all(isinstance(record, PlannedEvidenceGap) for record in result)
    return result


def _gaps(project: ProjectManager) -> list[tuple[str, str, str]]:
    """Compare component, evidence kind and reason within each individual finding."""
    tree = project.load_tree()
    assert tree is not None
    gaps = []
    for record in _report(project):
        components = tree.nodes.keys() & {record.component_id}
        kinds = {"contracts", "contract_tests", "goodhart_tests"} & {record.kind}
        reasons = {"missing", "not_file", "blank", "unreadable"} & {record.reason}
        assert len(components) == len(kinds) == len(reasons) == 1, record
        reason = "non-file" if record.reason == "not_file" else record.reason
        gaps.append((components.pop(), record.kind, reason))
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
    assert len(records) == 1
    assert any(
        record == PlannedEvidenceGap(None, "plan", "missing", unplanned.tree_path)
        for record in records
    ), records


def test_empty_tree_reports_no_planned_components(unplanned: ProjectManager):
    unplanned.save_tree(DecompositionTree(root_id="orchard", nodes={}))
    records = _report(unplanned)
    assert len(records) == 1
    assert any(
        record == PlannedEvidenceGap(None, "plan", "empty", unplanned.tree_path)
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


def test_unreadable_artifact_is_not_dropped(tmp_project: ProjectManager, artifact):
    kind, path = artifact
    path.write_bytes(b"\xff")

    assert _gaps(tmp_project) == [("pin", kind, "unreadable")]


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


def test_rust_uses_both_executables_selected_in_the_audit_tree(tmp_path: Path):
    project = _project(tmp_path)
    _complete(project, "spool")
    project.config_path.write_text("language: rust\n")
    tests = project.audit_root / "tests" / "spool"
    visible = tests / "contract_test.rs"
    hidden = tests / "goodhart" / "goodhart_test.rs"

    # The Python files left by the previous configuration cannot cover Rust.
    assert _report(project) == [
        PlannedEvidenceGap("spool", "contract_tests", "missing", visible),
        PlannedEvidenceGap("spool", "goodhart_tests", "missing", hidden),
    ]
    for path in (visible, hidden):
        path.with_suffix(".py").unlink()
        path.write_bytes(RUST)
    assert select_test_files(
        "spool", project.audit_root, EvalTier.EXHAUSTIVE, language="rust",
    ) == [visible, hidden]
    assert _report(project) == []


@pytest.mark.parametrize("alias", [
    "./loom", "loom/", "loom/.", ".//loom", "", ".", "..", "rack/../loom", "rack/loom",
    " ", "rack\\loom", "loom\x00",
])
def test_noncanonical_id_cannot_share_evidence(tmp_project: ProjectManager, alias: str):
    _complete(tmp_project, "loom")
    tmp_project.save_tree(_make_tree([("loom", "", [alias]), (alias, "loom", [])]))

    assert _report(tmp_project) == [
        PlannedEvidenceGap(alias, "plan", "invalid", tmp_project.tree_path),
    ]


def test_case_alias_cannot_share_a_component_directory(tmp_project: ProjectManager, monkeypatch):
    _complete(tmp_project, "Loom")
    tmp_project.save_tree(_make_tree([("loom", "", ["Loom"]), ("Loom", "loom", [])]))
    contracts = tmp_project.audit_root / "contracts"
    (contracts / "Loom").rename(contracts / "loom")
    tests = tmp_project.audit_root / "tests"
    _rename_case(tmp_project, monkeypatch, tests / "Loom", "loom")

    assert _report(tmp_project) == [
        PlannedEvidenceGap("Loom", "plan", "invalid", tmp_project.tree_path),
    ]


def test_tree_key_must_identify_the_planned_node(tmp_project: ProjectManager):
    _complete(tmp_project, "loom")
    tree = _make_tree([("loom", "", [])])
    tree.nodes["loom"].component_id = "./loom"
    tmp_project.save_tree(tree)

    assert _report(tmp_project) == [
        PlannedEvidenceGap("loom", "plan", "invalid", tmp_project.tree_path),
    ]


@pytest.mark.parametrize("config", [
    "language: [", "- rust", "language: [rust]", "language: unknown", "readiness: []",
])
def test_invalid_config_is_reported_once(tmp_project: ProjectManager, config: str):
    _complete(tmp_project, "cart", "wheel")
    tmp_project.config_path.write_text(config)

    assert _report(tmp_project) == [
        PlannedEvidenceGap(None, "project_config", "invalid", tmp_project.config_path),
    ]


def test_unreadable_config_still_allows_contract_checks(tmp_project: ProjectManager):
    tmp_project.save_tree(_make_tree([("loom", "", [])]))
    tmp_project.config_path.write_bytes(b"\xff")

    assert _report(tmp_project) == [
        PlannedEvidenceGap(None, "project_config", "unreadable", tmp_project.config_path),
        PlannedEvidenceGap(
            "loom", "contracts", "missing", tmp_project.audit_root / "contracts/loom/interface.json",
        ),
    ]


def test_language_is_read_once_for_all_components(tmp_project: ProjectManager):
    _complete(tmp_project, "cart", "wheel", "axle")

    with patch.object(tmp_project, "load_config", wraps=tmp_project.load_config) as load:
        assert _report(tmp_project) == []
    load.assert_called_once_with()
