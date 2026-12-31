"""Check the planned artifacts on disk, independently of test execution."""

from __future__ import annotations

import inspect
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from pact.planned_evidence import PlannedEvidenceGap, check_planned_evidence
from pact.project import ProjectManager
from pact.schemas import DecompositionTree
from pact.sync import sync_visible_tests
from pact.test_harness import EvalTier, select_test_files
from pact.wizard import build_wizard_questions, generate_pact_yaml, run_wizard_interactive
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
        cid = components.pop()
        assert cid is not None
        expected = {
            "contracts": project.audit_root / "contracts" / cid / "interface.json",
            "contract_tests": project.test_code_path(cid),
            "goodhart_tests": project.goodhart_test_code_path(cid),
        }[record.kind]
        if record.kind != "contracts" and project.language == "rust":
            expected = expected.with_suffix(".rs")
        assert record.path == expected
        reason = "non-file" if record.reason == "not_file" else record.reason
        gaps.append((cid, record.kind, reason))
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


@pytest.mark.parametrize("language", ["python", "Python", "JAVASCRIPT", "TypeScript", "Rust"])
def test_wizard_language_preserves_missing_visible_test(tmp_project: ProjectManager, language: str):
    question = next(q for q in build_wizard_questions() if q.id == "language")
    answers = iter([language])
    config = run_wizard_interactive([question], input_fn=lambda _: next(answers))
    tmp_project.config_path.write_text(yaml.safe_dump(generate_pact_yaml(config)))
    assert tmp_project.language == language
    _complete(tmp_project, "reed")
    visible = tmp_project.audit_root / "tests/reed/contract_test.py"
    hidden = tmp_project.audit_root / "tests/reed/goodhart/goodhart_test.py"
    assert select_test_files(
        "reed", tmp_project.audit_root, EvalTier.EXHAUSTIVE, language=language,
    ) == [visible, hidden]
    visible.unlink()
    assert tmp_project.load_test_suite("reed") is not None

    assert _report(tmp_project) == [
        PlannedEvidenceGap("reed", "contract_tests", "missing", visible),
    ]
    tmp_project.save_test_suite(_make_suite("reed"))
    assert _report(tmp_project) == []


@pytest.mark.parametrize("linked", [False, True], ids=["regular", "internal-link"])
def test_config_preserves_missing_visible_test(tmp_project: ProjectManager, linked: bool):
    _complete(tmp_project, "reed")
    config = tmp_project.config_path
    config.write_text("language: python\n")
    if linked:
        settings = config.rename(config.with_name("settings.yaml"))
        config.symlink_to(settings.name)
    visible = tmp_project.audit_root / "tests/reed/contract_test.py"
    visible.unlink()
    assert tmp_project.load_test_suite("reed") is not None

    assert _report(tmp_project) == [
        PlannedEvidenceGap("reed", "contract_tests", "missing", visible),
    ]
    tmp_project.save_test_suite(_make_suite("reed"))
    assert _report(tmp_project) == []


@pytest.mark.parametrize(("contents", "extension"), [
    (None, ".py"),
    ("", ".py"),
    ("null\n", ".py"),
    ("language: javascript\n", ".py"),
    ("language: python\nlanguage: typescript\n", ".test.ts"),
    ("language: rust\n", ".rs"),
])
def test_linked_config_selects_audit_tests(tmp_path: Path, contents: str | None, extension: str):
    project = _project(tmp_path)
    project.save_tree(_make_tree([("reed", "", [])]))
    project.save_contract(_make_contract("reed"))
    settings = project.project_dir / "settings.yaml"
    if contents is not None:
        settings.write_text(contents)
    (project.project_dir / "current.yaml").symlink_to(settings)
    project.config_path.symlink_to("tests/../current.yaml")

    tests = project.audit_root / "tests/reed"
    visible = tests / f"contract_test{extension}"
    hidden = tests / "goodhart" / f"goodhart_test{extension}"
    assert _report(project) == [
        PlannedEvidenceGap("reed", "contract_tests", "missing", visible),
        PlannedEvidenceGap("reed", "goodhart_tests", "missing", hidden),
    ]


@pytest.mark.parametrize("target", ["outside", "outside-and-back", "directory", "loop", "too-deep"])
def test_invalid_config_link_is_not_opened(tmp_project: ProjectManager, target: str):
    _complete(tmp_project, "reed")
    config = tmp_project.config_path
    settings = config.rename(config.with_name("settings.yaml"))
    outside = tmp_project.project_dir.parent / "other.yaml"
    if target == "outside":
        outside.write_text("language: python\n")
        config.symlink_to(outside)
    elif target == "outside-and-back":
        outside.symlink_to(settings)
        config.symlink_to(outside)
    elif target == "directory":
        config.symlink_to("tests")
    elif target == "too-deep":
        for index in range(65):
            link = config.with_name(f"link-{index}")
            link.symlink_to(settings.name)
            settings = link
        config.symlink_to(settings.name)
    else:
        config.symlink_to(config.name)

    with patch.object(tmp_project, "load_config") as load:
        assert _report(tmp_project) == [
            PlannedEvidenceGap(None, "project_config", "not_file", config),
        ]
    load.assert_not_called()


def test_split_audit_rejects_redirected_project_root(tmp_path: Path):
    project = _project(tmp_path)
    _complete(project, "reed")
    project.config_path.write_text("language: python\n")
    moved = project.project_dir.rename(tmp_path / "moved")
    project.project_dir.symlink_to(moved, target_is_directory=True)

    with patch.object(project, "load_config") as load:
        assert _report(project) == [
            PlannedEvidenceGap(None, "project_config", "not_file", project.config_path),
        ]
    load.assert_not_called()


def test_retargeted_config_invalidates_old_test_paths(tmp_project: ProjectManager):
    _complete(tmp_project, "reed")
    config = tmp_project.config_path
    settings = config.rename(config.with_name("settings.yaml"))
    config.symlink_to(settings.name)
    other = config.with_name("other.yaml")
    other.write_text("language: typescript\n")
    load = tmp_project.load_config

    def retarget_after_read():
        result = load()
        config.unlink()
        config.symlink_to(other.name)
        return result

    with patch.object(tmp_project, "load_config", side_effect=retarget_after_read):
        assert check_planned_evidence(tmp_project) == [
            PlannedEvidenceGap(None, "project_config", "unreadable", config),
        ]
    assert _gaps(tmp_project) == [
        ("reed", "contract_tests", "missing"),
        ("reed", "goodhart_tests", "missing"),
    ]


@pytest.mark.parametrize("change", ["remove-plan", "replace-plan", "change-language"])
def test_inputs_changed_during_evidence_lookup(tmp_project: ProjectManager, change: str):
    _complete(tmp_project, "reed")
    visible = tmp_project.test_code_path("reed")
    plan = tmp_project.tree_path
    config = tmp_project.config_path
    lstat = Path.lstat

    def change_during_lookup(path: Path):
        if path == visible:
            if change == "remove-plan":
                plan.unlink()
            elif change == "replace-plan":
                tmp_project.save_tree(_make_tree([("wheel", "", [])]))
            else:
                config.write_text("language: typescript\n")
        return lstat(path)

    with patch.object(Path, "lstat", change_during_lookup):
        gaps = check_planned_evidence(tmp_project)

    if change == "change-language":
        assert gaps == [PlannedEvidenceGap(None, "project_config", "unreadable", config)]
    else:
        reason = "missing" if change == "remove-plan" else "unreadable"
        assert gaps == [PlannedEvidenceGap(None, "plan", reason, plan)]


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


def test_one_executable_moved_between_checks_cannot_cover_both_kinds(tmp_project: ProjectManager):
    _complete(tmp_project, "reed")
    visible = tmp_project.test_code_path("reed")
    hidden = tmp_project.goodhart_test_code_path("reed")
    hidden.unlink()
    lstat = Path.lstat

    def move_before_hidden_lookup(path: Path):
        if path == hidden and visible.exists():
            visible.rename(hidden)
        return lstat(path)

    with patch.object(Path, "lstat", move_before_hidden_lookup):
        gaps = check_planned_evidence(tmp_project)

    assert hidden.is_file()
    assert gaps == [PlannedEvidenceGap("reed", "contract_tests", "missing", visible)]
    assert _report(tmp_project) == gaps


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
    project.goodhart_test_code_path("spool").unlink()
    assert _gaps(project) == [("spool", "goodhart_tests", "missing")]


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


def test_link_in_place_of_artifact(tmp_project: ProjectManager, artifact):
    kind, path = artifact
    target = path.rename(path.with_name("other"))
    path.symlink_to(target.name)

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


def test_unreadable_tail_after_nonblank_chunk(tmp_project: ProjectManager, artifact):
    kind, path = artifact
    prefix = b"x" * 65536
    path.write_bytes(prefix + b" \n")
    assert _report(tmp_project) == []

    path.write_bytes(prefix + b"\xff")
    assert _report(tmp_project) == [PlannedEvidenceGap("pin", kind, "unreadable", path)]


def test_complete_plan_has_no_evidence_gaps(tmp_project: ProjectManager):
    _complete(tmp_project, "cart", "wheel", "axle")

    assert _gaps(tmp_project) == []
    (tmp_project.audit_root / "contracts/axle/interface.json").unlink()
    assert _gaps(tmp_project) == [("axle", "contracts", "missing")]


def test_configured_executables_need_no_suite_metadata(tmp_project: ProjectManager):
    tmp_project.config_path.write_text("language: typescript\n")
    tmp_project.save_tree(_make_tree([("lathe", "", [])]))
    tmp_project.save_contract(_make_contract("lathe"))
    for path in (tmp_project.test_code_path("lathe"), tmp_project.goodhart_test_code_path("lathe")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TYPESCRIPT)

    assert _gaps(tmp_project) == []
    tmp_project.test_code_path("lathe").unlink()
    assert _gaps(tmp_project) == [("lathe", "contract_tests", "missing")]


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


def test_case_only_component_rename_keeps_evidence(tmp_project: ProjectManager, monkeypatch):
    _complete(tmp_project, "loom", "shuttle")
    _complete(tmp_project, "Loom", "shuttle")
    parents = {tmp_project.audit_root / name for name in ("contracts", "tests")}
    iterdir = Path.iterdir

    def original_spelling(path: Path):
        # On case-sensitive disks the second save created a second directory.
        # Show only the original spelling, as a case-insensitive disk does.
        for entry in iterdir(path):
            if path not in parents or entry.name != "Loom":
                yield entry

    monkeypatch.setattr(Path, "iterdir", original_spelling)
    assert _report(tmp_project) == []
    visible = tmp_project.test_code_path("Loom")
    visible.unlink()
    assert _report(tmp_project) == [
        PlannedEvidenceGap("Loom", "contract_tests", "missing", visible),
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

    # The same directories can become available during the first evidence lookup.
    pending_contracts = contracts.rename(contracts.with_name("pending-contracts"))
    pending_tests = tests.rename(tests.with_name("pending-tests"))
    lstat = Path.lstat

    def publish_during_lookup(path: Path):
        if path == contracts / "Loom" / "interface.json" and pending_contracts.exists():
            pending_contracts.rename(contracts)
            pending_tests.rename(tests)
        return lstat(path)

    with patch.object(Path, "lstat", publish_during_lookup):
        assert check_planned_evidence(tmp_project) == [
            PlannedEvidenceGap("Loom", "plan", "invalid", tmp_project.tree_path),
        ]
    assert (contracts / "loom" / "interface.json").is_file()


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

    tmp_project.config_path.write_text("language: PyThOn\n")
    visible = tmp_project.test_code_path("axle")
    hidden = tmp_project.goodhart_test_code_path("wheel")
    visible.unlink()
    hidden.unlink()
    with patch.object(tmp_project, "load_config", wraps=tmp_project.load_config) as load:
        assert _report(tmp_project) == [
            PlannedEvidenceGap("axle", "contract_tests", "missing", visible),
            PlannedEvidenceGap("wheel", "goodhart_tests", "missing", hidden),
        ]
    load.assert_called_once_with()
