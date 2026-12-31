"""Planned components need their own audit contract and both test sources."""

from __future__ import annotations

import builtins
import errno
import io
import logging
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

from pact.project import ProjectManager
from pact.schemas import ContractTestSuite, DecompositionTree
from tests.test_boundary_register import _contract, _tree
from tests.test_project import tmp_project as tmp_project
from tests.test_sync_visible_renames import (
    TYPESCRIPT,
    _archive,
    _save_hidden,
    _snapshot,
    _suite,
    project as project,
)


KINDS = ("contracts", "contract_tests", "goodhart_tests")
MISSING = r"\b(missing|absent|not found)\b"
NON_FILE = r"\b((not (a )?|non ?)(regular|file)|directory)\b"
BLANK = r"\b(blank|empty|whitespace)\b"
UNREADABLE = r"\b(unreadable|cannot read|read error|permission denied)\b"
CHANGED = r"\b(changed|replaced|inconsistent|unstable)\b"
PLAN = r"\b(plan|tree|decomposition)\b"


def _check(project: ProjectManager) -> list[str]:
    from pact.planned_evidence import check_planned_evidence

    findings = check_planned_evidence(project)
    assert isinstance(findings, list)
    # Inspect all reported data without depending on a particular record type.
    details = []
    for item in findings:
        if isinstance(item, BaseModel):
            item = item.model_dump()
        elif is_dataclass(item):
            item = asdict(item)
        # The temporary directory name can contain the expected reason.
        details.append(str(item).replace(str(project.audit_root), ""))
    return details


def _identifies(item, cid, kind):
    words = re.findall(r"\w+", item)
    return cid in words and kind in words


def _reason(item, pattern):
    return re.search(pattern, item.replace("_", " ").replace("-", " "), re.I)


def _expect(findings, *expected):
    assert len(findings) == len(expected), findings
    remaining = findings.copy()
    for cid, kind, reason in expected:
        matches = [item for item in remaining if _identifies(item, cid, kind)]
        assert len(matches) == 1, findings
        item, = matches
        remaining.remove(item)
        reasons = [p for p in (MISSING, NON_FILE, BLANK, UNREADABLE) if _reason(item, p)]
        assert reasons == [reason], item
    assert not remaining


def _expect_link_rejection(findings, kind):
    matches = [item for item in findings if _identifies(item, "spindle", kind)]
    assert matches, findings
    assert any(
        _reason(item, NON_FILE) or _reason(item, UNREADABLE)
        or _reason(item, r"link|alias|hidden|shared|unsafe|unverified|untrusted")
        for item in matches
    ), matches


def _plan(project, root, *children):
    tree = _tree(root, *children)
    tree.nodes[root].children = list(children)
    for cid in children:
        tree.nodes[cid].parent_id = root
        tree.nodes[cid].depth = 1
    project.save_tree(tree)


def _complete(project, cid):
    project.save_contract(_contract(cid))
    project.save_test_suite(_suite(cid))
    _save_hidden(project, cid)


def test_parent_needs_its_own_contract(tmp_project):
    _plan(tmp_project, "canopy", "twig")
    _complete(tmp_project, "twig")
    tmp_project.save_test_suite(_suite("canopy"))
    _save_hidden(tmp_project, "canopy")

    before = _snapshot(tmp_project.project_dir)
    _expect(_check(tmp_project), ("canopy", "contracts", MISSING))
    assert _snapshot(tmp_project.project_dir) == before
    tmp_project.save_contract(_contract("canopy"))
    assert _check(tmp_project) == []


@pytest.mark.parametrize("kind", ["contract_tests", "goodhart_tests"])
def test_typescript_needs_source_even_with_metadata_and_python(tmp_project, kind):
    tmp_project.config_path.write_text("language: typescript\n")
    _plan(tmp_project, "pebble")
    tmp_project.save_contract(_contract("pebble"))
    tmp_project.save_test_suite(ContractTestSuite(
        component_id="pebble", contract_version=1, test_language="typescript",
        generated_code=TYPESCRIPT,
    ))
    _save_hidden(tmp_project, "pebble")
    if kind == "contract_tests":
        source = tmp_project.test_code_path("pebble")
    else:
        source = tmp_project.goodhart_test_code_path("pebble")
    code = source.read_bytes()
    source.unlink()
    python = source.with_name(source.name.removesuffix(".test.ts") + ".py")
    python.write_text(_suite("pebble").generated_code)

    _expect(_check(tmp_project), ("pebble", kind, MISSING))
    source.write_bytes(code)
    assert _check(tmp_project) == []


def test_all_three_problems_are_reported_for_one_sibling(tmp_project):
    _plan(tmp_project, "root", "fern", "moss")
    _complete(tmp_project, "root")
    _complete(tmp_project, "moss")
    (tmp_project.contract_dir("fern") / "interface.json").mkdir()
    tmp_project.save_test_suite(_suite("fern"))
    _save_hidden(tmp_project, "fern")
    tmp_project.test_code_path("fern").write_bytes(b"")
    tmp_project.goodhart_test_code_path("fern").write_text("  \t \t")

    _expect(
        _check(tmp_project),
        ("fern", "contracts", NON_FILE),
        ("fern", "contract_tests", BLANK),
        ("fern", "goodhart_tests", BLANK),
    )


def test_complementary_suites_and_unplanned_component_cannot_fill_gaps(tmp_project):
    # All indexed nodes count, even when not reachable from root_id.
    tmp_project.save_tree(_tree("east", "west"))
    for cid in ("east", "west"):
        tmp_project.save_contract(_contract(cid))
    tmp_project.save_test_suite(_suite("east"))
    _save_hidden(tmp_project, "west")
    _complete(tmp_project, "dune")

    _expect(
        _check(tmp_project),
        ("east", "goodhart_tests", MISSING),
        ("west", "contract_tests", MISSING),
    )


def test_development_copy_does_not_fill_audit_gap(project, tmp_path):
    _plan(project, "spool")
    project.save_contract(_contract("spool"))
    _save_hidden(project, "spool")
    copy = project.dev_test_code_path("spool")
    copy.parent.mkdir(parents=True)
    copy.write_text(_suite("spool").generated_code)

    before = _snapshot(tmp_path)
    _expect(_check(project), ("spool", "contract_tests", MISSING))
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("reason", ["missing", "empty"])
def test_plan_required_without_scaffolding(tmp_path, reason):
    project = ProjectManager(tmp_path)
    if reason == "empty":
        missing, = _check(project)
        assert _reason(missing, MISSING)
        assert _snapshot(tmp_path) == {}
        project.save_tree(DecompositionTree(root_id="orchard", nodes={}))
    before = _snapshot(tmp_path)

    finding, = _check(project)
    assert _reason(finding, PLAN)
    assert bool(_reason(finding, MISSING)) == (reason == "missing")
    assert bool(_reason(finding, r"\b(empty|no nodes)\b")) == (reason == "empty")
    assert _snapshot(tmp_path) == before


def test_absent_component_directories_report_each_missing_file(tmp_project):
    _plan(tmp_project, "acorn")
    before = _snapshot(tmp_project.project_dir)
    _expect(_check(tmp_project), *(("acorn", kind, MISSING) for kind in KINDS))
    assert _snapshot(tmp_project.project_dir) == before


def _intercept(monkeypatch, during, *, lookups=False):
    """Cover Path.open, open and descriptor-relative opens, leaving open fds alone."""
    def wrap(original, *, opening=False):
        def intercepted(path, *args, **kwargs):
            if isinstance(path, int):
                return original(path, *args, **kwargs)
            with during(Path(os.fsdecode(path)).name, opening):
                return original(path, *args, **kwargs)

        return intercepted

    for module in (io, builtins, os):
        monkeypatch.setattr(module, "open", wrap(module.open, opening=True))
    if lookups:
        monkeypatch.setattr(os, "stat", wrap(os.stat))
        monkeypatch.setattr(os, "lstat", wrap(os.lstat))


def _swap_during_access(monkeypatch, active, alternate, use_alternate):
    """Replace a directory only during selected filesystem calls, even on retries."""
    parked = active.with_name("parked")
    swapping = False

    @contextmanager
    def swap(name, opening):
        nonlocal swapping
        if swapping or not use_alternate(name, opening):
            yield
            return
        swapping = True
        active.rename(parked)
        try:
            alternate.rename(active)
            try:
                yield
            finally:
                active.rename(alternate)
        finally:
            parked.rename(active)
            swapping = False

    _intercept(monkeypatch, swap, lookups=True)


@pytest.mark.parametrize("kind", ["plan", "contracts"])
def test_plan_and_suites_share_one_audit_root_with_contracts(project, tmp_path, monkeypatch, kind):
    _plan(project, "reed")
    _complete(project, "reed")
    source = project.tree_path
    if kind == "contracts":
        source = project.contract_dir("reed") / "interface.json"
    relative = source.relative_to(project.audit_root)
    alternate = tmp_path / "other"
    (alternate / relative).parent.mkdir(parents=True)
    source.rename(alternate / relative)

    def use_alternate(name, _opening):
        return name in (relative.parts[0], source.name)

    before = _snapshot(tmp_path)
    with monkeypatch.context() as patch:
        _swap_during_access(patch, project.audit_root, alternate, use_alternate)
        assert source.is_file() and source.read_bytes()
        findings = _check(project)
    assert _snapshot(tmp_path) == before
    assert any(
        _reason(item, CHANGED) or (
            _reason(item, MISSING)
            and (_reason(item, PLAN) if kind == "plan" else _identifies(item, "reed", kind))
        )
        for item in findings
    ), findings


@pytest.mark.parametrize("scope", ["audit", "component"])
def test_suites_cannot_be_combined_across_directory_swaps(project, tmp_path, monkeypatch, scope):
    other = ProjectManager(project.project_dir, audit_dir=tmp_path / "other")
    for manager in (project, other):
        _plan(manager, "reed")
        manager.save_contract(_contract("reed"))
    project.save_test_suite(_suite("reed"))
    _save_hidden(other, "reed")
    visible = project.test_code_path("reed")
    hidden = project.goodhart_test_code_path("reed")
    if scope == "audit":
        active, alternate = project.audit_root, other.audit_root
    else:
        active, alternate = visible.parent, other.test_code_path("reed").parent
    assert not hidden.exists()
    assert not other.test_code_path("reed").exists()
    read_visible = False

    def favor_requested_suite(name, opening):
        nonlocal read_visible
        if opening and name == visible.name:
            read_visible = True
        # Also catch opening a fresh directory descriptor for the second suite.
        reopen = opening and read_visible and name in (active.name, "tests", "reed")
        return reopen or name in (hidden.parent.name, hidden.name)

    before = _snapshot(tmp_path)
    with monkeypatch.context() as patch:
        _swap_during_access(patch, active, alternate, favor_requested_suite)
        # Independent path checks see a complete pair that never coexists.
        assert visible.is_file() and visible.read_bytes()
        assert hidden.is_file() and hidden.read_bytes()
        read_visible = False
        findings = _check(project)
    assert _snapshot(tmp_path) == before
    assert any(
        _reason(item, CHANGED)
        or (_reason(item, MISSING) and any(_identifies(item, "reed", kind) for kind in KINDS[1:]))
        for item in findings
    ), findings


@pytest.fixture
def spindle(tmp_project):
    _plan(tmp_project, "spindle")
    _complete(tmp_project, "spindle")
    return tmp_project


def _evidence(project, kind):
    return {
        "contracts": project.audit_root / "contracts" / "spindle" / "interface.json",
        "contract_tests": project.test_code_path("spindle"),
        "goodhart_tests": project.goodhart_test_code_path("spindle"),
    }[kind]


@pytest.mark.parametrize("kind", KINDS)
def test_directory_instead_of_one_file(spindle, kind):
    source = _evidence(spindle, kind)
    source.unlink()
    source.mkdir()
    _expect(_check(spindle), ("spindle", kind, NON_FILE))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("data", [b"", b" \r\n\t "])
def test_blank_file_with_other_evidence_complete(spindle, kind, data):
    _evidence(spindle, kind).write_bytes(data)
    _expect(_check(spindle), ("spindle", kind, BLANK))


@pytest.mark.parametrize("kind", KINDS)
def test_unreadable_file_is_distinct_from_missing_or_blank(spindle, monkeypatch, kind):
    source = _evidence(spindle, kind)

    @contextmanager
    def deny_read(name, opening):
        if opening and name == source.name:
            raise PermissionError(errno.EACCES, "Permission denied", name)
        yield

    with monkeypatch.context() as patch:
        _intercept(patch, deny_read)
        _expect(_check(spindle), ("spindle", kind, UNREADABLE))
    assert _check(spindle) == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("directory", [False, True])
def test_symbolic_link_to_ordinary_evidence_is_rejected(spindle, kind, directory):
    path = _evidence(spindle, kind)
    if directory:
        path = path.parent
    original = path.rename(path.with_name("original"))
    path.symlink_to(original.name, target_is_directory=directory)

    _expect_link_rejection(_check(spindle), kind)


@pytest.mark.parametrize("entry", [
    "decomposition/tree.json", "decomposition", "contracts", "tests",
])
def test_symlink_outside_the_audit_root_cannot_supply_evidence(spindle, tmp_path, entry):
    path = spindle.audit_root / entry
    outside = path.rename(tmp_path / "outside")
    path.symlink_to(outside, target_is_directory=outside.is_dir())
    before = _snapshot(tmp_path)

    assert _check(spindle)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("link", ["hardlink", "symlink"])
@pytest.mark.parametrize("archived", [False, True])
def test_visible_alias_of_hidden_source_is_rejected(spindle, link, archived, capsys, caplog):
    visible = spindle.test_code_path("spindle")
    hidden = spindle.goodhart_test_code_path("spindle")
    if archived:
        archive = hidden.parent.rename(visible.parent / "archive")
        _save_hidden(spindle, "spindle")
        hidden = archive / hidden.name
        hidden.write_text("def test_archived_private_case(): pass\n")
    visible.unlink()
    if link == "hardlink":
        visible.hardlink_to(hidden)
    else:
        visible.symlink_to(hidden)

    with caplog.at_level(logging.DEBUG):
        findings = _check(spindle)
    _expect_link_rejection(findings, "contract_tests")
    captured = capsys.readouterr()
    output = str(findings) + captured.out + captured.err + caplog.text
    assert "hidden_source_spindle" not in output
    assert "archived_private_case" not in output

    visible.unlink()
    spindle.save_test_suite(_suite("spindle"))
    backup = visible.parent / "backup"
    backup.mkdir()
    (backup / visible.name).hardlink_to(visible)
    assert _check(spindle) == []


def test_verified_visible_link_in_a_sibling_archive(spindle):
    spindle.save_test_suite(_suite("loom"))
    other = spindle.test_code_path("loom")
    other.unlink()
    other.hardlink_to(spindle.test_code_path("spindle"))
    _archive(other.parent)

    assert _check(spindle) == []


def test_sources_without_metadata_are_neither_run_nor_disclosed(tmp_project, capsys, caplog):
    _plan(tmp_project, "plum")
    tmp_project.save_contract(_contract("plum"))
    marker = tmp_project.project_dir / "executed"
    sources = (tmp_project.test_code_path("plum"), tmp_project.goodhart_test_code_path("plum"))
    for source in sources:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).touch()\n"
            "def test_private_plum_sample(): assert False\n"
        )

    before = _snapshot(tmp_project.project_dir)
    with caplog.at_level(logging.DEBUG):
        assert _check(tmp_project) == []
    assert _snapshot(tmp_project.project_dir) == before
    captured = capsys.readouterr()
    assert "private_plum_sample" not in captured.out + captured.err + caplog.text


@pytest.mark.parametrize("target", ["audit", "code"])
def test_replaced_ancestor_cannot_redirect_reads(tmp_path, monkeypatch, target):
    code = tmp_path / "code" / "project"
    code.mkdir(parents=True)
    project = ProjectManager(code, audit_dir=tmp_path / "audit" / "records")
    project.config_path.write_text("language: python\n")
    _plan(project, "reed")
    _complete(project, "reed")

    # ProjectManager resolves its paths at construction. Replace an ancestor
    # afterwards, leaving the final directory and every file a regular entry.
    ancestor = tmp_path / target
    moved = ancestor.rename(tmp_path / "outside")
    ancestor.symlink_to(moved, target_is_directory=True)
    forbidden = "tree.json" if target == "audit" else "pact.yaml"

    @contextmanager
    def check_access(name, opening):
        if opening:
            assert name != forbidden
        yield

    before = _snapshot(tmp_path)
    with monkeypatch.context() as patch:
        _intercept(patch, check_access)
        findings = _check(project)
    assert any(_reason(item, r"symlink|symbolic link") for item in findings), findings
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("section,trigger", [("contracts", "tests"), ("tests", "contracts")])
@pytest.mark.parametrize("nested", [False, True])
def test_components_cannot_take_turns_supplying_evidence(
    project, tmp_path, monkeypatch, section, trigger, nested,
):
    # With nested IDs even the top-level directory stays unchanged. Only
    # checking the same component again can reveal the intervening move.
    east, west = ("east/leaf", "west/leaf") if nested else ("east", "west")
    _plan(project, east, west)
    parent = project.audit_root / section
    parked = tmp_path / "parked"
    for cid in (east, west):
        _complete(project, cid)
        (parked / cid).parent.mkdir(parents=True, exist_ok=True)
    current, waiting = (east, west) if section == "contracts" else (west, east)
    (parent / waiting).rename(parked / waiting)
    generation = 0

    @contextmanager
    def rotate(name, opening):
        nonlocal current, waiting, generation
        if opening and name == trigger:
            # Swap between visits to the other section, including on recheck.
            # File identities stay fixed, but the two components never coexist.
            (parent / current).rename(parked / current)
            (parked / waiting).rename(parent / waiting)
            # Distinct timestamps even on filesystems with coarse clocks.
            generation += 1
            os.utime((parent / waiting).parent, (generation, generation))
            current, waiting = waiting, current
        yield

    with monkeypatch.context() as patch:
        _intercept(patch, rotate)
        findings = _check(project)
    assert any(_reason(item, CHANGED) or _reason(item, MISSING) for item in findings), findings


@pytest.mark.parametrize("cid,alias", [("reed", "./reed"), ("bin/reed", "bin//reed/")])
def test_distinct_plan_keys_cannot_share_one_directory(project, cid, alias):
    _plan(project, cid, alias)
    _complete(project, cid)
    assert project.test_code_path(cid).samefile(project.test_code_path(alias))

    findings = _check(project)
    assert any(
        alias in item and _reason(item, r"alias|duplicate|shared|invalid component")
        for item in findings
    ), findings
    _plan(project, alias)
    assert _check(project) == []


def test_case_variants_follow_the_filesystem_directory_identity(project):
    _plan(project, "reed", "Reed")
    for cid in ("reed", "Reed"):
        _complete(project, cid)
    lower = project.test_code_path("reed").parent
    upper = project.test_code_path("Reed").parent

    findings = _check(project)
    if lower.samefile(upper):
        assert any(
            _identifies(item, "Reed", "contract_tests") and _reason(item, r"alias")
            for item in findings
        ), findings
    else:
        assert findings == []


def test_separate_component_directories_can_share_visible_source(project):
    _plan(project, "east", "west")
    for cid in ("east", "west"):
        _complete(project, cid)
    west = project.test_code_path("west")
    west.unlink()
    west.hardlink_to(project.test_code_path("east"))

    assert _check(project) == []


@pytest.mark.parametrize("kind", KINDS[1:])
def test_python_source_encoding_from_second_line(spindle, kind):
    source = _evidence(spindle, kind)
    source.write_bytes(
        b"#!/usr/bin/python3\n# -*- coding: latin-1 -*-\n"
        b"def test_sample(): assert 'caf\xe9'\n"
    )
    assert _check(spindle) == []


@pytest.mark.parametrize("kind", KINDS[1:])
def test_unknown_python_source_encoding_is_unreadable(spindle, kind):
    _evidence(spindle, kind).write_bytes(b"# coding: private-unknown\npass\n")
    findings = _check(spindle)
    _expect(findings, ("spindle", kind, UNREADABLE))
    assert "private-unknown" not in str(findings)


@pytest.mark.parametrize("config", ["language: [\n", "- python\n", "[]\n", "language: [python]\n"])
def test_bad_project_config_does_not_blame_the_plan(project, config):
    _plan(project, "reed")
    _complete(project, "reed")
    project.config_path.write_text(config)

    finding, = _check(project)
    assert _reason(finding, r"\bconfig\b")
    assert _reason(finding, UNREADABLE)
    assert not _reason(finding, PLAN)


@pytest.mark.parametrize("restore", [False, True])
def test_split_project_reports_language_change_during_check(project, monkeypatch, restore):
    _plan(project, "reed")
    _complete(project, "reed")
    project.config_path.write_text("language: python\n")

    @contextmanager
    def switch_language(name, opening):
        if opening and name == "contract_test.py":
            project.config_path.write_text("language: typescript\n")
        if restore and opening and name == "goodhart_test.py":
            project.config_path.write_text("language: python")
        yield

    with monkeypatch.context() as patch:
        _intercept(patch, switch_language)
        finding, = _check(project)
    assert _reason(finding, r"\bconfig\b")
    assert _reason(finding, CHANGED)


@pytest.mark.parametrize("entry,repeat", [("code", False), ("code", True), ("pact.yaml", False)])
def test_split_project_cannot_default_to_python_during_rename(project, monkeypatch, entry, repeat):
    project.config_path.write_text("language: typescript\n")
    _plan(project, "reed")
    project.save_contract(_contract("reed"))
    visible = project.test_code_path("reed").with_name("contract_test.py")
    hidden = project.goodhart_test_code_path("reed").with_name("goodhart_test.py")
    hidden.parent.mkdir(parents=True)
    visible.write_text(_suite("reed").generated_code)
    target = project.project_dir if entry == "code" else project.config_path
    renamed = created = False

    @contextmanager
    def interrupt_lookup(name, opening):
        nonlocal renamed, created
        if not opening and name == target.name and (repeat or not renamed):
            renamed = True
            parked = target.rename(target.with_name("parked"))
            try:
                yield
            finally:
                parked.rename(target)
                if repeat:
                    # A second lookup alone would see the same absence.
                    os.utime(target.parent, (1, 1))
            return
        if name == visible.name and not created:
            # The Python pair becomes complete only after TypeScript is back.
            created = True
            hidden.write_text("def test_hidden(): pass\n")
        yield

    with monkeypatch.context() as patch:
        _intercept(patch, interrupt_lookup, lookups=True)
        findings = _check(project)
    assert renamed and created
    finding, = findings
    assert _reason(finding, r"\bconfig\b")
    assert _reason(finding, CHANGED)
    _expect(_check(project), *(("reed", kind, MISSING) for kind in KINDS[1:]))


@pytest.mark.parametrize("missing_code", [False, True])
def test_split_project_without_config_defaults_to_python(project, missing_code):
    _plan(project, "reed")
    _complete(project, "reed")
    if missing_code:
        project.project_dir.rename(project.project_dir.with_name("parked"))
    assert project.language == "python"
    assert _check(project) == []
    assert project.project_dir.exists() != missing_code
    project.goodhart_test_code_path("reed").unlink()
    _expect(_check(project), ("reed", "goodhart_tests", MISSING))


@pytest.mark.parametrize("alternate_code", [False, True])
def test_swapped_code_ancestor_cannot_supply_python_default(tmp_path, monkeypatch, alternate_code):
    workspace = tmp_path / "workspace"
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    if alternate_code:
        (alternate / "code").mkdir()
    project = ProjectManager(workspace / "code", audit_dir=tmp_path / "audit")
    project.project_dir.mkdir(parents=True)
    _plan(project, "reed")
    _complete(project, "reed")
    visible = project.test_code_path("reed")
    hidden = project.goodhart_test_code_path("reed")
    hidden.unlink()
    project.config_path.write_text("language: typescript\n")
    os.utime(tmp_path, (1, 1))
    swaps = 0

    def favor_alternate(name, opening):
        nonlocal swaps
        if name == workspace.name:
            swaps += 1
            # Make each move observable even with coarse timestamps.
            os.utime(alternate, (swaps, swaps))
            return True
        if opening and name == visible.name:
            hidden.write_text("def test_hidden(): pass\n")
        return False

    with monkeypatch.context() as patch:
        _swap_during_access(patch, workspace, alternate, favor_alternate)
        findings = _check(project)
    assert swaps
    finding, = findings
    assert _reason(finding, r"\bconfig\b")
    assert _reason(finding, CHANGED)
    _expect(_check(project), *(("reed", kind, MISSING) for kind in KINDS[1:]))


@pytest.mark.parametrize("trigger,both_levels", [
    ("contract_test.py", False), ("contract_test.py", True), ("shared", True),
])
def test_unrelated_sibling_does_not_invalidate_project_roots(
    tmp_path, monkeypatch, trigger, both_levels,
):
    shared = tmp_path / "shared"
    project = ProjectManager(shared / "code", audit_dir=shared / "audit")
    project.project_dir.mkdir(parents=True)
    _plan(project, "reed")
    _complete(project, "reed")
    sibling = shared / "sibling"
    os.utime(shared, (1, 1))
    os.utime(tmp_path, (1, 1))

    @contextmanager
    def add_sibling(name, opening):
        if opening and name == trigger and not sibling.exists():
            sibling.mkdir()
            if both_levels:
                (tmp_path / "unrelated").mkdir()
        yield

    with monkeypatch.context() as patch:
        _intercept(patch, add_sibling)
        assert _check(project) == []
    assert sibling.is_dir()


def test_in_place_edits_cannot_supply_complementary_suites(spindle, monkeypatch):
    visible = spindle.test_code_path("spindle")
    hidden = spindle.goodhart_test_code_path("spindle")
    content = hidden.read_bytes()
    hidden.write_bytes(b"")
    _expect(_check(spindle), ("spindle", "goodhart_tests", BLANK))
    edited = False

    @contextmanager
    def edit_in_place(name, opening):
        nonlocal edited
        if not edited and not opening and name == hidden.name:
            # Neither directory nor file identity changes.
            edited = True
            visible.write_bytes(b"")
            hidden.write_bytes(content)
        yield

    with monkeypatch.context() as patch:
        _intercept(patch, edit_in_place, lookups=True)
        finding, = _check(spindle)
    assert edited
    assert _identifies(finding, "spindle", "contract_tests")
    assert _reason(finding, CHANGED)
    _expect(_check(spindle), ("spindle", "contract_tests", BLANK))


@pytest.mark.parametrize("kind", KINDS[1:])
def test_python_source_encoding_with_cr_only_lines(spindle, kind):
    source = _evidence(spindle, kind)
    source.write_bytes(
        b"#!/usr/bin/python3\r# coding: latin-1\rdef test_sample(): assert 'caf\xe9'\r"
    )
    assert _check(spindle) == []
    source.write_bytes(b"# no declaration\rpass\r# caf\xe9\r")
    _expect(_check(spindle), ("spindle", kind, UNREADABLE))


@pytest.mark.parametrize("header", [
    b"# coding: latin-1; caf\xe9\n",
    b"# caf\xe9\n# coding: latin-1\n",
])
def test_declared_python_encoding_applies_to_header_comments(spindle, header):
    source = spindle.test_code_path("spindle")
    source.write_bytes(header + b"def test_sample(): pass\n")
    assert _check(spindle) == []
    source.write_bytes(header.replace(b"latin-1", b"utf-8") + b"pass\n")
    _expect(_check(spindle), ("spindle", "contract_tests", UNREADABLE))


@pytest.mark.parametrize("kind", KINDS[1:])
def test_typescript_bom_does_not_supply_evidence(tmp_project, kind):
    tmp_project.config_path.write_text("language: typescript\n")
    _plan(tmp_project, "spindle")
    _complete(tmp_project, "spindle")
    source = _evidence(tmp_project, kind)
    source.write_text("\ufeff \t\r\n")
    _expect(_check(tmp_project), ("spindle", kind, BLANK))
    source.write_text("\ufeff" + TYPESCRIPT)
    assert _check(tmp_project) == []
    source.write_bytes(b"\xef\xbb")
    _expect(_check(tmp_project), ("spindle", kind, UNREADABLE))
