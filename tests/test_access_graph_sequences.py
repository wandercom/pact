"""Dependency identity across contract edits, interrupted saves, and reloads."""

from __future__ import annotations

import builtins
import fcntl
import hashlib
import io
import json
import os
import random
import stat
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from pact.access_graph import generate_access_graph, save_access_graph
from pact.certification import verify_artifact_hashes
from pact.cli import cmd_sentinel_push_contract
from pact.contracts import validate_all_contracts, validate_contract_incremental
from pact.project import ProjectManager
from pact.schemas import CertificationArtifact
from tests.test_external_deps import _make_contract, _make_suite, _make_tree
from tests.test_project import tmp_project as tmp_project


SHOW_EDGES = {
    ("show", "rise"),
    ("show", "fall"),
    ("show", "paper_moon"),
    ("rise", "paper_moon"),
    ("fall", "paper_moon"),
}
TWO_PROP_EDGES = {
    ("show", "paper_moon"),
    ("show", "moon_paper"),
    ("show", "rise"),
    ("rise", "paper_moon"),
}


def _save_show(project, children, **dependencies):
    project.save_tree(_make_tree("show", *children))
    for cid in ["show", *children]:
        deps = children if cid == "show" else dependencies.get(cid, [])
        project.save_contract(_make_contract(cid, deps))
        project.save_test_suite(_make_suite(cid))


@pytest.fixture
def show(tmp_project: ProjectManager) -> ProjectManager:
    _save_show(
        tmp_project, ["rise", "fall", "paper_moon"],
        rise=["paper_moon"], fall=["paper_moon"],
    )
    return tmp_project


def _edit(project, cid, deps):
    contract = project.load_contract(cid)
    assert contract is not None
    contract.dependencies = deps
    project.save_contract(contract)


def _validate(project):
    tree = project.load_tree()
    assert tree is not None
    return validate_all_contracts(
        tree, project.load_all_contracts(), project.load_all_test_suites(), project.project_dir,
    )


def _assert_valid(project, cid):
    gate = _validate(project)
    assert gate.passed, gate.details
    contracts = project.load_all_contracts()
    assert validate_contract_incremental(contracts[cid], contracts) == []


def _saved_graph(project):
    return json.loads((project.project_dir / "access_graph.json").read_text())


def _graphs(project):
    graph = generate_access_graph(project)
    save_access_graph(project, graph)
    return graph, _saved_graph(project)


def _assert_edges(graph, expected, context=None):
    pairs = [(edge["from"], edge["to"]) for edge in graph["edges"]]
    assert set(pairs) == expected, context
    assert len(pairs) == len(expected), context


@pytest.mark.parametrize("alias", ["PAPER_MOON", "moon_paper"])
def test_single_scene_edit(show, alias):
    _edit(show, "rise", [alias])
    _assert_valid(show, "rise")
    for graph in _graphs(show):
        _assert_edges(graph, SHOW_EDGES)


def test_repeated_exact_dependency(show):
    _edit(show, "rise", ["paper_moon", "paper_moon"])
    _assert_valid(show, "rise")
    for graph in _graphs(show):
        _assert_edges(graph, SHOW_EDGES)


@pytest.mark.parametrize("deps", [
    ["paper_moon", "paper_moon", "PAPER_MOON", "moon_paper"],
    ["moon_paper"],
])
def test_distinct_edges_use_resolved_target_tiers(show, deps):
    contracts = show.load_all_contracts()
    rise = contracts["rise"]
    rise.dependencies = deps
    rise.data_access.reads = ["blue", "gold"]
    rise.data_access.rationale = "Read both colors to select the rising moon."
    show.save_contract(rise)
    prop = contracts["paper_moon"]
    prop.data_access.writes = ["gold"]
    prop.data_access.rationale = "Paint the moon gold for the evening scene."
    show.save_contract(prop)
    _edit(show, "fall", ["PAPER_MOON"])

    _assert_valid(show, "rise")
    for graph in _graphs(show):
        _assert_edges(graph, SHOW_EDGES)
        edge = next(e for e in graph["edges"] if e["from"] == "rise")
        assert edge["data_tiers_in_flight"] == ["gold"]


@pytest.fixture(params=[False, True], ids=["forward", "reverse"])
def ordered_project(tmp_project, request, monkeypatch):
    # Keep the tree fixed and vary directory load order, including on retries.
    load = tmp_project.load_all_contracts

    def ordered():
        contracts = load()
        return {cid: contracts[cid] for cid in sorted(contracts, reverse=request.param)}

    monkeypatch.setattr(tmp_project, "load_all_contracts", ordered)
    return tmp_project


@pytest.mark.parametrize("deps", [
    ["light_paper_moon", "moon_light_paper"],
    ["moon_light_paper"],
])
def test_requester_excluded_from_alias_candidates(ordered_project, deps):
    project = ordered_project
    children = ["light_paper_moon", "paper_moon_light"]
    _save_show(project, children, paper_moon_light=deps)
    _assert_valid(project, "paper_moon_light")
    expected = {("show", cid) for cid in children}
    expected.add(("paper_moon_light", "light_paper_moon"))
    for graph in _graphs(project):
        _assert_edges(graph, expected)


def test_requester_sorts_before_the_only_other_candidate(ordered_project):
    children = ["light_paper_moon", "paper_moon_light"]
    _save_show(ordered_project, children, light_paper_moon=["moon_light_paper"])
    _assert_valid(ordered_project, "light_paper_moon")
    expected = {("show", cid) for cid in children}
    for graph in _graphs(ordered_project):
        _assert_edges(graph, expected | {("light_paper_moon", "paper_moon_light")})


@pytest.fixture
def ambiguous_show(ordered_project):
    _save_show(
        ordered_project, ["paper_moon_light", "light_paper_moon", "rise", "fall"],
        rise=["paper_moon_light", "moon_light_paper"], fall=["paper_moon_light"],
    )
    return ordered_project


def _assert_ambiguous(errors, spelling):
    assert any("ambig" in e.lower() and spelling in e for e in errors), errors


def test_full_validation_rejects_word_tie(ambiguous_show):
    gate = _validate(ambiguous_show)
    assert not gate.passed
    _assert_ambiguous(gate.details, "moon_light_paper")


def test_incremental_validation_rejects_word_tie(ambiguous_show):
    contracts = ambiguous_show.load_all_contracts()
    errors = validate_contract_incremental(contracts["rise"], contracts)
    _assert_ambiguous(errors, "moon_light_paper")


def test_ambiguous_edge_during_tree_replacement_and_correction(ambiguous_show):
    project = ambiguous_show
    expected = {
        ("show", "paper_moon_light"), ("show", "light_paper_moon"),
        ("show", "rise"), ("show", "fall"),
        ("rise", "paper_moon_light"), ("fall", "paper_moon_light"),
    }
    tree = project.tree_path.read_text()
    for contents in (tree, '{"nodes":', tree):
        project.tree_path.write_text(contents)
        for graph in _graphs(project):
            _assert_edges(graph, expected)

    _edit(project, "rise", ["paper_moon_light", "light_paper_moon"])
    _assert_valid(project, "rise")
    for graph in _graphs(project):
        _assert_edges(graph, expected | {("rise", "light_paper_moon")})


def test_ambiguous_alias_alone_has_no_target(ambiguous_show):
    _edit(ambiguous_show, "rise", ["moon_light_paper"])
    for graph in _graphs(ambiguous_show):
        assert not any(e["from"] == "rise" for e in graph["edges"])


@pytest.fixture
def case_tie(tmp_project, monkeypatch):
    # Case-only IDs can coexist in a mapping even on case-insensitive disks.
    children = ["rise", "paper_moon", "Paper_Moon", "moon_paper"]
    tree = _make_tree("show", *children)
    contracts = {cid: _make_contract(cid) for cid in tree.nodes}
    contracts["rise"].dependencies = ["PAPER_MOON"]
    tmp_project.save_tree(tree)
    monkeypatch.setattr(tmp_project, "load_all_contracts", lambda: contracts)
    monkeypatch.setattr(tmp_project, "load_all_test_suites", lambda: {
        cid: _make_suite(cid) for cid in tree.nodes
    })
    return tmp_project


def test_full_validation_rejects_case_tie(case_tie):
    gate = _validate(case_tie)
    assert not gate.passed
    _assert_ambiguous(gate.details, "PAPER_MOON")


def test_incremental_validation_rejects_case_tie(case_tie):
    contracts = case_tie.load_all_contracts()
    errors = validate_contract_incremental(contracts["rise"], contracts)
    _assert_ambiguous(errors, "PAPER_MOON")


def test_case_tie_does_not_fall_back_to_word_match(case_tie):
    for graph in _graphs(case_tie):
        _assert_edges(graph, set())


def test_repeated_words_and_unrelated_external_names(tmp_project):
    children = ["rise", "paper_moon_moon", "paper_paper_moon"]
    _save_show(
        tmp_project, children,
        rise=["moon_paper_moon", "paper_moon", "theater.curtain"],
    )
    _assert_valid(tmp_project, "rise")
    expected = {("show", cid) for cid in children}
    for graph in _graphs(tmp_project):
        _assert_edges(graph, expected | {("rise", "paper_moon_moon")})


@pytest.mark.parametrize(("forward", "back"), [
    ("PAPER_MOON", "rise"),
    ("moon_paper", "rise"),
    ("paper_moon", "RISE"),
])
def test_incremental_cycle_uses_resolved_names(forward, back):
    rise = _make_contract("rise", [forward])
    existing = {"paper_moon": _make_contract("paper_moon", [back])}
    errors = validate_contract_incremental(rise, existing)
    assert any("circular" in e.lower() or "cycle" in e.lower() for e in errors), errors


@pytest.fixture
def two_props(tmp_project):
    _save_show(tmp_project, ["paper_moon", "moon_paper", "rise"], rise=["paper_moon"])
    return tmp_project


def test_case_match_precedes_word_match(two_props):
    _edit(two_props, "rise", ["PAPER_MOON"])
    _assert_valid(two_props, "rise")
    for graph in _graphs(two_props):
        _assert_edges(graph, TWO_PROP_EDGES)


def test_case_alias_survives_reload_without_readable_tree(two_props):
    _edit(two_props, "rise", ["PAPER_MOON"])
    two_props.tree_path.write_text('{"nodes":')
    reader = ProjectManager(two_props.project_dir)
    for graph in _graphs(reader):
        _assert_edges(graph, TWO_PROP_EDGES)


def test_exact_self_reference_cannot_be_reassigned(two_props):
    _edit(two_props, "paper_moon", ["paper_moon"])
    for graph in _graphs(two_props):
        _assert_edges(graph, TWO_PROP_EDGES)


def test_case_only_self_reference_cannot_be_reassigned(two_props):
    _edit(two_props, "paper_moon", ["PAPER_MOON"])
    for graph in _graphs(two_props):
        _assert_edges(graph, TWO_PROP_EDGES)
    contracts = two_props.load_all_contracts()
    errors = validate_contract_incremental(contracts["paper_moon"], contracts)
    assert any("circular" in e.lower() for e in errors), errors
    assert not _validate(two_props).passed


@pytest.mark.parametrize("via_fall", [False, True])
def test_full_validation_rejects_resolved_cycle(show, via_fall):
    _edit(show, "rise", ["moon_paper"])
    _edit(show, "paper_moon", ["FALL" if via_fall else "RISE"])
    if via_fall:
        _edit(show, "fall", ["RISE"])
    gate = _validate(show)
    assert not gate.passed
    assert any(
        "cycle" in e.lower() and "rise" in e and "paper_moon" in e
        for e in gate.details
    ), gate.details
    contracts = show.load_all_contracts()
    errors = validate_contract_incremental(contracts["rise"], contracts)
    assert any("circular" in e.lower() for e in errors), errors


@pytest.mark.parametrize("missing", [False, True])
def test_tree_only_target_reserved_before_first_contract_save(tmp_project, missing):
    project = tmp_project
    _save_show(project, ["rise", "moon_paper"], rise=["paper_moon"])
    project.save_tree(_make_tree("show", "rise", "moon_paper", "paper_moon"))
    assert not (project.project_dir / "contracts" / "paper_moon").exists()
    expected = {("show", "rise"), ("show", "moon_paper")}
    _assert_edges(generate_access_graph(project), expected)
    if missing:
        project.tree_path.unlink()
    else:
        project.tree_path.write_text('{"nodes":')
    reader = ProjectManager(project.project_dir)
    for graph in _graphs(reader):
        _assert_edges(graph, expected)
    contracts = reader.load_all_contracts()
    errors = validate_contract_incremental(contracts["rise"], contracts)
    assert any("rise" in e and "paper_moon" in e and "no contract" in e for e in errors)


@pytest.mark.parametrize("tree_only_target", [True, False])
def test_legacy_tree_membership_survives_reload(tmp_project, tree_only_target):
    project = tmp_project
    ids = ["show", "rise", "moon_paper"]
    # Base projects wrote tree.json before contracts, without a membership file.
    tree_ids = ids + ["paper_moon"] if tree_only_target else ids
    tree = _make_tree(*tree_ids)
    original = tree.model_dump_json(indent=2)
    project.tree_path.write_text(original)
    for cid in ids:
        project.save_contract(_make_contract(cid, ["paper_moon"] if cid == "rise" else []))
    # Status reads just the tree and must leave the project untouched.
    assert project.load_tree() == tree
    assert not project.tree_path.with_name("component_ids.json").exists()

    expected = set() if tree_only_target else {("rise", "moon_paper")}
    for contents in (None, '{"nodes":', original):
        if contents is not None:
            project.tree_path.write_text(contents)
        reader = ProjectManager(project.project_dir)
        for graph in _graphs(reader):
            _assert_edges(graph, expected)
        contracts = reader.load_all_contracts()
        errors = validate_contract_incremental(contracts["rise"], contracts)
        if tree_only_target:
            assert any("rise" in e and "paper_moon" in e and "no contract" in e for e in errors)
        else:
            assert errors == []


def test_contract_load_refreshes_stale_membership(tmp_project):
    project = tmp_project
    _save_show(project, ["rise", "moon_paper"], rise=["paper_moon"])
    target = project.tree_path.with_name("legacy.json")
    project.tree_path.rename(target)
    project.tree_path.symlink_to(target.name)
    exact = _make_tree("show", "rise", "moon_paper", "paper_moon")
    edges = {("show", "rise"), ("show", "moon_paper")}
    for contents, expected in [
        (exact.model_dump_json(), edges),
        ('{"root_id": "show"}', edges | {("rise", "moon_paper")}),
    ]:
        target.write_text(contents)
        project.load_all_contracts()
        target.unlink()
        for graph in _graphs(ProjectManager(project.project_dir)):
            _assert_edges(graph, expected)
        assert project.tree_path.is_symlink()


@pytest.mark.parametrize("failure", ["directory", "lock"])
def test_unwritable_membership_does_not_hide_readable_tree(tmp_project, monkeypatch, failure):
    project = tmp_project
    project.save_contract(_make_contract("rise", ["paper_moon"]))
    project.save_contract(_make_contract("moon_paper"))
    tree = _make_tree("show", "rise", "moon_paper", "paper_moon")
    project.tree_path.write_text(tree.model_dump_json())
    if failure == "directory":
        project.tree_path.with_name("component_ids.json").mkdir()
    else:
        def unavailable(fd, operation):
            raise OSError("lock unavailable")

        monkeypatch.setattr(fcntl, "flock", unavailable)
    for graph in _graphs(project):
        _assert_edges(graph, set())


@pytest.mark.parametrize("artifact", ["tree", "interface"])
@pytest.mark.parametrize("dangling", [False, True])
def test_atomic_save_preserves_linked_artifact(tmp_project, artifact, dangling):
    project = tmp_project
    if artifact == "tree":
        path = project.tree_path
        value = _make_tree("show", "rise")
        save = project.save_tree
    else:
        path = project.contract_dir("rise") / "interface.json"
        value = _make_contract("rise", ["paper_moon"])
        save = project.save_contract
    target = path.with_name("s" * 230 + ".json" if dangling else "shared.json")
    if not dangling:
        target.write_text("{}")
    path.symlink_to(target.name)
    save(value)
    assert path.is_symlink()
    assert json.loads(target.read_text()) == value.model_dump(mode="json")


def test_overlapping_tree_saves_keep_last_membership(tmp_project, monkeypatch):
    project = tmp_project
    other = ProjectManager(project.project_dir)
    _save_show(project, ["rise", "moon_paper"], rise=["paper_moon"])
    first = _make_tree("show", "rise", "moon_paper", "fall")
    last = _make_tree("show", "rise", "moon_paper", "paper_moon")
    resume = Event()
    pending = []
    flock = fcntl.flock
    publish = project._atomic_write_text

    def probe(fd, operation):
        if operation == fcntl.LOCK_EX:
            try:
                return flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                resume.set()
        return flock(fd, operation)

    def overlap(path, text):
        publish(path, text)
        if path == project.tree_path:
            # Resume when the second writer either blocks or finishes its save.
            future = worker.submit(other.save_tree, last)
            pending.append(future)
            future.add_done_callback(lambda _: resume.set())
            assert resume.wait(5)

    monkeypatch.setattr(fcntl, "flock", probe)
    monkeypatch.setattr(project, "_atomic_write_text", overlap)
    with ThreadPoolExecutor(max_workers=1) as worker:
        project.save_tree(first)
    assert len(pending) == 1
    pending[0].result()
    assert json.loads(project.tree_path.read_text()) == last.model_dump(mode="json")
    project.tree_path.write_text('{"nodes":')
    for graph in _graphs(ProjectManager(project.project_dir)):
        _assert_edges(graph, {("show", "rise"), ("show", "moon_paper")})


@pytest.mark.parametrize("failure", ["before_ids", "after_ids", "before_tree", "after_tree"])
def test_interrupted_save_keeps_published_membership(tmp_project, monkeypatch, failure):
    project = tmp_project
    _save_show(project, ["rise", "moon_paper"], rise=["paper_moon"])
    prior = _make_tree("show", "rise", "moon_paper", "paper_moon")
    updated = _make_tree("show", "rise", "moon_paper")
    project.save_tree(prior)
    replace = os.replace

    def interrupt(source, destination):
        name = "tree" if destination == project.tree_path else "ids"
        if failure == f"before_{name}":
            raise OSError("interrupted publication")
        replace(source, destination)
        if failure == f"after_{name}":
            patch.setattr(os, "replace", replace)
            raise OSError("interrupted publication")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            project.save_tree(updated)
    expected = {("show", "rise"), ("show", "moon_paper")}
    published = prior
    if failure == "after_tree":
        published = updated
        expected.add(("rise", "moon_paper"))
    assert json.loads(project.tree_path.read_text()) == published.model_dump(mode="json")
    project.tree_path.unlink()
    for graph in _graphs(ProjectManager(project.project_dir)):
        _assert_edges(graph, expected)


def test_certification_directory_does_not_reserve_external_name(show):
    _edit(show, "rise", ["paper_moon", "theater.curtain"])
    cert = CertificationArtifact(contract_hashes={"theater.curtain": "old"})
    assert verify_artifact_hashes(cert, show)
    reader = ProjectManager(show.project_dir)
    _assert_valid(reader, "rise")
    for graph in _graphs(reader):
        _assert_edges(graph, SHOW_EDGES)


def test_unrelated_dangling_link_does_not_reserve_external_name(show):
    link = show.project_dir / "contracts" / "theater.curtain"
    link.symlink_to("missing", target_is_directory=True)
    _edit(show, "rise", ["paper_moon", link.name])
    reader = ProjectManager(show.project_dir)
    _assert_valid(reader, "rise")
    for graph in _graphs(reader):
        _assert_edges(graph, SHOW_EDGES)


@pytest.mark.parametrize("contents", ['["theater.curtain"]', '[null, 0]', '{"unfinished":'])
def test_preexisting_file_is_not_a_contract_cache(tmp_project, contents):
    path = tmp_project.tree_path.with_name("contract_ids.json")
    path.write_text(contents)
    _save_show(tmp_project, ["rise"], rise=["theater.curtain"])
    _assert_valid(tmp_project, "rise")
    for graph in _graphs(tmp_project):
        _assert_edges(graph, {("show", "rise")})
    assert path.read_text() == contents


def test_legacy_offline_interface_link_reserves_exact_name(tmp_project):
    _save_show(tmp_project, ["rise", "moon_paper"], rise=["paper_moon"])
    path = tmp_project.contract_dir("paper_moon") / "interface.json"
    path.symlink_to("missing.json")
    reader = ProjectManager(tmp_project.project_dir)
    for graph in _graphs(reader):
        _assert_edges(graph, {("show", "rise"), ("show", "moon_paper")})
    gate = _validate(reader)
    assert not gate.passed
    assert any("rise" in e and "paper_moon" in e and "no contract" in e for e in gate.details)
    assert path.is_symlink()


@pytest.mark.parametrize("legacy", [False, True])
def test_offline_contract_identity_without_suite(tmp_project, tmp_path, legacy):
    _save_show(tmp_project, ["rise", "moon_paper"], rise=["PAPER_MOON"])
    contract = _make_contract("paper_moon")
    if legacy:
        path = tmp_project.contract_dir("paper_moon") / "interface.json"
        path.write_text(contract.model_dump_json())
        assert tmp_project.load_all_contracts()["paper_moon"] == contract
    else:
        # No reader or test suite between publication and the outage.
        tmp_project.save_contract(contract)
    tmp_project.contract_dir("paper_moon").rename(tmp_path / "offline")
    tmp_project.save_tree(_make_tree("show", "rise", "moon_paper"))
    tmp_project.tree_path.unlink()
    reader = ProjectManager(tmp_project.project_dir)
    for graph in _graphs(reader):
        _assert_edges(graph, {("show", "rise"), ("show", "moon_paper")})
    contracts = reader.load_all_contracts()
    errors = validate_contract_incremental(contracts["rise"], contracts)
    assert any("rise" in e and "paper_moon" in e and "no contract" in e for e in errors)


def test_case_variant_saves_reserve_only_distinct_directories(tmp_project):
    tmp_project.save_contract(_make_contract("rise", ["PAPER_MOON"]))
    for name in ("paper_moon", "Paper_Moon"):
        tmp_project.save_contract(_make_contract(name))
    reader = ProjectManager(tmp_project.project_dir)
    contracts = reader.load_all_contracts()
    errors = validate_contract_incremental(contracts["rise"], contracts)
    if "Paper_Moon" in contracts:
        _assert_ambiguous(errors, "PAPER_MOON")
        expected = set()
    else:
        assert errors == []
        expected = {("rise", "paper_moon")}
    for graph in _graphs(reader):
        _assert_edges(graph, expected)


@pytest.mark.parametrize("cache", ["normal", "linked", "unavailable"])
def test_sentinel_contract_outside_tree_survives_offline_directory(tmp_project, tmp_path, cache):
    root = tmp_project.project_dir
    children = ["rise", "moon_paper"]
    tmp_project.save_tree(_make_tree("show", *children))
    membership = tmp_project.tree_path.with_name("contract_ids.json")
    if cache == "linked":
        membership.symlink_to("shared.json")
    elif cache == "unavailable":
        membership.mkdir()
    target = tmp_path / "props"
    target.mkdir()
    link = root / "contracts" / "paper_moon"
    link.symlink_to(target, target_is_directory=True)
    source = tmp_path / "contract.json"
    for cid in ["show", *children, "paper_moon"]:
        deps = {"show": children, "rise": ["paper_moon"]}.get(cid, [])
        source.write_text(_make_contract(cid, deps).model_dump_json())
        cmd_sentinel_push_contract(Namespace(
            project_dir=root, component_id=cid, contract_file=source,
        ))
        tmp_project.save_test_suite(_make_suite(cid))

    edges = {("show", "rise"), ("show", "moon_paper")}
    for offline in (False, True, False):
        if offline:
            moved = target.rename(tmp_path / "offline")
        reader = ProjectManager(root)
        expected = edges if offline else edges | {("rise", "paper_moon")}
        for graph in _graphs(reader):
            _assert_edges(graph, expected)
        if offline:
            gate = _validate(reader)
            assert not gate.passed
            contracts = reader.load_all_contracts()
            errors = validate_contract_incremental(contracts["rise"], contracts)
            for messages in (gate.details, errors):
                assert any(
                    "rise" in e and "paper_moon" in e and "no contract" in e
                    for e in messages
                ), messages
            moved.rename(target)
        else:
            _assert_valid(reader, "rise")
        assert link.is_symlink()
        if cache == "linked":
            assert membership.is_symlink()


def test_replacement_keeps_private_interface_mode(tmp_project, monkeypatch):
    path = tmp_project.contract_dir("rise") / "interface.json"
    contract = _make_contract("rise")
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
        f.write(contract.model_dump_json())
    replace = os.replace
    staged_modes = []

    def observe(source, destination):
        if destination == path:
            staged_modes.append(stat.S_IMODE(Path(source).stat().st_mode))
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", observe)
    tmp_project.save_contract(contract)
    assert staged_modes == [0o600]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_unchanged_contract_save_publishes_complete_interface(two_props, monkeypatch):
    project = two_props
    prop = project.load_contract("paper_moon")
    assert prop is not None
    for graph in _graphs(project):
        _assert_edges(graph, TWO_PROP_EDGES)

    directory = project.contract_dir("paper_moon")
    reader = ProjectManager(project.project_dir)
    during = []

    # Run the reader synchronously after open (and any truncation), before
    # returning the handle to the writer. Also catch temporary file creation.
    def observe(open_file):
        def open_and_read(path, *args, **kwargs):
            handle = open_file(path, *args, **kwargs)
            if during or isinstance(path, int) or Path(path).parent != directory:
                return handle
            if open_file is original_os_open:
                flags = args[0] if args else kwargs["flags"]
                writing = flags & (os.O_WRONLY | os.O_RDWR)
            else:
                writing = handle.writable()
            if writing:
                during.append((_graphs(reader), reader.load_contract("paper_moon")))
            return handle

        return open_and_read

    original_os_open = os.open
    with monkeypatch.context() as patch:
        for module in (io, builtins, os):
            patch.setattr(module, "open", observe(module.open))
        project.save_contract(prop)

    assert len(during) == 1
    graphs, visible = during[0]
    for graph in graphs:
        _assert_edges(graph, TWO_PROP_EDGES)
    assert visible == prop
    _assert_edges(_saved_graph(reader), TWO_PROP_EDGES)
    assert reader.load_contract("paper_moon") == prop
    for graph in _graphs(reader):
        _assert_edges(graph, TWO_PROP_EDGES)


def test_missing_exact_contract_identifies_requester_and_target(two_props):
    path = two_props.contract_dir("paper_moon") / "interface.json"
    path.write_text('{"component_id":')
    gate = _validate(two_props)
    assert not gate.passed
    assert any(
        "rise" in e and "paper_moon" in e and "contract" in e.lower()
        and any(word in e.lower() for word in ("missing", "no contract", "unreadable"))
        for e in gate.details
    ), gate.details


@pytest.mark.parametrize("broken_tree", [False, True])
@pytest.mark.parametrize("spelling", ["paper_moon", "PAPER_MOON"])
def test_unreadable_contract_never_redirects_on_reload(two_props, broken_tree, spelling):
    _edit(two_props, "rise", [spelling])
    path = two_props.contract_dir("paper_moon") / "interface.json"
    original = path.read_text()
    path.write_text('{"component_id":')
    if broken_tree:
        two_props.tree_path.write_text('{"nodes":')
    reader = ProjectManager(two_props.project_dir)
    assert reader.load_contract("paper_moon") is None
    assert reader.load_contract("moon_paper") is not None
    for graph in _graphs(reader):
        _assert_edges(graph, {("show", "moon_paper"), ("show", "rise")})

    path.write_text(original)
    for graph in _graphs(reader):
        _assert_edges(graph, TWO_PROP_EDGES)


def _suite_path(project, cid):
    return project.test_code_path(cid).parent / "contract_test_suite.json"


def _interrupt_suite(project, cid):
    _suite_path(project, cid).write_text(_make_suite(cid).model_dump_json()[:-1])


def _assert_suites(project, missing):
    gate = _validate(project)
    assert gate.passed == (not missing), gate.details
    errors = [e for e in gate.details if not e.startswith("[warning]")]
    assert sorted(errors) == sorted(f"Component '{cid}' missing test suite" for cid in missing)


def test_interrupted_suite_then_contract_retry(show):
    _edit(show, "rise", ["PAPER_MOON"])
    _interrupt_suite(show, "rise")
    _assert_suites(show, {"rise"})
    for graph in _graphs(show):
        _assert_edges(graph, SHOW_EDGES)

    show.save_test_suite(_make_suite("rise"))
    _edit(show, "rise", ["PAPER_MOON"])
    _assert_suites(show, set())
    for graph in _graphs(show):
        _assert_edges(graph, SHOW_EDGES)


def _assert_component_hashes(project, graph):
    components = graph["components"]
    assert sorted(c["id"] for c in components) == ["fall", "paper_moon", "rise", "show"]
    for component in components:
        cid = component["id"]
        interface = project.contract_dir(cid) / "interface.json"
        suite = _suite_path(project, cid)
        assert component["contract_hash"] == hashlib.sha256(interface.read_bytes()).hexdigest()
        assert component["test_hash"] == hashlib.sha256(suite.read_bytes()).hexdigest()


@pytest.mark.parametrize("seed", range(10))
def test_access_graph_sequences(show, seed):
    rng = random.Random(seed)
    missing = set()
    scenes = {"rise": ["paper_moon"], "fall": ["paper_moon"]}
    snapshots = []
    for step in range(50):
        action = rng.choices(
            ["edit", "retry", "interrupt", "complete", "regenerate"],
            weights=[6, 3, 2, 3, 4],
        )[0] if step else "edit"
        cid = rng.choice(["rise", "fall"])
        if action == "edit":
            choices = [["PAPER_MOON"], ["moon_paper"]]
            if step:
                choices.extend([["paper_moon"], ["paper_moon", "moon_paper", "PAPER_MOON"]])
            scenes[cid] = rng.choice(choices)
        if action in ("edit", "retry"):
            _edit(show, cid, scenes[cid])
        elif action == "interrupt":
            _interrupt_suite(show, cid)
            missing.add(cid)
        elif action == "complete":
            if missing:
                cid = rng.choice(sorted(missing))
            show.save_test_suite(_make_suite(cid))
            missing.discard(cid)

        _assert_suites(show, missing)
        graph, saved = _graphs(show)
        _assert_component_hashes(show, saved)
        snapshots.append((step, action, graph, saved))

    # Exercise all transitions even if the very first alias loses an edge.
    for step, action, graph, saved in snapshots:
        for snapshot in (graph, saved):
            _assert_edges(snapshot, SHOW_EDGES, (seed, step, action))
