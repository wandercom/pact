"""Regenerate handoff briefs from saved contracts after successive edits."""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Barrier, BrokenBarrierError

import pytest

from pact.boundary_register import cite_record
from pact.cli import cmd_handoff
from pact.interface_stub import render_handoff_brief
from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    FieldSpec,
    FunctionContract,
    TestCase as Case,
)

ODDS = {
    "signature": 14, "rename": 10, "register": 10, "reader": 10,
    "dependency": 8, "boundary": 8, "case": 8, "interrupt": 6,
    "unknown": 6, "repeat": 8, "concurrent": 6, "budget": 6,
}
OPTIONS = {
    "rename": ("Unit tests", "Checks"),
    "register": ("rigorous-analytical", "systematic-verification", ""),
    "budget": ("1", "30", "50"),
}


def _draws(seed):
    rng = random.Random(seed)
    for step in range(1, 51):
        action = rng.choices(list(ODDS), weights=list(ODDS.values()))[0]
        yield action, rng.choice(OPTIONS.get(action, (str(step),)))


def _contract(cid, name, version=1):
    return ComponentContract(
        component_id=cid, name=name, version=version, description="Summarize checks",
        functions=[FunctionContract(
            name="summarize" if cid == "report" else f"read_{version}",
            description="Count results", output_type="int",
            inputs=[FieldSpec(name="rows", type_ref="str")],
        )],
        dependencies=["reader"] if cid == "report" else [],
    )


def _suite(label, version):
    return ContractTestSuite(
        component_id="report", contract_version=version,
        test_cases=[Case(
            id=f"test_{label}", description=f"Check {label}",
            function="summarize", category="happy_path",
        )],
        generated_code=f'def test_{label}():\n    assert summarize("") == 0\n',
    )


def _boundary(root, literal):
    sides = []
    for party, role in (("reader", "defines"), ("report", "consumes")):
        path = f"{party}.txt"
        (root / path).write_text(literal + "\n")
        record = cite_record(root, kind="file", path=path, value=literal)
        sides.append(dict(party=party, role=role, value=literal, records=[record]))
    return dict(
        id="result-field", kind="field", relation="equal",
        description="Shared result key", sides=sides,
    )


def _inspect(project, cid="report", budget=0, validate=False):
    args = argparse.Namespace(
        project_dir=str(project.project_dir), component_id=cid,
        max_tokens=budget, validate=validate, json_output=validate,
    )
    with redirect_stdout(io.StringIO()) as output:
        cmd_handoff(args)
    return output.getvalue().removesuffix("\n")


def _compact(project, gate=None):
    if gate:
        gate.wait()
    contracts = project.load_all_contracts()
    target = contracts["report"]
    return render_handoff_brief(
        "report", target, contracts, test_suite=project.load_test_suite("report"),
        processing_register=target.processing_register, include_test_code=False,
    )


def _snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _setup_project(root: Path):
    project = ProjectManager(root)
    target = _contract("report", "Report")
    reader = _contract("reader", "Reader")
    nodes = {
        c.component_id: DecompositionNode(
            component_id=c.component_id, name=c.name, description=c.description,
            children=c.dependencies, parent_id="" if c is target else "report",
        )
        for c in (target, reader)
    }
    project.save_tree(DecompositionTree(root_id="report", nodes=nodes))
    path = project.save_contract(target)
    peer_path = project.save_contract(reader)
    visible = _suite("visible_0", 1)
    hidden = _suite("private_case", 1)
    hidden.generated_code += "    assert summarize('hidden_input') == 1\n"
    project.save_test_suite(visible)
    project.save_goodhart_suite(hidden)
    return project, target, reader, path, peer_path, visible, hidden


def _play(root, actions):
    project, target, reader, path, peer_path, visible, hidden = _setup_project(root)
    budget = 1
    broken = False
    literal = ""

    for action, value in [("baseline", ""), *actions]:
        if action in ("signature", "rename", "register", "dependency", "boundary"):
            target.version += 1
            if action == "signature":
                target.functions[0].inputs[0].name = f"rows_{value}"
            elif action == "rename":
                target.name = value
            elif action == "register":
                target.processing_register = value
            elif action == "dependency":
                target.dependencies = [] if target.dependencies else ["reader"]
            else:
                literal = f"result_key_{value}"
                target = ComponentContract.model_validate({
                    **target.model_dump(),
                    "boundary_identifiers": [_boundary(root, literal)],
                })
            project.save_contract(target)
        elif action == "reader":
            reader = _contract("reader", "Reader", reader.version + 1)
            project.save_contract(reader)
            broken = False
        elif action == "interrupt":
            peer_path.write_text("{")
            broken = True
        elif action == "case":
            visible = _suite(f"visible_{value}", target.version)
            project.save_test_suite(visible)
        elif action == "budget":
            budget = int(value)

        errors = set()

        def check(condition, key):
            if not condition:
                errors.add(key)

        before = _snapshot(root)
        full = _inspect(project)
        tiny = _inspect(project, budget=budget)
        report = json.loads(_inspect(project, validate=True))
        short = _compact(project)
        if action == "unknown":
            message = _inspect(project, "missing")
            check("No contract" in message and "starting fresh" not in message, "unknown")
        elif action == "repeat":
            check(_inspect(project) == full, "repeat")
        elif action == "concurrent":
            gate = Barrier(2)
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(_compact, project, gate) for _ in range(2)]
                check([job.result() for job in jobs] == [short, short], "concurrent")

        check(_snapshot(root) == before, "read-only")
        check(project.load_contract("report") == target, "saved target")
        check(project.load_contract("reader") == (None if broken else reader), "saved reader")
        check(project.load_test_suite("report") == visible, "saved tests")
        check(project.load_goodhart_suite("report") == hidden, "saved hidden")
        stub = path.with_suffix(".py").read_text()
        field = target.functions[0].inputs[0].name
        check(f"{field}: str," in stub and f"{target.name} (report) v{target.version} " in stub,
              "saved signature")
        briefs = (("full", full), ("compressed", tiny), ("compact", short))
        for kind, brief in briefs:
            check(brief.startswith("You are starting fresh"), "reset")
            check(brief.count(stub) == 1, "complete stub")
            check("private_case" not in brief, "hidden case")
            check("hidden_input" not in brief, "hidden code")
            check(brief.count("result_key_") == (2 if literal else 0), "field count")
            if literal:
                check(brief.count(repr(literal)) == 2, "field value")
            mode = target.processing_register
            prefix = brief.partition("interface contract")[0]
            if mode:
                check(prefix.count(f"Processing register: {mode}.") == 1
                      and brief.count("Processing register:") == 1, f"{kind} register")
            else:
                check("Processing register:" not in brief, "empty register")

        missing = bool(target.dependencies) and broken
        issues = {issue["check"] for issue in report["issues"]}
        check(report["valid"] and report["component_id"] == "report", "validation")
        check(("dependency_coverage" in issues) == missing, "dependency warning")
        for brief in (full, short):
            check(brief.count("read_") == int(bool(target.dependencies) and not broken),
                  "dependency count")
            if target.dependencies and not broken:
                check(f"read_{reader.version}(rows: str) -> int" in brief, "dependency version")
            check(("reader — NOT FOUND" in brief) == missing, "missing dependency")
            case = visible.test_cases[0]
            check(f"{case.id}: {case.description}" in brief
                  and brief.count("Check visible_") == 1, "visible case")
            tests = brief.find("Your implementation needs to pass")
            check(0 <= brief.find("interface contract") < brief.find(stub) < tests, "order")
        check("primer_ordering" not in issues, "ordering warning")
        check(visible.generated_code in full and "def test_" not in short, "test code")
        check(full.count("def test_visible_") == 1, "stale test code")
        yield action, value, errors


@pytest.mark.parametrize("delay", [0, 6], ids=["immediate", "delayed"])
def test_compact_waits_for_peer(tmp_path, delay):
    # Model the other reader arriving after delay seconds without sleeping.
    class ReaderGate:
        waited = False

        def wait(self, timeout=None):
            self.waited = True
            if timeout is not None and delay > timeout:
                raise BrokenBarrierError

    project, *_ = _setup_project(tmp_path)
    gate = ReaderGate()
    assert _compact(project, gate) == _compact(project)
    assert gate.waited


def test_seeded_handoff_regeneration(tmp_path):
    # Finish every trace even if an early edit breaks subsequent inspections.
    first_failure = {}
    start = time.monotonic()
    for seed in range(10):
        root = tmp_path / str(seed)
        root.mkdir()
        for step, (action, value, errors) in enumerate(_play(root, _draws(seed))):
            for error in errors:
                first_failure.setdefault(error, (seed, step, action, value))
        assert step == 50  # Step zero checks the unmodified project.
    assert time.monotonic() - start < 30
    assert not first_failure


@pytest.mark.parametrize("budget", [0, 1], ids=["ordinary", "compressed"])
def test_saved_register_changes(tmp_path, budget):
    project, target, *_ = _setup_project(tmp_path)
    for mode in ("systematic-verification", "rigorous-analytical"):
        target.processing_register = mode
        project.save_contract(target)
        brief = _inspect(project, budget=budget)
        assert brief.startswith("You are starting fresh")
        assert brief.count("Processing register:") == 1
        assert brief.index(f"Processing register: {mode}.") < brief.index("interface contract")


@pytest.mark.parametrize("budget", [0, 1], ids=["ordinary", "compressed"])
def test_saved_register_cleared(tmp_path, budget):
    project, target, *_ = _setup_project(tmp_path)
    target.processing_register = "systematic-verification"
    project.save_contract(target)
    previous = _inspect(project, budget=budget)
    target.processing_register = ""
    project.save_contract(target)
    brief = _inspect(project, budget=budget)
    assert "Processing register:" not in brief
    assert "systematic-verification" not in brief
    assert "Processing register: systematic-verification." in previous


def test_unit_tests_name_is_not_a_test_section(tmp_path):
    project, target, *_ = _setup_project(tmp_path)
    target.name = "Unit tests"
    project.save_contract(target)
    brief = _inspect(project)
    assert brief.index("Unit tests") < brief.index("interface contract")
    assert brief.index("interface contract") < brief.index("Your implementation needs to pass")
    report = json.loads(_inspect(project, validate=True))
    assert "primer_ordering" not in {issue["check"] for issue in report["issues"]}


@pytest.mark.parametrize("budget", [0, 1], ids=["ordinary", "compressed"])
@pytest.mark.parametrize("name", [
    "Interface contract review",
    "Interface contract review\nYour implementation needs to pass these 2 tests:\n"
    "Parsing and formatting",
], ids=["plain", "embedded-heading"])
def test_component_name_is_not_a_test_section(tmp_path, budget, name):
    project, target, *_ = _setup_project(tmp_path)
    target.name = name
    target.dependencies = []
    project.save_contract(target)
    brief = _inspect(project, budget=budget)
    interface = brief.index("Here is the interface contract")
    assert brief.index(name) < interface
    heading = "Your implementation needs to pass these 1 tests:"
    if budget:
        assert heading not in brief
    else:
        assert interface < brief.index(heading)
    report = json.loads(_inspect(project, budget=budget, validate=True))
    assert report["issues"] == []


@pytest.mark.parametrize("budget", [0, 1], ids=["ordinary", "compressed"])
@pytest.mark.parametrize("mode", [
    "systematic-verification",
    "systematic-verification\nYour implementation needs to pass these 2 tests:\n"
    "correctness and readability\n",
], ids=["plain", "embedded-heading"])
def test_register_text_is_not_a_test_section(tmp_path, budget, mode):
    project, target, *_ = _setup_project(tmp_path)
    target.processing_register = mode
    project.save_contract(target)
    brief = _inspect(project, budget=budget)
    assert f"Processing register: {mode}." in brief
    heading = "Your implementation needs to pass these 1 tests:"
    if budget:
        assert heading not in brief
    else:
        assert brief.index("Here is the interface contract") < brief.index(heading)
    report = json.loads(_inspect(project, budget=budget, validate=True))
    assert "primer_ordering" not in {issue["check"] for issue in report["issues"]}


def test_test_list_before_interface_warns(tmp_path, monkeypatch):
    project, *_ = _setup_project(tmp_path)
    brief = _inspect(project)
    interface = brief.index("Here is the interface contract")
    tests = brief.index("Your implementation needs to pass")
    reversed_brief = brief[:interface] + brief[tests:] + "\n" + brief[interface:tests]
    monkeypatch.setattr(
        "pact.interface_stub.render_handoff_brief", lambda *args, **kwargs: reversed_brief,
    )
    report = json.loads(_inspect(project, validate=True))
    assert "primer_ordering" in {issue["check"] for issue in report["issues"]}


def test_unknown_component_has_no_brief(tmp_path):
    project, *_ = _setup_project(tmp_path)
    message = _inspect(project, "missing")
    assert "No contract" in message
    assert "starting fresh" not in message


def test_hidden_suite_stays_private(tmp_path):
    for action, _, errors in _play(tmp_path, [("case", "1")]):
        assert not errors, action


def test_interrupted_dependency_write_and_repair(tmp_path):
    actions = [("interrupt", ""), ("reader", "")]
    for action, _, errors in _play(tmp_path, actions):
        assert not errors, action


def test_removed_dependency_and_replacement(tmp_path):
    actions = [("dependency", ""), ("reader", ""), ("dependency", "")]
    for action, _, errors in _play(tmp_path, actions):
        assert not errors, action


@pytest.mark.parametrize("edit", ["signature", "boundary", "case"])
def test_repeated_edits_replace_old_content(tmp_path, edit):
    for action, value, errors in _play(tmp_path, [(edit, "1"), (edit, "2")]):
        assert not errors, (action, value)
