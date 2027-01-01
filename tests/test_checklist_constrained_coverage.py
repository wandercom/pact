"""Checklist coverage for constrained functions and contract invariants."""

from __future__ import annotations

import re

from pact.checklist_gen import generate_checklist, render_checklist_markdown
from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract,
    ErrorCase,
    FieldSpec,
    FunctionContract,
    TestCase,
    ValidatorSpec,
)
from pact.schemas_tasks import ChecklistCategory, ChecklistItem, RequirementsChecklist
from tests.test_checklist_gen import _contract, _suite, _tree
from tests.test_project import tmp_project as tmp_project


def _sort() -> FunctionContract:
    return FunctionContract(
        name="sort", description="Sort the list",
        inputs=[FieldSpec(name="items", type_ref="list[str]")],
        output_type="list[str]", preconditions=["items must be nonempty"],
    )


def _spool() -> ComponentContract:
    return _contract("spool", functions=[
        FunctionContract(
            name="wind", description="Wind the spool", output_type="int",
            inputs=[
                FieldSpec(name="label", type_ref="str"),
                FieldSpec(
                    name="turns", type_ref="int",
                    validators=[ValidatorSpec(kind="range", expression="1 <= turns <= 8")],
                ),
            ],
        ),
        FunctionContract(
            name="unwind", description="Unwind the spool",
            inputs=[FieldSpec(name="turns", type_ref="int")], output_type="int",
        ),
    ])


def _edge_gaps(checklist: RequirementsChecklist, cid: str) -> list[str]:
    return [
        item.question for item in checklist.items
        if item.component_id == cid and item.satisfied is False
        and item.category == ChecklistCategory.edge_cases
    ]


def test_clear_edge_case_does_not_cover_sort_precondition():
    contracts = {"sieve": _contract("sieve", functions=[
        _sort(),
        FunctionContract(name="clear", description="Empty sieve", inputs=[], output_type="None"),
    ])}
    suites = {"sieve": _suite("sieve", test_cases=[
        TestCase(id="t1", description="Sort two items", function="sort", category="happy_path"),
        TestCase(id="t2", description="Already empty", function="clear", category="edge_case"),
    ])}
    checklist = generate_checklist(_tree("root", "sieve"), contracts, suites, "test")
    gaps = _edge_gaps(checklist, "sieve")
    assert len(gaps) == 1
    assert re.search(r"\bsort\b", gaps[0])
    assert any(
        item.satisfied is None and "items must be nonempty" in item.question
        and item.category == ChecklistCategory.testability
        for item in checklist.items
    )


def test_sort_edge_case_covers_its_precondition():
    contracts = {"sieve": _contract("sieve", functions=[_sort()])}
    suites = {"sieve": _suite("sieve", test_cases=[
        TestCase(id="t1", description="Sort two items", function="sort", category="happy_path"),
        TestCase(id="t2", description="Sort one item", function="sort", category="edge_case"),
    ])}
    checklist = generate_checklist(_tree("root", "sieve"), contracts, suites, "test")
    assert _edge_gaps(checklist, "sieve") == []


def test_unwind_edge_case_does_not_cover_wind_validator():
    suites = {"spool": _suite("spool", test_cases=[
        TestCase(id="t1", description="Wind four turns", function="wind", category="happy_path"),
        TestCase(id="t2", description="Unwind zero turns", function="unwind", category="edge_case"),
    ])}
    checklist = generate_checklist(_tree("root", "spool"), {"spool": _spool()}, suites, "test")
    gaps = _edge_gaps(checklist, "spool")
    assert len(gaps) == 1
    assert re.search(r"\bwind\b", gaps[0])
    assert any(
        item.satisfied is None and "'wind' input 'turns'" in item.question
        for item in checklist.items
    )


def test_own_edge_case_covers_wind_and_unconstrained_unwind_needs_none():
    suites = {"spool": _suite("spool", test_cases=[
        TestCase(id="t1", description="Wind four turns", function="wind", category="happy_path"),
        TestCase(id="t2", description="Wind eight turns", function="wind", category="edge_case"),
        TestCase(id="t3", description="Unwind once", function="unwind", category="happy_path"),
    ])}
    checklist = generate_checklist(_tree("root", "spool"), {"spool": _spool()}, suites, "test")
    assert _edge_gaps(checklist, "spool") == []


def _container(cid: str, invariants: list[str]) -> ComponentContract:
    return _contract(cid, invariants=invariants, functions=[
        FunctionContract(
            name="take", description="Remove one item", inputs=[], output_type="int",
            error_cases=[ErrorCase(name="empty", condition="count == 0", error_type="ValueError")],
        ),
    ])


def _take_cases() -> list[TestCase]:
    return [
        TestCase(id="t1", description="Take one item", function="take", category="happy_path"),
        TestCase(id="t2", description="Empty container", function="take", category="error_case"),
        TestCase(id="t3", description="Take last item", function="take", category="edge_case"),
    ]


def _invariant_gaps(checklist: RequirementsChecklist) -> list[ChecklistItem]:
    return [
        item for item in checklist.items
        if item.satisfied is False and "invariant" in item.question.lower()
        and "measurable" not in item.question.lower()
    ]


def test_tray_needs_invariant_case_even_with_all_other_categories():
    contracts = {"tray": _container("tray", ["count stays nonnegative"])}
    suites = {"tray": _suite("tray", _take_cases())}
    checklist = generate_checklist(_tree("root", "tray"), contracts, suites, "test")
    assert [item.component_id for item in _invariant_gaps(checklist)] == ["tray"]


def test_no_invariant_gap_without_declared_invariants():
    contracts = {"tray": _container("tray", [])}
    suites = {"tray": _suite("tray", _take_cases())}
    checklist = generate_checklist(_tree("root", "tray"), contracts, suites, "test")
    assert _invariant_gaps(checklist) == []


def test_empty_saved_basket_suite_has_one_gap_and_two_measurements(tmp_project: ProjectManager):
    invariants = ["count stays nonnegative", "count never exceeds capacity"]
    contracts = {"basket": _container("basket", invariants)}
    tmp_project.save_test_suite(_suite("basket"))
    suites = tmp_project.load_all_test_suites()
    assert suites["basket"].test_cases == []

    checklist = generate_checklist(_tree("root", "basket"), contracts, suites, "test")
    measurements = [
        item.question for item in checklist.items
        if item.component_id == "basket" and item.satisfied is None
        and item.category == ChecklistCategory.acceptance_criteria
    ]
    assert sorted(measurements) == sorted(
        f"Is invariant measurable for 'Basket': {inv}?" for inv in invariants
    )
    assert [item.component_id for item in _invariant_gaps(checklist)] == ["basket"]


def test_markdown_flags_missing_invariant_only_for_cedar():
    contracts = {cid: _container(cid, ["count stays nonnegative"]) for cid in ("birch", "cedar")}
    suites = {cid: _suite(cid, _take_cases()) for cid in contracts}
    suites["birch"].test_cases.append(TestCase(
        id="t4", description="Count never goes below zero", function="take", category="invariant",
    ))
    checklist = generate_checklist(_tree("root", "birch", "cedar"), contracts, suites, "test")
    gaps = _invariant_gaps(checklist)
    assert [item.component_id for item in gaps] == ["cedar"]
    lines = render_checklist_markdown(checklist).splitlines()
    assert [line for line in lines if line.startswith("- [!]")] == [
        f"- [!] {gaps[0].id} [cedar] {gaps[0].question}",
    ]


def test_missing_suite_keeps_existing_coverage_question():
    contracts = {"sieve": _contract("sieve", functions=[_sort()], invariants=["size is unchanged"])}
    checklist = generate_checklist(_tree("root", "sieve"), contracts, {}, "test")
    assert [item.question for item in checklist.items if item.satisfied is False] == [
        "Does 'sort' have any test coverage?",
    ]
