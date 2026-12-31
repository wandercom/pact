"""Polish needs execution evidence for both suites on every planned component."""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from importlib import import_module

from pydantic import BaseModel

from pact.schemas import TestFailure, TestResults
from tests.test_certification import _failing_results, _passing_results


def _decide(
    planned: list[str],
    visible: Mapping[str, TestResults | Exception],
    hidden: Mapping[str, TestResults | Exception],
    *,
    remaining: int = 1,
) -> tuple[str, str]:
    # The ticket specifies the module and inputs, but leaves the function unnamed.
    module = import_module("pact.polish_results")
    (decide,) = [
        fn for name, fn in inspect.getmembers(module, inspect.isfunction)
        if fn.__module__ == module.__name__ and not name.startswith("_")
        and len(inspect.signature(fn).parameters) >= 4
    ]
    parameters = inspect.signature(decide).parameters
    allowance = (remaining,) if len(parameters) == 4 else (2 - remaining, 2)
    inputs = (planned, visible, hidden, *allowance)
    decision = decide(**dict(zip(parameters, inputs, strict=True)))

    # Read the decision and its reasons separately so a word in an explanation
    # cannot turn a blocked decision into permission to repair or complete.
    if isinstance(decision, BaseModel):
        decision = decision.model_dump()
    elif is_dataclass(decision):
        decision = asdict(decision)
    action, *reasons = decision.values() if isinstance(decision, Mapping) else decision
    if isinstance(action, Enum):
        action = action.value
    return action, str(reasons).lower().replace("_", " ")


def _assert_reason(reasons: str, component_id: str, suite: str) -> None:
    words = re.findall(r"[a-z]+", reasons)
    assert component_id in words
    assert suite in words or (suite == "hidden" and "goodhart" in words)


def _blocked(decision: tuple[str, str], component_id: str, suite: str) -> str:
    action, reasons = decision
    assert action in ("block", "blocked", "fail", "diagnose")
    _assert_reason(reasons, component_id, suite)
    return reasons


def test_missing_hidden_run_blocks_completion():
    decision = _decide(["fern"], {"fern": TestResults(total=3, passed=3)}, {})

    reasons = _blocked(decision, "fern", "hidden")
    assert "missing" in reasons or "not run" in reasons


def test_missing_visible_run_blocks_completion():
    decision = _decide(["reed"], {}, {"reed": _passing_results()})

    _blocked(decision, "reed", "visible")


def test_zero_visible_tests_do_not_count_as_a_pass():
    decision = _decide(
        ["reed"], {"reed": TestResults()}, {"reed": TestResults(total=2, passed=2)},
    )

    _blocked(decision, "reed", "visible")


def test_zero_hidden_tests_do_not_count_as_a_pass():
    decision = _decide(["fern"], {"fern": _passing_results()}, {"fern": TestResults()})

    _blocked(decision, "fern", "hidden")


def test_incomplete_visible_count_without_reported_failures():
    visible = TestResults(total=4, passed=3, failed=0, errors=0)
    decision = _decide(["moss"], {"moss": visible}, {"moss": _passing_results()})

    _blocked(decision, "moss", "visible")


def test_incomplete_hidden_count_is_not_a_repairable_failure():
    hidden = TestResults(total=4, passed=3, failed=0, errors=0)
    decision = _decide(["moss"], {"moss": _passing_results()}, {"moss": hidden})

    _blocked(decision, "moss", "hidden")


def test_visible_failure_does_not_trigger_goodhart_repair():
    decision = _decide(["reed"], {"reed": _failing_results()}, {"reed": _passing_results()})

    _blocked(decision, "reed", "visible")


def test_visible_runner_exception_blocks_completion():
    visible = RuntimeError("runner stopped")
    decision = _decide(["oak"], {"oak": visible}, {"oak": _passing_results()})

    _blocked(decision, "oak", "visible")


def test_visible_execution_error_blocks_completion():
    visible = TestResults(total=1, errors=1)
    decision = _decide(["oak"], {"oak": visible}, {"oak": _passing_results()})

    _blocked(decision, "oak", "visible")


def test_hidden_runner_exception_blocks_without_disclosing_its_message():
    hidden = RuntimeError("private sample violet")
    decision = _decide(["oak"], {"oak": _passing_results()}, {"oak": hidden})

    reasons = _blocked(decision, "oak", "hidden")
    assert "error" in reasons or "exception" in reasons
    assert "violet" not in reasons


def test_hidden_execution_error_does_not_trigger_repair():
    hidden = TestResults(
        total=1, errors=1,
        failure_details=[TestFailure(test_id="collection", stderr="private sample violet")],
    )
    decision = _decide(["oak"], {"oak": _passing_results()}, {"oak": hidden})

    reasons = _blocked(decision, "oak", "hidden")
    assert "violet" not in reasons


def _ash_decision(remaining: int) -> tuple[str, str]:
    hidden = _failing_results()
    hidden.failure_details = [TestFailure(test_id="violet", error_message="private sample")]
    return _decide(
        ["ash"], {"ash": _passing_results()}, {"ash": hidden}, remaining=remaining,
    )


def test_one_of_two_goodhart_attempts_used_allows_repair():
    action, reasons = _ash_decision(remaining=1)

    assert action in ("repair", "remediate", "retry")
    _assert_reason(reasons, "ash", "hidden")
    assert "violet" not in reasons
    assert "private sample" not in reasons


def test_both_goodhart_attempts_used_block_completion():
    decision = _ash_decision(remaining=0)

    reasons = _blocked(decision, "ash", "hidden")
    assert "violet" not in reasons
    assert "private sample" not in reasons


def test_unrelated_passing_component_cannot_replace_a_planned_component():
    visible = {"elm": _passing_results(), "cedar": _passing_results()}
    hidden = {"elm": _passing_results(), "cedar": _passing_results()}
    decision = _decide(["elm", "pine"], visible, hidden)

    _blocked(decision, "pine", "visible")


def test_all_planned_suites_pass_even_if_no_repairs_remain():
    visible = {"elm": _passing_results(), "pine": TestResults(total=3, passed=3)}
    hidden = {"pine": _passing_results(), "elm": TestResults(total=2, passed=2)}
    action, _ = _decide(["elm", "pine"], visible, hidden, remaining=0)

    assert action in ("complete", "advance", "pass", "passed")


def test_passing_hidden_run_needs_no_repair():
    action, _ = _decide(["ash"], {"ash": _passing_results()}, {"ash": _passing_results()})

    assert action in ("complete", "advance", "pass", "passed")
