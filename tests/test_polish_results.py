"""Polish needs execution evidence for both suites on every planned component."""

from __future__ import annotations

from dataclasses import asdict

from pact.polish_results import PolishDecision, PolishReason, evaluate_polish_results
from pact.schemas import TestFailure, TestResults
from tests.test_certification import _failing_results, _passing_results


def _assert_reason(decision: PolishDecision, expected: PolishReason) -> str:
    reason, = decision.reasons
    assert reason.component_id == expected.component_id
    assert reason.suite == expected.suite
    assert reason.reason == expected.reason
    # Check the whole decision for leaks, including any extra diagnostic fields.
    return str(asdict(decision)).lower().replace("_", " ")


def _blocked(decision: PolishDecision, expected: PolishReason) -> str:
    assert decision.action == "block"
    return _assert_reason(decision, expected)


def test_missing_hidden_run_blocks_completion():
    decision = evaluate_polish_results(
        ["fern"], {"fern": TestResults(total=3, passed=3)}, {}, 1,
    )

    reasons = _blocked(decision, PolishReason("fern", "hidden", "missing_run"))
    assert "missing" in reasons or "not run" in reasons


def test_missing_visible_run_blocks_completion():
    decision = evaluate_polish_results(["reed"], {}, {"reed": _passing_results()}, 1)

    _blocked(decision, PolishReason("reed", "visible", "missing_run"))


def test_zero_visible_tests_do_not_count_as_a_pass():
    decision = evaluate_polish_results(
        ["reed"], {"reed": TestResults()}, {"reed": TestResults(total=2, passed=2)}, 1,
    )

    _blocked(decision, PolishReason("reed", "visible", "zero_tests"))


def test_zero_hidden_tests_do_not_count_as_a_pass():
    decision = evaluate_polish_results(
        ["fern"], {"fern": _passing_results()}, {"fern": TestResults()}, 1,
    )

    _blocked(decision, PolishReason("fern", "hidden", "zero_tests"))


def test_incomplete_visible_count_without_reported_failures():
    visible = TestResults(total=4, passed=3, failed=0, errors=0)
    decision = evaluate_polish_results(
        ["moss"], {"moss": visible}, {"moss": _passing_results()}, 1,
    )

    _blocked(decision, PolishReason("moss", "visible", "incomplete_counts"))


def test_incomplete_hidden_count_is_not_a_repairable_failure():
    hidden = TestResults(total=4, passed=3, failed=0, errors=0)
    decision = evaluate_polish_results(
        ["moss"], {"moss": _passing_results()}, {"moss": hidden}, 1,
    )

    _blocked(decision, PolishReason("moss", "hidden", "incomplete_counts"))


def test_visible_failure_does_not_trigger_goodhart_repair():
    decision = evaluate_polish_results(
        ["reed"], {"reed": _failing_results()}, {"reed": _passing_results()}, 1,
    )

    _blocked(decision, PolishReason("reed", "visible", "failed"))


def test_visible_runner_exception_blocks_completion():
    visible = RuntimeError("runner stopped")
    decision = evaluate_polish_results(
        ["oak"], {"oak": visible}, {"oak": _passing_results()}, 1,
    )

    _blocked(decision, PolishReason("oak", "visible", "runner_error"))


def test_visible_execution_error_blocks_completion():
    visible = TestResults(total=1, errors=1)
    decision = evaluate_polish_results(
        ["oak"], {"oak": visible}, {"oak": _passing_results()}, 1,
    )

    _blocked(decision, PolishReason("oak", "visible", "runner_error"))


def test_subprocess_error_with_zero_total_is_a_runner_error():
    decision = evaluate_polish_results(
        ["oak"], {"oak": _passing_results()}, {"oak": TestResults(errors=1)}, 1,
    )

    _blocked(decision, PolishReason("oak", "hidden", "runner_error"))


def test_hidden_runner_exception_blocks_without_disclosing_its_message():
    hidden = RuntimeError("private sample violet")
    decision = evaluate_polish_results(
        ["oak"], {"oak": _passing_results()}, {"oak": hidden}, 1,
    )

    reasons = _blocked(decision, PolishReason("oak", "hidden", "runner_error"))
    assert "error" in reasons or "exception" in reasons
    assert "violet" not in reasons


def test_hidden_execution_error_does_not_trigger_repair():
    hidden = TestResults(
        total=1, errors=1,
        failure_details=[TestFailure(test_id="collection", stderr="private sample violet")],
    )
    decision = evaluate_polish_results(
        ["oak"], {"oak": _passing_results()}, {"oak": hidden}, 1,
    )

    reasons = _blocked(decision, PolishReason("oak", "hidden", "runner_error"))
    assert "violet" not in reasons


def _ash_decision(remaining: int) -> PolishDecision:
    hidden = _failing_results()
    hidden.failure_details = [TestFailure(test_id="violet", error_message="private sample")]
    return evaluate_polish_results(
        ["ash"], {"ash": _passing_results()}, {"ash": hidden},
        remaining_goodhart_attempts=remaining,
    )


def test_one_of_two_goodhart_attempts_used_allows_repair():
    decision = _ash_decision(remaining=1)

    assert decision.action == "repair"
    reasons = _assert_reason(decision, PolishReason("ash", "hidden", "failed"))
    assert "violet" not in reasons
    assert "private sample" not in reasons


def test_both_goodhart_attempts_used_block_completion():
    decision = _ash_decision(remaining=0)

    reasons = _blocked(decision, PolishReason("ash", "hidden", "repairs_exhausted"))
    assert "violet" not in reasons
    assert "private sample" not in reasons


def test_missing_runs_block_repair_on_another_component():
    decision = evaluate_polish_results(
        ["ash", "fern"], {"ash": _passing_results()}, {"ash": _failing_results()},
        remaining_goodhart_attempts=1,
    )

    assert decision.action == "block"
    assert not decision.can_repair
    assert not decision.can_complete
    assert decision.reasons == (
        PolishReason("ash", "hidden", "failed"),
        PolishReason("fern", "visible", "missing_run"),
        PolishReason("fern", "hidden", "missing_run"),
    )


def test_unrelated_passing_component_cannot_replace_a_planned_component():
    visible = {"elm": _passing_results(), "cedar": _passing_results()}
    hidden = {"elm": _passing_results(), "cedar": _passing_results()}
    decision = evaluate_polish_results(["elm", "pine"], visible, hidden, 1)

    assert decision.action == "block"
    assert decision.reasons == (
        PolishReason("pine", "visible", "missing_run"),
        PolishReason("pine", "hidden", "missing_run"),
    )


def test_single_string_names_one_planned_component():
    results = {"elm": _passing_results()}
    decision = evaluate_polish_results("elm", results, results, 1)

    assert decision.action == "complete"
    assert decision.reasons == ()


def test_empty_plan_blocks_completion():
    decision = evaluate_polish_results([], {}, {}, 1)

    _blocked(decision, PolishReason(None, "plan", "empty_plan"))


def test_empty_component_id_blocks_even_with_passing_results():
    results = {"": _passing_results()}
    bare = evaluate_polish_results("", results, results, 1)
    listed = evaluate_polish_results([""], results, results, 1)

    _blocked(listed, PolishReason("", "plan", "empty_component_id"))
    assert bare == listed


def test_blank_id_in_a_larger_plan_blocks_repair():
    visible = {"ash": _passing_results(), "  ": _passing_results()}
    hidden = {"ash": _failing_results(), "  ": _passing_results()}
    decision = evaluate_polish_results(["  ", "ash"], visible, hidden, 1)

    assert decision.action == "block"
    assert decision.reasons == (
        PolishReason("  ", "plan", "empty_component_id"),
        PolishReason("ash", "hidden", "failed"),
    )


def test_all_planned_suites_pass_even_if_no_repairs_remain():
    visible = {"elm": _passing_results(), "pine": TestResults(total=3, passed=3)}
    hidden = {"pine": _passing_results(), "elm": TestResults(total=2, passed=2)}
    decision = evaluate_polish_results(["elm", "pine"], visible, hidden, 0)

    assert decision.action == "complete"


def test_passing_hidden_run_needs_no_repair():
    decision = evaluate_polish_results(
        ["ash"], {"ash": _passing_results()}, {"ash": _passing_results()}, 1,
    )

    assert decision.action == "complete"
