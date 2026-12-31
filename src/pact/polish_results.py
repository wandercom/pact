"""Decide whether polish can finish from visible and hidden test runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from pact.schemas import TestResults

RunOutcome = TestResults | Exception | None
_Reason = Literal[
    "empty_plan", "empty_component_id", "missing_run", "runner_error", "zero_tests",
    "invalid_counts", "incomplete_counts", "failed", "repairs_exhausted",
]


@dataclass(frozen=True)
class PolishReason:
    """A safe diagnostic that never carries runner output or test details."""
    component_id: str | None
    suite: Literal["visible", "hidden", "plan"]
    reason: _Reason


@dataclass(frozen=True)
class PolishDecision:
    """Next action for the entire plan, with every non-passing suite."""
    action: Literal["complete", "repair", "block"]
    reasons: tuple[PolishReason, ...] = ()

    @property
    def can_complete(self) -> bool:
        return self.action == "complete"

    @property
    def can_repair(self) -> bool:
        return self.action == "repair"


def _suite_problem(result: RunOutcome) -> _Reason | None:
    """Polish needs positive execution evidence even when all_passed is true."""
    if result is None:
        return "missing_run"
    # The harness also reports subprocess errors with total=0 and errors=1.
    if not isinstance(result, TestResults) or result.errors > 0:
        return "runner_error"
    if min(result.total, result.passed, result.failed, result.errors) < 0:
        return "invalid_counts"
    accounted = result.passed + result.failed
    if accounted != result.total:
        return "incomplete_counts" if accounted < result.total else "invalid_counts"
    if result.total == 0:
        return "zero_tests"
    if result.failed:
        return "failed"
    return None


def evaluate_polish_results(
    planned_component_ids: Iterable[str],
    visible_results: Mapping[str, RunOutcome],
    hidden_results: Mapping[str, RunOutcome],
    remaining_goodhart_attempts: int,
) -> PolishDecision:
    """Check both suites for each planned component in plan order.

    A single string names one component. An empty plan or a blank component
    ID blocks both completion and repair.
    Results outside the plan are ignored. A missing key or None means the
    suite did not run. Supply a caught exception for a runner failure.

    Only fully accounted hidden failures qualify for repair. The allowance
    counts remaining rounds across the plan. Any other problem blocks repair.
    """
    if isinstance(planned_component_ids, str):
        planned_component_ids = (planned_component_ids,)
    plan = dict.fromkeys(planned_component_ids)
    if not plan:
        return PolishDecision("block", (PolishReason(None, "plan", "empty_plan"),))

    reasons: list[PolishReason] = []
    for cid in plan:
        if not cid.strip():
            reasons.append(PolishReason(cid, "plan", "empty_component_id"))
            continue

        visible = _suite_problem(visible_results.get(cid))
        if visible:
            reasons.append(PolishReason(cid, "visible", visible))

        hidden = _suite_problem(hidden_results.get(cid))
        if hidden == "failed" and remaining_goodhart_attempts <= 0:
            hidden = "repairs_exhausted"
        if hidden:
            reasons.append(PolishReason(cid, "hidden", hidden))

    if not reasons:
        return PolishDecision("complete")
    if all(r.suite == "hidden" and r.reason == "failed" for r in reasons):
        return PolishDecision("repair", tuple(reasons))
    return PolishDecision("block", tuple(reasons))
