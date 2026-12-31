"""Check Claude Code charges against the prompts and responses seen by the CLI."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from pact.backends.agent_runtime import wrap_worker_prompt
from pact.backends.claude_code import ClaudeCodeBackend
from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens
from pact.schemas import ResearchReport


@contextmanager
def _claude_call(budget, result, input_tokens, output_tokens):
    raw = json.dumps({
        "result": result,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }, indent=2)
    proc = MagicMock(returncode=0)
    proc.communicate = AsyncMock(return_value=(raw.encode(), b""))
    with (
        patch("pact.backends.claude_code.AgentRuntimeSpec.env", return_value={}),
        patch("asyncio.create_subprocess_exec", return_value=proc) as execute,
        patch.object(budget, "record_tokens", wraps=budget.record_tokens) as charge,
    ):
        yield execute, raw
    execute.assert_awaited_once()
    charge.assert_called_once()


def _assessment_prompt(execute):
    cmd = execute.await_args.args
    return cmd[cmd.index("-p") + 1]


def test_assess_charges_complete_submitted_prompt():
    budget = BudgetTracker()
    backend = ClaudeCodeBackend(budget=budget)
    task = "a" * 9_000
    report = ResearchReport(task_summary="Sort tiles")

    with _claude_call(budget, report.model_dump_json(), 2, 200) as (execute, _):
        result = asyncio.run(backend.assess(ResearchReport, task, "Summarize the task"))

    submitted = _assessment_prompt(execute)
    assert task in submitted
    assert estimate_tokens(submitted) > estimate_tokens(task)
    assert result == (report, 2, 200)
    assert budget.project_tokens == (estimate_tokens(submitted), 200)


def test_assess_charges_complete_response():
    budget = BudgetTracker()
    backend = ClaudeCodeBackend(budget=budget)
    report = ResearchReport(task_summary="b" * 4_500)

    with _claude_call(budget, report.model_dump_json(), 5_000, 1) as (_, raw):
        result = asyncio.run(backend.assess(ResearchReport, "Sort tiles", "Summarize the task"))

    assert result == (report, 5_000, 1)
    assert budget.project_tokens == (5_000, estimate_tokens(raw))


def test_assess_accepts_valid_timeout_summary_at_project_cap():
    budget = BudgetTracker(per_project_cap=5.00, input_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)
    report = ResearchReport(task_summary="The operation timed out.")

    with _claude_call(budget, report.model_dump(), 5_000, 200):
        result = asyncio.run(backend.assess(ResearchReport, "a" * 9_000, "Summarize the task"))

    assert result == (report, 5_000, 200)
    assert budget.project_tokens == (5_000, 200)
    assert budget.project_spend == 5.00


def test_assess_charges_both_responses_when_retry_exceeds_project_cap():
    budget = BudgetTracker(per_project_cap=5.00, input_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)
    task = "a" * 9_000
    responses = [
        json.dumps(
            {"result": result, "input_tokens": 2, "output_tokens": 1},
            separators=(",", ":"),
        )
        for result in ("The operation timed out.", '{"task_summary":"ok"}')
    ]
    proc = MagicMock(returncode=0)
    proc.communicate = AsyncMock(side_effect=[(raw.encode(), b"") for raw in responses])

    with (
        patch("pact.backends.claude_code.AgentRuntimeSpec.env", return_value={}),
        patch("asyncio.create_subprocess_exec", return_value=proc) as execute,
        patch.object(budget, "record_tokens", wraps=budget.record_tokens) as charge,
        pytest.raises(BudgetExceeded),
    ):
        asyncio.run(backend.assess(ResearchReport, task, "Summarize the task"))

    assert execute.await_count == 2
    submitted = _assessment_prompt(execute)
    assert task in submitted
    assert charge.call_args_list == [
        call(estimate_tokens(submitted), estimate_tokens(raw)) for raw in responses
    ]
    assert budget.project_tokens == (
        2 * estimate_tokens(submitted), sum(estimate_tokens(raw) for raw in responses),
    )
    assert budget.is_exceeded()


def test_assess_stops_before_retry_when_first_response_exceeds_project_cap():
    budget = BudgetTracker(per_project_cap=1.00, input_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)

    with _claude_call(budget, "The operation timed out.", 2, 1) as (execute, raw):
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.assess(ResearchReport, "a" * 9_000, "Summarize the task"))

    assert budget.project_tokens == (
        estimate_tokens(_assessment_prompt(execute)), estimate_tokens(raw),
    )
    assert budget.is_exceeded()


def test_implement_charges_prompt_with_worker_instructions():
    budget = BudgetTracker()
    backend = ClaudeCodeBackend(budget=budget, session_id="tile-7")
    request = "c" * 6_000

    with _claude_call(budget, "done", 3, 200) as (execute, _):
        result = asyncio.run(backend.implement(request))

    submitted = execute.return_value.communicate.await_args.kwargs["input"].decode()
    assert submitted == wrap_worker_prompt(request, "tile-7")
    assert estimate_tokens(submitted) > estimate_tokens(request)
    assert result == ("done", 3, 200)
    assert budget.project_tokens == (estimate_tokens(submitted), 200)


def test_implement_charges_reported_input_and_estimated_output_once():
    budget = BudgetTracker(input_cost_per_million=1.00, output_cost_per_million=2.00)
    backend = ClaudeCodeBackend(budget=budget)
    response = "d" * 9_000

    with _claude_call(budget, response, 5_000, 2) as (_, raw):
        result = asyncio.run(backend.implement("Sort tiles"))

    assert result == (response, 5_000, 2)
    assert budget.project_tokens == (5_000, estimate_tokens(raw))
    assert budget.project_spend == budget.tokens_to_dollars(5_000, estimate_tokens(raw))


def test_implement_raises_when_estimated_input_exceeds_project_cap():
    budget = BudgetTracker(per_project_cap=1.00, input_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)
    request = "e" * 9_000

    with _claude_call(budget, "done", 1, 1) as (_, raw):
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.implement(request))

    assert budget.project_tokens == (
        estimate_tokens(wrap_worker_prompt(request)), estimate_tokens(raw),
    )
    assert budget.is_exceeded()


def test_assess_raises_when_estimated_output_exceeds_project_cap():
    budget = BudgetTracker(per_project_cap=1.00, output_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)
    report = ResearchReport(task_summary="f" * 4_500)

    with _claude_call(budget, report.model_dump_json(), 2, 1) as (execute, raw):
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.assess(ResearchReport, "Sort tiles", "Summarize the task"))

    assert budget.project_tokens == (
        estimate_tokens(_assessment_prompt(execute)), estimate_tokens(raw),
    )
    assert budget.is_exceeded()
