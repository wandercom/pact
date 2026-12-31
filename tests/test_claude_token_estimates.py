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


@contextmanager
def _assessment_attempts(budget, *attempts, first_process=None):
    processes = [first_process] if first_process is not None else []
    for returncode, stdout, stderr in attempts:
        proc = MagicMock(returncode=returncode)
        proc.communicate = AsyncMock(return_value=(stdout, stderr))
        processes.append(proc)
    with (
        patch("pact.backends.claude_code.AgentRuntimeSpec.env", return_value={}),
        patch("asyncio.create_subprocess_exec", side_effect=processes) as execute,
        patch.object(budget, "record_tokens", wraps=budget.record_tokens) as charge,
    ):
        yield execute, charge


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


def test_assess_charges_failed_cli_response_and_retry_against_project_cap():
    budget = BudgetTracker(per_project_cap=5.00, input_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)
    task = "a" * 9_000
    failed = b'{"result":"The operation timed out.","input_tokens":2,"output_tokens":1}'
    retry = b'{"result":{"task_summary":"ok"},"input_tokens":2,"output_tokens":1}'

    with _assessment_attempts(
        budget, (1, failed, b"timed out"), (0, retry, b""),
    ) as (execute, charge):
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.assess(ResearchReport, task, "Summarize the task"))

    assert execute.await_count == 2
    submitted = _assessment_prompt(execute)
    assert task in submitted
    assert charge.call_args_list == [
        call(estimate_tokens(submitted), estimate_tokens(raw.decode())) for raw in (failed, retry)
    ]
    assert budget.is_exceeded()


@pytest.mark.parametrize("stdout", [b"", b"not JSON", b"\xff", b"null", b"[]"])
def test_assess_retries_cli_timeout_without_a_response(stdout):
    budget = BudgetTracker(per_project_cap=5.00, input_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)
    retry = b'{"result":{"task_summary":"ok"},"input_tokens":2,"output_tokens":1}'

    with _assessment_attempts(
        budget, (1, stdout, b"timed out"), (0, retry, b""),
    ) as (execute, charge):
        result = asyncio.run(backend.assess(ResearchReport, "a" * 9_000, "Summarize the task"))

    assert execute.await_count == 2
    assert result == (ResearchReport(task_summary="ok"), 2, 1)
    charge.assert_called_once_with(
        estimate_tokens(_assessment_prompt(execute)), estimate_tokens(retry.decode()),
    )


@pytest.mark.parametrize("project_cap, daily_cap, retry", [
    (1.00, 50.00, False),
    (10.00, 1.00, False),
    (10.00, 50.00, True),
])
def test_assess_rechecks_shared_budget_before_timeout_retry(project_cap, daily_cap, retry):
    budget = BudgetTracker(
        per_project_cap=project_cap, daily_cap=daily_cap, input_cost_per_million=1_000,
    )
    backend = ClaudeCodeBackend(budget=budget)
    raw = b'{"result":{"task_summary":"ok"},"input_tokens":2,"output_tokens":1}'

    async def assess(letter):
        result = backend.assess(ResearchReport, letter * 9_000, "Summarize the task")
        if retry:
            assert await result == (ResearchReport(task_summary="ok"), 2, 1)
        else:
            with pytest.raises(BudgetExceeded):
                await result

    async def timeout():
        # Finish b while a's first CLI process is still in flight.
        await asyncio.create_task(assess("b"))
        return b"", b"timed out"

    first = MagicMock(returncode=1)
    first.communicate = timeout
    with _assessment_attempts(
        budget, (0, raw, b""), (0, raw, b""), first_process=first,
    ) as (execute, charge):
        asyncio.run(assess("a"))

    assert execute.await_count == (3 if retry else 2)
    submitted = [args[args.index("-p") + 1] for args, _ in execute.await_args_list]
    assert "a" * 9_000 in submitted[0]
    assert "b" * 9_000 in submitted[1]
    if retry:
        assert submitted[2] == submitted[0]
    output_tokens = estimate_tokens(raw.decode())
    assert charge.call_args_list == [
        call(estimate_tokens(prompt), output_tokens) for prompt in submitted[1:]
    ]
    assert budget.project_tokens == (
        sum(estimate_tokens(prompt) for prompt in submitted[1:]),
        (2 if retry else 1) * output_tokens,
    )
    assert budget.project_spend == budget.tokens_to_dollars(*budget.project_tokens)


@pytest.mark.parametrize("cap", ["per_project_cap", "daily_cap"])
@pytest.mark.parametrize("input_rate, retry", [(1.00, True), (1.0000000000000002, False)])
def test_assess_retry_checks_exact_spend_after_timeout_cleanup(cap, input_rate, retry):
    budget = BudgetTracker(
        input_cost_per_million=input_rate, output_cost_per_million=2, **{cap: 0.025},
    )
    backend = ClaudeCodeBackend(budget=budget)
    raw = b'{"result":{"task_summary":"ok"},"input_tokens":2,"output_tokens":1}'

    async def wait():
        # Both charges display as $0.025. Only the second rate exceeds the cap.
        assert budget.record_tokens(5_000, 10_000) is retry
        assert budget.project_spend == budget.daily_spend == getattr(budget, cap)

    first = MagicMock(pid=123)
    first.communicate = AsyncMock(side_effect=asyncio.TimeoutError)
    first.wait = AsyncMock(side_effect=wait)
    with _assessment_attempts(budget, (0, raw, b""), first_process=first) as (execute, charge):
        # At exact equality the retry itself puts spend over the cap.
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.assess(ResearchReport, "Sort tiles", "Summarize the task"))

    first.kill.assert_called_once_with()
    first.wait.assert_awaited_once()
    assert execute.await_count == (2 if retry else 1)
    assert charge.call_count == (2 if retry else 1)


def test_assess_failed_cli_usage_can_stop_retry_at_daily_limit():
    budget = BudgetTracker(daily_cap=1.00, output_cost_per_million=1_000)
    backend = ClaudeCodeBackend(budget=budget)
    failed = b'{"result":"Timed out","input_tokens":2,"output_tokens":1001}'

    with _assessment_attempts(budget, (1, failed, b"timed out")) as (execute, charge):
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.assess(ResearchReport, "Sort tiles", "Summarize the task"))

    execute.assert_awaited_once()
    charge.assert_called_once_with(estimate_tokens(_assessment_prompt(execute)), 1_001)
    assert budget.daily_spend > budget.daily_cap


def test_assess_failed_cli_preserves_exit_error_despite_valid_result():
    budget = BudgetTracker()
    backend = ClaudeCodeBackend(budget=budget)
    failed = b'{"result":{"task_summary":"The operation timed out."}}'

    with _assessment_attempts(budget, (2, failed, b"bad exit")) as (execute, charge):
        with pytest.raises(RuntimeError, match=r"claude CLI failed \(exit 2\): bad exit"):
            asyncio.run(backend.assess(ResearchReport, "Sort tiles", "Summarize the task"))

    execute.assert_awaited_once()
    charge.assert_called_once_with(
        estimate_tokens(_assessment_prompt(execute)), estimate_tokens(failed.decode()),
    )


@pytest.mark.parametrize("returncode, input_tokens, output_tokens", [
    (1, None, 200),
    (0, 5_000, ""),
    (1, "unknown", 200),
    (0, 5_000, []),
    (1, {}, 200),
    (1, float("nan"), 200),
])
def test_assess_unusable_usage_does_not_mask_timeout(returncode, input_tokens, output_tokens):
    budget = BudgetTracker()
    backend = ClaudeCodeBackend(budget=budget)
    failed = json.dumps({
        "result": "The operation timed out.",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    })
    retry = b'{"result":{"task_summary":"ok"},"input_tokens":2,"output_tokens":1}'

    with _assessment_attempts(
        budget, (returncode, failed.encode(), b"timed out"), (0, retry, b""),
    ) as (execute, charge):
        result = asyncio.run(backend.assess(ResearchReport, "Sort tiles", "Summarize the task"))

    assert execute.await_count == 2
    assert result == (ResearchReport(task_summary="ok"), 2, 1)
    prompt_tokens = estimate_tokens(_assessment_prompt(execute))
    assert charge.call_args_list == [
        call(
            5_000 if input_tokens == 5_000 else prompt_tokens,
            200 if output_tokens == 200 else estimate_tokens(failed),
        ),
        call(prompt_tokens, estimate_tokens(retry.decode())),
    ]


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
