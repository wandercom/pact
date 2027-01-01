"""Spend accounting for direct and batch team workers."""

from __future__ import annotations

import asyncio
import shlex
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from pact.backends.agent_runtime import collaboration_preamble
from pact.backends.claude_code_team import AgentTask, ClaudeCodeTeamBackend
from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens


class RecordingBudget(BudgetTracker):
    def __init__(self) -> None:
        super().__init__(input_cost_per_million=1.00, output_cost_per_million=2.00)
        self.records: list[tuple[int, int]] = []

    def record_tokens(self, input_tokens: int, output_tokens: int) -> bool:
        self.records.append((input_tokens, output_tokens))
        return super().record_tokens(input_tokens, output_tokens)


@pytest.fixture
def budget() -> RecordingBudget:
    return RecordingBudget()


def _task(tmp_path: Path, name: str, prompt: str, session_id: str = "") -> AgentTask:
    return AgentTask(
        prompt=prompt,
        output_file=str(tmp_path / f"{name}.txt"),
        pane_name=name,
        session_id=session_id,
    )


def _finish(output_file: str, content: str) -> None:
    Path(output_file).write_text(f"{content}\n__CF_AGENT_DONE__\n")


@contextmanager
def _team(budget, outputs=None, max_concurrent=4):
    backend = ClaudeCodeTeamBackend(
        budget=budget,
        max_concurrent=max_concurrent,
        agent_timeout=5,
        poll_interval=0.01,
    )
    windows = []

    async def fake_exec(*cmd, **kwargs):
        if cmd[:2] == ("tmux", "new-window"):
            name = cmd[cmd.index("-n") + 1]
            # Read the same file as the worker's $(cat ...) at launch.
            command = shlex.split(cmd[-1])
            prompt_file = Path(command[command.index("$(cat") + 1].removesuffix(")"))
            windows.append((name, prompt_file.read_text()))
            if outputs and name in outputs:
                _finish(command[command.index(">") + 1], outputs[name])
        proc = AsyncMock(returncode=0)
        proc.wait.return_value = 0
        return proc

    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
        try:
            yield backend, windows
        finally:
            asyncio.run(backend.close())


def test_direct_worker_charges_staged_prompt_and_output_once(tmp_path, budget):
    task = _task(tmp_path, "sprout", "Sort six seeds")

    async def run():
        await backend.spawn_agent(task)
        assert budget.records == []
        _finish(task.output_file, "sorted")
        return await backend.wait_for_completion(task.output_file)

    with _team(budget) as (backend, windows):
        content = asyncio.run(run())

    ((name, prompt),) = windows
    assert name == "sprout"
    assert "Sort six seeds" in prompt
    assert collaboration_preamble() in prompt
    assert content == "sorted"
    assert budget.records == [(estimate_tokens(prompt), estimate_tokens("sorted"))]


def test_batch_charges_prompt_with_preamble_reference_and_session(tmp_path, budget):
    # Symbols and prose give different estimates from a flat four characters per token.
    orchard = "\n".join(["...+....+..."] * 6)
    request = f"Count the trees marked + on this map:\n{orchard}"
    task = _task(tmp_path, "grove", request, session_id="grove-7")
    answer = "twelve trees across six rows"
    with _team(budget, {"grove": answer}) as (backend, windows):
        preamble = backend.write_shared_preamble("Count only trees inside the fence.")
        (result,) = asyncio.run(backend.spawn_parallel([task]))

    ((name, prompt),) = windows
    assert name == result.pane_name == "grove"
    assert request in prompt
    assert str(preamble) in prompt
    assert "grove-7" in prompt
    assert result.success
    assert result.content == answer
    assert budget.records == [
        (estimate_tokens(prompt), estimate_tokens(result.content)),
    ]


def test_direct_workers_charge_their_own_prompts_in_reverse_order(tmp_path, budget):
    north = _task(tmp_path, "north", "Count seeds")
    south = _task(tmp_path, "south", "Sort the seeds by size and report each group")
    report = "There are three small seeds and six large seeds."

    async def run():
        await backend.spawn_agent(north)
        await backend.spawn_agent(south)
        prompts = dict(windows)
        assert north.prompt in prompts["north"]
        assert south.prompt in prompts["south"]
        _finish(south.output_file, report)
        assert await backend.wait_for_completion(south.output_file) == report
        south_charge = (estimate_tokens(prompts["south"]), estimate_tokens(report))
        assert budget.records == [south_charge]
        _finish(north.output_file, "nine")
        assert await backend.wait_for_completion(north.output_file) == "nine"
        assert budget.records == [
            south_charge,
            (estimate_tokens(prompts["north"]), estimate_tokens("nine")),
        ]

    with _team(budget) as (backend, windows):
        asyncio.run(run())


def test_exceeded_project_budget_blocks_direct_launch(tmp_path, budget):
    task = _task(tmp_path, "fern", "Label the pots")
    budget.per_project_cap = budget.tokens_to_dollars(1, 0)
    assert budget.record_tokens(2, 0) is False
    assert budget.is_exceeded()

    with _team(budget) as (backend, windows):
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.spawn_agent(task))

    assert windows == []
    assert budget.records == [(2, 0)]


def test_direct_worker_surfaces_rejected_charge(tmp_path, budget):
    task = _task(tmp_path, "reed", "Gather reeds")
    budget.daily_cap = budget.tokens_to_dollars(1, 0)

    async def run():
        await backend.spawn_agent(task)
        _finish(task.output_file, "gathered")
        with pytest.raises(BudgetExceeded):
            await backend.wait_for_completion(task.output_file)

    with _team(budget) as (backend, windows):
        asyncio.run(run())

    ((name, prompt),) = windows
    assert name == "reed"
    assert budget.records == [(estimate_tokens(prompt), estimate_tokens("gathered"))]


def test_batch_worker_reports_rejected_charge_as_failure(tmp_path, budget):
    task = _task(tmp_path, "clay", "Prepare the soil")
    # A daily refusal leaves is_exceeded() false for the project.
    budget.daily_cap = budget.tokens_to_dollars(1, 0)
    with _team(budget, {"clay": "ready"}) as (backend, windows):
        (result,) = asyncio.run(backend.spawn_parallel([task]))

    ((name, prompt),) = windows
    assert name == result.pane_name == "clay"
    assert not result.success
    assert "budget" in result.error.lower()
    assert budget.records == [(estimate_tokens(prompt), estimate_tokens("ready"))]


def test_queued_worker_does_not_launch_after_project_overrun(tmp_path, budget):
    amber = _task(tmp_path, "amber", "Sort amber stones")
    jade = _task(tmp_path, "jade", "Sort jade stones")
    budget.per_project_cap = budget.tokens_to_dollars(1, 0)
    outputs = {"amber": "sorted", "jade": "polished"}
    with _team(budget, outputs, max_concurrent=1) as (backend, windows):
        results = asyncio.run(backend.spawn_parallel([amber, jade]))

    assert [name for name, _ in windows] == ["amber"]
    assert budget.is_exceeded()
    _, prompt = windows[0]
    assert budget.records == [(estimate_tokens(prompt), estimate_tokens("sorted"))]
    assert sorted(result.pane_name for result in results) == ["amber", "jade"]
    for result in results:
        assert not result.success
        assert "budget" in result.error.lower()
