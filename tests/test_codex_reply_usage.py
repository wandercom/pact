"""Codex usage follows the prompt sent to the CLI and its final message."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from pact.backends.agent_runtime import collaboration_preamble, wrap_worker_prompt
from pact.backends.codex_code import CodexCodeBackend
from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens


class Label(BaseModel):
    label: str


@pytest.fixture
def budget():
    return BudgetTracker(input_cost_per_million=1.0, output_cost_per_million=2.0)


@contextmanager
def _codex(*messages, use_stdout=False):
    prompts = []

    async def fake_exec(*cmd, **kwargs):
        output = Path(cmd[cmd.index("--output-last-message") + 1])

        async def communicate(input):
            message = messages[len(prompts)]
            prompts.append(input.decode())
            if use_stdout:
                stdout = message.encode()
            else:
                output.write_text(message)
                stdout = b"Inspecting the workspace and preparing a response."
            return stdout, b"Reading project files and checking the results."

        proc = MagicMock(returncode=0)
        proc.communicate = AsyncMock(side_effect=communicate)
        return proc

    with (
        patch("pact.backends.codex_code.require_agent_cli"),
        patch("pact.backends.codex_code.AgentRuntimeSpec.env", return_value={}),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        yield prompts
    assert len(prompts) == len(messages)


def _usage(prompt, message):
    return estimate_tokens(prompt), estimate_tokens(message)


@pytest.mark.parametrize("use_stdout", [False, True], ids=["last-message", "stdout"])
def test_assess_returns_charged_tokens(budget, use_stdout):
    backend = CodexCodeBackend(budget, session_id="beads")
    message = '{"label":"pine"}'
    with _codex(message, use_stdout=use_stdout) as prompts:
        result, in_tok, out_tok = asyncio.run(backend.assess(Label, "Sort beads", "System"))

    assert result == Label(label="pine")
    assert collaboration_preamble("beads") in prompts[0]
    assert "Sort beads" in prompts[0]
    assert in_tok > 0 and out_tok > 0
    assert (in_tok, out_tok) == budget.project_tokens == _usage(prompts[0], message)


@pytest.mark.parametrize("use_stdout", [False, True], ids=["last-message", "stdout"])
def test_implement_returns_wrapped_prompt_and_reply_tokens(budget, use_stdout):
    prior_in, prior_out = 11, 7
    assert budget.record_tokens(prior_in, prior_out)
    backend = CodexCodeBackend(budget, session_id="reed")
    message = "Created reed.py"
    with _codex(message, use_stdout=use_stdout) as prompts:
        text, in_tok, out_tok = asyncio.run(backend.implement("Build reed"))

    assert text == message
    assert prompts == [wrap_worker_prompt("Build reed", "reed")]
    assert (in_tok, out_tok) == _usage(prompts[0], message)
    assert budget.project_tokens == (prior_in + in_tok, prior_out + out_tok)


def test_assess_charges_unfinished_json_once(budget):
    backend = CodexCodeBackend(budget)
    with _codex("{") as prompts, pytest.raises(RuntimeError, match="No valid JSON"):
        asyncio.run(backend.assess(Label, "Sort beads", "System"))

    expected = _usage(prompts[0], "{")
    assert budget.project_tokens == expected
    assert budget.project_spend == budget.tokens_to_dollars(*expected)


def test_assess_budget_refusal_precedes_json_error(budget):
    budget.per_project_cap = 0.0
    backend = CodexCodeBackend(budget)
    with _codex("No answer") as prompts, pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(Label, "Sort beads", "System"))

    assert budget.project_tokens == _usage(prompts[0], "No answer")
    assert budget.is_exceeded()


def test_assess_returns_per_call_tokens_on_shared_budget(budget):
    backend = CodexCodeBackend(budget)
    fern = '{"label":"Fern"}'
    willow = '{\n  "label": "Willow"\n}'
    with _codex(fern, willow) as prompts:
        first, fern_in, fern_out = asyncio.run(backend.assess(Label, "Fern", "System"))
        after_fern = budget.project_tokens
        second, willow_in, willow_out = asyncio.run(
            backend.assess(Label, "Willow", "Use the common name for this plant.")
        )

    assert first == Label(label="Fern")
    assert second == Label(label="Willow")
    assert (fern_in, fern_out) == after_fern == _usage(prompts[0], fern)
    assert (willow_in, willow_out) == _usage(prompts[1], willow)
    assert budget.project_tokens == (fern_in + willow_in, fern_out + willow_out)
