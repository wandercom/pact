"""Gemini must charge for every reply, even with incomplete usage metadata."""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from pact import budget as budget_module
from pact.agents.base import AgentBase
from pact.backends.gemini import GeminiBackend
from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens
from pact.decomposer import run_interview
from pact.schemas import InterviewResult
from pact.schemas_shaping import Appetite, Place, ShapingPitch


def _make_mock_response(text=None, parsed=None, prompt_tokens=None, output_tokens=None):
    usage = None
    if prompt_tokens is not None or output_tokens is not None:
        usage = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
        )
    return SimpleNamespace(text=text, parsed=parsed, usage_metadata=usage)


@pytest.fixture
def gemini(monkeypatch):
    google = MagicMock()
    generate = AsyncMock()
    google.genai.Client.return_value.aio.models.generate_content = generate
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", google.genai)

    budget = BudgetTracker(input_cost_per_million=1.0, output_cost_per_million=0.0)
    backend = GeminiBackend(budget=budget, api_key="fake")
    return backend, generate, budget


def test_text_without_usage_estimates_prompt_and_reply(gemini):
    backend, generate, budget = gemini
    text = '{"name": "fern"}'
    generate.return_value = _make_mock_response(text=text)

    result, _, _ = asyncio.run(backend.assess(Place, "x" * 450, ""))

    assert result == Place(name="fern")
    in_tok, out_tok = budget.project_tokens
    assert in_tok >= 100
    assert out_tok == estimate_tokens(text)


def test_null_output_count_estimates_parsed_pitch_without_text(gemini):
    backend, generate, budget = gemini
    pitch = ShapingPitch(problem="Sort jars", appetite=Appetite.small)
    generate.return_value = _make_mock_response(
        parsed=pitch, prompt_tokens=250, output_tokens=None,
    )

    result, _, _ = asyncio.run(backend.assess(ShapingPitch, "Sort jars", "Plan"))

    assert result == pitch
    in_tok, out_tok = budget.project_tokens
    assert in_tok == 250
    assert out_tok >= estimate_tokens(pitch.model_dump_json(exclude_unset=True))


def test_null_input_count_includes_system_instruction(gemini):
    backend, generate, budget = gemini
    system = "s" * 450
    generate.return_value = _make_mock_response(
        text='{"name": "fern"}', prompt_tokens=None, output_tokens=80,
    )

    result, _, _ = asyncio.run(backend.assess(Place, "label", system))

    assert result.name == "fern"
    in_tok, out_tok = budget.project_tokens
    assert in_tok >= estimate_tokens(system + "label")
    assert out_tok == 80


def test_underreported_input_preserves_larger_output_count(gemini):
    backend, generate, budget = gemini
    generate.return_value = _make_mock_response(
        text='{"name": "fern"}', prompt_tokens=1, output_tokens=90,
    )

    result, _, _ = asyncio.run(backend.assess(Place, "x" * 450, ""))

    assert result.name == "fern"
    in_tok, out_tok = budget.project_tokens
    assert in_tok >= 100
    assert out_tok == 90


def test_underreported_output_uses_reply_text_and_preserves_input_count(gemini):
    backend, generate, budget = gemini
    place = Place(name="fern", description="green " * 75)
    text = place.model_dump_json(indent=2)
    generate.return_value = _make_mock_response(
        text=text, parsed=place, prompt_tokens=250, output_tokens=1,
    )

    result, _, _ = asyncio.run(backend.assess(Place, "label", "Describe"))

    assert result == place
    assert budget.project_tokens == (250, estimate_tokens(text))


def test_unmetered_malformed_reply_exceeds_budget_before_retry(gemini):
    backend, generate, budget = gemini
    budget.per_project_cap = 0.00005
    text = '{"name":'
    generate.return_value = _make_mock_response(text=text)

    with pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(Place, "x" * 450, ""))

    generate.assert_awaited_once()
    assert budget.is_exceeded()
    in_tok, out_tok = budget.project_tokens
    assert in_tok >= 100
    assert out_tok == estimate_tokens(text)


def test_empty_reply_and_successful_retry_are_both_charged(gemini):
    backend, generate, budget = gemini
    generate.side_effect = [
        _make_mock_response(text=""),
        _make_mock_response(text='{"name": "fern"}', prompt_tokens=250, output_tokens=80),
    ]

    result, _, _ = asyncio.run(backend.assess(Place, "x" * 450, ""))

    assert result.name == "fern"
    assert generate.await_count == 2
    in_tok, out_tok = budget.project_tokens
    assert in_tok >= 350
    assert out_tok == 80


def test_invalid_name_and_parsed_retry_exceed_budget_before_return(gemini):
    backend, generate, budget = gemini
    budget.per_project_cap = 0.00015
    generate.side_effect = [
        _make_mock_response(text='{"name": ""}'),
        _make_mock_response(parsed=Place(name="fern")),
    ]

    with pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(Place, "x" * 450, ""))

    assert generate.await_count == 2
    assert budget.is_exceeded()


def test_parsed_pitch_fits_budget_for_only_the_supplied_fields(gemini):
    backend, generate, budget = gemini
    pitch = ShapingPitch(problem="Sort jars", appetite=Appetite.small)
    expected = estimate_tokens('{"problem":"Sort jars","appetite":"small"}')
    budget.output_cost_per_million = 1.0
    budget.per_project_cap = budget.tokens_to_dollars(250, expected)
    generate.return_value = _make_mock_response(parsed=pitch, prompt_tokens=250)

    result, in_tok, out_tok = asyncio.run(backend.assess(ShapingPitch, "Sort jars", "Plan"))

    assert result == pitch
    assert (in_tok, out_tok) == budget.project_tokens == (250, expected)
    generate.assert_awaited_once()


@pytest.mark.parametrize("rates", [
    pytest.param((0.30, 2.50), id="default"),
    pytest.param((0.25, 2.50), id="input-override"),
    pytest.param((0.30, 5.00), id="output-override"),
])
@pytest.mark.parametrize("with_text", [True, False], ids=["with-text", "parsed-only"])
def test_interview_budget_excludes_local_question_rows(gemini, with_text, rates, monkeypatch):
    # An earlier load_global_config() may have overridden the process-wide rates.
    monkeypatch.setitem(budget_module._active_pricing, "gemini-2.5-flash", rates)
    backend, generate, budget = gemini
    agent = AgentBase.__new__(AgentBase)
    agent._backend = backend
    budget.input_cost_per_million = 0.30
    budget.output_cost_per_million = 2.50
    budget.per_project_cap = 0.00049
    text = '{"questions":["Which jars?"]}'
    generate.return_value = _make_mock_response(
        text=text if with_text else None,
        parsed=InterviewResult.model_validate_json(text),
        prompt_tokens=1500,
        output_tokens=12,
    )

    result = asyncio.run(run_interview(agent, "Sort jars", processing_register="pragmatic"))

    assert result.questions[0] == "Which jars?"
    assert result.question_rows[0].text == "Which jars?"
    assert budget.project_tokens == (1500, 12)
    assert budget.project_spend == pytest.approx(0.00048)
    generate.assert_awaited_once()


@pytest.mark.parametrize("with_rows", [False, True], ids=["new-rows", "existing-rows"])
@pytest.mark.parametrize("text", [
    pytest.param('{}', id="empty-interview"),
    pytest.param('{"risks":["Slips"],"approved":false,"audited_answers":[]}', id="no-questions"),
    pytest.param('{"questions":["Which jars?","Which jars?"]}', id="repeated-questions"),
    pytest.param(
        '{"questions":["Which jars?"],"audited_answers":[{"question_id":" Q1 ",'
        '"answer":"Green","source":"unknown","confidence":0.0}]}',
        id="bound-answer",
    ),
    pytest.param(
        '{"questions":["Which jars?"],"user_answers":{"Which jars?":"green"},'
        '"audited_answers":[{"question_id":"q_123","answer":"green",'
        '"source":"user_interactive","confidence":1.0}]}',
        id="unplaced-answer",
    ),
    pytest.param(
        '{"questions":["Jars?","Jars?"],"user_answers":{"Jars?":"green"},'
        '"audited_answers":[{"question_id":"q_123","answer":"green",'
        '"source":"user_interactive","confidence":1.0},{"question_id":"q_000",'
        '"answer":"green","source":"unknown","confidence":0.0,"matched_assumption":null}]}',
        id="supplied-unknown-answer",
    ),
])
def test_parsed_interview_estimate_preserves_only_supplied_content(gemini, text, with_rows):
    backend, generate, budget = gemini
    interview = InterviewResult.model_validate_json(text)
    if with_rows:
        interview = InterviewResult(question_rows=interview.question_rows, **json.loads(text))
    before = interview.model_dump_json()
    generate.return_value = _make_mock_response(parsed=interview, prompt_tokens=1500)

    result, in_tok, out_tok = asyncio.run(backend.assess(InterviewResult, "Sort jars", "Plan"))

    assert result is interview
    assert result.model_dump_json() == before
    assert (in_tok, out_tok) == budget.project_tokens == (1500, estimate_tokens(text))
    generate.assert_awaited_once()


def test_unplaced_answer_is_counted_when_rows_are_already_bound(gemini):
    backend, generate, budget = gemini
    text = (
        '{"questions":["Jars?"],"user_answers":{"Jars?":"green"},'
        '"audited_answers":[{"question_id":"q_123","answer":"green",'
        '"source":"user_interactive","confidence":1.0}]}'
    )
    rows = InterviewResult(questions=["Jars?"]).question_rows
    interview = InterviewResult(question_rows=rows, **json.loads(text))
    generate.return_value = _make_mock_response(parsed=interview, prompt_tokens=1500)

    result, _, _ = asyncio.run(backend.assess(InterviewResult, "Sort jars", "Plan"))

    assert len(result.audited_answers) == 1
    assert budget.project_tokens == (1500, estimate_tokens(text))


def test_thinking_tokens_exceed_budget_before_retry_without_candidate_count(gemini):
    backend, generate, budget = gemini
    budget.output_cost_per_million = 1.0
    budget.per_project_cap = budget.tokens_to_dollars(10, 80)
    text = '{"name":'
    generate.return_value = _make_mock_response(text=text, prompt_tokens=10)
    generate.return_value.usage_metadata.thoughts_token_count = 80

    with pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(Place, "label", ""))

    generate.assert_awaited_once()
    assert budget.project_tokens == (10, estimate_tokens(text) + 80)


def test_thinking_tokens_are_added_to_reported_candidate_count(gemini):
    backend, generate, budget = gemini
    generate.return_value = _make_mock_response(
        text='{"name": "fern"}', prompt_tokens=10, output_tokens=90,
    )
    generate.return_value.usage_metadata.thoughts_token_count = 30

    result, in_tok, out_tok = asyncio.run(backend.assess(Place, "label", ""))

    assert result.name == "fern"
    assert (in_tok, out_tok) == budget.project_tokens == (10, 120)
