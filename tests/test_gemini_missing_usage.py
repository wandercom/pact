"""Gemini must charge for every reply, even with incomplete usage metadata."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from pact.backends.gemini import GeminiBackend
from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens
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
