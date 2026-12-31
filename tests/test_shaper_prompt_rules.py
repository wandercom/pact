"""Keep the context fence and boundary evidence rule on every shaping call."""

from __future__ import annotations

import asyncio

import pytest

from pact.agents.shaper import Shaper
from pact.boundary_register import BOUNDARY_RULE_PROMPT
from pact.schemas_shaping import Appetite, RabbitHole, ShapingPitch
from tests.test_agent_fence_order import _fenced_prompt
from tests.test_agent_fence_order import recording_agent as recording_agent


@pytest.mark.parametrize(
    "depth, task, expected_calls",
    [
        ("light", "List jars", 1),
        ("standard", "Label crates", 1),
        ("thorough", "Route parcels", 2),
    ],
)
def test_shaping_fence_precedes_role_and_boundary_rule(
    recording_agent, depth, task, expected_calls,
):
    agent, assess = recording_agent
    pitch = ShapingPitch(problem=task, appetite=Appetite.big)
    assess.return_value = (pitch, 100, 20)
    shaper = Shaper(agent=agent, shaping_depth=depth)
    asyncio.run(shaper.shape(task=task, sops=""))

    assert assess.await_count == expected_calls
    first = assess.await_args_list[0]
    prompt = _fenced_prompt(first, role="product shaper following Shape Up")
    system = first.args[2]
    assert system.count(BOUNDARY_RULE_PROMPT) == 1
    assert "uncited boundary identifier as a rabbit hole" in system
    assert task in prompt
    if depth == "light":
        assert "no_gos: explicit exclusions from interview context" in prompt
    else:
        assert "no_gos: explicit exclusions" in prompt
        assert "solution_breadboard:" in prompt
        assert "rabbit_holes:" in prompt


def _enrichment_call(recording_agent):
    agent, assess = recording_agent
    prior = ShapingPitch(
        problem="Find a shelf for each parcel", appetite=Appetite.big,
        rabbit_holes=[RabbitHole(description="Unresolved shelf header")],
    )
    assess.return_value = (prior, 100, 20)
    shaper = Shaper(agent=agent, shaping_depth="thorough")
    asyncio.run(shaper.shape(task="Route parcels", sops=""))

    assert assess.await_count == 2
    return assess.await_args_list[1]


def test_enrichment_fence_precedes_deep_analysis(recording_agent):
    call = _enrichment_call(recording_agent)
    prompt = _fenced_prompt(call, role="product shaper performing deep analysis")
    assert "region maps and fit checks" in call.args[2]
    assert "Route parcels" in prompt
    assert "Find a shelf for each parcel" in prompt
    assert "Unresolved shelf header" in prompt
    # The serialized prior pitch also contains both field names, even when unset.
    assert "- solution_region_map:" in prompt
    assert "- fit_check:" in prompt


def test_enrichment_requires_boundary_evidence_once(recording_agent):
    call = _enrichment_call(recording_agent)
    assert call.args[2].count(BOUNDARY_RULE_PROMPT) == 1
