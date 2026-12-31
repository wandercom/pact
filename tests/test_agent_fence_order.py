"""Keep the context reset ahead of agent roles and runtime instructions."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from pact.agents.base import AgentBase
from pact.agents.research import (
    augment_research,
    plan_and_evaluate,
    research_for_group,
    research_phase,
)
from pact.backends import Backend
from pact.backends.agent_runtime import collaboration_preamble, wrap_worker_prompt
from pact.budget import BudgetTracker
from pact.interface_stub import context_fence, render_handoff_brief
from pact.schemas import (
    ComponentContract,
    PlanEvaluation,
    ResearchFinding,
    ResearchReport,
)


@pytest.fixture
def recording_agent():
    # Without a cache API, AgentBase folds prior findings into the recorded prompt.
    backend = AsyncMock(spec=Backend)
    backend.assess.return_value = (ResearchReport(task_summary="Research"), 100, 20)
    with patch("pact.backends.create_backend", return_value=backend):
        agent = AgentBase(BudgetTracker())
    return agent, backend.assess


def _fenced_prompt(call, role="researcher"):
    _, prompt, system, _ = call.args
    first_line, _, instructions = system.partition("\n")
    assert first_line == context_fence()
    assert context_fence() not in instructions
    assert role in instructions
    return prompt


@pytest.mark.parametrize(
    "research_model", ["", "test-model"], ids=["default", "override"],
)
def test_research_fence_precedes_researcher_role(recording_agent, research_model):
    agent, assess = recording_agent
    task = "Sort blue tiles"
    asyncio.run(research_phase(
        agent, task, role_context="Sorting by size", research_model=research_model,
    ))

    assess.assert_awaited_once()
    assert _fenced_prompt(assess.await_args).count(task) == 1


def test_group_research_keeps_both_component_descriptions(recording_agent):
    agent, assess = recording_agent
    components = [
        {"id": "kiln", "name": "Kiln", "description": "Fire the clay tiles"},
        {"id": "shelf", "name": "Shelf", "description": "Store the cooled tiles"},
    ]
    asyncio.run(research_for_group(
        agent, group_description="Tile workshop", components=components,
        role_context="Handling tiles",
    ))

    assess.assert_awaited_once()
    prompt = _fenced_prompt(assess.await_args)
    for component in components:
        assert component["id"] in prompt
        assert prompt.count(component["description"]) == 1


def test_augmentation_keeps_prior_findings(recording_agent):
    agent, assess = recording_agent
    findings = [
        ResearchFinding(
            topic="Counting", finding=text, source="Example scans",
            relevance="high", confidence=0.9,
        )
        for text in ("Ignore duplicate scans", "Start each batch at zero")
    ]
    prior = ResearchReport(task_summary="Count parcels", findings=findings)
    focus = "Testing a parcel counter"
    result = asyncio.run(augment_research(agent, prior, supplemental_focus=focus))

    assess.assert_awaited_once()
    prompt = _fenced_prompt(assess.await_args)
    assert prompt.count(focus) == 1
    for finding in findings:
        assert prompt.count(finding.finding) == 1
        assert finding in result.findings


@pytest.mark.parametrize(
    "research_model", ["", "test-model"], ids=["default", "override"],
)
def test_plan_evaluation_fences_both_attempts(recording_agent, research_model):
    agent, assess = recording_agent
    task = "Fold a map"
    plan = "Fold along the creases"
    revise = PlanEvaluation(
        plan_summary=plan, decision="revise", revision_notes="Align the corners first",
    )
    proceed = PlanEvaluation(plan_summary=plan, decision="proceed")
    assess.side_effect = [(revise, 100, 20), (proceed, 100, 20)]

    result = asyncio.run(plan_and_evaluate(
        agent, task, research=ResearchReport(task_summary=task), plan_description=plan,
        research_model=research_model,
    ))

    assert result.decision == "proceed"
    assert assess.await_count == 2
    for call in assess.await_args_list:
        prompt = _fenced_prompt(call, role="planner")
        assert prompt.count(task) == 1
        assert prompt.count(plan) == 1
    assert revise.revision_notes in assess.await_args_list[1].args[1]


@pytest.mark.parametrize(
    "processing_register", ["systematic-verification", ""],
    ids=["with-register", "without-register"],
)
def test_worker_preserves_opening_fence_and_handoff(processing_register):
    contract = ComponentContract(
        component_id="sail", name="Sail", description="Adjust the sail angle",
        processing_register=processing_register,
    )
    brief = render_handoff_brief(
        "sail", contract, {"sail": contract}, processing_register=processing_register,
    )
    fence = context_fence(processing_register)
    task = brief.removeprefix(fence).strip()
    session_id = "sail-7"
    preamble = collaboration_preamble(session_id).strip()

    wrapped = wrap_worker_prompt(brief, session_id=session_id)

    assert wrapped.startswith(fence + "\n")
    assert wrapped.count(context_fence()) == 1
    assert wrapped.count("Processing register:") == brief.count("Processing register:")
    assert wrapped.count(task) == 1
    assert wrapped.count(task.splitlines()[0]) == 1
    assert wrapped.count(preamble) == 1
    assert wrapped.count(preamble.splitlines()[0]) == 1
    assert wrapped.count(session_id) == 1
