"""Escalate plans that still need revision after the last evaluation."""

from __future__ import annotations

import asyncio

from pact.agents.contract_author import author_contract
from pact.agents.research import plan_and_evaluate
from pact.schemas import ComponentContract, PlanEvaluation, ResearchReport
from tests.test_agent_fence_order import recording_agent as recording_agent


def _check_revision_limit(recording_agent, task, plan, replies, **kwargs):
    agent, assess = recording_agent
    assess.side_effect = [(reply, 100, 20) for reply in replies]
    # Snapshot the final reply before the planner can change it in place.
    expected = replies[-1].model_copy(update={"decision": "escalate"})

    result = asyncio.run(plan_and_evaluate(
        agent, task, research=ResearchReport(task_summary=task), plan_description=plan,
        **kwargs,
    ))

    assert assess.await_count == len(replies)
    assert all(call.args[0] is PlanEvaluation for call in assess.await_args_list)
    assert result.decision == "escalate"
    assert result == expected


def test_kiln_escalates_on_first_evaluation_with_zero_revisions(recording_agent):
    revise = PlanEvaluation(
        plan_summary="The kiln schedule omits cooling", decision="revise",
        risk_assessment="Tiles may crack", revision_notes="Add a cooling stage",
    )
    _check_revision_limit(
        recording_agent, "Fire tiles in the kiln", "Heat the kiln and unload it",
        [revise], max_revisions=0,
    )


def test_shelf_escalates_with_final_notes_after_one_revision(recording_agent):
    first = PlanEvaluation(
        plan_summary="Shelf dimensions are missing", decision="revise",
        risk_assessment="Trays may not fit", revision_notes="Measure the trays",
    )
    second = PlanEvaluation(
        plan_summary="The trays fit but their weight is unknown", decision="revise",
        risk_assessment="The shelf may buckle", revision_notes="Check the load limits",
    )
    _check_revision_limit(
        recording_agent, "Store trays on a shelf", "Stack the trays on the shelf",
        [first, second], max_revisions=1,
    )


def test_sorter_escalates_with_third_risk_at_default_limit(recording_agent):
    first = PlanEvaluation(
        plan_summary="The sorter has one bin", decision="revise",
        risk_assessment="Mixed sizes", revision_notes="Assign a bin per size",
    )
    second = PlanEvaluation(
        plan_summary="Bins have no capacity checks", decision="revise",
        risk_assessment="Overflow", revision_notes="Detect full bins",
    )
    third = PlanEvaluation(
        plan_summary="The sorter keeps feeding a full bin", decision="revise",
        efficiency_assessment="Clearing the feed requires a restart",
        compliance_assessment="The feed must stop when a bin fills",
        risk_assessment="The feed may jam", revision_notes="Pause the feed",
    )
    _check_revision_limit(
        recording_agent, "Build a tile sorter", "Route tiles by size",
        [first, second, third],
    )


def test_loom_restores_original_model_after_escalation(recording_agent):
    agent, assess = recording_agent
    agent.set_model("loom-primary")
    task = "Thread the loom"
    revise = PlanEvaluation(
        plan_summary="The loom tension is unspecified", decision="revise",
        risk_assessment="Threads may snap", revision_notes="Set the tension",
    )
    expected = revise.model_copy(update={"decision": "escalate"})

    def evaluate(schema, prompt, system, max_tokens):
        assert schema is PlanEvaluation
        assert agent._model == "loom-research"
        agent._backend.set_model.assert_called_with("loom-research")
        return revise, 100, 20

    assess.side_effect = evaluate
    result = asyncio.run(plan_and_evaluate(
        agent, task, research=ResearchReport(task_summary=task),
        plan_description="Fit yarn", max_revisions=0, research_model="loom-research",
    ))

    assess.assert_awaited_once()
    assert agent._model == "loom-primary"
    agent._backend.set_model.assert_called_with("loom-primary")
    assert result.decision == "escalate"
    assert result == expected


def test_spool_escalates_without_requesting_a_generated_contract(recording_agent):
    agent, assess = recording_agent
    description = "Wind thread onto a spool"
    research = ResearchReport(
        task_summary=description, recommended_approach="Count turns",
    )
    revise = PlanEvaluation(
        plan_summary="There is no stopping rule", decision="revise",
        risk_assessment="The spool may overflow", revision_notes="Limit the turns",
    )
    expected = revise.model_copy(update={"decision": "escalate"})
    assess.side_effect = [
        (research, 100, 20),
        (revise, 100, 20),
        AssertionError("Unexpected request after the spool plan was rejected"),
    ]

    contract, report, plan = asyncio.run(author_contract(
        agent, component_id="spool", component_name="Spool",
        component_description=description, max_plan_revisions=0,
    ))

    schemas = [call.args[0] for call in assess.await_args_list]
    assert schemas == [ResearchReport, PlanEvaluation]
    assert contract == ComponentContract(
        component_id="spool", name="Spool", description=f"ESCALATED: {description}",
    )
    assert report == research
    assert plan == expected
