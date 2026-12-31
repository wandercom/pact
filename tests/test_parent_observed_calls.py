"""Parent diagnosis must use only calls observed for the selected failure."""

from __future__ import annotations

import asyncio
import inspect
import re
from unittest.mock import patch

import pytest

from pact.agents.trace_analyst import analyze_trace
from pact.diagnoser import diagnose_failure
from pact.schemas import (
    IOTrace,
    PlanEvaluation,
    ResearchReport,
    TestFailure,
    TestResults,
    TraceDiagnosis,
)
from tests.test_agent_fence_order import recording_agent as recording_agent
from tests.test_hierarchy import _make_contract, _make_tree
from tests.test_project import tmp_project as tmp_project


def _weigh(count: str, output: str) -> IOTrace:
    return IOTrace(
        component_id="scale", function="weigh", inputs={"count": count}, output=output,
    )


def _analyst(recording_agent, test_id):
    agent, assess = recording_agent
    assess.side_effect = [
        (ResearchReport(task_summary="Check the bag"), 100, 20),
        (PlanEvaluation(plan_summary="Check the calls"), 100, 20),
        (TraceDiagnosis(
            failing_test=test_id, root_cause="glue_bug",
            component_id="bag", explanation="Wrong total",
        ), 100, 20),
    ]
    return agent, assess


def _prompts(assess):
    by_schema = {call.args[0]: call.args[1] for call in assess.await_args_list}
    return by_schema[ResearchReport], by_schema[TraceDiagnosis]


@pytest.fixture
def diagnose(tmp_project, recording_agent):
    tree = _make_tree([
        ("bag", "", ["scale", "pack"]),
        ("scale", "bag", []),
        ("pack", "bag", ["label"]),
        ("label", "pack", []),
    ])
    tree.nodes["scale"].implementation_status = "failed"
    tree.nodes["pack"].implementation_status = "tested"
    tmp_project.save_tree(tree)
    for cid, node in tree.nodes.items():
        tmp_project.save_contract(_make_contract(cid, node.children))

    def run(observed=None, failures=("bag_total",)):
        agent, assess = _analyst(recording_agent, failures[0])
        results = TestResults(
            total=len(failures), failed=len(failures),
            failure_details=[
                TestFailure(test_id=tid, error_message="Total mismatch") for tid in failures
            ],
        )
        kwargs = {}
        if observed is not None:
            # Discover the new argument without assuming its spelling or position.
            existing = {
                "agent", "project", "component_id", "test_results", "parent_id", "sops",
            }
            added = inspect.signature(diagnose_failure).parameters.keys() - existing
            assert added, "diagnose_failure has no input for traces grouped by test ID"
            (name,) = added
            kwargs[name] = observed

        with patch("pact.diagnoser.analyze_trace", wraps=analyze_trace) as analyze:
            asyncio.run(diagnose_failure(agent, tmp_project, "bag", results, **kwargs))

        analyze.assert_awaited_once()
        call = analyze.await_args
        args = inspect.signature(analyze_trace).bind(*call.args, **call.kwargs)
        args.apply_defaults()
        assert args.arguments["failing_test"].test_id == failures[0]
        return args.arguments["io_traces"], _prompts(assess)

    return run


def test_observed_call_reaches_analyst_with_input_and_output(diagnose):
    calls, prompts = diagnose({"bag_total": [_weigh("3", "12")]})

    assert len(calls) == 1
    call = calls[0]
    assert (call.component_id, call.function) == ("scale", "weigh")
    assert call.inputs == {"count": "3"}
    assert call.output == "12"
    assert not call.error
    for prompt in prompts:
        assert re.search(r"scale\.weigh.*\bcount\b\W+3\b.*\b12\b", prompt)
        assert not re.search(r"\berror\b\W+failed\b", prompt, re.IGNORECASE)


@pytest.mark.parametrize(("failures", "selected", "excluded"), [
    (("bag_total", "bag_empty"), "3", "0"),
    (("bag_empty", "bag_total"), "0", "3"),
])
def test_only_selected_failure_contributes_calls(diagnose, failures, selected, excluded):
    # Keep mapping order fixed while changing which failure is selected.
    calls, prompts = diagnose({
        "bag_empty": [_weigh("0", "0")],
        "bag_total": [_weigh("3", "12")],
    }, failures=failures)

    assert [call.inputs for call in calls] == [{"count": selected}]
    for prompt in prompts:
        assert prompt.count("scale.weigh") == 1
        assert re.search(rf"\bcount\b\W+{selected}\b", prompt)
        assert not re.search(rf"\bcount\b\W+{excluded}\b", prompt)


@pytest.mark.parametrize("outputs", [("12", "17"), ("17", "12")])
def test_repeated_calls_keep_recorded_order_in_diagnosis(diagnose, outputs):
    calls, (_, prompt) = diagnose({"bag_total": [_weigh("3", value) for value in outputs]})

    assert [call.output for call in calls] == list(outputs)
    parts = prompt.split("scale.weigh")
    assert len(parts) == 3
    for part, value in zip(parts[1:], outputs, strict=True):
        assert re.findall(r"\b(?:12|17)\b", part) == [value]


def test_nested_error_beneath_enclosing_call_in_research_and_diagnosis(recording_agent):
    agent, assess = _analyst(recording_agent, "bag_total")
    prepare = IOTrace(component_id="pack", function="prepare", sub_traces=[
        IOTrace(component_id="label", function="format", error="missing unit"),
    ])
    asyncio.run(analyze_trace(
        agent, _make_contract("bag", ["pack", "scale"]),
        {"pack": _make_contract("pack", ["label"]), "scale": _make_contract("scale", [])},
        TestFailure(test_id="bag_total"), [prepare, _weigh("3", "12")],
    ))

    for prompt in _prompts(assess):
        lines = prompt.splitlines()
        assert prompt.count("pack.prepare") == prompt.count("label.format") == 1
        parent = next(line for line in lines if "pack.prepare" in line)
        child = next(line for line in lines if "label.format" in line)
        assert prompt.index(parent) < prompt.index(child) < prompt.index("scale.weigh")
        assert child.index("label.format") > parent.index("pack.prepare")
        assert "missing unit" in child


def test_parent_preserves_nested_sibling_order(diagnose):
    prepare = IOTrace(component_id="pack", function="prepare", sub_traces=[
        _weigh("4", "17"),
        IOTrace(
            component_id="label", function="format", error="missing unit",
            sub_traces=[_weigh("2", "8")],
        ),
        _weigh("3", "12"),
    ])
    calls, prompts = diagnose({"bag_total": [prepare]})

    assert len(calls) == 1
    assert [call.function for call in calls[0].sub_traces] == ["weigh", "format", "weigh"]
    for prompt in prompts:
        assert re.findall(
            r"\b(?:pack\.prepare|scale\.weigh|label\.format|missing unit|17|8|12)\b", prompt,
        ) == [
            "pack.prepare", "scale.weigh", "17", "label.format", "missing unit",
            "scale.weigh", "8", "scale.weigh", "12",
        ]


def _assert_no_child_calls(prompt):
    assert "(all)" not in prompt
    assert not re.search(r"\b(?:scale|pack|label)\.", prompt)
    assert not re.search(r"\berror\b\W+failed\b", prompt, re.IGNORECASE)


def test_failed_child_does_not_create_calls_or_errors(diagnose):
    calls, prompts = diagnose()

    assert not calls
    for prompt in prompts:
        _assert_no_child_calls(prompt)


@pytest.mark.parametrize("observed", [
    None,
    {},
    {"bag_empty": [_weigh("0", "0")]},
    {"bag_total": []},
], ids=["omitted", "empty-mapping", "other-test-only", "empty-list"])
def test_missing_trace_is_explicit_for_selected_failure(diagnose, observed):
    calls, prompts = diagnose(observed, failures=("bag_total", "bag_empty"))

    for prompt in prompts:
        assert re.search(
            r"\b(?:no|missing|without|unavailable)\b.*\b(?:traces?|calls?)\b"
            r"|\b(?:traces?|calls?)\b.*(?:\n.*)?"
            r"\b(?:none|missing|unavailable|absent|not|no)\b",
            prompt, re.IGNORECASE,
        ), prompt
        assert "scale.weigh" not in prompt
        _assert_no_child_calls(prompt)
    assert not calls
