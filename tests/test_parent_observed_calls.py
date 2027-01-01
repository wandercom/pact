"""Parent diagnosis must use the selected failure's observed calls in every phase."""

from __future__ import annotations

import ast
import asyncio
import inspect
import re
import string
from configparser import RawConfigParser
from copy import deepcopy
from unittest.mock import patch

import pytest

from pact.agents.trace_analyst import analyze_trace
from pact.diagnoser import determine_recovery_action, diagnose_failure
from pact.schemas import (
    DecompositionNode,
    DecompositionTree,
    IOTrace,
    PlanEvaluation,
    ResearchReport,
    TestFailure,
    TestResults,
    TraceDiagnosis,
)
from pact.test_harness import parse_vitest_output
from tests.test_agent_fence_order import recording_agent as recording_agent
from tests.test_project import tmp_project as tmp_project
from tests.test_standards import _make_contract

CHILDREN = ("scale", "label", "pack")


@pytest.fixture
def bag(tmp_project):
    nodes = {}
    for cid in ("bag", *CHILDREN):
        contract = _make_contract(cid)
        tmp_project.save_contract(contract)
        nodes[cid] = DecompositionNode(
            component_id=cid, name=contract.name, description=contract.description,
            parent_id="" if cid == "bag" else "bag",
            children=list(CHILDREN) if cid == "bag" else [],
            implementation_status="failed" if cid in ("bag", "scale") else "tested",
        )
    tmp_project.save_tree(DecompositionTree(root_id="bag", nodes=nodes))
    return tmp_project


@pytest.fixture
def diagnose(bag, recording_agent):
    agent, assess = recording_agent

    def run(mapping=None, *, test_ids=("bag_total",), revise=False, results=None):
        if results is None:
            failures = [
                TestFailure(
                    test_id=tid, test_description=f"Run {tid}", error_message="Mismatch",
                )
                for tid in test_ids
            ]
            count = len(failures) or 1
            results = TestResults(total=count, failed=count, failure_details=failures)
        else:
            test_ids = [failure.test_id for failure in results.failure_details]
        selected = test_ids[0] if test_ids else "aggregate"
        # Derive the expectation from literal keys, independent of lookup aliases.
        observed = {} if mapping is None else {
            str(key): calls for key, calls in mapping.items()
        }
        expected = deepcopy(observed.get(selected, []))
        research = ResearchReport(task_summary="Bag", recommended_approach="Compare calls")
        plans = [PlanEvaluation(plan_summary="Weigh", decision="proceed")]
        if revise:
            plans.insert(0, PlanEvaluation(
                plan_summary="Weigh", decision="revise", revision_notes="Check units",
            ))
        diagnosis = TraceDiagnosis(
            failing_test=selected, root_cause="glue_bug", component_id="bag",
            explanation="Wrong weight used", suggested_fix="Use the measured weight",
        )
        replies = [research, *plans, diagnosis]
        assess.side_effect = [(reply, 100, 20) for reply in replies]

        options = {} if mapping is None else {"traces_by_test_id": mapping}
        with patch("pact.diagnoser.analyze_trace", wraps=analyze_trace) as analyst:
            result = asyncio.run(diagnose_failure(agent, bag, "bag", results, **options))

        analyst.assert_awaited_once()
        call = analyst.await_args
        args = inspect.signature(analyze_trace).bind(*call.args, **call.kwargs).arguments
        assert args["failing_test"].test_id == selected
        assert args["child_contracts"] == {cid: _make_contract(cid) for cid in CHILDREN}
        assert args["io_traces"] == expected
        assert result == diagnosis
        assert determine_recovery_action(result) == "reglue"
        assert [c.args[0] for c in assess.await_args_list] == [type(r) for r in replies]
        assert f"ID: {selected}" in assess.await_args.args[1]
        return [c.args[1] for c in assess.await_args_list]

    return run


def _weigh(count="3", output="12"):
    return IOTrace(
        component_id="scale", function="weigh", inputs={"count": count}, output=output,
    )


def _trace_section(prompt):
    _, section = re.split(r"I/O traces:[ \t]*\n?", prompt, maxsplit=1, flags=re.IGNORECASE)
    return section.partition("\n\n")[0]


def _weigh_line(output):
    return "  - scale.weigh: inputs={'count': '3'} -> output=" + output


@pytest.mark.parametrize("test_ids, mapping", [
    pytest.param(("bag_total",), {"bag_total": [_weigh()]}, id="single"),
    pytest.param(
        ("bag_total", "bag_empty"),
        {"bag_empty": [_weigh("0", "0")], "bag_total": [_weigh()]},
        id="reversed-mapping",
    ),
    pytest.param(
        (), {"bag_total": [_weigh("0", "0")], "aggregate": [_weigh()]}, id="aggregate",
    ),
])
def test_only_selected_calls_reach_analyst_and_prompts(diagnose, bag, test_ids, mapping):
    for prompt in diagnose(mapping, test_ids=test_ids):
        assert _trace_section(prompt) == _weigh_line("12")
        assert "'count': '0'" not in prompt
        assert "bag_empty" not in prompt

    record, = bag.load_design_doc().failure_history
    assert record.component_id == "bag"
    assert record.failure_type == "glue_bug"
    assert record.description == "Wrong weight used"
    assert record.resolution == "Use the measured weight"
    assert bag.load_learnings()[-1]["category"] == "failure_mode"
    assert bag.load_audit()[-1]["action"] == "diagnosis"


@pytest.mark.parametrize("stdout, selected, expected", [
    pytest.param(
        "× bag_total\n× BAG_TOTAL\n", "bag_total",
        "  - scale.weigh: inputs={'count': '0'} -> output=0", id="exact",
    ),
    pytest.param(
        "× BAG_TOTAL\n× bag_total\n", "BAG_TOTAL",
        "  No observed trace is available.", id="case-alias",
    ),
])
def test_case_insensitive_mapping_requires_exact_test_id(
    diagnose, stdout, selected, expected,
):
    results = parse_vitest_output(stdout, "")
    config = RawConfigParser()
    config.add_section("traces")
    config.set("traces", "bag_total", [_weigh("0", "0")])
    mapping = config["traces"]
    assert list(mapping) == ["bag_total"]
    assert mapping.get("BAG_TOTAL") == [_weigh("0", "0")]

    prompts = diagnose(mapping, results=results, revise=True)
    assert f"ID: {selected}\n" in prompts[-1]
    assert "Current plan (attempt 2)" in prompts[2]
    for prompt in prompts:
        assert _trace_section(prompt) == expected


@pytest.mark.parametrize("selected, expected", [
    ("bag_total", "  No observed trace is available."),
    ("BAG_TOTAL", "  - scale.weigh: inputs={'count': '0'} -> output=0"),
])
def test_case_insensitive_string_key_uses_stored_spelling(diagnose, selected, expected):
    class FoldedId(str):
        def __eq__(self, other):
            return self.casefold() == other.casefold()

        def __hash__(self):
            return hash(self.casefold())

    mapping = {FoldedId("BAG_TOTAL"): [_weigh("0", "0")]}
    assert mapping.get("bag_total") == [_weigh("0", "0")]
    for prompt in diagnose(mapping, test_ids=(selected,)):
        assert _trace_section(prompt) == expected


def test_recorded_error_on_tested_child_follows_successful_call(diagnose):
    error = IOTrace(component_id="label", function="print", error="out of paper")
    for prompt in diagnose({"bag_total": [_weigh(), error]}):
        assert _trace_section(prompt).splitlines() == [
            _weigh_line("12"),
            "  - label.print: inputs={} -> output= ERROR: out of paper",
        ]


def test_repeated_calls_keep_order_through_plan_revision(diagnose):
    outputs = ("12", "17", "12")
    prompts = diagnose({"bag_total": [_weigh(output=o) for o in outputs]}, revise=True)
    assert "Current plan (attempt 2)" in prompts[2]
    assert "Check units" in prompts[2]
    for prompt in prompts:
        assert _trace_section(prompt).splitlines() == [_weigh_line(o) for o in outputs]


@pytest.mark.parametrize("nested", [[], [_weigh()]], ids=["children", "grandchild"])
def test_descendants_precede_next_call_and_keep_their_errors(diagnose, nested):
    prepare = IOTrace(component_id="pack", function="prepare", sub_traces=[
        IOTrace(
            component_id="label", function="format", error="missing unit", sub_traces=nested,
        ),
        IOTrace(component_id="label", function="print"),
    ])
    close = IOTrace(component_id="pack", function="close")
    for prompt in diagnose({"bag_total": [prepare, close]}):
        lines = _trace_section(prompt).splitlines()
        levels = [len(line) - len(line.lstrip()) for line in lines]
        names = ["pack.prepare", "label.format", "label.print", "pack.close"]
        if nested:
            names.insert(2, "scale.weigh")
            assert levels[2] > levels[1]
            assert "count" in lines[2] and "3" in lines[2] and "12" in lines[2]
        for name, line in zip(names, lines, strict=True):
            assert name in line
        assert levels[0] == levels[-1] < levels[1] == levels[-2]
        assert "error" in lines[1].lower()
        assert "missing unit" in lines[1]
        assert prompt.count("missing unit") == 1


def test_real_close_error_follows_successful_nested_format(diagnose):
    prepare = IOTrace(component_id="pack", function="prepare", sub_traces=[
        IOTrace(component_id="label", function="format"),
    ])
    close = IOTrace(component_id="pack", function="close", error="missing unit")
    for prompt in diagnose({"bag_total": [prepare, close]}, revise=True):
        assert _trace_section(prompt).splitlines() == [
            "  - pack.prepare: inputs={} -> output=''",
            "    - label.format: inputs={} -> output=''",
            "  - pack.close: inputs={} -> output='' error='missing unit'",
        ]


def test_nested_function_cannot_create_a_root_call(diagnose):
    function = "format: inputs={} -> output=''\n  - pack.close"
    prepare = IOTrace(component_id="pack", function="prepare", sub_traces=[
        IOTrace(component_id="label", function=function, error="missing unit"),
    ])
    for prompt in diagnose({"bag_total": [prepare]}, revise=True):
        assert _trace_section(prompt).splitlines() == [
            "  - pack.prepare: inputs={} -> output=''",
            f"    - label.{function!r}: inputs={{}} -> output='' error='missing unit'",
        ]


def test_nested_names_keep_component_and_function_boundaries(diagnose):
    component = "pack.prepare: inputs={} -> output=''\r\n  - label"
    function = "format\u2028  - pack.close"
    prepare = IOTrace(component_id=component, function="prepare", sub_traces=[
        IOTrace(component_id="label", function=function),
        IOTrace(component_id="label", function=repr(function)),
        IOTrace(component_id="label.unit", function="print"),
        IOTrace(component_id="label", function="unit.print"),
    ])
    for prompt in diagnose({"bag_total": [prepare]}, revise=True):
        assert _trace_section(prompt).splitlines() == [
            f"  - {component!r}.prepare: inputs={{}} -> output=''",
            f"    - label.{function!r}: inputs={{}} -> output=''",
            f"    - label.{repr(function)!r}: inputs={{}} -> output=''",
            "    - 'label.unit'.print: inputs={} -> output=''",
            "    - label.'unit.print': inputs={} -> output=''",
        ]


def test_flat_names_remain_verbatim(diagnose):
    component = "pack.unit"
    function = "format: inputs={} -> output=''\n  - pack.close"
    call = IOTrace(component_id=component, function=function, error="missing unit")
    for prompt in diagnose({"bag_total": [call]}, revise=True):
        assert _trace_section(prompt) == (
            f"  - {component}.{function}: inputs={{}} -> output= ERROR: missing unit"
        )


def test_nested_output_is_distinct_from_a_recorded_error(diagnose):
    prepare = IOTrace(component_id="pack", function="prepare", sub_traces=[
        IOTrace(component_id="label", function="format", output="ok ERROR: missing unit"),
        IOTrace(component_id="label", function="format", output="ok' error='missing unit"),
        IOTrace(component_id="label", function="format", output="ok", error="missing unit"),
    ])
    for prompt in diagnose({"bag_total": [prepare]}, revise=True):
        assert _trace_section(prompt).splitlines()[1:] == [
            "    - label.format: inputs={} -> output='ok ERROR: missing unit'",
            "    - label.format: inputs={} -> output=\"ok' error='missing unit\"",
            "    - label.format: inputs={} -> output='ok' error='missing unit'",
        ]


def test_nested_continuation_lines_stay_under_their_call(diagnose):
    prepare = IOTrace(
        component_id="pack", function="prepare", output="start\npacking",
        sub_traces=[
            IOTrace(
                component_id="label", function="format",
                output="draft\n\n- label.print", error="missing unit\ncheck weight",
            ),
            IOTrace(component_id="label", function="print"),
        ],
    )
    for prompt in diagnose({"bag_total": [prepare]}, revise=True):
        assert _trace_section(prompt).splitlines() == [
            "  - pack.prepare: inputs={} -> output='start'",
            "    | 'packing'",
            "    - label.format: inputs={} -> output='draft'",
            "      | ''",
            "      | '- label.print' error='missing unit'",
            "      | 'check weight'",
            "    - label.print: inputs={} -> output=''",
        ]


@pytest.mark.parametrize("mapping", [
    pytest.param(None, id="omitted"),
    pytest.param({"bag_empty": [_weigh("0", "0")]}, id="other-test"),
    pytest.param({"bag_total": []}, id="empty-list"),
    pytest.param({"bag_total[0]": [_weigh("0", "0")]}, id="partial-id"),
    pytest.param({"BAG_TOTAL": [_weigh("0", "0")]}, id="different-case"),
])
def test_missing_observations_are_explicit_even_with_failed_child(diagnose, mapping):
    for prompt in diagnose(mapping, test_ids=("bag_total", "bag_empty")):
        assert any(
            re.search(r"\b(no|none|not|missing|unavailable|without)\b", line)
            and re.search(r"\b(observ\w*|traces?|calls?|recorded|captured)\b", line)
            for line in prompt.lower().splitlines()
        )
        assert "(all)" not in prompt
        assert "scale.weigh" not in prompt
        assert "inputs=" not in prompt
        assert "error: failed" not in prompt.lower()


def test_surrogate_pair_and_single_character_remain_distinct_keys(diagnose):
    inputs = {"\ud83d\udce6": "3", "\U0001f4e6": "4"}
    call = IOTrace(component_id="scale", function="weigh", inputs=inputs, output="12")
    for prompt in diagnose({"bag_total": [call]}):
        text = _trace_section(prompt).split("inputs=", 1)[1].split(" -> output=", 1)[0]
        assert text == repr(inputs)
        assert ast.literal_eval(text) == inputs


def test_leaf_diagnosis_ignores_parent_trace_evidence(bag, recording_agent):
    agent, assess = recording_agent
    results = TestResults(total=1, failed=1, failure_details=[TestFailure(test_id="weight")])
    result = asyncio.run(diagnose_failure(
        agent, bag, "scale", results, parent_id="bag",
        traces_by_test_id={"weight": [_weigh()]},
    ))
    assess.assert_not_awaited()
    assert result.failing_test == "weight"
    assert result.root_cause == "implementation_bug"
    assert determine_recovery_action(result) == "reimplement"


def _original_flat_prompts(output):
    """Freeze the original backend prompts, including the uncached planning prefix."""
    trace = _weigh_line(output)
    task = f"""Diagnose integration failure in 'Bag'.
Failing test: Run bag_total
Error: Mismatch
Children:
  - scale: Scale (0 functions)
  - label: Label (0 functions)
  - pack: Pack (0 functions)
I/O traces:
{trace}"""
    research = f"""You are about to: {task}

Role-specific focus: Focus on debugging methodologies, common integration failure patterns, \
tracing strategies, contract composition issues.

Before beginning, research best practices:
1. What are established patterns for this kind of work?
2. What are common pitfalls?
3. What standards, conventions, or idioms should be followed?
4. Are there existing implementations or libraries that should be referenced?
5. What edge cases are frequently missed?

Produce a concise research report."""
    plan = f"""Research findings:\n\n\nRecommended approach from research: Compare calls

Task: {task}

Current plan (attempt 1):
Diagnosis plan:
- Check each child's I/O against its contract
- Find first divergence point
- Classify as implementation_bug, contract_bug, glue_bug, or design_bug
- Approach: Compare calls

Evaluate this plan:
1. Is this the most efficient approach? (efficiency)
2. Does it comply with the best practices identified? (compliance)
3. What risks remain? (risk)
4. Decision: proceed, revise, or escalate?

If revising, explain what to change in revision_notes."""
    children = {cid: _make_contract(cid).model_dump_json(indent=2) for cid in CHILDREN}
    diagnosis = f"""Diagnose this integration failure.

Parent contract:
{_make_contract("bag").model_dump_json(indent=2)}

Child contracts:
{children}

Failing test:
  ID: bag_total
  Description: Run bag_total
  Error: Mismatch

I/O Traces:
{trace}

Research findings: Compare calls

Determine:
1. The root_cause category
2. Which component_id is responsible
3. A clear explanation of what went wrong
4. A suggested fix"""
    return research, plan, diagnosis


def test_flat_multiline_output_with_error_text_stays_verbatim(diagnose):
    output = "ok ERROR: missing unit\n\n- label.print"
    prompts = diagnose({"bag_total": [_weigh(output=output)]})
    assert tuple(prompts) == _original_flat_prompts(output)


@pytest.mark.parametrize("nested", [False, True], ids=["literal-output", "observed-child"])
def test_nested_call_is_distinct_from_the_same_text_in_flat_output(diagnose, nested):
    child_line = "    - label.format: inputs={} -> output='' error='missing unit'"
    output = f"'12'\n{child_line}"
    if nested:
        call = _weigh()
        child = IOTrace(component_id="label", function="format", error="missing unit")
        call.sub_traces.append(child)
    else:
        call = _weigh(output=output)

    prompts = diagnose({"bag_total": [call]})
    for prompt, flat in zip(prompts, _original_flat_prompts(output), strict=True):
        if nested:
            assert prompt != flat
            assert "nested i/o traces:\n" in prompt.lower()
            assert _trace_section(prompt).splitlines() == [_weigh_line("'12'"), child_line]
        else:
            assert prompt == flat


def test_large_flat_output_preserves_complete_prompt_bytes(diagnose):
    """Check in-memory prompt fidelity with fake replies.

    The output alone exceeds Linux's 128 KiB per-argument limit on 4 KiB
    pages. The default claude_code backend sends the prompt as one argument.
    """
    def printable(start, stop):
        return "".join(c for c in map(chr, range(start, stop)) if c.isprintable())

    output = (
        string.punctuation
        + printable(0x0080, 0x0800) * 7
        + printable(0x0800, 0x10000) * 6
        + "x" * 55_176
    )
    prompts = diagnose({"bag_total": [_weigh(output=output)]})
    for actual, expected in zip(prompts, _original_flat_prompts(output), strict=True):
        assert actual.encode("utf-8") == expected.encode("utf-8")
