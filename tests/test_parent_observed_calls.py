"""Parent diagnosis must use only the failing test's observed calls."""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import re
import string
from copy import deepcopy
from email.message import Message
from types import MappingProxyType
from unittest.mock import patch

import pytest

from pact.agents.trace_analyst import analyze_trace
from pact.diagnoser import determine_recovery_action, diagnose_failure
from pact.schemas import (
    FieldSpec,
    FunctionContract,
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
from tests.test_wavefront import _make_tree


@pytest.fixture
def bag(tmp_project):
    tree = _make_tree([
        ("bag", "", ["scale", "label"]),
        ("scale", "bag", []),
        ("label", "bag", []),
    ])
    tree.nodes["scale"].implementation_status = "failed"
    tree.nodes["label"].implementation_status = "tested"
    tmp_project.save_tree(tree)
    tmp_project.save_contract(_make_contract("bag", dependencies=["scale", "label"]))
    for cid, functions in [
        ("scale", [("weigh", "count", "Weigh a bag")]),
        ("label", [("format", "unit", "Format a label"), ("print", "text", "Print a label")]),
    ]:
        tmp_project.save_contract(_make_contract(cid, functions=[
            FunctionContract(
                name=name, description=description,
                inputs=[FieldSpec(name=arg, type_ref="str")], output_type="str",
            ) for name, arg, description in functions
        ]))
    return tmp_project


def _failures(*ids):
    details = [
        TestFailure(test_id=name, test_description=f"Check {name}", error_message="Wrong total")
        for name in ids
    ]
    return TestResults(total=len(ids), failed=len(ids), failure_details=details)


def _weigh(output, count="3"):
    return IOTrace(component_id="scale", function="weigh", inputs={"count": count}, output=output)


@pytest.fixture
def diagnose(bag, recording_agent):
    agent, assess = recording_agent
    contracts = bag.load_all_contracts()
    children = {cid: contracts[cid] for cid in ("scale", "label")}

    def run(expected, *, results=None, test_id="bag_total", revise=False, **kwargs):
        if results is None:
            results = _failures("bag_total")
        diagnosis = TraceDiagnosis(
            failing_test=test_id, root_cause="glue_bug", component_id="bag",
            explanation="Wrong count", suggested_fix="Forward the count",
        )
        replies: list[ResearchReport | PlanEvaluation | TraceDiagnosis] = [
            ResearchReport(task_summary="Bag total", recommended_approach="Compare counts"),
        ]
        if revise:
            replies.append(PlanEvaluation(
                plan_summary="Inspect calls", decision="revise", revision_notes="Check order",
            ))
        replies.extend([PlanEvaluation(plan_summary="Inspect calls"), diagnosis])
        assess.side_effect = [(reply, 100, 20) for reply in replies]

        # Observe the handoff while still exercising the real analyst and planner.
        before = deepcopy(expected)
        with patch("pact.diagnoser.analyze_trace", wraps=analyze_trace) as analyst:
            result = asyncio.run(diagnose_failure(agent, bag, "bag", results, **kwargs))
        analyst.assert_awaited_once()
        call = analyst.await_args
        args = inspect.signature(analyze_trace).bind(*call.args, **call.kwargs).arguments
        assert args["failing_test"].test_id == test_id
        assert args["child_contracts"] == children
        assert args["io_traces"] == before
        if expected:
            assert args["io_traces"] is expected
        assert result == diagnosis
        assert determine_recovery_action(result) == "reglue"
        record, = bag.load_design_doc().failure_history
        assert (record.component_id, record.failure_type) == ("bag", "glue_bug")
        assert record.description == diagnosis.explanation
        assert record.resolution == diagnosis.suggested_fix

        calls = assess.await_args_list
        assert [c.args[0] for c in calls] == [type(reply) for reply in replies]
        prompts = [c.args[1] for c in calls]
        assert f"  ID: {test_id}\n" in prompts[-1]
        if revise:
            assert "Check order" in prompts[2]
        return prompts

    return run


def _traces(prompt):
    _, body = re.split(r"\nI/O [Tt]races:", prompt)
    return body.removeprefix("\n").partition("\n\n")[0]


def _assert_weights(prompts, *pairs):
    expected = [
        f"  - scale.weigh: inputs={{'count': '{count}'}} -> output={weight}"
        for count, weight in pairs
    ]
    for prompt in prompts:
        assert _traces(prompt).splitlines() == expected
        assert prompt.count("inputs=") == len(expected)


def _assert_missing(prompts):
    for prompt in prompts:
        body = _traces(prompt).lower()
        assert re.search(r"\b(no|none|missing|unavailable|absent|not|without|zero|0)\b", body)
        assert re.search(r"\b(observ\w*|traces?|calls?|record\w*|captur\w*|none)\b", body)
        assert "scale." not in body and "label." not in body
        assert "inputs=" not in prompt
        assert "(all)" not in prompt
        assert "ERROR:" not in prompt
        assert "failed" not in body
    for prompt in prompts[:-1]:
        assert "  - scale: Scale (1 functions)" in prompt
        assert "  - label: Label (2 functions)" in prompt
    assert "Test contract for scale" in prompts[-1]
    assert "Test contract for label" in prompts[-1]


def test_first_failure_wins_over_mapping_order(bag, diagnose):
    total = [_weigh("12")]
    prompts = diagnose(
        total, results=_failures("bag_total", "bag_empty"),
        traces_by_test_id={"bag_empty": [_weigh("0", "0")], "bag_total": total},
    )
    _assert_weights(prompts, ("3", "12"))
    assert list(inspect.signature(diagnose_failure).parameters)[-1] == "traces_by_test_id"
    learning, = bag.load_learnings()
    assert (learning["category"], learning["component_id"]) == ("failure_mode", "bag")
    audit, = bag.load_audit()
    assert audit["action"] == "diagnosis"
    assert "bag: glue_bug" in audit["detail"]


@pytest.mark.parametrize("upper", [[_weigh("12")], [], None], ids=["present", "empty", "absent"])
def test_vitest_uses_the_exact_pair_even_when_lookup_ignores_case(diagnose, upper):
    results = parse_vitest_output("× BAG_TOTAL\n× bag_total", "")
    assert [f.test_id for f in results.failure_details] == ["BAG_TOTAL", "bag_total"]
    message = Message()
    message["bag_total"] = [_weigh("0", "0")]
    if upper is not None:
        message["BAG_TOTAL"] = upper
    # Message.items() retains both pairs, but indexing returns the first one.
    prompts = diagnose(
        upper or [], results=results, test_id="BAG_TOTAL", revise=True,
        traces_by_test_id=MappingProxyType(message),
    )
    if upper:
        _assert_weights(prompts, ("3", "12"))
    else:
        _assert_missing(prompts)


def test_case_insensitive_string_key_cannot_supply_a_different_test(diagnose):
    class FoldedId(str):
        def __eq__(self, other):
            return self.casefold() == other.casefold()

        def __hash__(self):
            return hash(self.casefold())

    traces = {FoldedId("BAG_TOTAL"): [_weigh("9")]}
    _assert_missing(diagnose([], traces_by_test_id=traces))


def test_aggregate_only_when_failure_details_are_absent(diagnose):
    aggregate = [_weigh("24")]
    prompts = diagnose(
        aggregate, results=TestResults(total=1, failed=1), test_id="aggregate",
        traces_by_test_id={"bag_total": [_weigh("9")], "aggregate": aggregate},
    )
    _assert_weights(prompts, ("3", "24"))


@pytest.mark.parametrize("last_count", ["3", "4"], ids=["identical-call", "distinct-input"])
def test_revised_plan_keeps_repeated_calls_in_order(diagnose, last_count):
    calls = [_weigh("12"), _weigh("17"), _weigh("12", last_count)]
    prompts = diagnose(calls, traces_by_test_id={"bag_total": calls}, revise=True)
    _assert_weights(prompts, ("3", "12"), ("3", "17"), (last_count, "12"))


def test_descendants_follow_their_caller_with_only_the_recorded_error(diagnose):
    calls = [
        IOTrace(component_id="pack", function="prepare", output="ready", sub_traces=[
            IOTrace(
                component_id="label", function="format", inputs={"unit": ""}, error="missing unit",
            ),
            IOTrace(component_id="label", function="print", output="printed", sub_traces=[
                IOTrace(
                    component_id="ink", function="check", inputs={"color": "red"}, output="full",
                ),
            ]),
        ]),
        IOTrace(component_id="pack", function="close", output="closed"),
    ]
    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}, revise=True):
        lines = _traces(prompt).splitlines()
        assert [line.lstrip() for line in lines] == [
            "- pack.prepare: inputs={} -> output=ready",
            "- label.format: inputs={'unit': ''} -> output= ERROR: missing unit",
            "- label.print: inputs={} -> output=printed",
            "- ink.check: inputs={'color': 'red'} -> output=full",
            "- pack.close: inputs={} -> output=closed",
        ]
        prepare, fmt, printing, ink, close = [len(line) - len(line.lstrip()) for line in lines]
        assert prepare == close < fmt == printing < ink
        assert prompt.count("missing unit") == 1


@pytest.mark.parametrize("real_close", [True, False], ids=["real-call", "child-output"])
def test_child_output_cannot_add_a_top_level_call(diagnose, real_close):
    output = "ready" if real_close else "ready\n  - pack.close: inputs={} -> output=closed"
    child = IOTrace(component_id="label", function="format", output=output)
    calls = [IOTrace(component_id="pack", function="prepare", sub_traces=[child])]
    expected = ["  - pack.prepare: inputs={} -> output="]
    if real_close:
        calls.append(IOTrace(component_id="pack", function="close", output="closed"))
        expected.extend([
            "    - label.format: inputs={} -> output=ready",
            "  - pack.close: inputs={} -> output=closed",
        ])
    else:
        expected.append(f"    - label.format: inputs={{}} -> output={output!r}")

    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}, revise=True):
        assert _traces(prompt).splitlines() == expected


def test_multiline_root_fields_cannot_add_children_in_a_nested_history(diagnose):
    value = "ready\n    - label.format: inputs={} -> output=ready"
    root = IOTrace(component_id="pack", function="check", output=value)
    parent = IOTrace(component_id="pack", function="prepare", error=value, sub_traces=[
        IOTrace(component_id="label", function="print", output="printed"),
    ])
    calls = [root, parent, root]
    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}, revise=True):
        assert _traces(prompt).splitlines() == [
            f"  - pack.check: inputs={{}} -> output={value!r}",
            f"  - pack.prepare: inputs={{}} -> output= ERROR: {value!r}",
            "    - label.print: inputs={} -> output=printed",
            f"  - pack.check: inputs={{}} -> output={value!r}",
        ]


def test_quoted_values_stay_in_their_recorded_fields(diagnose):
    # Each pair would print identically if the preceding field could supply its own delimiter.
    value = "red\nblue"
    function = "prepare: inputs={} -> output=ready"
    output = f"ready ERROR: {value!r}"
    calls = [
        IOTrace(component_id="pack.box", function=value),
        IOTrace(component_id="pack", function=f"box.{value!r}"),
        IOTrace(component_id="pack", function=function, output=value),
        IOTrace(
            component_id="pack", function="prepare",
            output=f"ready: inputs={{}} -> output={value!r}",
        ),
        IOTrace(component_id="pack", function="close", output=output),
        IOTrace(component_id="pack", function="close", output="ready", error=value),
    ]
    calls[-1].sub_traces.append(IOTrace(component_id="label", function="format"))
    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}, revise=True):
        assert _traces(prompt).splitlines() == [
            f"  - 'pack.box'.{value!r}: inputs={{}} -> output=",
            f"  - pack.box.{value!r}: inputs={{}} -> output=",
            f"  - pack.{function!r}: inputs={{}} -> output={value!r}",
            f"  - pack.prepare: inputs={{}} -> output=ready: inputs={{}} -> output={value!r}",
            f"  - pack.close: inputs={{}} -> output={output!r}",
            f"  - pack.close: inputs={{}} -> output=ready ERROR: {value!r}",
            "    - label.format: inputs={} -> output=",
        ]


@pytest.mark.parametrize("output, expected", [
    pytest.param(r"red\x00blue", r"red\x00blue", id="literal-backslash"),
    pytest.param("red\x00blue", r"'red\x00blue'", id="embedded-nul"),
])
def test_nested_output_is_safe_for_cli_arguments(diagnose, output, expected):
    child = IOTrace.model_validate_json(json.dumps({
        "component_id": "label", "function": "format", "output": output,
    }))
    assert child.output == output
    calls = [IOTrace(component_id="pack", function="prepare", output="ready", sub_traces=[child])]
    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}):
        assert "\x00" not in prompt
        assert _traces(prompt).splitlines() == [
            "  - pack.prepare: inputs={} -> output=ready",
            f"    - label.format: inputs={{}} -> output={expected}",
        ]


@pytest.mark.parametrize("value", [
    pytest.param("\x00red\x00blue\x00", id="repeated-nul"),
    pytest.param("\ud83d\udce6", id="separate-surrogates"),
    pytest.param("ink\udfff", id="lone-surrogate"),
    pytest.param(r"'red\x00blue'", id="literal-quoted-escape"),
    pytest.param(r'"red\x00blue"', id="literal-double-quoted-escape"),
    pytest.param("red\r\nblue\r", id="crlf-and-trailing-cr"),
    pytest.param("\nred\n\nblue", id="leading-and-repeated-newlines"),
    pytest.param("red\rblue", id="carriage-return"),
    pytest.param("red\vblue", id="vertical-tab"),
    pytest.param("red\fblue", id="form-feed"),
    pytest.param("red\x1cblue", id="file-separator"),
    pytest.param("red\x1dblue", id="group-separator"),
    pytest.param("red\x1eblue", id="record-separator"),
    pytest.param("red\x85blue", id="next-line"),
    pytest.param("red\u2028blue", id="line-separator"),
    pytest.param("red\u2029blue", id="paragraph-separator"),
    pytest.param(r"'red\nblue'", id="literal-quoted-newline"),
])
def test_nested_call_fields_remain_distinct_on_revision(diagnose, value):
    child = IOTrace(
        component_id=value, function=value, inputs={value: value}, output=value, error=value,
    )
    calls = [IOTrace(component_id="pack", function="prepare", sub_traces=[child])]
    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}, revise=True):
        assert b"\x00" not in prompt.encode("utf-8")
        assert _traces(prompt).splitlines() == [
            "  - pack.prepare: inputs={} -> output=",
            f"    - {value!r}.{value!r}: inputs={child.inputs} "
            f"-> output={value!r} ERROR: {value!r}",
        ]


def test_shared_trace_repeats_with_its_children_after_each_return(diagnose):
    shared = _weigh("12")
    shared.sub_traces.append(_weigh("17"))
    calls = [
        IOTrace(component_id="pack", function="prepare", sub_traces=[shared, shared]),
        shared,
    ]
    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}, revise=True):
        assert _traces(prompt).splitlines() == [
            "  - pack.prepare: inputs={} -> output=",
            "    - scale.weigh: inputs={'count': '3'} -> output=12",
            "      - scale.weigh: inputs={'count': '3'} -> output=17",
            "    - scale.weigh: inputs={'count': '3'} -> output=12",
            "      - scale.weigh: inputs={'count': '3'} -> output=17",
            "  - scale.weigh: inputs={'count': '3'} -> output=12",
            "    - scale.weigh: inputs={'count': '3'} -> output=17",
        ]


@pytest.fixture
def glue_bug_agent(recording_agent):
    agent, assess = recording_agent
    diagnosis = TraceDiagnosis(
        failing_test="bag_total", root_cause="glue_bug", component_id="bag",
        explanation="Wrong count",
    )
    assess.side_effect = [
        (ResearchReport(task_summary="Bag total"), 100, 20),
        (PlanEvaluation(plan_summary="Inspect calls"), 100, 20),
        (diagnosis, 100, 20),
    ]
    return agent, assess, diagnosis


def test_direct_analyst_keeps_flat_iterator_order(glue_bug_agent):
    agent, assess, diagnosis = glue_bug_agent
    result, _, _ = asyncio.run(analyze_trace(
        agent, _make_contract("bag"), {}, _failures("bag_total").failure_details[0],
        iter([_weigh("12"), _weigh("17")]),
    ))
    assert result == diagnosis
    assert assess.await_count == 3
    _assert_weights([call.args[1] for call in assess.await_args_list], ("3", "12"), ("3", "17"))


def test_flat_iterator_captures_each_value_before_the_next_yield(glue_bug_agent):
    def calls():
        trace = _weigh("12")
        yield trace
        trace.inputs["count"] = "4"
        trace.output = "17"
        yield trace

    agent, assess, diagnosis = glue_bug_agent
    result, _, _ = asyncio.run(analyze_trace(
        agent, _make_contract("bag"), {}, _failures("bag_total").failure_details[0], calls(),
    ))
    assert result == diagnosis
    assert assess.await_count == 3
    _assert_weights([call.args[1] for call in assess.await_args_list], ("3", "12"), ("4", "17"))


def _diagnose_cycle(bag, glue_bug_agent, calls):
    # Bound a regression without a timeout or letting the prompt grow indefinitely.
    reads = 0

    def guarded_read(trace, name):
        nonlocal reads
        if name == "sub_traces":
            reads += 1
            assert reads <= 8, "repeated descent into the same trace cycle"
        return object.__getattribute__(trace, name)

    agent, assess, diagnosis = glue_bug_agent
    with patch.object(IOTrace, "__getattribute__", guarded_read):
        result = asyncio.run(diagnose_failure(
            agent, bag, "bag", _failures("bag_total"), traces_by_test_id={"bag_total": calls},
        ))
    assert result == diagnosis
    record, = bag.load_design_doc().failure_history
    assert (record.component_id, record.failure_type) == ("bag", "glue_bug")
    assert assess.await_count == 3
    return [_traces(call.args[1]).splitlines() for call in assess.await_args_list]


def test_shallow_copy_cycle_preserves_both_observed_calls(bag, glue_bug_agent):
    t = IOTrace(component_id="scale", function="weigh", output="12")
    t.sub_traces.append(t.model_copy(update={"output": "17"}))
    child, = t.sub_traces
    assert child.sub_traces is t.sub_traces

    prompts = _diagnose_cycle(bag, glue_bug_agent, [t])
    assert child.sub_traces is t.sub_traces
    assert child.sub_traces[0] is child
    for lines in prompts:
        assert lines == [
            "  - scale.weigh: inputs={} -> output=12",
            "    - scale.weigh: inputs={} -> output=17",
            "      [cycle to call at depth 2]",
        ]


def test_cycle_to_earlier_caller_keeps_later_siblings_and_roots(bag, glue_bug_agent):
    caller = _weigh("12")
    child = _weigh("17")
    caller.sub_traces.append(child)
    child.sub_traces.extend([caller, IOTrace(component_id="label", function="print", error="jam")])
    calls = [caller, IOTrace(component_id="pack", function="close", output="closed")]
    for lines in _diagnose_cycle(bag, glue_bug_agent, calls):
        assert lines == [
            "  - scale.weigh: inputs={'count': '3'} -> output=12",
            "    - scale.weigh: inputs={'count': '3'} -> output=17",
            "      [cycle to call at depth 1]",
            "      - label.print: inputs={} -> output= ERROR: jam",
            "  - pack.close: inputs={} -> output=closed",
        ]


@pytest.mark.parametrize("mapping", [
    pytest.param(None, id="omitted"),
    pytest.param({}, id="empty-mapping"),
    pytest.param({"bag_empty": [_weigh("0", "0")], "aggregate": [_weigh("24")]}, id="no-match"),
    pytest.param({"bag_total ": [_weigh("9")]}, id="trailing-space"),
    pytest.param({"bag_total": [], "bag_empty": [_weigh("0", "0")]}, id="empty-list"),
])
def test_no_observations_do_not_turn_child_statuses_into_calls(diagnose, mapping):
    options = {} if mapping is None else {"traces_by_test_id": mapping}
    _assert_missing(diagnose([], **options))


def test_surrogate_pair_and_single_character_remain_distinct_inputs(diagnose):
    inputs = {"\ud83d\udce6": "3", "\U0001f4e6": "4"}
    calls = [IOTrace(component_id="scale", function="weigh", inputs=inputs, output="12")]
    for prompt in diagnose(calls, traces_by_test_id={"bag_total": calls}):
        line = _traces(prompt)
        assert line == f"  - scale.weigh: inputs={inputs} -> output=12"
        encoded = line.split("inputs=", 1)[1].split(" -> output=", 1)[0]
        assert ast.literal_eval(encoded) == inputs


def test_leaf_diagnosis_stays_local_with_observations(bag, recording_agent):
    agent, assess = recording_agent
    result = asyncio.run(diagnose_failure(
        agent, bag, "scale", _failures("scale_count"), parent_id="bag",
        traces_by_test_id={"scale_count": [_weigh("12")]},
    ))
    assess.assert_not_awaited()
    assert result.failing_test == "scale_count"
    assert result.root_cause == "implementation_bug"
    assert determine_recovery_action(result) == "reimplement"
    record, = bag.load_design_doc().failure_history
    assert (record.component_id, record.failure_type) == ("scale", "implementation_bug")


def _original_prompts(contracts, output):
    """The original flat prompts, including the recording backend's plan prefix."""
    line = "  - scale.weigh: inputs={'count': '3'} -> output=" + output
    task = (
        "Diagnose integration failure in 'Bag'.\nFailing test: Check bag_total\n"
        "Error: Wrong total\nChildren:\n  - scale: Scale (1 functions)\n"
        "  - label: Label (2 functions)\nI/O traces:\n" + line
    )
    research = (
        f"You are about to: {task}\n\n"
        "Role-specific focus: Focus on debugging methodologies, common integration failure "
        "patterns, tracing strategies, contract composition issues.\n\n"
        "Before beginning, research best practices:\n"
        "1. What are established patterns for this kind of work?\n"
        "2. What are common pitfalls?\n"
        "3. What standards, conventions, or idioms should be followed?\n"
        "4. Are there existing implementations or libraries that should be referenced?\n"
        "5. What edge cases are frequently missed?\n\nProduce a concise research report."
    )
    plan = (
        "Research findings:\n\n\nRecommended approach from research: Compare counts\n\n"
        f"Task: {task}\n\nCurrent plan (attempt 1):\nDiagnosis plan:\n"
        "- Check each child's I/O against its contract\n"
        "- Find first divergence point\n"
        "- Classify as implementation_bug, contract_bug, glue_bug, or design_bug\n"
        "- Approach: Compare counts\n\nEvaluate this plan:\n"
        "1. Is this the most efficient approach? (efficiency)\n"
        "2. Does it comply with the best practices identified? (compliance)\n"
        "3. What risks remain? (risk)\n4. Decision: proceed, revise, or escalate?\n\n"
        "If revising, explain what to change in revision_notes."
    )
    parent = contracts["bag"].model_dump_json(indent=2)
    children = {cid: contracts[cid].model_dump_json(indent=2) for cid in ("scale", "label")}
    diagnosis = (
        f"Diagnose this integration failure.\n\nParent contract:\n{parent}\n\n"
        f"Child contracts:\n{children}\n\nFailing test:\n"
        "  ID: bag_total\n  Description: Check bag_total\n  Error: Wrong total\n\n"
        f"I/O Traces:\n{line}\n\nResearch findings: Compare counts\n\n"
        "Determine:\n1. The root_cause category\n2. Which component_id is responsible\n"
        "3. A clear explanation of what went wrong\n4. A suggested fix"
    )
    return research, plan, diagnosis


def test_flat_quoted_escape_stays_verbatim(bag, diagnose):
    output = r"'red\x00blue'"
    calls = [_weigh(output)]
    prompts = diagnose(calls, traces_by_test_id={"bag_total": calls})
    assert tuple(prompts) == _original_prompts(bag.load_all_contracts(), output)


@pytest.mark.parametrize("nested", [False, True], ids=["flat-output", "real-child"])
def test_real_child_is_distinct_from_the_same_text_in_flat_output(bag, diagnose, nested):
    child_line = "    - label.format: inputs={} -> output=ready"
    flat_output = f"12\n{child_line}"
    calls = [_weigh("12" if nested else flat_output)]
    if nested:
        calls[0].sub_traces.append(IOTrace(
            component_id="label", function="format", output="ready",
        ))

    original = _original_prompts(bag.load_all_contracts(), flat_output)
    prompts = diagnose(calls, traces_by_test_id={"bag_total": calls})
    for prompt, flat in zip(prompts, original, strict=True):
        if nested:
            assert prompt != flat
            assert "Nested calls are indented" in prompt
            assert _traces(prompt).splitlines() == [
                "  - scale.weigh: inputs={'count': '3'} -> output=12",
                child_line,
            ]
        else:
            assert prompt == flat


def test_large_flat_output_preserves_every_prompt_byte(bag, diagnose):
    output = (
        string.punctuation
        + 7 * "".join(chr(i) for i in range(0x80, 0x800) if chr(i).isprintable())
        + 6 * "".join(chr(i) for i in range(0x800, 0x10000) if chr(i).isprintable())
        + "x" * 55_176
    )
    expected = _original_prompts(bag.load_all_contracts(), output)
    calls = [_weigh(output)]
    prompts = diagnose(calls, traces_by_test_id={"bag_total": calls})
    for actual, original in zip(prompts, expected, strict=True):
        assert actual.encode("utf-8") == original.encode("utf-8")
