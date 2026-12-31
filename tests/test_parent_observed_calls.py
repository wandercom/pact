"""Parent diagnosis must use only calls observed for the selected failure."""

from __future__ import annotations

import asyncio
import csv
import inspect
import json
import re
from io import StringIO
from itertools import takewhile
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


# Reproduce the reported macOS argv limit on any test runner.
_CLI_ARG_LIMIT = 1_048_576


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

    assert "traces_by_test" in inspect.signature(diagnose_failure).parameters, (
        "diagnose_failure has no input for traces grouped by test ID"
    )

    def run(observed=None, failures=("bag_total",)):
        test_id = failures[0] if failures else "aggregate"
        agent, assess = _analyst(recording_agent, test_id)
        failed = len(failures) or 1  # An empty tuple models a summary without details.
        results = TestResults(
            total=failed, failed=failed,
            failure_details=[
                TestFailure(test_id=tid, error_message="Total mismatch") for tid in failures
            ],
        )
        with patch("pact.diagnoser.analyze_trace", wraps=analyze_trace) as analyze:
            if observed is None:
                asyncio.run(diagnose_failure(agent, tmp_project, "bag", results))
            else:
                asyncio.run(diagnose_failure(
                    agent, tmp_project, "bag", results, traces_by_test=observed,
                ))

        analyze.assert_awaited_once()
        call = analyze.await_args
        args = inspect.signature(analyze_trace).bind(*call.args, **call.kwargs)
        args.apply_defaults()
        assert args.arguments["failing_test"].test_id == test_id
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


@pytest.mark.parametrize("call_count", [1, 9_000, 18_000])
def test_weigh_calls_fit_in_each_cli_prompt(recording_agent, call_count):
    agent, assess = _analyst(recording_agent, "bag_total")
    traces = [_weigh("3", "12") for _ in range(call_count)]
    asyncio.run(analyze_trace(
        agent, _make_contract("bag", ["scale"]), {"scale": _make_contract("scale", [])},
        TestFailure(test_id="bag_total"), traces,
    ))

    assert [call.args[0] for call in assess.await_args_list] == [
        ResearchReport, PlanEvaluation, TraceDiagnosis,
    ]
    for call in assess.await_args_list:
        prompt = call.args[1]
        assert len(prompt.encode("utf-8")) < _CLI_ARG_LIMIT
        assert prompt.count("scale.weigh") == call_count
        matches = re.findall(r"scale\.weigh.*\bcount\b\W+3\b.*\b12\b", prompt)
        assert len(matches) == call_count


@pytest.mark.parametrize(("field", "value", "repeats"), [
    ("component_id", "x", 530_000),
    ("function", "turn.", 110_000),
    ("output", "📦", 100_000),
    ("output", '["a","b"]', 90_000),
    ("output", "%|📦", 140_000),
    ("output", "'\"`", 290_000),
    ("error", r"C:\a\b\c", 100_000),
    ("error", r"repr:\a\b\c\d\e", 56_000),
])
def test_large_trace_fields_fit_without_losing_data(diagnose, field, value, repeats):
    fields = _weigh("3", "12").model_dump()
    fields[field] = value * repeats
    trace = IOTrace(**fields)
    _, prompts = diagnose({"bag_total": [trace]})

    assert getattr(trace, field) == value * repeats
    for prompt in prompts:
        assert len(prompt.encode("utf-8")) < _CLI_ARG_LIMIT
        assert getattr(trace, field) in prompt


@pytest.mark.parametrize("chunk", ["C:\\a\\b\\c\n", "\t", "\n", "'\""])
def test_large_escaped_output_does_not_overflow_cli(diagnose, chunk):
    output = chunk * (880_000 // len(chunk))
    _, prompts = diagnose({"bag_total": [_weigh("3", output)]})

    for prompt in prompts:
        assert len(prompt.encode("utf-8")) < _CLI_ARG_LIMIT
        assert output in prompt


def test_large_unicode_inputs_preserve_escaped_and_literal_results(diagnose):
    output = "\x00\ud800"
    literal = f"repr:{output!r}"
    trace = IOTrace(
        component_id="scale", function="weigh", inputs={"unit": "📦" * 100_000},
        output=output, error=literal,
    )
    _, prompts = diagnose({"bag_total": [trace]})

    for prompt in prompts:
        assert len(prompt.encode("utf-8")) < _CLI_ARG_LIMIT
        assert "\x00" not in prompt
        assert repr(trace.inputs) in prompt
        assert f'"{literal}","repr:{literal}"' in prompt


def test_large_plain_output_keeps_the_shorter_named_record(diagnose):
    trace = _weigh("3", "x" * 70_000)
    _, prompts = diagnose({"bag_total": [trace]})

    for prompt in prompts:
        section = re.split(r"I/O [Tt]races:\n", prompt)[1].split("\n\n", 1)[0]
        assert json.loads(section)["output"] == trace.output


def test_large_trace_keeps_indentation_separate_from_component_names(diagnose):
    prepare = IOTrace(
        component_id="pack", function="prepare", output="x" * 70_000,
        sub_traces=[_weigh("3", "12")],
    )
    other = IOTrace(
        component_id="  scale", function="weigh", inputs={"count": "3"}, output="12",
    )
    _, prompts = diagnose({"bag_total": [prepare, other]})

    for prompt in prompts:
        nested, root = [line for line in prompt.splitlines() if "scale.weigh" in line]
        assert nested != root
        assert len(nested) - len(nested.lstrip()) > len(root) - len(root.lstrip())
        assert "  scale.weigh" in root.lstrip()


def _compact_records(prompt):
    section = re.split(r"I/O [Tt]races:\n", prompt, maxsplit=1)[1]
    header, rows = section.split("\n", 1)
    quote = rows.lstrip()[0]
    assert repr(quote) in header
    reader = csv.reader(
        StringIO(rows, newline=""), quotechar=quote, skipinitialspace=True, strict=True,
    )
    # Stop at a blank record, not an embedded newline in a recorded output.
    return header, list(takewhile(bool, reader))


def test_deep_trace_keeps_call_depth_without_exhausting_cli_argument(diagnose):
    nested = _weigh("3", "12")
    for _ in range(1_100):
        nested = IOTrace(component_id="pack", function="prepare", sub_traces=[nested])
    _, prompts = diagnose({"bag_total": [nested, _weigh("4", "17")]})

    for prompt in prompts:
        assert len(prompt.encode("utf-8")) < _CLI_ARG_LIMIT
        header, records = _compact_records(prompt)
        assert "depth" in header
        assert [int(row[0]) for row in records] == [*range(1_101), 0]
        expected = ["pack.prepare"] * 1_100 + ["scale.weigh"] * 2
        assert [row[1] for row in records] == expected
        assert [row[-2] for row in records[-2:]] == ["12", "17"]


def test_large_trace_keeps_nested_fields_and_repeated_calls_distinct(diagnose):
    inputs = {"a,b": "0", "A\tB": "-3", "": "雪"}
    output = '12 ERROR: missing unit\n\n    "label.format","{}", "","missing unit"'
    first = IOTrace(
        component_id="pack.label", function="format", inputs=inputs, output=output,
    )
    second = IOTrace(
        component_id="pack", function="label.format", output="12", error="missing unit",
    )
    prepare = IOTrace(
        component_id="pack", function="prepare", output="x" * 70_000,
        sub_traces=[first, second, first],
    )
    _, prompts = diagnose({"bag_total": [prepare, _weigh("3", "17")]})

    for prompt in prompts:
        _, records = _compact_records(prompt)
        expected = ["pack.label", "format", repr(inputs), output, ""]
        assert records == [
            ["pack.prepare", "{}", prepare.output, ""],
            expected,
            ["pack", "label.format", "{}", "12", "missing unit"],
            expected,
            ["scale.weigh", "{'count': '3'}", "17", ""],
        ]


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


@pytest.mark.parametrize(("output", "error"), [
    ("12 ERROR: missing unit", ""),
    ("12", "missing unit"),
    ("12\n    - label.format: inputs={} -> output= ERROR: missing unit", ""),
    ('12\n    {"call": "label.format", "error": "missing unit"}', ""),
])
def test_output_cannot_create_an_error_or_nested_call(diagnose, output, error):
    trace = _weigh("3", output)
    trace.error = error
    _, prompts = diagnose({"bag_total": [trace]})

    for prompt in prompts:
        section = re.split(r"I/O [Tt]races:\n", prompt)[1].split("\n\n", 1)[0]
        assert len(section.splitlines()) == 1
        record = json.loads(section)
        assert record["call"] == "scale.weigh"
        assert record["inputs"] == {"count": "3"}
        assert record["output"] == output
        assert record["error"] == error


def test_dotted_names_preserve_component_and_function_boundaries(diagnose):
    traces = [
        IOTrace(component_id="pack.label", function="format"),
        IOTrace(component_id="pack", function="label.format"),
    ]
    _, prompts = diagnose({"bag_total": traces})

    for prompt in prompts:
        records = [
            json.loads(line) for line in prompt.splitlines() if "pack.label.format" in line
        ]
        assert [(record["component_id"], record["function"]) for record in records] == [
            ("pack.label", "format"), ("pack", "label.format"),
        ]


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


def test_ancestor_cycle_is_omitted_but_repeated_siblings_remain(diagnose):
    class Children(list):
        # Fail promptly if the traversal ever starts following the cycle.
        visited = False

        def __reversed__(self):
            assert not self.visited, "followed a cycle back to pack.prepare"
            self.visited = True
            return super().__reversed__()

    prepare = IOTrace(component_id="pack", function="prepare")
    label = IOTrace(component_id="label", function="format", sub_traces=[prepare])
    weigh = _weigh("3", "12")
    prepare.sub_traces = Children([weigh, label, weigh])
    _, prompts = diagnose({"bag_total": [prepare]})

    for prompt in prompts:
        assert re.findall(
            r"pack\.prepare|scale\.weigh|label\.format|cyclic trace reference omitted", prompt,
        ) == [
            "pack.prepare", "scale.weigh", "label.format",
            "cyclic trace reference omitted", "scale.weigh",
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


def test_aggregate_fallback_ignores_traces_for_a_test_named_aggregate(diagnose):
    calls, prompts = diagnose({"aggregate": [_weigh("3", "12")]}, failures=())

    assert not calls
    for prompt in prompts:
        assert "No trace available for test 'aggregate'" in prompt
        _assert_no_child_calls(prompt)


def test_real_failure_named_aggregate_uses_its_own_trace(diagnose):
    trace = _weigh("3", "12")
    calls, prompts = diagnose({"aggregate": [trace]}, failures=("aggregate",))

    assert calls == [trace]
    for prompt in prompts:
        assert prompt.count("scale.weigh") == 1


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
