"""Trace analyst agent — I/O tracing for diagnosis.

Traces I/O through composition levels to find the first divergence
point when parent-level tests fail.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from io import StringIO
from string import punctuation

from pact.agents.base import AgentBase
from pact.agents.research import plan_and_evaluate, research_phase
from pact.schemas import (
    ComponentContract,
    IOTrace,
    PlanEvaluation,
    ResearchReport,
    TestFailure,
    TraceDiagnosis,
)

logger = logging.getLogger(__name__)

TRACE_SYSTEM = """You are starting fresh on this diagnosis with no prior context.

You are a trace analyst diagnosing integration failures. Given I/O traces
at component boundaries, find where actual behavior diverges from expected.

Diagnosis categories: implementation_bug, contract_bug, glue_bug, design_bug.
Identify the divergent component and function when the evidence supports it.
Distinguish hypotheses from observed calls and their results."""


def _compact_field(value: str) -> str:
    """Escape characters that cannot travel in an argv string."""
    if re.search(r"[\x00\ud800-\udfff]", value):
        return f"repr:{value!r}"
    if value.startswith("repr:"):
        return f"repr:{value}"
    return value


def _compact_traces(calls: list[tuple[int, IOTrace | None]]) -> str:
    """Share column labels without dropping calls or duplicating names."""
    # Deep chains need quadratic space if represented by indentation alone.
    max_indent = 4
    show_depth = any(depth > max_indent for depth, _ in calls)
    rows = []
    for depth, call in calls:
        if call is None:
            rows.append((depth, ["[cyclic trace reference omitted]"]))
            continue
        if "." in call.component_id or "." in call.function:
            names = [call.component_id, call.function]
        else:
            names = [f"{call.component_id}.{call.function}"]
        fields = [*names, repr(call.inputs), call.output, call.error]
        rows.append((depth, [_compact_field(value) for value in fields]))

    # CSV doubles embedded quotes. Avoid expanding quote-heavy outputs.
    contents = "".join(field for _, row in rows for field in row)
    quotes = ('"', "'", "`", "|", *punctuation.replace(",", ""))
    quote = min(quotes, key=contents.count)
    depth_column = "depth (root 0), " if show_depth else ""
    out = StringIO(newline="")
    out.write(
        f"  CSV quoted with {quote!r}. "
        f"Fields are {depth_column}call, inputs, output, error. "
        "Dotted names have separate component and function columns. "
        "Inputs and repr: fields use Python literals. A doubled repr: prefix is literal. "
        "Newlines within fields are data.\n"
    )
    writer = csv.writer(out, quotechar=quote, quoting=csv.QUOTE_ALL, lineterminator="\n")
    for depth, row in rows:
        out.write("  " * (min(depth, max_indent) + 1))
        writer.writerow([str(depth), *row] if show_depth else row)
    return out.getvalue().removesuffix("\n")


def _format_traces(traces: list[IOTrace]) -> str:
    """Render one record per call, indenting nested calls in recorded order."""
    calls: list[tuple[int, IOTrace | None]] = []
    pending = [(trace, 0) for trace in traces]
    pending.reverse()
    ancestors: list[IOTrace] = []
    while pending:
        trace, depth = pending.pop()
        # Only a reference back to a caller is a cycle. Siblings may repeat.
        del ancestors[depth:]
        if any(trace is caller for caller in ancestors):
            calls.append((depth, None))
            continue
        ancestors.append(trace)
        calls.append((depth, trace))
        pending.extend((child, depth + 1) for child in reversed(trace.sub_traces))

    # The CLI passes the whole prompt in argv. Above 64 KiB, check whether
    # sharing the column labels saves space. A single large value may still
    # be shorter in JSON. Stop rendering JSON once it exceeds the CSV size.
    lines = []
    size = 0
    compact = ""
    compact_size = 0
    for depth, call in calls:
        indent = "  " * (depth + 1)
        if call is None:
            line = f"{indent}[cyclic trace reference omitted]"
        else:
            record = {
                "call": f"{call.component_id}.{call.function}",
                # Either name can itself contain dots.
                "component_id": call.component_id,
                "function": call.function,
                "inputs": call.inputs,
                "output": call.output,
                "error": call.error,
            }
            line = f"{indent}{json.dumps(record)}"
        size += len(line) + (1 if lines else 0)  # JSON above is ASCII.
        if size > 64 * 1024 and not compact:
            compact = _compact_traces(calls)
            compact_size = len(compact.encode("utf-8"))
        if compact and size > compact_size:
            return compact
        lines.append(line)
    return "\n".join(lines)


async def analyze_trace(
    agent: AgentBase,
    parent_contract: ComponentContract,
    child_contracts: dict[str, ComponentContract],
    failing_test: TestFailure,
    io_traces: list[IOTrace],
    sops: str = "",
    max_plan_revisions: int = 2,
) -> tuple[TraceDiagnosis, ResearchReport, PlanEvaluation]:
    """Analyze I/O traces to diagnose an integration failure.

    Returns:
        Tuple of (diagnosis, research, plan).
    """
    trace_summary = _format_traces(io_traces) or (
        f"  No trace available for test '{failing_test.test_id}'. "
        "Do not assume any calls occurred."
    )

    child_summary = "\n".join(
        f"  - {cid}: {c.name} ({len(c.functions)} functions)"
        for cid, c in child_contracts.items()
    )

    task_desc = (
        f"Diagnose integration failure in '{parent_contract.name}'.\n"
        f"Failing test: {failing_test.test_description or failing_test.test_id}\n"
        f"Error: {failing_test.error_message}\n"
        f"Children:\n{child_summary}\n"
        f"I/O traces:\n{trace_summary}"
    )

    # Phase 1: Research
    research = await research_phase(
        agent, task_desc,
        role_context=(
            "Focus on debugging methodologies, common integration failure patterns, "
            "tracing strategies, contract composition issues."
        ),
        sops=sops,
    )

    # Phase 2: Plan
    plan_desc = (
        f"Diagnosis plan:\n"
        f"- Check observed calls against their contracts\n"
        f"- Find the first divergence supported by the evidence\n"
        f"- Classify as implementation_bug, contract_bug, glue_bug, or design_bug\n"
        f"- Approach: {research.recommended_approach}"
    )
    plan = await plan_and_evaluate(
        agent, task_desc, research, plan_desc,
        sops=sops, max_revisions=max_plan_revisions,
    )

    # Phase 3: Diagnose
    contract_json = parent_contract.model_dump_json(indent=2)
    children_json = {
        cid: c.model_dump_json(indent=2)
        for cid, c in child_contracts.items()
    }

    prompt = f"""Diagnose this integration failure.

Parent contract:
{contract_json}

Child contracts:
{children_json}

Failing test:
  ID: {failing_test.test_id}
  Description: {failing_test.test_description}
  Error: {failing_test.error_message}

I/O Traces:
{trace_summary}

Research findings: {research.recommended_approach}

Determine:
1. The root_cause category
2. Which component_id is responsible
3. A clear explanation of what went wrong
4. A suggested fix"""

    diagnosis, in_tok, out_tok = await agent.assess(
        TraceDiagnosis, prompt, TRACE_SYSTEM,
    )

    logger.info(
        "Trace diagnosis for %s: %s in %s (%d tokens)",
        parent_contract.component_id, diagnosis.root_cause,
        diagnosis.component_id, in_tok + out_tok,
    )

    return diagnosis, research, plan
