"""Trace analyst agent — I/O tracing for diagnosis.

Traces I/O through composition levels to find the first divergence
point when parent-level tests fail.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator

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
Be precise — identify the specific component and function where divergence occurs."""


def _trace_field(value: str, separator: str = "") -> str:
    """Keep line breaks and field separators inside the recorded value."""
    # Quote literal lookalikes too, so escaped values remain reversible.
    if (
        not value.isprintable()
        or value.startswith(("'", '"'))
        or (separator and separator in value)
    ):
        return repr(value)
    return value


def _format_traces(io_traces: Iterable[IOTrace]) -> tuple[str, bool]:
    """Show calls in recorded order and report whether any were nested."""
    # Snapshot fields as the iterator yields them. Even the first root must
    # use single-line fields if a later call has descendants.
    rows: list[tuple[int, str, str, str, str, str] | str] = []
    nested = False
    # Track identity only along the current path. A shared call can occur
    # again under a sibling or as a later top-level observation.
    ancestors: dict[int, int] = {}
    stack: list[tuple[IOTrace | None, Iterator[IOTrace]]] = [(None, iter(io_traces))]
    while stack:
        parent, siblings = stack[-1]
        try:
            trace = next(siblings)
        except StopIteration:
            stack.pop()
            if parent is not None:
                del ancestors[id(parent)]
            continue

        depth = len(stack)
        if depth > 1:
            nested = True
        ancestor_depth = ancestors.get(id(trace))
        if ancestor_depth is not None:
            rows.append(f"{'  ' * depth}[cycle to call at depth {ancestor_depth}]")
            continue

        rows.append((
            depth, trace.component_id, trace.function,
            f"{trace.inputs}", trace.output, trace.error,
        ))
        ancestors[id(trace)] = depth
        stack.append((trace, iter(trace.sub_traces)))

    lines = []
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
            continue
        depth, component_id, function, inputs, output, error = row
        if nested:
            component_id = _trace_field(component_id, ".")
            function = _trace_field(function, ": inputs=")
            output = _trace_field(output, " ERROR:")
            error = _trace_field(error)
        lines.append(
            f"{'  ' * depth}- {component_id}.{function}: "
            f"inputs={inputs} -> output={output}"
            + (f" ERROR: {error}" if error else "")
        )
    summary = "\n".join(lines) or "  No observed trace is available."
    return summary, nested


async def analyze_trace(
    agent: AgentBase,
    parent_contract: ComponentContract,
    child_contracts: dict[str, ComponentContract],
    failing_test: TestFailure,
    io_traces: Iterable[IOTrace],
    sops: str = "",
    max_plan_revisions: int = 2,
) -> tuple[TraceDiagnosis, ResearchReport, PlanEvaluation]:
    """Analyze I/O traces to diagnose an integration failure.

    Returns:
        Tuple of (diagnosis, research, plan).
    """
    trace_summary, nested = _format_traces(io_traces)
    # A verbatim flat output can itself contain what looks like a child row.
    trace_note = (
        "Nested calls are indented beneath their callers. Quoted fields use Python escapes.\n"
        if nested else ""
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
        f"{trace_note}I/O traces:\n{trace_summary}"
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
        f"- Check each child's I/O against its contract\n"
        f"- Find first divergence point\n"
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

{trace_note}I/O Traces:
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
