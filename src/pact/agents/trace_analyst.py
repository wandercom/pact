"""Trace analyst agent — I/O tracing for diagnosis.

Traces I/O through composition levels to find the first divergence
point when parent-level tests fail.
"""

from __future__ import annotations

import logging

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


def _format_nested_name(name: str) -> str:
    """Keep simple names bare and quote anything that could look like trace syntax."""
    return name if name.isidentifier() else repr(name)


def _format_nested_value(value: str, indent: str) -> str:
    """Quote each line so field labels and call markers in a value stay literal."""
    return f"\n{indent}  | ".join(repr(line) for line in value.split("\n"))


def _format_nested_traces(io_traces: list[IOTrace]) -> str:
    """Show each call followed by its descendants in recorded order."""
    lines = []
    ancestors: list[IOTrace] = []
    pending = [(t, 0) for t in reversed(io_traces)]
    while pending:
        t, depth = pending.pop()
        indent = "  " * (depth + 1)
        component = _format_nested_name(t.component_id)
        function = _format_nested_name(t.function)
        output = _format_nested_value(t.output, indent)
        error = f" error={_format_nested_value(t.error, indent)}" if t.error else ""
        lines.append(
            f"{indent}- {component}.{function}: "
            f"inputs={t.inputs} -> output={output}{error}"
        )
        if t.sub_traces:
            # Track only this path so sibling calls can reuse a record.
            del ancestors[depth:]
            if any(t is parent for parent in ancestors):
                raise ValueError("Cycle in observed I/O traces")
            ancestors.append(t)
            pending.extend((child, depth + 1) for child in reversed(t.sub_traces))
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
    if any(t.sub_traces for t in io_traces):
        # A flat output can contain the exact text of an indented call.
        trace_prefix = "Nested "
        trace_summary = _format_nested_traces(io_traces)
    else:
        # Preserve the original flat prompt byte for byte.
        trace_prefix = ""
        trace_summary = "\n".join(
            f"  - {t.component_id}.{t.function}: "
            f"inputs={t.inputs} -> output={t.output}"
            + (f" ERROR: {t.error}" if t.error else "")
            for t in io_traces
        ) or "  No observed trace is available."

    child_summary = "\n".join(
        f"  - {cid}: {c.name} ({len(c.functions)} functions)"
        for cid, c in child_contracts.items()
    )

    task_desc = (
        f"Diagnose integration failure in '{parent_contract.name}'.\n"
        f"Failing test: {failing_test.test_description or failing_test.test_id}\n"
        f"Error: {failing_test.error_message}\n"
        f"Children:\n{child_summary}\n"
        f"{trace_prefix}I/O traces:\n{trace_summary}"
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

{trace_prefix}I/O Traces:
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
