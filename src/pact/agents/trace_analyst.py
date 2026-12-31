"""Trace analyst agent — I/O tracing for diagnosis.

Traces I/O through composition levels to find the first divergence
point when parent-level tests fail.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import Counter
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

You are a trace analyst. Find the first divergence between observed calls
and contracts. Identify the component and function when supported. Separate
observations from hypotheses. Classify as implementation_bug, contract_bug,
glue_bug, or design_bug."""

_UNSAFE_ARG = re.compile(r"[\x00\ud800-\udfff]")
_COMPACT_AT = 64 * 1024


def _compact_field(value: str) -> str:
    """Escape characters that cannot travel in an argv string."""
    if _UNSAFE_ARG.search(value):
        return f"repr:{value!r}"
    if value.startswith("repr:"):
        return f"repr:{value}"
    return value


def _csv_quote(contents: str) -> str:
    """Prefer an unused quote so doubling it cannot inflate the prompt."""
    quotes = ('"', "'", "`", "|", *punctuation.replace(",", ""))
    for quote in quotes:
        if quote not in contents:
            return quote

    # Every ASCII symbol occurs. Choose the rarest printable two- or
    # three-byte character, preferring symbols and then narrower characters.
    counts = Counter(contents)
    candidates = (chr(code) for code in range(0x80, 0x10000))
    return min(
        (char for char in candidates if char.isprintable()),
        key=lambda char: (counts[char], char.isalnum()),
    )


def _compact_traces(calls: list[tuple[int, IOTrace | None]]) -> str:
    """Share column labels without dropping calls or duplicating names."""
    # Deep chains need quadratic space if represented by indentation alone.
    max_indent = 4
    show_depth = any(depth > max_indent for depth, _ in calls)
    rows = []
    comma_in_inputs = False
    for depth, call in calls:
        if call is None:
            rows.append((depth, ["[cyclic trace reference omitted]"]))
            continue
        if "." in call.component_id or "." in call.function:
            names = [call.component_id, call.function]
        else:
            names = [f"{call.component_id}.{call.function}"]
        inputs = repr(call.inputs)
        comma_in_inputs = comma_in_inputs or "," in inputs
        rows.append((depth, [*names, inputs, call.output, call.error]))

    # Reserve the repr: prefix only when a field actually needs escaping.
    escape_hint = ""
    if any(_UNSAFE_ARG.search(value) for _, row in rows for value in row):
        rows = [(depth, [_compact_field(v) for v in row]) for depth, row in rows]
        escape_hint = " repr: marks a Python literal. A doubled repr: prefix is literal."

    contents = "".join(field for _, row in rows for field in row)
    quote = _csv_quote(contents)
    wide = not quote.isascii()
    # A Python dict literal always escapes tabs. With a multibyte quote,
    # tab separation avoids enclosing every comma-bearing input dict.
    use_tabs = wide and comma_in_inputs
    delimiter = "\t" if use_tabs else ","
    dialect = "TSV" if use_tabs else "CSV"
    depth_column = "depth (root 0), " if show_depth else ""
    out = StringIO(newline="")
    out.write(
        f"  {dialect} quote {quote!r}: {depth_column}call (component then function if dotted), "
        f"inputs (Python dict), output, error.{escape_hint}\n"
    )
    writer = csv.writer(
        out, delimiter=delimiter, quotechar=quote, quoting=csv.QUOTE_ALL, lineterminator="",
    )
    special = (quote, delimiter, "\r", "\n")
    for index, (depth, row) in enumerate(rows):
        out.write("  " * min(depth, max_indent))
        fields = [str(depth), *row] if show_depth else row
        if not wide or index == 0:
            writer.writerow(fields)
        else:
            # Wide quotes on every field can cost more than the labels.
            # Protect indentation, embedded delimiters and line endings.
            for column, value in enumerate(fields):
                if column:
                    out.write(delimiter)
                if value[:1].isspace() or any(c in value for c in special):
                    writer.writerow([value])
                else:
                    out.write(value)
        out.write("\n")
    return out.getvalue().removesuffix("\n")


def _format_traces(traces: list[IOTrace], context_bytes: int) -> tuple[str, str]:
    """Return the research/diagnosis and planning summaries in recorded order."""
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

    # The CLI passes the whole prompt in argv. Prefer named JSON for small
    # traces, but reserve room for findings and revision notes by always
    # using the shorter encoding for the plan. Both use the same call order.
    compact = _compact_traces(calls)
    compact_size = len(compact.encode("utf-8"))
    lines = []
    size = 0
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
        if size > compact_size and context_bytes + size > _COMPACT_AT:
            return compact, compact
        lines.append(line)
    named = "\n".join(lines)
    return named, (compact if size > compact_size else named)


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
    contract_json = parent_contract.model_dump_json(indent=2)
    children_json = {
        cid: c.model_dump_json(indent=2)
        for cid, c in child_contracts.items()
    }
    contracts = f"Parent contract:\n{contract_json}\n\nChild contracts:\n{children_json}"
    child_summary = "\n".join(
        f"  - {cid}: {c.name} ({len(c.functions)} functions)"
        for cid, c in child_contracts.items()
    )
    test_id = failing_test.test_id
    description = failing_test.test_description
    if description == test_id:
        description = ""
    error = failing_test.error_message
    test_details = f"  Description: {description}\n" if description else ""
    if io_traces:
        # A short escaped trace can overflow a prompt with large contracts or SOPs.
        context_bytes = sum(
            len(value.encode("utf-8", errors="surrogatepass"))
            for value in (sops or "", contracts, child_summary, test_id, description, error)
        )
        trace_summary, plan_traces = _format_traces(io_traces, context_bytes)
        task_traces = trace_summary
        task_test = f"Failing test: {description or test_id}\n"
        test_details = f"  ID: {test_id}\n{test_details}"
    else:
        # The notice names the test. If a description already identifies it,
        # keep the notice in research and planning to a single short line.
        task_test = f"Failing test: {description}\n" if description else ""
        trace_summary = (
            f"  No trace available for test '{test_id}'. "
            "Do not assume any calls occurred."
        )
        task_traces = trace_summary
        if description and len(trace_summary.encode("utf-8", errors="surrogatepass")) > 80:
            task_traces = "  No trace available. Do not assume any calls occurred."
        plan_traces = task_traces

    task_desc = (
        f"Diagnose '{parent_contract.name}'.\n"
        f"{task_test}Error: {error}\n"
        f"Children:\n{child_summary}\n"
        "I/O traces:\n"
    )

    # Phase 1: Research
    research = await research_phase(
        agent, task_desc + task_traces,
        role_context="Trace integration failures.",
        sops=sops,
    )

    # Phase 2: Plan
    # plan_and_evaluate already includes the recommended approach.
    plan_desc = (
        "Classify the first contract divergence as implementation_bug, "
        "contract_bug, glue_bug or design_bug."
    )
    plan = await plan_and_evaluate(
        agent, task_desc + plan_traces, research, plan_desc,
        sops=sops, max_revisions=max_plan_revisions,
    )

    # Phase 3: Diagnose
    prompt = f"""Diagnose this integration failure.

{contracts}

Failing test:
{test_details}  Error: {error}

I/O Traces:
{trace_summary}

Research findings: {research.recommended_approach}

Give the root_cause category, responsible component_id, explanation, and suggested fix."""

    diagnosis, in_tok, out_tok = await agent.assess(
        TraceDiagnosis, prompt, TRACE_SYSTEM,
    )

    logger.info(
        "Trace diagnosis for %s: %s in %s (%d tokens)",
        parent_contract.component_id, diagnosis.root_cause,
        diagnosis.component_id, in_tok + out_tok,
    )

    return diagnosis, research, plan
