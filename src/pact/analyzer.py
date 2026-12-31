"""Cross-artifact analysis — purely mechanical consistency checks.

Validates consistency across decomposition tree, contracts, and test suites.
No LLM calls required.
"""

from __future__ import annotations


from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    DecompositionTree,
    EngineeringDecision,
)
from pact.schemas_shaping import ShapingPitch
from pact.schemas_tasks import (
    AnalysisFinding,
    AnalysisReport,
    FindingCategory,
    FindingSeverity,
)


# Vague words that indicate ambiguity in descriptions
VAGUE_WORDS = frozenset({
    "etc", "maybe", "various", "somehow", "stuff", "things",
    "probably", "possibly", "whatever", "something", "somehow",
    "tbd", "todo", "fixme", "hack",
})

# Minimum description length (word count) before flagging
MIN_DESCRIPTION_WORDS = 10


def _next_id(counter: list[int]) -> str:
    counter[0] += 1
    return f"F{counter[0]:03d}"


def _check_coverage(
    tree: DecompositionTree,
    contracts: dict[str, ComponentContract],
    test_suites: dict[str, ContractTestSuite],
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check for coverage gaps: components without contracts, contracts without tests."""
    findings: list[AnalysisFinding] = []

    for node_id, node in tree.nodes.items():
        # Component without contract
        if node_id not in contracts:
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.error,
                category=FindingCategory.coverage_gap,
                component_id=node_id,
                description=f"Component '{node.name}' ({node_id}) has no contract",
                suggestion="Generate a contract for this component",
            ))
            continue

        # Contract without test suite
        if node_id not in test_suites:
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.error,
                category=FindingCategory.coverage_gap,
                component_id=node_id,
                description=f"Component '{node.name}' ({node_id}) has no test suite",
                suggestion="Generate a test suite from the contract",
            ))
            continue

        # Functions without test cases
        contract = contracts[node_id]
        suite = test_suites[node_id]
        tested_functions = {tc.function for tc in suite.test_cases}
        for fn in contract.functions:
            if fn.name not in tested_functions:
                findings.append(AnalysisFinding(
                    id=_next_id(counter),
                    severity=FindingSeverity.warning,
                    category=FindingCategory.coverage_gap,
                    component_id=node_id,
                    description=f"Function '{fn.name}' in '{node.name}' has no test cases",
                    suggestion=f"Add test cases for {fn.name}",
                ))

    return findings


def _check_ambiguity(
    contracts: dict[str, ComponentContract],
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check for ambiguous or vague descriptions."""
    findings: list[AnalysisFinding] = []

    for cid, contract in contracts.items():
        # Short contract description
        words = contract.description.split()
        if len(words) < MIN_DESCRIPTION_WORDS:
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.warning,
                category=FindingCategory.ambiguity,
                component_id=cid,
                description=f"Contract description for '{contract.name}' is too short ({len(words)} words)",
                suggestion="Expand the description to at least 10 words",
            ))

        # Vague words in description
        lower_words = {w.lower().strip(".,!?;:()") for w in words}
        vague_found = lower_words & VAGUE_WORDS
        if vague_found:
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.warning,
                category=FindingCategory.ambiguity,
                component_id=cid,
                description=f"Contract '{contract.name}' contains vague words: {', '.join(sorted(vague_found))}",
                suggestion="Replace vague terms with specific requirements",
            ))

        # Check function descriptions too
        for fn in contract.functions:
            fn_words = fn.description.split()
            fn_lower = {w.lower().strip(".,!?;:()") for w in fn_words}
            fn_vague = fn_lower & VAGUE_WORDS
            if fn_vague:
                findings.append(AnalysisFinding(
                    id=_next_id(counter),
                    severity=FindingSeverity.info,
                    category=FindingCategory.ambiguity,
                    component_id=cid,
                    description=f"Function '{fn.name}' in '{contract.name}' contains vague words: {', '.join(sorted(fn_vague))}",
                    suggestion="Replace vague terms with specific requirements",
                ))

    return findings


def _check_duplication(
    contracts: dict[str, ComponentContract],
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check for duplicate type names and similar function signatures."""
    findings: list[AnalysisFinding] = []

    # Duplicate type names across contracts
    type_locations: dict[str, list[str]] = {}
    for cid, contract in contracts.items():
        for type_name in dict.fromkeys(t.name for t in contract.types):
            type_locations.setdefault(type_name, []).append(cid)

    for type_name, locations in type_locations.items():
        if len(locations) >= 2:
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.warning,
                category=FindingCategory.duplication,
                description=f"Type '{type_name}' is defined in multiple contracts: {', '.join(locations)}",
                suggestion="Consider extracting to a shared types module",
                artifacts=[f"contracts/{cid}/interface.json" for cid in locations],
            ))

    # Similar function signatures across contracts
    sig_locations: dict[str, list[tuple[str, str]]] = {}
    for cid, contract in contracts.items():
        for fn in contract.functions:
            input_types = tuple(i.type_ref for i in fn.inputs)
            sig = f"{fn.output_type}({','.join(input_types)})"
            sig_locations.setdefault(sig, []).append((cid, fn.name))

    for sig, locations in sig_locations.items():
        if len(locations) >= 2:
            names = [f"{cid}.{fn}" for cid, fn in locations]
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.info,
                category=FindingCategory.duplication,
                description=f"Similar function signatures: {', '.join(names)} (signature: {sig})",
                suggestion="Check if these could share a common implementation",
            ))

    return findings


def _delimiters(expr: str) -> dict[int, int]:
    """Index balanced groups. Quoted spans are opaque even after a string prefix."""
    pairs = {}
    stack = []
    closing = {"(": ")", "[": "]", "{": "}"}
    i = 0
    while i < len(expr):
        char = expr[i]
        if char in ("'", '"'):
            quote = char * 3 if expr.startswith(char * 3, i) else char
            start = i
            i += len(quote)
            while i < len(expr) and not expr.startswith(quote, i):
                i += 2 if expr[i] == "\\" else 1
            i += len(quote)
            pairs[start] = i - 1
            continue
        if char in closing:
            stack.append(i)
        elif stack and char == closing[expr[stack[-1]]]:
            pairs[stack.pop()] = i
        i += 1
    return pairs


def _type_references(
    expr: str,
    owners: list[str],
) -> list[tuple[str, str | None]]:
    """Read qualified names without consulting any declarations.

    Walk spans iteratively so even deeply nested groups need no Python frames.
    A comma separates container arguments only. Within a name, balanced
    punctuation such as app_[id]_shell is part of the name.
    """
    if "." not in expr:
        return []

    references = []
    pending = [(expr, _delimiters(expr), 0, len(expr), "")]
    while pending:
        text, pairs, start, end, container = pending.pop()
        # Try the original spelling before discarding separator whitespace.
        owner = None
        while start < end:
            owner = next((cid for cid in owners if text.startswith(cid + ".", start, end)), None)
            if owner is not None or not text[start].isspace():
                break
            start += 1

        # Skip the intact owner and all nested spans. Queue the rest of this
        # level, except for metadata after Annotated's first argument.
        i = start if owner is None else start + len(owner) + 1
        while i < end:
            if text[i] == "|" or (container and text[i] == ","):
                if container != "Annotated" or text[i] != ",":
                    pending.append((text, pairs, i + 1, end, container))
                end = i
                break
            i = pairs.get(i, i) + 1

        while end > start and text[end - 1].isspace():
            end -= 1
        if start >= end:
            continue

        if owner is None:
            if pairs.get(start) == end - 1 and text[start] == "(":
                pending.append((text, pairs, start + 1, end - 1, ""))
                continue
            if text[end - 1] in ("'", '"'):
                quote = start
                if text[start] in "rRuU":
                    quote += 1
                if pairs.get(quote) == end - 1 and text[quote] in ("'", '"'):
                    width = 3 if text.startswith(text[quote] * 3, quote) else 1
                    inner = text[quote + width:end - width]
                    pending.append((inner, _delimiters(inner), 0, len(inner), ""))
                    continue
            bracket = text.find("[", start, end)
            if pairs.get(bracket) == end - 1:
                wrapper = text[start:bracket].rstrip()
                if wrapper.startswith(("typing.", "typing_extensions.")):
                    wrapper = wrapper.split(".", 1)[1]
                if "." not in wrapper:
                    if wrapper != "Literal":
                        pending.append((text, pairs, bracket + 1, end - 1, wrapper or "[]"))
                    continue

        reference = text[start:end]
        if "." in reference and reference != "...":
            references.append((reference, owner))
    return references


def _check_consistency(
    tree: DecompositionTree,
    contracts: dict[str, ComponentContract],
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check consistency between tree structure and contracts."""
    findings: list[AnalysisFinding] = []
    owners = sorted(tree.nodes.keys() | contracts.keys(), key=len, reverse=True)
    exports = {cid: {t.name for t in contract.types} for cid, contract in contracts.items()}

    for cid, contract in contracts.items():
        node = tree.nodes.get(cid)
        if not node:
            continue

        # Contract dependencies should match tree children (for non-leaf nodes)
        if node.children:
            child_set = set(node.children)
            dep_set = set(contract.dependencies)
            missing_deps = child_set - dep_set

            # Only flag missing children — extra deps might be valid cross-references
            if missing_deps:
                findings.append(AnalysisFinding(
                    id=_next_id(counter),
                    severity=FindingSeverity.error,
                    category=FindingCategory.consistency,
                    component_id=cid,
                    description=f"Contract for '{contract.name}' is missing dependencies on tree children: {', '.join(sorted(missing_deps))}",
                    suggestion="Add missing children as contract dependencies",
                ))

        # Cross-boundary type references should resolve
        for fn in contract.functions:
            for inp in fn.inputs:
                for reference, owner in _type_references(inp.type_ref, owners):
                    if owner is None:
                        problem = "references unknown component"
                        suggestion = f"Check the component and type in '{reference}'"
                    else:
                        name = reference[len(owner) + 1:]
                        if name in exports.get(owner, ()):
                            continue
                        problem = f"references missing type '{name}' on component '{owner}'"
                        suggestion = f"Export '{name}' from '{owner}' or correct '{reference}'"
                    findings.append(AnalysisFinding(
                        id=_next_id(counter),
                        severity=FindingSeverity.warning,
                        category=FindingCategory.consistency,
                        component_id=cid,
                        description=f"Cross-boundary type reference '{reference}' in '{fn.name}' {problem}",
                        suggestion=suggestion,
                    ))

    return findings


def analyze_project(
    tree: DecompositionTree,
    contracts: dict[str, ComponentContract],
    test_suites: dict[str, ContractTestSuite],
    decisions: list[EngineeringDecision] | None = None,
    pitch: ShapingPitch | None = None,
) -> AnalysisReport:
    """Run cross-artifact analysis on a project.

    Performs purely mechanical checks:
    - Coverage: components without contracts, functions without tests
    - Ambiguity: short/vague descriptions
    - Duplication: identical type names, similar function signatures
    - Consistency: contract deps vs tree children, cross-boundary refs
    """
    counter = [0]
    findings: list[AnalysisFinding] = []

    findings.extend(_check_coverage(tree, contracts, test_suites, counter))
    findings.extend(_check_ambiguity(contracts, counter))
    findings.extend(_check_duplication(contracts, counter))
    findings.extend(_check_consistency(tree, contracts, counter))

    # Summary
    errors = sum(1 for f in findings if f.severity == FindingSeverity.error)
    warnings = sum(1 for f in findings if f.severity == FindingSeverity.warning)
    infos = sum(1 for f in findings if f.severity == FindingSeverity.info)
    summary = f"{errors} error(s), {warnings} warning(s), {infos} info(s)"

    return AnalysisReport(
        project_id=tree.root_id,
        findings=findings,
        summary=summary,
    )


def render_analysis_markdown(report: AnalysisReport) -> str:
    """Render an analysis report as markdown."""
    lines: list[str] = []
    lines.append(f"# Cross-Artifact Analysis — {report.project_id}")
    lines.append(f"Summary: {report.summary}")
    lines.append("")

    if not report.findings:
        lines.append("No findings. All artifacts are consistent.")
        lines.append("")
        return "\n".join(lines)

    # Group by severity
    for severity in (FindingSeverity.error, FindingSeverity.warning, FindingSeverity.info):
        items = [f for f in report.findings if f.severity == severity]
        if not items:
            continue

        lines.append(f"## {severity.value.upper()}S ({len(items)})")
        lines.append("")
        for f in items:
            component_tag = f" [{f.component_id}]" if f.component_id else ""
            lines.append(f"- **{f.id}**{component_tag} [{f.category}] {f.description}")
            if f.suggestion:
                lines.append(f"  - Suggestion: {f.suggestion}")
        lines.append("")

    return "\n".join(lines)
