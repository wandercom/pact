"""Cross-artifact analysis — purely mechanical consistency checks.

Validates consistency across decomposition tree, contracts, and test suites.
No LLM calls required.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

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


_QUOTED = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""")
_NAME_END = re.compile(r"\s*(?:$|[|,\])])")


def _annotation_marks(
    text: str, prefixes: dict[str, str], names: list[str], marks: str,
) -> Iterator[int]:
    """Locate top-level punctuation outside strings and declared names."""
    index = depth = 0
    at_name = True
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if at_name:
            # Even unmatched brackets can be part of a component or export.
            # A partial export (such as an auto-stub for "Outline | list")
            # must not hide a union separator in "Outline | list[str]".
            name = next((
                name for name in names
                if text.startswith(name, index)
                and (name in prefixes or _NAME_END.match(text, index + len(name)))
            ), None)
            if name:
                index += len(name)
                at_name = False
                continue
        quoted = _QUOTED.match(text, index)
        if quoted:
            index = quoted.end()
            at_name = False
            continue
        if depth == 0 and char in marks:
            yield index
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        at_name = char in "([|,"
        index += 1


def _annotation_parts(
    text: str, prefixes: dict[str, str], names: list[str], separators: str,
) -> Iterator[str]:
    start = 0
    for index in _annotation_marks(text, prefixes, names, separators):
        yield text[start:index].strip()
        start = index + 1
    yield text[start:].strip()


def _qualified_inputs(
    type_ref: str,
    prefixes: dict[str, str],
    names: list[str],
    *,
    separators: str = "|",
) -> Iterator[tuple[str, str | None]]:
    """Walk type expressions while keeping each qualified reference intact."""
    for ref in _annotation_parts(type_ref, prefixes, names, separators):
        if "." not in ref or ref == "...":
            continue

        prefix = next((p for p in prefixes if ref.startswith(p)), None)
        if prefix is not None:
            yield ref, prefixes[prefix]
        elif _QUOTED.fullmatch(ref):
            yield from _qualified_inputs(ref[1:-1], prefixes, names)
        elif wrapper := re.match(r"(\w*)\s*\[|\(", ref):
            # Only unwrap a group if its matching close ends the expression.
            # An unknown component and its export can each contain brackets.
            close = ")" if ref.startswith("(") else "]"
            body = ref[wrapper.end():-1]
            inner_closes = _annotation_marks(body, prefixes, names, ")]")
            if not ref.endswith(close) or next(inner_closes, None) is not None:
                yield ref, None
                continue

            # Literal values and Annotated metadata are not type expressions.
            container = wrapper.group(1)
            if container == "Literal":
                continue
            if container == "Annotated":
                comma = next(_annotation_marks(body, prefixes, names, ","), None)
                body = body[:comma]
            # Commas separate arguments inside wrappers but can belong to a bare ID.
            yield from _qualified_inputs(body, prefixes, names, separators="|,")
        else:
            yield ref, None


def _check_consistency(
    tree: DecompositionTree,
    contracts: dict[str, ComponentContract],
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check consistency between tree structure and contracts."""
    findings: list[AnalysisFinding] = []

    exports = {cid: {spec.name for spec in contract.types} for cid, contract in contracts.items()}
    # A more specific component id takes precedence over a dotted type name.
    component_ids = sorted(tree.nodes.keys() | contracts.keys(), key=len, reverse=True)
    prefixes = {cid + ".": cid for cid in component_ids}
    names = sorted(
        {*prefixes, *(f"{cid}.{name}" for cid, types in exports.items() for name in types)},
        key=len,
        reverse=True,
    )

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
                for ref, owner in _qualified_inputs(inp.type_ref, prefixes, names):
                    if owner is None:
                        problem = "unknown component"
                        suggestion = f"Check the component named in '{ref}'"
                    else:
                        type_name = ref.removeprefix(owner + ".")
                        if type_name in exports.get(owner, set()):
                            continue
                        problem = "unknown type"
                        suggestion = f"Define '{type_name}' in component '{owner}' or correct the reference"

                    findings.append(AnalysisFinding(
                        id=_next_id(counter),
                        severity=FindingSeverity.warning,
                        category=FindingCategory.consistency,
                        component_id=cid,
                        description=f"Cross-boundary type reference '{ref}' in '{fn.name}' references {problem}",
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
