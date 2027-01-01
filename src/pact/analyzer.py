"""Cross-artifact analysis — purely mechanical consistency checks.

Validates consistency across decomposition tree, contracts, and test suites.
No LLM calls required.
"""

from __future__ import annotations

from decimal import Decimal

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


def _check_artifact_consistency(
    node_id: str,
    contract: ComponentContract | None,
    suite: ContractTestSuite | None,
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check each declaration against the plan, even if the other file is missing."""
    findings: list[AnalysisFinding] = []

    def check_id(path: str, actual: str) -> None:
        if actual != node_id:
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.error,
                category=FindingCategory.consistency,
                component_id=node_id,
                description=f"{path} component_id mismatch (expected {node_id!r}, actual {actual!r})",
                suggestion="Check the component ID and the artifact's directory",
                artifacts=[path],
            ))

    contract_path = f"contracts/{node_id}/interface.json"
    suite_path = f"tests/{node_id}/contract_test_suite.json"
    if contract is None or suite is None:
        if contract is not None:
            check_id(contract_path, contract.component_id)
        if suite is not None:
            check_id(suite_path, suite.component_id)
        return findings

    def read_pair() -> tuple[tuple[str, str], int, int]:
        owners = contract.component_id, suite.component_id
        return owners, contract.version, suite.contract_version

    # An ID can change away and back between reads in the same order.
    # Confirm a complete reading in both directions, with one bounded retry.
    ids, expected_version, actual_version = read_pair()
    correction = None
    for attempt in range(2):
        repeated = read_pair()
        actual, expected = suite.contract_version, contract.version
        suite_id, contract_id = suite.component_id, contract.component_id
        reverse = (contract_id, suite_id), expected, actual
        if repeated == reverse == (ids, expected_version, actual_version):
            break

        latest = read_pair()
        confirmed = repeated == reverse == latest
        if confirmed and latest == correction:
            break
        # A contract can advance before we read its suite. Prefer the
        # confirmed new revision in that case. Preserve an initial mismatch
        # if a suite correction or contract rollback holds through the retry.
        if (
            attempt == 0 and confirmed and ids == (contract_id, suite_id)
            and expected_version != actual_version and expected == actual
            and expected in (expected_version, actual_version)
            and expected <= expected_version
        ):
            correction = latest
            continue
        ids, expected_version, actual_version = latest
        if confirmed:
            break
    else:
        # Under sustained writes, keep the whole reverse reading if it was
        # corroborated or the contract moved before we could confirm the
        # suite. Never splice versions from different readings.
        if repeated == reverse or expected_version != expected or (
            actual_version != actual
            and contract.version != expected_version
            and suite.contract_version == actual_version
        ):
            ids, expected_version, actual_version = reverse

    contract_id, suite_id = ids
    check_id(contract_path, contract_id)
    check_id(suite_path, suite_id)
    if actual_version != expected_version:
        # Decimal formats even versions beyond Python's integer string limit.
        findings.append(AnalysisFinding(
            id=_next_id(counter),
            severity=FindingSeverity.error,
            category=FindingCategory.consistency,
            component_id=node_id,
            description=(
                f"{suite_path} contract_version mismatch "
                f"(expected {Decimal(expected_version)}, actual {Decimal(actual_version)})"
            ),
            suggestion="Regenerate the test suite from the current contract",
            artifacts=[suite_path],
        ))

    return findings


def _check_coverage(
    tree: DecompositionTree,
    contracts: dict[str, ComponentContract],
    test_suites: dict[str, ContractTestSuite],
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check for missing artifacts and measure function coverage for matching pairs."""
    findings: list[AnalysisFinding] = []

    for node_id, node in tree.nodes.items():
        contract = contracts.get(node_id)
        suite = test_suites.get(node_id)
        mismatches = _check_artifact_consistency(node_id, contract, suite, counter)
        findings.extend(mismatches)

        # Component without contract
        if contract is None:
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
        if suite is None:
            findings.append(AnalysisFinding(
                id=_next_id(counter),
                severity=FindingSeverity.error,
                category=FindingCategory.coverage_gap,
                component_id=node_id,
                description=f"Component '{node.name}' ({node_id}) has no test suite",
                suggestion="Generate a test suite from the contract",
            ))
            continue

        if mismatches:
            continue

        # Functions without test cases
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


def _owner_at(expression: str, components: list[str], start: int, end: int) -> str | None:
    """Components are ordered longest first, including IDs with punctuation."""
    return next((
        cid for cid in components if expression.startswith(cid + ".", start, end)
    ), None)


def _matching_delimiters(expression: str, components: list[str]) -> dict[int, int]:
    """Index balanced groups so even deeply nested expressions need one scan."""
    pairs = {}
    stack: list[int] = []
    closing = {"(": ")", "[": "]", "{": "}"}
    quote = ""
    start = 0
    escaped = False
    boundary = True
    i = 0
    while i < len(expression):
        # Punctuation in a known owner cannot open or close a group.
        if boundary and not quote:
            owner = _owner_at(expression, components, i, len(expression))
            if owner is not None:
                i += len(owner) + 1
                boundary = False
                continue
        char = expression[i]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                pairs[start] = i
                quote = ""
        elif boundary and char in ("'", '"'):
            quote = char
            start = i
        elif char in closing:
            stack.append(i)
        elif stack and char == closing[expression[stack[-1]]]:
            pairs[stack.pop()] = i
        if not char.isspace():
            boundary = char in "([,{|"
        i += 1
    return pairs


# Only a trailing comma separates a single argument from the closing bracket.
_SINGLE_ARGUMENT = {
    "list", "List", "set", "Set", "frozenset", "FrozenSet", "Optional",
    "Iterator", "Sequence", "Iterable", "Awaitable", "AsyncIterator",
    "type", "Type", "ClassVar", "Final", "Required", "NotRequired",
}


def _qualified_references(
    expression: str,
    components: list[str],
) -> list[tuple[str, str | None]]:
    """Read references using syntax and longest-first component IDs only."""
    if "." not in expression:
        return []

    pairs = _matching_delimiters(expression, components)
    references: list[tuple[str, str | None]] = []
    quote_ends: set[int] = set()
    pending = [(0, len(expression), "")]
    while pending:
        start, end, container = pending.pop()
        # Quoted forward references preserve their outer whitespace.
        quoted = start > 0 and expression[start - 1] in ("'", '"')
        # Try the intact ID before treating leading spaces as formatting.
        owner = None
        while start < end:
            owner = _owner_at(expression, components, start, end)
            if quoted or owner is not None or not expression[start].isspace():
                break
            start += 1
        if start == end:
            continue

        # Skip paired punctuation inside names. Commas separate arguments
        # only inside containers, and never inside a recognized owner.
        i = start if owner is None else start + len(owner) + 1
        bracket = None
        split_args = container and container not in _SINGLE_ARGUMENT
        while i < end:
            char = expression[i]
            if char == "|" or (char == "," and split_args):
                if char != "," or container != "Annotated":
                    pending.append((i + 1, end, container))
                end = i
                break
            # Only a type identifier can introduce generic arguments.
            # A suffix such as (draft)[id] is part of the exported name.
            if char == "[" and expression[start:i].rstrip().rsplit(".", 1)[-1].isidentifier():
                bracket = i
            i = pairs.get(i, i) + 1

        while end > start and end not in quote_ends and expression[end - 1].isspace():
            end -= 1
        if end == start:
            continue
        if owner is None and pairs.get(start) == end - 1:
            if expression[start] in ("'", '"'):
                # The outer scan treated the quoted region as opaque.
                quote_ends.add(end - 1)
                inner = _matching_delimiters(expression[start + 1:end - 1], components)
                pairs.update({start + 1 + a: start + 1 + b for a, b in inner.items()})
            pending.append((start + 1, end - 1, "[]" if expression[start] == "[" else ""))
        elif bracket is not None and pairs.get(bracket) == end - 1:
            base = expression[start:bracket].rstrip()
            if base not in ("Literal", "typing.Literal"):
                generic = base.removeprefix("typing.")
                args_end = end - 1
                if generic in _SINGLE_ARGUMENT:
                    while args_end > bracket + 1 and expression[args_end - 1].isspace():
                        args_end -= 1
                    if expression[args_end - 1] == ",":
                        args_end -= 1
                pending.append((bracket + 1, args_end, generic))
            if "." in base and (owner is not None or not base.startswith("typing.")):
                references.append((base, owner))
        else:
            ref = expression[start:end]
            if "." in ref and ref != "...":
                references.append((ref, owner))
    return references


def _check_consistency(
    tree: DecompositionTree,
    contracts: dict[str, ComponentContract],
    counter: list[int],
) -> list[AnalysisFinding]:
    """Check consistency between tree structure and contracts."""
    findings: list[AnalysisFinding] = []

    components = sorted(tree.nodes.keys() | contracts.keys(), key=len, reverse=True)
    exports = {cid: {spec.name for spec in contract.types} for cid, contract in contracts.items()}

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
            seen: set[str] = set()
            for inp in fn.inputs:
                for ref, owner in _qualified_references(inp.type_ref, components):
                    if ref in seen:
                        continue
                    seen.add(ref)
                    if owner is None:
                        problem = "references unknown component"
                        suggestion = f"Check the component and type in '{ref}'"
                    else:
                        name = ref[len(owner) + 1:]
                        if name in exports.get(owner, set()):
                            continue
                        problem = f"references missing type '{name}' on component '{owner}'"
                        suggestion = f"Export '{name}' from '{owner}' or correct '{ref}'"
                    findings.append(AnalysisFinding(
                        id=_next_id(counter),
                        severity=FindingSeverity.warning,
                        category=FindingCategory.consistency,
                        component_id=cid,
                        description=f"Cross-boundary type reference '{ref}' in '{fn.name}' {problem}",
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
    - Consistency: artifact IDs and versions, contract deps vs tree children, cross-boundary refs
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
