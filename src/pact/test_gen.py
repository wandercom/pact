"""Test generation pipeline — reverse-engineer contracts and generate tests for any codebase.

Ties together mechanical analysis (codebase_analyzer) with LLM agents
(contract + test authoring) and security audit output.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from pact.schemas_testgen import ToolIndex

from pact.agents.base import AgentBase
from pact.budget import BudgetTracker
from pact.codebase_analyzer import analyze_codebase
from pact.readiness import _atomic_write_text
from pact.schemas import ComponentContract, ContractTestSuite
from pact.schemas_testgen import (
    CodebaseAnalysis,
    SecurityAuditReport,
    SecurityRiskLevel,
    TestGenPlan,
    TestGenPlanEntry,
    TestGenResult,
)

logger = logging.getLogger(__name__)

# ── System Prompts ─────────────────────────────────────────────────

REVERSE_ENGINEER_SYSTEM = """You are a contract reverse-engineer. Given source code for a module,
you produce a ComponentContract that precisely describes what the code ACTUALLY does.

Key principles:
- Describe actual behavior, not aspirational behavior
- Extract real preconditions and postconditions from the code
- Identify actual error cases (exceptions raised, error returns)
- List real dependencies (imports used)
- Types should reflect the actual parameter and return types
- Be precise about side effects"""


# ── Plan Generation ────────────────────────────────────────────────


def plan_test_generation(
    analysis: CodebaseAnalysis,
    complexity_threshold: int = 5,
    skip_covered: bool = True,
) -> TestGenPlan:
    """Prioritize functions for test generation.

    Priority order:
    1. Security-sensitive + untested (critical)
    2. High complexity + untested
    3. Remaining uncovered functions

    Args:
        analysis: Mechanical analysis result.
        complexity_threshold: Functions at or above this are "high complexity".
        skip_covered: If True, exclude already-covered functions.

    Returns:
        TestGenPlan with prioritized entries.
    """
    # Build security-sensitive function set
    security_funcs: set[tuple[str, str]] = set()
    for finding in analysis.security.findings:
        security_funcs.add((finding.file_path, finding.function_name))

    entries: list[TestGenPlanEntry] = []

    for entry in analysis.coverage.entries:
        if skip_covered and entry.covered:
            continue

        is_security = (entry.file_path, entry.function_name) in security_funcs
        is_high_complexity = entry.complexity >= complexity_threshold

        # Priority: lower = higher priority
        if is_security and not entry.covered:
            priority = 0
        elif is_high_complexity and not entry.covered:
            priority = 1
        elif not entry.covered:
            priority = 2
        else:
            priority = 3

        # Module name from file path
        module_name = entry.file_path.replace("/", ".").replace("\\", ".")
        for _ext in (".py", ".ts", ".js", ".tsx", ".jsx", ".rs"):
            if module_name.endswith(_ext):
                module_name = module_name[:-len(_ext)]
                break

        entries.append(TestGenPlanEntry(
            function_name=entry.function_name,
            file_path=entry.file_path,
            module_name=module_name,
            complexity=entry.complexity,
            security_sensitive=is_security,
            priority=priority,
        ))

    # Sort by priority, then by complexity (descending)
    entries.sort(key=lambda e: (e.priority, -e.complexity))

    return TestGenPlan(entries=entries)


# ── Contract Reverse-Engineering ───────────────────────────────────


async def reverse_engineer_contract(
    agent: AgentBase,
    source_code: str,
    module_path: str,
    function_names: list[str],
    tool_index: "ToolIndex | None" = None,
) -> ComponentContract:
    """Use LLM to reverse-engineer a ComponentContract from source code.

    Unlike the standard contract_author which designs contracts from specs,
    this reads actual code and describes what it does.

    Args:
        agent: LLM agent for structured extraction.
        source_code: Full source code of the module.
        module_path: Module path (e.g., "src.auth").
        function_names: Specific functions to focus on.

    Returns:
        ComponentContract describing the module's actual behavior.
    """
    func_list = ", ".join(function_names) if function_names else "all functions"

    prompt = f"""Reverse-engineer a ComponentContract for this Python module.

Module: {module_path}
Focus on functions: {func_list}

Source code:
```python
{source_code}
```

Requirements:
- component_id should be "{module_path.replace('.', '_')}"
- name should be a clean title derived from the module name
- description should summarize what this module does
- Extract FunctionContract for each target function with:
  * Actual input types and output type from the code
  * Preconditions visible in the code (assertions, guards, validation)
  * Postconditions (what the function guarantees on success)
  * Error cases (exceptions raised, error returns)
- Extract TypeSpec for any classes/dataclasses/named tuples defined
- List actual dependencies (imported modules used by the functions)
- List any invariants (constants, constraints maintained across calls)"""

    # Enrich prompt with tool index context if available
    if tool_index:
        from pact.tool_index import render_tool_index_context
        file_path = module_path.replace(".", "/") + ".py"
        tool_context = render_tool_index_context(
            tool_index, file_path=file_path, max_symbols=30,
        )
        if tool_context:
            prompt += f"\n\nAdditional codebase context (from static analysis tools):\n{tool_context}"

    cache_prefix = f"Module: {module_path}\nSource:\n{source_code[:8000]}"

    contract, in_tok, out_tok = await agent.assess_cached(
        ComponentContract, prompt, REVERSE_ENGINEER_SYSTEM,
        cache_prefix=cache_prefix,
    )

    # Ensure component_id is set
    contract.component_id = module_path.replace(".", "_")

    logger.info(
        "Reverse-engineered contract for %s: %d functions (%d tokens)",
        module_path, len(contract.functions), in_tok + out_tok,
    )

    return contract


# ── Test Generation ────────────────────────────────────────────────


async def generate_tests_for_contract(
    agent: AgentBase,
    contract: ComponentContract,
    source_code: str,
    module_path: str,
    language: str = "python",
) -> ContractTestSuite:
    """Generate tests using the existing test_author infrastructure.

    Wraps author_tests() and adjusts import paths to point at the actual
    source module instead of src/<component_id>.
    """
    from pact.agents.test_author import author_tests

    suite, _research, _plan = await author_tests(
        agent, contract, language=language,
    )

    # Fix import paths in generated code to point at actual module
    if suite.generated_code:
        # Replace the default import path with the actual module
        old_import = f"from {contract.component_id} import"
        new_import = f"from {module_path} import"
        suite.generated_code = suite.generated_code.replace(old_import, new_import)

    return suite


# ── Security Audit Rendering ──────────────────────────────────────


def render_security_audit(report: SecurityAuditReport) -> str:
    """Render security audit report as markdown."""
    lines: list[str] = []
    lines.append("# Security Audit Report")
    lines.append("")
    lines.append(f"**Generated:** {report.analyzed_at}")
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Critical: {report.critical_count}")
    lines.append(f"- High: {report.high_count}")
    lines.append(f"- Medium: {report.medium_count}")
    lines.append(f"- Low: {report.low_count}")
    lines.append(f"- Info: {report.info_count}")
    lines.append(f"- **Total: {len(report.findings)}**")
    lines.append("")

    if not report.findings:
        lines.append("No security-sensitive patterns detected.")
        return "\n".join(lines)

    # Findings grouped by risk level
    for level in (SecurityRiskLevel.critical, SecurityRiskLevel.high,
                  SecurityRiskLevel.medium, SecurityRiskLevel.low, SecurityRiskLevel.info):
        items = [f for f in report.findings if f.risk_level == level]
        if not items:
            continue

        lines.append(f"## {level.value.upper()} ({len(items)})")
        lines.append("")
        for f in items:
            covered_tag = "covered" if f.covered else "NOT COVERED"
            lines.append(f"- **{f.function_name}** ({f.file_path}:{f.line_number}) [{covered_tag}]")
            lines.append(f"  - Pattern: {f.pattern_matched}")
            lines.append(f"  - Complexity: {f.complexity}")
            if f.suggestion:
                lines.append(f"  - Suggestion: {f.suggestion}")
        lines.append("")

    return "\n".join(lines)


def render_summary(result: TestGenResult) -> str:
    """Render a console-friendly summary of test generation results."""
    lines: list[str] = []

    if result.dry_run:
        lines.append("=== Test-Gen Dry Run ===")
    else:
        lines.append("=== Test-Gen Complete ===")

    lines.append(f"Coverage before: {result.coverage_before:.0%}")
    lines.append(f"Security findings: {result.security_findings}")

    if not result.dry_run:
        lines.append(f"Contracts generated: {result.contracts_generated}")
        lines.append(f"Tests generated: {result.tests_generated}")
        lines.append(f"Cost: ${result.total_cost_usd:.4f}")

    if result.output_path:
        lines.append(f"Output: {result.output_path}")

    return "\n".join(lines)


# ── Output Writing ─────────────────────────────────────────────────


@contextmanager
def _output_lock(output_dir: Path) -> Iterator[None]:
    """Serialize run registration and publication, never the agent calls."""
    if output_dir.parent.is_symlink() or output_dir.is_symlink():
        raise OSError(f"Refusing to write through a linked output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _test_filename(suite: ContractTestSuite) -> str:
    return "contract_test.py" if suite.test_language == "python" else "contract_test.ts"


def _regular_output(path: Path) -> bool:
    """Check the category, module and file without following links to fixtures."""
    if path.parent.parent.is_symlink() or path.parent.is_symlink() or path.is_symlink():
        return False
    return path.is_file()


def _previous_outputs(output_dir: Path) -> dict[str, str]:
    """Load per-file fingerprints independently of the last (possibly dry) plan."""
    manifest = output_dir / ".generated.json"
    if manifest.is_symlink():
        raise OSError(f"Refusing to use a linked output manifest: {manifest}")
    if manifest.is_file():
        saved = json.loads(manifest.read_bytes())
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid output manifest: {manifest}")
        return saved

    # Before manifests, the writer saved the exact executable in the suite.
    # A standard Pact audit also writes interface.json, so require test-gen's
    # own test_suite.json for that module before claiming a legacy contract.
    previous: dict[str, str] = {}
    if not (output_dir / "plan.json").is_file():
        return previous
    for directory, filename, model in (
        ("tests", "test_suite.json", ContractTestSuite),
        ("contracts", "interface.json", ComponentContract),
    ):
        root = output_dir / directory
        if root.is_symlink() or not root.is_dir():
            continue
        for module_dir in root.iterdir():
            suite_name = f"tests/{module_dir.name}/test_suite.json"
            if model is ComponentContract and suite_name not in previous:
                continue
            path = module_dir / filename
            if not _regular_output(path):
                continue
            data = path.read_bytes()
            try:
                record = model.model_validate_json(data)
            except ValueError:
                continue
            if (
                record.component_id != module_dir.name.replace(".", "_")
                or record.model_dump_json(indent=2).encode() != data
            ):
                continue
            previous[str(path.relative_to(output_dir))] = hashlib.sha256(data).hexdigest()
            if isinstance(record, ContractTestSuite) and record.generated_code:
                code = module_dir / _test_filename(record)
                previous[str(code.relative_to(output_dir))] = hashlib.sha256(
                    record.generated_code.encode(),
                ).hexdigest()
    return previous


_OutputKey = tuple[int, int, str]


def _output_key(path: Path) -> _OutputKey:
    # A case-only module rename can reuse the same directory on disk.
    parent = path.parent.stat()
    return parent.st_dev, parent.st_ino, path.name


def _matches_output(path: Path, previous: dict[str, str], names: list[str]) -> bool:
    if not _regular_output(path):
        return False
    # Older manifests can list several spellings, in any order, for one file.
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return any(previous[name] == digest for name in names)


def _tracked_outputs(
    output_dir: Path, previous: dict[str, str],
) -> tuple[dict[_OutputKey, list[str]], dict[str, Path]]:
    """Group manifest names by directory identity and keep unresolved names separate."""
    tracked: dict[_OutputKey, list[str]] = {}
    unresolved: dict[str, Path] = {}
    filenames = {
        "contracts": ("interface.json",),
        "tests": ("test_suite.json", "contract_test.py", "contract_test.ts"),
    }
    for name in previous:
        # Never follow arbitrary paths from a saved manifest.
        parts = Path(name).parts
        if len(parts) != 3 or parts[1] == ".." or parts[2] not in filenames.get(parts[0], ()):
            continue
        path = output_dir / name
        if _regular_output(path):
            tracked.setdefault(_output_key(path), []).append(name)
        else:
            unresolved[name] = path
    return tracked, unresolved


def _write_output(
    output_dir: Path,
    analysis: CodebaseAnalysis,
    plan: TestGenPlan,
    security_report: SecurityAuditReport,
    contracts: dict[str, ComponentContract],
    test_suites: dict[str, ContractTestSuite],
    *,
    run_id: str,
    complete: bool = False,
) -> None:
    """Write reports and module files, pruning only after a complete generation."""
    files: dict[Path, str] = {}
    for module_name, contract in contracts.items():
        path = output_dir / "contracts" / module_name / "interface.json"
        files[path] = contract.model_dump_json(indent=2)
    for module_name, suite in test_suites.items():
        test_dir = output_dir / "tests" / module_name
        files[test_dir / "test_suite.json"] = suite.model_dump_json(indent=2)
        files[test_dir / _test_filename(suite)] = suite.generated_code

    with _output_lock(output_dir):
        if (output_dir / ".run-id").read_text() != run_id:
            raise RuntimeError("Test generation superseded by a newer run")

        previous = _previous_outputs(output_dir) if complete or files else {}
        tracked, unresolved = _tracked_outputs(output_dir, previous)
        replacing: dict[Path, list[str]] = {}
        for path in files:
            if path.parent.parent.is_symlink() or path.parent.is_symlink():
                raise OSError(f"Refusing to write through a linked directory: {path.parent}")
            if path.is_symlink() or path.exists():
                prior = tracked.pop(_output_key(path), None)
                if prior is None or not _matches_output(path, previous, prior):
                    raise FileExistsError(f"Refusing to overwrite an unowned file: {path}")
                replacing[path] = prior

        _atomic_write_text(output_dir / "analysis.json", analysis.model_dump_json(indent=2))
        _atomic_write_text(output_dir / "plan.json", plan.model_dump_json(indent=2))
        _atomic_write_text(
            output_dir / "security_audit.md", render_security_audit(security_report),
        )
        _atomic_write_text(
            output_dir / "security_audit.json", security_report.model_dump_json(indent=2),
        )

        manifest = output_dir / ".generated.json"
        written: dict[str, str] = {}
        created: dict[_OutputKey, str] = {}
        try:
            for path, content in files.items():
                _atomic_write_text(path, content)
                name = str(path.relative_to(output_dir))
                written[name] = hashlib.sha256(content.encode()).hexdigest()
                if path in replacing:
                    for alias in replacing[path]:
                        del previous[alias]
                else:
                    # Two new spellings can share a directory created by this run.
                    key = _output_key(path)
                    if key in created:
                        del written[created[key]]
                    created[key] = name
        finally:
            # Record even partial writes for retries before retiring any prior files.
            if created:
                # A missing file's old spelling may only resolve after creation.
                for name, path in unresolved.items():
                    try:
                        if _regular_output(path) and _output_key(path) in created:
                            del previous[name]
                    except OSError:
                        # Keep unverified records without masking a failed write.
                        continue
            if complete or written:
                _atomic_write_text(manifest, json.dumps(previous | written, indent=2))

        if complete and previous.keys() - written.keys():
            for names in tracked.values():
                path = output_dir / names[0]
                if _matches_output(path, previous, names):
                    path.unlink(missing_ok=True)
            _atomic_write_text(manifest, json.dumps(written, indent=2))


# ── Main Pipeline ──────────────────────────────────────────────────


def _analysis_complete(analysis: CodebaseAnalysis) -> bool:
    """The analyzer represents a Python parse failure as an empty source file."""
    if analysis.language != "python":
        return True
    for source in analysis.source_files:
        if source.functions or source.classes or source.imports:
            continue
        path = Path(analysis.root_path) / source.path
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text, filename=str(path))
        except (OSError, SyntaxError) as exc:
            logger.warning("Incomplete analysis of %s, keeping prior outputs: %s", path, exc)
            return False
        # A repair during indexing can make the file parseable again, but its
        # functions were still absent when the analyzer built coverage.
        if any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(tree)
        ):
            logger.warning("Source changed during analysis of %s, keeping prior outputs", path)
            return False
    return True


def _tests_complete(module_name: str, suite: ContractTestSuite) -> bool:
    """Check the rewritten test file before publishing the module's outputs."""
    if not suite.generated_code.strip():
        logger.warning("No executable tests generated for %s", module_name)
        return False
    if suite.test_language != "python":
        return True

    # Compile the bytes we publish without inheriting this module's future flags.
    try:
        compile(
            suite.generated_code.encode("utf-8"), _test_filename(suite), "exec",
            dont_inherit=True,
        )
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        logger.warning(
            "Cannot compile generated tests for %s: %s: %s",
            module_name, type(exc).__name__, exc,
        )
        return False
    return True


async def run_test_gen(
    project_path: str | Path,
    language: str = "python",
    budget: float = 10.0,
    model: str = "claude-sonnet-4-5-20250929",
    backend: str = "anthropic",
    complexity_threshold: int = 5,
    skip_covered: bool = True,
    dry_run: bool = False,
) -> TestGenResult:
    """Run the full test-gen pipeline.

    Phases 1-6 are purely mechanical (AST, no LLM).
    Phases 7-8 use LLM agents (skipped in dry_run mode).
    Phase 9-10: Security audit report and output writing.

    Args:
        project_path: Root directory of the codebase to analyze.
        language: Programming language ("python" or "typescript").
        budget: Maximum LLM spend in dollars.
        model: LLM model to use for contract/test generation.
        backend: LLM backend to use.
        complexity_threshold: Functions at or above this complexity get priority.
        skip_covered: Skip functions that already have test coverage.
        dry_run: If True, only run mechanical analysis (no LLM calls).

    Returns:
        TestGenResult with counts and output path.
    """
    project_path = Path(project_path).resolve()
    output_dir = project_path / ".pact" / "test-gen"
    run_id = uuid4().hex
    with _output_lock(output_dir):
        _atomic_write_text(output_dir / ".run-id", run_id)

    # Phases 1-5: Mechanical analysis
    logger.info("Analyzing codebase at %s...", project_path)
    analysis = analyze_codebase(project_path, language)
    logger.info(
        "Found %d source files, %d functions, %d test files",
        analysis.total_source_files, analysis.total_functions, analysis.total_test_files,
    )

    # Phase 6: Plan
    plan = plan_test_generation(analysis, complexity_threshold, skip_covered)
    logger.info(
        "Plan: %d functions to generate (%d security-sensitive)",
        plan.total, plan.security_sensitive_count,
    )

    result = TestGenResult(
        coverage_before=analysis.coverage.coverage_ratio,
        security_findings=len(analysis.security.findings),
        output_path=str(output_dir),
        dry_run=dry_run,
    )

    if dry_run:
        # Write analysis and plan only
        _write_output(output_dir, analysis, plan, analysis.security, {}, {}, run_id=run_id)
        return result

    analysis_complete = _analysis_complete(analysis)

    # Phases 7-8: LLM-powered contract + test generation
    budget_tracker = BudgetTracker(per_project_cap=budget)
    budget_tracker.set_model_pricing(model)
    budget_tracker.start_project()

    agent = AgentBase(budget_tracker, model=model, backend=backend)

    contracts: dict[str, ComponentContract] = {}
    test_suites: dict[str, ContractTestSuite] = {}

    # Group plan entries by module for batch processing
    modules: dict[str, list[TestGenPlanEntry]] = {}
    for entry in plan.entries:
        modules.setdefault(entry.module_name, []).append(entry)

    try:
        for module_name, entries in modules.items():
            if budget_tracker.is_exceeded():
                logger.warning("Budget exceeded, stopping generation")
                break

            # Read the source file
            file_path = entries[0].file_path
            full_path = project_path / file_path
            if not full_path.exists():
                logger.warning("Source file not found: %s", full_path)
                continue

            source_code = full_path.read_text(encoding="utf-8", errors="replace")
            function_names = [e.function_name for e in entries]

            # Phase 7: Reverse-engineer contract
            logger.info("Reverse-engineering contract for %s...", module_name)
            contract = await reverse_engineer_contract(
                agent, source_code, module_name, function_names,
            )
            contracts[module_name] = contract
            result.contracts_generated += 1

            if budget_tracker.is_exceeded():
                logger.warning("Budget exceeded after contract generation")
                break

            # Phase 8: Generate tests
            logger.info("Generating tests for %s...", module_name)
            suite = await generate_tests_for_contract(
                agent, contract, source_code, module_name, language,
            )
            if not _tests_complete(module_name, suite):
                del contracts[module_name]
                continue
            test_suites[module_name] = suite
            result.tests_generated += 1

    finally:
        await agent.close()
        result.total_cost_usd = budget_tracker.project_spend

    # Phases 9-10: Write output
    _write_output(
        output_dir, analysis, plan, analysis.security, contracts, test_suites,
        run_id=run_id,
        complete=analysis_complete and modules.keys() == contracts.keys() == test_suites.keys(),
    )

    return result
