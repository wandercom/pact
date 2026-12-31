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
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

if TYPE_CHECKING:
    from pact.schemas_testgen import ToolIndex

from pact.agents.base import AgentBase
from pact.budget import BudgetTracker
from pact.codebase_analyzer import (
    _RUST_USE_RE,
    _extract_rust_test_function_names,
    _extract_ts_imports,
    _extract_ts_referenced_names,
    _extract_ts_test_function_names,
    _module_name,
    analyze_codebase,
)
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


def _module_directory(output_dir: Path, category: str, module: str) -> Path:
    # Stripping ".py" from "..py" or "...py" gives "." or "..". Preserve
    # the base writer's destinations without walking through a parent link.
    return output_dir if module == ".." else output_dir / category / module


def _linked_output(path: Path) -> bool:
    """Check the category, module and file without following links to fixtures."""
    return path.parent.parent.is_symlink() or path.parent.is_symlink() or path.is_symlink()


def _regular_output(path: Path) -> bool:
    if path.parent.parent.is_symlink() or path.parent.is_symlink():
        return False
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _audit_contract(path: Path, data: bytes) -> bool:
    """ProjectManager saves a copy in history and a language-specific stub."""
    history = path.parent / "history"
    if history.is_symlink():
        return True
    if history.is_dir() and any(
        _regular_output(snapshot) and snapshot.read_bytes() == data
        for snapshot in history.glob("*.json")
    ):
        return True
    for ext in (".py", ".ts", ".js", ".rs"):
        stub = path.with_suffix(ext)
        if _regular_output(stub):
            try:
                contract = ComponentContract.model_validate_json(data)
            except ValueError:
                return True
            header = f"=== {contract.name} ({contract.component_id}) v{contract.version} ==="
            if stub.read_bytes().startswith((f"# {header}".encode(), f"// {header}".encode())):
                return True
    return False


def _legacy_imports_target(data: bytes, module: str, functions: set[str], source: str) -> bool:
    """Without suite metadata, require a test importing the planned module and function."""
    try:
        code = data.decode()
        if source.endswith((".ts", ".tsx", ".js", ".jsx")):
            imports = {_module_name(name.removeprefix("./")) for name in _extract_ts_imports(code)}
            return bool(
                imports & {module, module.replace(".", "_")}
                and functions.intersection(_extract_ts_referenced_names(code))
                and _extract_ts_test_function_names(code)
            )
        if source.endswith(".rs") and _extract_rust_test_function_names(code):
            for match in _RUST_USE_RE.finditer(code):
                target, _, name = match.group(1).removeprefix("crate::").rpartition("::")
                if target.replace("::", ".") == module and name in functions:
                    return True
            return False
        tree = ast.parse(code)
    except (SyntaxError, UnicodeDecodeError):
        return False
    if not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        for node in ast.walk(tree)
    ):
        return False
    names = {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    receivers = {
        ast.unparse(node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in functions
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module == module:
                    if alias.name == "*" and functions & names:
                        return True
                    if alias.name in functions and local in names:
                        return True
                if f"{node.module}.{alias.name}" == module and local in receivers:
                    return True
        elif isinstance(node, ast.Import):
            if any(
                alias.name == module and (alias.asname or alias.name) in receivers
                for alias in node.names
            ):
                return True
    return False


def _previous_outputs(output_dir: Path) -> dict[str, str]:
    """Load per-file fingerprints independently of the last (possibly dry) plan."""
    manifest = output_dir / ".generated.json"
    if manifest.is_symlink():
        raise OSError(f"Refusing to use a linked output manifest: {manifest}")
    if manifest.is_file():
        saved = json.loads(manifest.read_bytes())
        if not isinstance(saved, dict) or not isinstance(saved.get(".pending", {}), dict):
            raise ValueError(f"Invalid output manifest: {manifest}")
        # An interrupted publication can leave a mixture of old and new files.
        # Only adopt a pending fingerprint if those bytes actually reached disk.
        pending = saved.pop(".pending", {})
        for path, digest in _tracked_outputs(output_dir, pending).values():
            if _matches_output(path, digest):
                saved[str(path.relative_to(output_dir))] = digest
        return saved

    return _legacy_outputs(output_dir)


_LegacyRecord = TypeVar("_LegacyRecord", ComponentContract, ContractTestSuite)


def _legacy_record(
    path: Path, module: str, model: type[_LegacyRecord],
) -> tuple[_LegacyRecord, bytes] | None:
    """Require the component ID and exact serialization used by the old writer."""
    if not _regular_output(path):
        return None
    data = path.read_bytes()
    try:
        record = model.model_validate_json(data)
    except ValueError:
        return None
    if (
        record.component_id != module.replace(".", "_")
        or record.model_dump_json(indent=2).encode() != data
    ):
        return None
    return record, data


def _legacy_outputs(output_dir: Path) -> dict[str, str]:
    """Recover pre-manifest outputs without claiming a neighboring Pact audit."""
    previous: dict[str, str] = {}
    planned: dict[str, list[TestGenPlanEntry]] = {}
    plan_path = output_dir / "plan.json"
    if _regular_output(plan_path):
        try:
            entries = TestGenPlan.model_validate_json(plan_path.read_bytes()).entries
        except ValueError:
            # A torn plan cannot identify a missing suite, but an intact suite
            # still carries its own contract version and exact executable.
            entries = []
        for entry in entries:
            if entry.module_name == _module_name(entry.file_path):
                planned.setdefault(entry.module_name, []).append(entry)
    elif not _regular_output(output_dir / "analysis.json"):
        return previous

    modules: set[str] = set()
    for directory in ("tests", "contracts"):
        root = output_dir / directory
        if not root.is_symlink() and root.is_dir():
            modules.update(d.name for d in root.iterdir() if not d.is_symlink() and d.is_dir())
    # Case-only renames can leave the old directory spelling on disk. Avoid
    # probing arbitrary dry-run names, which need not even fit in a filename.
    spellings = {name.casefold() for name in modules}
    modules.update(
        name for name in planned if name in ("", ".", "..") or name.casefold() in spellings
    )

    def remember(path: Path, data: bytes) -> None:
        previous[str(path.relative_to(output_dir))] = hashlib.sha256(data).hexdigest()

    for module in modules:
        tests = _module_directory(output_dir, "tests", module)
        metadata = tests / "test_suite.json"
        pair = _legacy_record(metadata, module, ContractTestSuite)
        if pair is not None:
            suite, data = pair
            remember(metadata, data)
            if suite.generated_code:
                remember(tests / _test_filename(suite), suite.generated_code.encode())

        path = _module_directory(output_dir, "contracts", module) / "interface.json"
        saved = _legacy_record(path, module, ComponentContract)
        if saved is None:
            continue
        contract, data = saved
        if _audit_contract(path, data):
            continue
        if pair is not None:
            if contract.version == pair[0].contract_version:
                remember(path, data)
            continue

        # Never treat a linked or edited suite as absent. With a missing
        # suite, use the prior plan and canonical contract as independent evidence.
        if _linked_output(metadata) or metadata.exists():
            continue
        entries = planned.get(module, [])
        functions = {entry.function_name for entry in entries}.intersection(
            fn.name for fn in contract.functions
        )
        if not functions:
            continue
        remember(path, data)
        source = entries[0].file_path
        code = tests / ("contract_test.py" if source.endswith(".py") else "contract_test.ts")
        if _regular_output(code):
            content = code.read_bytes()
            if _legacy_imports_target(content, module, functions, source):
                remember(code, content)
    return previous


def _output_key(path: Path) -> tuple[int, int, str]:
    # A case-only module rename can reuse the same directory on disk.
    parent = path.parent.stat()
    return parent.st_dev, parent.st_ino, path.name


def _matches_output(path: Path, digest: str) -> bool:
    if not _regular_output(path):
        return False
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        return False
    if path.name == "interface.json" and _audit_contract(path, data):
        return False
    if path.name == "contract_test.py":
        audit = path.with_name("contract_test_suite.json")
        if audit.is_symlink():
            return False
        if audit.exists():
            if not _regular_output(audit):
                return False
            try:
                suite = ContractTestSuite.model_validate_json(audit.read_bytes())
            except ValueError:
                return False
            if suite.generated_code and suite.generated_code.encode() == data:
                return False
    return True


def _tracked_outputs(
    output_dir: Path, previous: dict[str, str],
) -> dict[tuple[int, int, str], tuple[Path, str]]:
    """Locate tracked files independently of missing siblings and case aliases."""
    tracked: dict[tuple[int, int, str], tuple[Path, str]] = {}
    filenames = {
        "contracts": ("interface.json",),
        "tests": ("test_suite.json", "contract_test.py", "contract_test.ts"),
    }
    for name, digest in previous.items():
        # Never follow arbitrary paths from a saved manifest.
        parts = Path(name).parts
        if ".." in parts:
            continue
        if len(parts) == 1:
            if not any(name in allowed for allowed in filenames.values()):
                continue
        elif len(parts) not in (2, 3) or parts[-1] not in filenames.get(parts[0], ()):
            continue
        path = output_dir / name
        if _regular_output(path):
            tracked[_output_key(path)] = (path, digest)
    return tracked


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
        path = _module_directory(output_dir, "contracts", module_name) / "interface.json"
        files[path] = contract.model_dump_json(indent=2)
    for module_name, suite in test_suites.items():
        test_dir = _module_directory(output_dir, "tests", module_name)
        files[test_dir / "test_suite.json"] = suite.model_dump_json(indent=2)
        files[test_dir / _test_filename(suite)] = suite.generated_code

    with _output_lock(output_dir):
        if (output_dir / ".run-id").read_text() != run_id:
            raise RuntimeError("Test generation superseded by a newer run")

        manifest = output_dir / ".generated.json"
        previous = {}
        if complete or files or not manifest.exists():
            previous = _previous_outputs(output_dir)
        tracked = _tracked_outputs(output_dir, previous)
        written = {
            str(path.relative_to(output_dir)): hashlib.sha256(content.encode()).hexdigest()
            for path, content in files.items()
        }

        # A dry run can preserve the legacy contract but have no evidence for
        # code without imports. Accept only an exact re-creation beside that
        # tracked contract, subject to the same audit and fingerprint checks.
        for module, suite in test_suites.items():
            tests = _module_directory(output_dir, "tests", module)
            metadata = tests / "test_suite.json"
            if _linked_output(metadata) or metadata.exists():
                continue
            code = tests / _test_filename(suite)
            contract_path = _module_directory(output_dir, "contracts", module) / "interface.json"
            if _regular_output(code) and _regular_output(contract_path):
                if _output_key(contract_path) in tracked:
                    digest = written[str(code.relative_to(output_dir))]
                    tracked.setdefault(_output_key(code), (code, digest))

        def check_destination(path: Path) -> None:
            if path.parent.parent.is_symlink() or path.parent.is_symlink():
                raise OSError(f"Refusing to write through a linked directory: {path.parent}")
            if path.is_symlink() or path.exists():
                prior = tracked.get(_output_key(path))
                if prior is None or not _matches_output(*prior):
                    raise FileExistsError(f"Refusing to overwrite an unowned file: {path}")

        for path in files:
            check_destination(path)

        if files:
            # Keep both fingerprints until every replacement succeeds. A failed
            # manifest write must never strand files unknown to the next run.
            _atomic_write_text(manifest, json.dumps({**previous, ".pending": written}, indent=2))
        elif previous and not manifest.exists():
            # Even a dry run replaces the only plan identifying a missing legacy suite.
            _atomic_write_text(manifest, json.dumps(previous, indent=2))

        _atomic_write_text(output_dir / "analysis.json", analysis.model_dump_json(indent=2))
        _atomic_write_text(output_dir / "plan.json", plan.model_dump_json(indent=2))
        _atomic_write_text(
            output_dir / "security_audit.md", render_security_audit(security_report),
        )
        _atomic_write_text(
            output_dir / "security_audit.json", security_report.model_dump_json(indent=2),
        )

        for path, content in files.items():
            # ProjectManager and handwritten edits do not take the test-gen lock.
            check_destination(path)
            _atomic_write_text(path, content)
            tracked.pop(_output_key(path), None)
        if complete or written:
            _atomic_write_text(manifest, json.dumps(previous | written, indent=2))

        if complete and previous.keys() - written.keys():
            for path, digest in tracked.values():
                if _matches_output(path, digest):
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
            if not suite.generated_code.strip():
                logger.warning("No executable tests generated for %s", module_name)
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
