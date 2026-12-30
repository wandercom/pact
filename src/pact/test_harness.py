"""Functional test execution against implementations.

Runs contract-generated tests against black-box implementations.
Parses pytest output to produce TestResults.

Supports tiered evaluation:
  - smoke: import checks only (near-instant, no execution)
  - standard: contract tests (default, visible test suite)
  - exhaustive: contract + Goodhart + emission compliance tests
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from pact.languages import component_source_files, target_for

from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pact.config import EnvironmentSpec

from pact.schemas import TestFailure, TestResults

logger = logging.getLogger(__name__)


def format_test_counts(count: int, total: int, label: str = "passed") -> str:
    """Report a test outcome without implying success for an empty run."""
    return f"{count}/{total} {label}" if total else "not tested"


class EvalTier(StrEnum):
    """Evaluation cost tiers — controls which tests run."""
    SMOKE = "smoke"
    STANDARD = "standard"
    EXHAUSTIVE = "exhaustive"


def select_test_files(
    component_id: str,
    project_dir: Path,
    tier: EvalTier = EvalTier.STANDARD,
    language: str = "python",
) -> list[Path]:
    """Select test files to run based on evaluation tier.

    Args:
        component_id: The component to evaluate.
        project_dir: Project root directory.
        tier: Which evaluation tier to use.
        language: Test language for file extension selection.

    Returns:
        List of test file paths to execute, in order.

    Tier behavior:
        smoke: Only smoke tests (tests/smoke/ if they exist)
        standard: Contract test suite only
        exhaustive: Contract + Goodhart + emission compliance
    """
    ext = target_for(language).test_extension
    tests_dir = project_dir / "tests" / component_id
    files: list[Path] = []

    if tier == EvalTier.SMOKE:
        # Just check that imports work — use the smoke test if available
        smoke_dir = project_dir / "tests" / "smoke"
        smoke_file = smoke_dir / f"test_{component_id}{ext}"
        if smoke_file.exists():
            files.append(smoke_file)
        # Fall back to contract test with -x (stop at first failure)
        elif (tests_dir / f"contract_test{ext}").exists():
            files.append(tests_dir / f"contract_test{ext}")
        return files

    if tier == EvalTier.STANDARD:
        contract_test = tests_dir / f"contract_test{ext}"
        if contract_test.exists():
            files.append(contract_test)
        return files

    # EXHAUSTIVE: contract + goodhart + emission
    contract_test = tests_dir / f"contract_test{ext}"
    if contract_test.exists():
        files.append(contract_test)

    goodhart_dir = tests_dir / "goodhart"
    goodhart_test = goodhart_dir / f"goodhart_test{ext}"
    if goodhart_test.exists():
        files.append(goodhart_test)

    emission_test = tests_dir / f"emission_test{ext}"
    if emission_test.exists():
        files.append(emission_test)

    return files


# ── Shared subprocess execution ────────────────────────────────────


class TestSubprocessError(Exception):
    """Raised when a test subprocess fails to execute."""
    def __init__(self, test_id: str, message: str):
        self.test_id = test_id
        self.message = message
        super().__init__(message)


async def _run_test_subprocess(
    cmd: list[str],
    env: dict[str, str],
    cwd: str,
    timeout: int,
) -> tuple[int, str, str]:
    """Run a test subprocess with timeout and error handling.

    Returns the exit status and decoded stdout and stderr.
    Raises TestSubprocessError on timeout or execution failure.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=cwd,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout,
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise TestSubprocessError("timeout", f"Tests timed out after {timeout}s")
    except Exception as e:
        raise TestSubprocessError("execution", str(e))

    return proc.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")


def _error_results(test_id: str, message: str) -> TestResults:
    """Create a TestResults for a subprocess error."""
    return TestResults(
        total=0, passed=0, failed=0, errors=1,
        failure_details=[TestFailure(test_id=test_id, error_message=message)],
    )


def _checked_results(results: TestResults, status: int, stdout: str, stderr: str) -> TestResults:
    if (status or not results.passed) and not (results.failed or results.errors):
        outcome = format_test_counts(results.passed, results.total)
        return _error_results("execution", f"Test runner exited {status}; {outcome}.\n{(stdout + stderr)[-4000:]}")
    return results


async def run_contract_tests(
    test_file: Path,
    impl_dir: Path,
    timeout: int = 120,
    environment: "EnvironmentSpec | None" = None,
    extra_paths: list[Path] | None = None,
    language: str = "python",
    project_dir: Path | None = None,
    evidence_root: Path | None = None,
) -> TestResults:
    """Run tests on a contract test file against an implementation.

    Args:
        test_file: The selected visible, hidden, or emission suite.
        impl_dir: Path to the implementation source directory.
        timeout: Max seconds to wait for tests.
        extra_paths: Additional directories to add to the module path
            (PYTHONPATH for Python, NODE_PATH for TypeScript).
        language: Configured project target.
        project_dir: Project root directory (where package.json / vitest.config.ts
            live). Used as cwd for TypeScript tests. If None, discovered by
            walking up from impl_dir looking for pact.yaml.

    Returns:
        TestResults with pass/fail counts and failure details.
    """
    target = target_for(language)
    if project_dir:
        root = Path(project_dir).resolve()
        for path in [impl_dir, *(extra_paths or [])]:
            if ".." in path.parts or not path.resolve().is_relative_to(root):
                return _error_results("setup", f"Source path outside project: {path}")
        if ".." in test_file.parts or not test_file.resolve().is_relative_to((evidence_root or root).resolve()):
            return _error_results("setup", f"Test file outside evidence root: {test_file}")
    test_file = test_file.resolve()
    impl_dir = impl_dir.resolve()
    extra_paths = [path.resolve() for path in (extra_paths or [])]
    if project_dir is not None:
        project_dir = project_dir.resolve()
    elif language in ("rust", "typescript", "javascript"):
        roots = [impl_dir, *impl_dir.parents]
        package = "Cargo.toml" if language == "rust" else "package.json"
        project_dir = next((root for marker in ("pact.yaml", package)
                            for root in roots if (root / marker).is_file()), None)
    if test_file.suffix != target.extension:
        return _error_results("setup", f"Expected {target.extension} test for {language}: {test_file}")
    source_dirs = [impl_dir, *(extra_paths or [])]
    if project_dir is not None or language != "python":
        try:
            for directory in source_dirs:
                component_source_files(directory, language)
        except (ValueError, OSError) as exc:
            return _error_results("setup", str(exc))
    if not test_file.is_file():
        return TestResults(
            total=0, passed=0, failed=0, errors=1,
            failure_details=[TestFailure(
                test_id="setup",
                error_message=f"Test file not found: {test_file}",
            )],
        )

    if language != "python":
        if language in ("typescript", "javascript"):
            framework = _js_suite_framework(test_file, project_dir)
            if framework != "node:test":
                try:
                    return await run_typescript_tests(
                        test_file, impl_dir, extra_paths, timeout, project_dir,
                        framework=framework, environment=environment,
                    )
                except (OSError, ValueError) as exc:
                    return _error_results("setup", str(exc))
        from pact.native_runner import run_native_suite
        return await run_native_suite(
            test_file, impl_dir, language, extra_paths, environment, timeout, project_dir, evidence_root,
        )

    # Older compositions placed their importable modules one level below the
    # component. Keep the selected parent and children ahead of sibling packages.
    if project_dir is None:
        # Standalone callers own module resolution and may provide the entire implementation
        # through EnvironmentSpec or extra_paths.
        roots = [impl_dir, impl_dir.parent, *extra_paths]
    else:
        roots = []
        for directory in source_dirs:
            roots.append(directory)
            if (directory / "src").is_dir():
                roots.append(directory / "src")
        roots.append(impl_dir.parent)
    env_path = os.pathsep.join(map(str, roots))

    if environment:
        env = environment.build_env(env_path)
        if project_dir is not None and env.get("PYTHONPATH") != env_path:
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [env_path, env.get("PYTHONPATH")]))
    else:
        # Default: inherit parent PATH (fixes the 0/0 test failure root cause)
        env = {
            "PYTHONPATH": env_path,
            "PATH": os.environ.get("PATH", "/usr/bin:/usr/local/bin"),
        }

    python = environment.python_path if environment else sys.executable
    cmd = [
        python, *(["-P"] if project_dir is not None else []), "-m", "pytest",
        str(test_file),
        "-v", "--tb=short", "--no-header",
        f"--rootdir={impl_dir.parent}",
    ]

    try:
        rc, stdout_text, stderr_text = await _run_test_subprocess(
            cmd, env, str(impl_dir.parent), timeout,
        )
    except TestSubprocessError as e:
        return _error_results(e.test_id, e.message)

    # Otherwise this parses as zero tests with zero errors.
    if "No module named pytest" in stderr_text:
        return _error_results(
            "environment",
            f"pytest is not installed for {python}; install it there or set "
            "environment.python_path to an interpreter that has it",
        )

    results = parse_pytest_output(stdout_text, stderr_text)
    if results.errors and not results.failure_details:
        # A collection error can have a summary count without a pytest node ID.
        output = stdout_text + stderr_text
        cause = next((line[4:].strip() for line in output.splitlines() if line.startswith("E   ")), "")
        results.failure_details.append(TestFailure(
            test_id=test_file.name, error_message=(cause or output.strip()[-1000:])[:1000],
        ))
    return _checked_results(results, rc, stdout_text, stderr_text)


def parse_pytest_output(stdout: str, stderr: str) -> TestResults:
    """Parse pytest verbose output into TestResults."""
    total = 0
    passed = 0
    failed = 0
    errors = 0
    failures: list[TestFailure] = []

    # Count verbose outcomes only on pytest node IDs. Tracebacks and captured
    # output can also contain the words PASSED, FAILED, or ERROR.
    outcomes = re.findall(
        r"^(\S.*?::.+?) (PASSED|FAILED|ERROR)(?:\s+\[.*?\])?\s*$", stdout, re.M
    )
    for node_id, status in outcomes:
        passed += status == "PASSED"
        failed += status == "FAILED"
        errors += status == "ERROR"
        if status != "PASSED":
            failures.append(TestFailure(test_id=node_id, error_message=status,
                                        stdout=stdout, stderr=stderr))
    # The final summary is authoritative even when an error occurred during
    # teardown after a test passed, or pytest was configured for quiet output.
    for line in reversed(stdout.splitlines()):
        summary = re.fullmatch(
            r"[= ]*((?:\d+ [a-zA-Z]+(?:, )?)+)(?: in [\d.:]+s)?[= ]*", line.strip()
        )
        if summary:
            counts = {kind: int(n) for n, kind in re.findall(r"(\d+) (\w+)", summary[1])}
            passed = counts.get("passed", 0)
            failed = counts.get("failed", 0)
            errors = counts.get("error", counts.get("errors", 0))
            break
    total = passed + failed + errors

    # If still nothing parsed, check for collection errors.
    # Use specific pytest error patterns to avoid false positives from test
    # names that happen to contain the word "error" (e.g. test_valid_error).
    combined = stdout + stderr
    _COLLECTION_ERROR_MARKERS = (
        "ERROR collecting",
        "error during collection",
        "= ERRORS =",
        "INTERNALERROR",
    )
    collection_error = any(m in combined for m in _COLLECTION_ERROR_MARKERS)
    if total == 0 and (collection_error or "no tests ran" in combined):
        errors = 1
        total = int(collection_error)
        failures.append(TestFailure(
            test_id="collection",
            error_message="Failed to collect tests",
            stdout=stdout,
            stderr=stderr,
        ))

    from datetime import datetime
    return TestResults(
        total=total,
        passed=passed,
        failed=failed,
        errors=errors,
        failure_details=failures,
        timestamp=datetime.now().isoformat(),
    )


# ── TypeScript / Vitest support ──────────────────────────────────────


def _js_suite_framework(test_file: Path, project_dir: Path | None) -> str:
    source = test_file.read_text()
    packages = {"node:test": "node:test", "vitest": "vitest", "@jest/globals": "jest"}
    imports = re.findall(
        r"""(?:\bfrom\s*|\b(?:import|require)\s*\(?\s*)['"](node:test|vitest|@jest/globals)['"]""",
        source,
    )
    if imports:
        return packages[imports[0]]
    # Older suites may use globals supplied by their installed project runner.
    if project_dir:
        from pact.config import load_project_config

        configured = load_project_config(project_dir).test_framework
        if configured in ("jest", "vitest"):
            return configured
    if re.search(r"\b(?:describe|it|test|expect)\s*[.(]", source):
        return "jest" if test_file.suffix == ".js" else "vitest"
    return "node:test"


@contextmanager
def _installed_js_suite(test_file: Path, source_dirs: list[Path], project: Path):
    """Give legacy sibling imports the selected implementation in project runner scope."""
    suite = test_file.resolve()
    modules = {}
    for directory in source_dirs:
        for module in directory.rglob(f"*{suite.suffix}"):
            if module.is_file() and not module.name.endswith((".test.js", ".test.ts")):
                modules.setdefault(module.stem, []).append(module)
    imports = re.findall(
        r"""(?:\bfrom\s*|\b(?:import|require)\s*\(?\s*)['"]\./(?:src/)?([^/'"]+)['"]""",
        suite.read_text(),
    )
    siblings = {Path(name).stem for name in imports} & modules.keys()
    if not siblings and suite.is_relative_to(project.resolve()):
        yield suite
        return

    # A sibling temporary suite retains ../../src and the project's package/config
    # lookup, without writing source files into the canonical evidence directory.
    parent = suite.parent.parent if suite.is_relative_to(project.resolve()) else project / "tests"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pact-run-", dir=parent) as temporary:
        cwd = Path(temporary)
        source_names = {p.name for group in modules.values() for p in group}
        for sibling in suite.parent.iterdir():
            if sibling != suite and sibling.name != "src" and sibling.name not in source_names:
                (cwd / sibling.name).symlink_to(sibling, target_is_directory=sibling.is_dir())
        for name, paths in modules.items():
            if len(paths) == 1:
                (cwd / paths[0].name).symlink_to(paths[0].resolve())
            elif name in siblings:
                raise ValueError(f"Ambiguous component module {name} in {source_dirs}")
        source_root = source_dirs[0].resolve()
        if (source_root / "src").is_dir():
            source_root = source_root / "src"
        (cwd / "src").symlink_to(source_root, target_is_directory=True)
        selected = cwd / suite.name
        shutil.copyfile(suite, selected)
        yield selected


async def run_typescript_tests(
    test_file: Path,
    src_dir: Path,
    extra_paths: list[Path] | None = None,
    timeout: int = 120,
    project_dir: Path | None = None,
    *,
    framework: str = "auto",
    environment: "EnvironmentSpec | None" = None,
) -> TestResults:
    """Run the project's installed Vitest or Jest and count assertions from the selected file."""
    if not test_file.is_file():
        return _error_results("setup", f"Test file not found: {test_file}")
    if project_dir is None:
        project_dir = next(
            (p for p in [src_dir, *src_dir.parents] if (p / "pact.yaml").is_file()),
            src_dir.parent,
        )
    env = (
        environment.build_env("")
        if environment
        else {"PATH": os.environ.get("PATH", os.defpath)}
    )
    env.update(
        NODE_PATH=os.pathsep.join(
            map(str, [src_dir, src_dir.parent, *(extra_paths or [])])
        ),
        NODE_NO_WARNINGS="1",
        PACT_IMPL_DIR=str(src_dir.resolve()),
    )
    if "HOME" in os.environ:
        env.setdefault("HOME", os.environ["HOME"])
    candidates = ("vitest", "jest") if framework == "auto" else (framework,)
    for runner in candidates:
        if runner not in {"vitest", "jest"}:
            raise ValueError(f"Unsupported JavaScript suite runner: {runner}")
        installed = project_dir / "node_modules" / ".bin" / runner
        executable = (
            str(installed.resolve())
            if installed.is_file()
            else shutil.which(runner, path=env["PATH"])
        )
        if executable:
            break
    else:
        return _error_results(
            "environment",
            f"Install {' or '.join(candidates)} for the suite {test_file}",
        )

    with (
        tempfile.TemporaryDirectory(prefix="pact-js-report-") as tmp,
        _installed_js_suite(test_file, [src_dir, *(extra_paths or [])], project_dir) as selected,
    ):
        report = Path(tmp) / "results.json"
        if runner == "vitest":
            cmd = [
                executable,
                "run",
                str(selected),
                "--reporter=json",
                f"--outputFile={report}",
            ]
        else:
            package = project_dir / "package.json"
            if package.is_file() and json.loads(package.read_text()).get("type") == "module":
                options = env.get("NODE_OPTIONS", "")
                if "--experimental-vm-modules" not in options.split():
                    env["NODE_OPTIONS"] = (options + " --experimental-vm-modules").strip()
            cmd = [
                executable,
                "--runInBand",
                "--runTestsByPath",
                str(selected),
                "--json",
                f"--outputFile={report}",
            ]
        try:
            status, stdout, stderr = await _run_test_subprocess(
                cmd, env, str(project_dir), timeout
            )
            if not report.is_file():
                return _error_results(
                    "execution",
                    f"{runner} produced no run report.\n{(stdout + stderr)[-4000:]}",
                )
            files = json.loads(report.read_text())["testResults"]
            assertions = [
                assertion
                for file in files
                if (project_dir / file["name"]).resolve() == selected
                for assertion in file["assertionResults"]
            ]
            passed = sum(a["status"] == "passed" for a in assertions)
            failures = [
                TestFailure(
                    test_id=a.get("fullName", test_file.name),
                    error_message="\n".join(a.get("failureMessages", [])) or "FAILED",
                )
                for a in assertions
                if a["status"] == "failed"
            ]
            result = TestResults(
                total=passed + len(failures),
                passed=passed,
                failed=len(failures),
                failure_details=failures,
            )
            return _checked_results(result, status, stdout, stderr)
        except (TestSubprocessError, OSError, ValueError, TypeError, KeyError) as exc:
            return _error_results("execution", f"{runner}: {exc}")


def parse_vitest_output(stdout: str, stderr: str) -> TestResults:
    """Parse vitest verbose output into TestResults.

    Vitest verbose format emits lines like:
        ✓ test name (5ms)
        × test name

    And a summary line:
        Tests  42 passed | 1 failed
    """
    total = 0
    passed = 0
    failed = 0
    errors = 0
    failures: list[TestFailure] = []

    combined = stdout + "\n" + stderr

    # Parse individual test result lines
    for line in combined.splitlines():
        stripped = line.strip()

        # Passed: ✓ test name  or  √ test name  or  ✓ test name (5ms)
        if re.match(r"[✓√]\s+", stripped):
            total += 1
            passed += 1

        # Failed: × test name  or  ✕ test name  or  x test name (vitest uses ×)
        elif re.match(r"[×✕x]\s+", stripped):
            total += 1
            failed += 1
            # Extract test name (strip the marker and optional timing)
            test_name = re.sub(r"^[×✕x]\s+", "", stripped)
            test_name = re.sub(r"\s+\(\d+\s*m?s\)\s*$", "", test_name)
            failures.append(TestFailure(
                test_id=test_name,
                error_message="FAILED",
                stdout=stdout,
                stderr=stderr,
            ))

    # Fallback: parse the summary line "Tests  N passed | M failed"
    if total == 0:
        summary = re.search(
            r"Tests\s+(?:(\d+)\s+passed)?(?:\s*\|\s*)?(?:(\d+)\s+failed)?",
            combined,
        )
        if summary:
            passed = int(summary.group(1) or 0)
            failed = int(summary.group(2) or 0)
            total = passed + failed

    # Also try jest-style summary: "Tests: N passed, M failed, K total"
    if total == 0:
        jest_summary = re.search(
            r"Tests:\s+(?:(\d+)\s+passed)?(?:,\s*)?(?:(\d+)\s+failed)?(?:,\s*)?(?:(\d+)\s+total)?",
            combined,
        )
        if jest_summary:
            passed = int(jest_summary.group(1) or 0)
            failed = int(jest_summary.group(2) or 0)
            total_parsed = int(jest_summary.group(3) or 0)
            total = total_parsed if total_parsed else passed + failed

    # If still nothing parsed, check for errors
    if total == 0 and ("Error" in combined or "error" in combined or "ERR" in combined):
        errors = 1
        total = 1
        failures.append(TestFailure(
            test_id="collection",
            error_message="Failed to collect or run tests",
            stdout=stdout,
            stderr=stderr,
        ))

    from datetime import datetime
    return TestResults(
        total=total,
        passed=passed,
        failed=failed,
        errors=errors,
        failure_details=failures,
        timestamp=datetime.now().isoformat(),
    )


# ── Rust / cargo test support ───────────────────────────────────────


async def run_rust_tests(
    impl_dir: Path,
    timeout: int = 120,
    project_dir: Path | None = None,
) -> TestResults:
    """Run cargo test on a Rust project.

    Args:
        impl_dir: Path to the implementation source directory.
        timeout: Max seconds to wait for tests.
        project_dir: Project root directory (where Cargo.toml lives).
            If None, discovered by walking up from impl_dir.

    Returns:
        TestResults with pass/fail counts and failure details.
    """
    # Resolve project root: walk up from impl_dir looking for Cargo.toml
    if project_dir is None:
        candidate = impl_dir
        while candidate != candidate.parent:
            if (candidate / "Cargo.toml").exists():
                project_dir = candidate
                break
            candidate = candidate.parent
        if project_dir is None:
            project_dir = impl_dir

    if not (project_dir / "Cargo.toml").exists():
        return TestResults(
            total=0, passed=0, failed=0, errors=1,
            failure_details=[TestFailure(
                test_id="setup",
                error_message=f"Cargo.toml not found in {project_dir}",
            )],
        )

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/usr/local/bin"),
        "HOME": os.environ.get("HOME", ""),
        "CARGO_TERM_COLOR": "never",
    }

    cmd = ["cargo", "test", "--offline", "--", "--format=pretty"]

    try:
        rc, stdout_text, stderr_text = await _run_test_subprocess(
            cmd, env, str(project_dir), timeout,
        )
    except TestSubprocessError as e:
        return _error_results(e.test_id, e.message)

    return _checked_results(parse_cargo_test_output(stdout_text, stderr_text), rc, stdout_text, stderr_text)


def parse_cargo_test_output(stdout: str, stderr: str) -> TestResults:
    """Parse cargo test output into TestResults.

    Cargo test output formats:
        test module::test_name ... ok
        test module::test_name ... FAILED

    Summary line:
        test result: ok. 42 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
        test result: FAILED. 40 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out
    """
    total = 0
    passed = 0
    failed = 0
    errors = 0
    failures: list[TestFailure] = []

    combined = stdout + "\n" + stderr

    # Parse individual test result lines
    for line in combined.splitlines():
        stripped = line.strip()

        # Match: test some::path::test_name ... ok
        match = re.match(r"^test\s+(.+?)\s+\.\.\.\s+ok$", stripped)
        if match:
            total += 1
            passed += 1
            continue

        # Match: test some::path::test_name ... FAILED
        match = re.match(r"^test\s+(.+?)\s+\.\.\.\s+FAILED$", stripped)
        if match:
            total += 1
            failed += 1
            test_name = match.group(1)
            failures.append(TestFailure(
                test_id=test_name,
                error_message="FAILED",
                stdout=stdout,
                stderr=stderr,
            ))
            continue

        # Match: test some::path::test_name ... ignored
        match = re.match(r"^test\s+(.+?)\s+\.\.\.\s+ignored$", stripped)
        if match:
            # Ignored tests don't count toward pass/fail
            continue

    # Fallback: parse the summary line
    if total == 0:
        summary = re.search(
            r"test result:.*?(\d+)\s+passed;\s*(\d+)\s+failed",
            combined,
        )
        if summary:
            passed = int(summary.group(1))
            failed = int(summary.group(2))
            total = passed + failed

    # Check for compilation errors (cargo won't run tests if build fails)
    if total == 0 and ("error[E" in combined or "could not compile" in combined.lower()):
        errors = 1
        total = 1
        failures.append(TestFailure(
            test_id="compilation",
            error_message="Rust compilation failed",
            stdout=stdout,
            stderr=stderr,
        ))

    from datetime import datetime
    return TestResults(
        total=total,
        passed=passed,
        failed=failed,
        errors=errors,
        failure_details=failures,
        timestamp=datetime.now().isoformat(),
    )
