"""Run exactly one native suite against the selected component source and dependencies."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from pact.config import EnvironmentSpec

from pact.languages import target_for
from pact.native_emission import observed_keys
from pact.schemas import TestFailure, TestResults
from pact.test_harness import TestSubprocessError, _error_results, _run_test_subprocess

# Discover only test functions declared by the supplied PHP suite.
_PHP_RUNNER = """
$file = realpath($argv[1]);
foreach (array_slice($argv, 2) as $module) require_once $module;
require $file;
$passed = $failed = 0;
foreach (get_defined_functions()['user'] as $name) {
    if (str_starts_with($name, 'test_') && (new ReflectionFunction($name))->getFileName() === $file) {
        try {
            $name();
            $passed++;
        } catch (Throwable $e) {
            $failed++;
            fwrite(STDERR, $name . ": " . $e->getMessage() . PHP_EOL);
        }
    }
}
echo "\\nPACT-PHP-RESULT $passed $failed\\n";
exit($failed ? 1 : 0);
"""


def _stage_modules(work: Path, dirs: list[Path], extension: str) -> list[Path]:
    modules = []
    for directory in dirs:
        sources = [
            p
            for p in sorted(directory.glob(f"*{extension}"))
            if p.is_file() and not p.name.endswith(("_test.go", ".test.ts", ".test.js"))
        ]
        if not sources:
            raise ValueError(f"No {extension} implementation files in {directory}")
        for source in sources:
            if not source.resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"Source escapes component directory: {source}")
            destination = work / source.name
            if destination.exists():
                raise ValueError(f"Duplicate native module name: {source.name}")
            shutil.copyfile(source, destination)
            modules.append(destination)
    return modules


async def _execute_suite(
    language: str,
    suite: Path,
    work: Path,
    modules: list[Path],
    env: dict[str, str],
    timeout: int,
) -> TestResults:

    if language == "rust":
        # The module filter selects this suite even if a source contains unit tests.
        root = work / "pact_harness.rs"
        paths = [p for p in modules if p.stem.isidentifier()]
        if (
            len(paths) != len(modules)
            or root in modules
            or any(p.stem == "pact_suite" for p in modules)
        ):
            raise ValueError(
                "Rust source filenames must be distinct native module identifiers"
            )
        root.write_text(
            "".join(f"pub mod {p.stem};\n" for p in paths)
            + f'#[path = "{suite.name}"] mod pact_suite;\n'
        )
        binary = work / "pact-harness"
        rc, stdout, stderr = await _run_test_subprocess(
            ["rustc", "--edition=2021", "--test", str(root), "-o", str(binary)],
            env,
            str(work),
            timeout,
        )
        if rc:
            return _error_results("rustc", stderr or stdout)
        cmd = [str(binary), "pact_suite::"]
    elif language == "go":
        env.update(GO111MODULE="off", GOPROXY="off", GOTOOLCHAIN="local")
        cmd = [
            "go",
            "test",
            "-count=1",
            "-json",
            *[p.name for p in modules],
            suite.name,
        ]
    elif language == "ruby":
        cmd = ["ruby", *[f"-r{p}" for p in modules], suite.name]
    elif language == "php":
        cmd = [
            "php",
            "-d",
            "zend.assertions=1",
            "-d",
            "assert.exception=1",
            "-r",
            _PHP_RUNNER,
            suite.name,
            *[str(p) for p in modules],
        ]
    else:
        cmd = [
            "node",
            "--test-reporter=tap",
            *[f"--import={p.as_uri()}" for p in modules],
            suite.name,
        ]

    rc, stdout, stderr = await _run_test_subprocess(cmd, env, str(work), timeout)
    passed = failed = 0
    if language == "rust":
        outcomes = re.findall(
            r"^test pact_suite::\S+ \.\.\. (ok|FAILED)$", stdout, re.M
        )
        passed, failed = outcomes.count("ok"), outcomes.count("FAILED")
    elif language == "go":
        for line in stdout.splitlines():
            if line.startswith("{"):
                record = json.loads(line)
                if record.get("Test"):
                    passed += record.get("Action") == "pass"
                    failed += record.get("Action") == "fail"
    elif language == "ruby":
        summary = re.search(
            r"^(\d+) runs?, \d+ assertions?, (\d+) failures?, (\d+) errors?, (\d+) skips?",
            stdout,
            re.M,
        )
        if summary:
            runs, failures, errors, skipped = map(int, summary.groups())
            failed = failures + errors
            passed = runs - failed - skipped
    elif language == "php":
        match = re.search(r"^PACT-PHP-RESULT (\d+) (\d+)$", stdout, re.M)
        if match:
            passed, failed = map(int, match.groups())
    else:
        counts = dict(re.findall(r"^# (pass|fail) (\d+)$", stdout, re.M))
        passed, failed = int(counts.get("pass", 0)), int(counts.get("fail", 0))

    result = TestResults(total=passed + failed, passed=passed, failed=failed)
    if rc or failed or not passed:
        reason = f"{cmd[0]} exited {rc}" if rc or failed else "No native tests executed"
        result.errors = int(not failed)
        result.failure_details.append(
            TestFailure(
                test_id=suite.name,
                error_message=f"{reason}\n{(stdout + stderr)[-4000:]}",
            )
        )
    return result


async def run_native_suite(
    test_file: Path,
    impl_dir: Path,
    language: str,
    extra_paths: list[Path] | None,
    environment: EnvironmentSpec | None,
    timeout: int,
    project_dir: Path | None = None,
    evidence_root: Path | None = None,
) -> TestResults:

    target = target_for(language)
    env = (
        environment.build_env("")
        if environment
        else {"PATH": os.environ.get("PATH", os.defpath)}
    )
    for name in ("HOME", "TMPDIR", "GOCACHE", "SDKROOT"):
        if name in os.environ:
            env.setdefault(name, os.environ[name])
    try:
        with tempfile.TemporaryDirectory(prefix="pact-suite-") as tmp:
            work = Path(tmp)
            modules = _stage_modules(
                work, [impl_dir, *(extra_paths or [])], target.extension
            )
            env["PACT_IMPL_DIR"] = str(work)
            if language in ("typescript", "javascript"):
                (work / "package.json").write_text('{"type":"module"}')

            async def run(path):
                # Fixed names avoid collisions with implementation and compiler inputs.
                dest = work / ("pact_selected_test" + target.test_extension)
                if dest in modules:
                    raise ValueError(f"Reserved suite filename: {dest.name}")
                shutil.copyfile(path, dest)
                return await _execute_suite(language, dest, work, modules, env, timeout)

            if test_file.name == f"emission_test{target.test_extension}":
                visible = test_file.with_name(f"contract_test{target.test_extension}")
                if not visible.resolve().is_relative_to(test_file.parent.resolve()):
                    raise ValueError(
                        f"Visible suite escapes emission suite directory: {visible}"
                    )
                trace = work / "pact-events.jsonl"
                from pact.test_harness import run_contract_tests

                base_env = environment or EnvironmentSpec()
                tracing_env = replace(
                    base_env,
                    env_vars={**base_env.env_vars, "PACT_EVENT_LOG": str(trace)},
                )
                result = await run_contract_tests(
                    visible,
                    impl_dir,
                    timeout=timeout,
                    environment=tracing_env,
                    extra_paths=extra_paths,
                    language=language,
                    project_dir=project_dir,
                    evidence_root=evidence_root,
                )
                if not result.all_passed:
                    return result
                if trace.is_symlink():
                    raise ValueError(
                        "Emission trace must be a regular file in the suite directory"
                    )
                env["PACT_OBSERVED_KEYS"] = observed_keys(
                    trace.read_text() if trace.is_file() else ""
                )
            return await run(test_file)
    except (OSError, ValueError, TestSubprocessError) as exc:
        return _error_results(test_file.name, str(exc))
