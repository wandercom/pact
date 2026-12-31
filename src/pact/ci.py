"""CI workflow generator for pact-managed projects.

Reads a project's .pact/ directory and contracts to detect language, then
emits a self-contained GitHub Actions workflow that runs contract tests
and static error checks on pull requests.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import yaml

from pact.config import load_project_config


def detect_language(project_dir: Path) -> str:
    """Detect project language from pact.yaml config or contract test files.

    Priority:
      1. pact.yaml language field
      2. Presence of .ts test files -> typescript
      3. Presence of .py test files -> python
      4. Default to python
    """
    pact_yaml = project_dir / "pact.yaml"
    if pact_yaml.exists():
        cfg = load_project_config(str(project_dir))
        if cfg.language and cfg.language != "python":
            return cfg.language

    # Check for Rust project markers
    if (project_dir / "Cargo.toml").exists():
        return "rust"

    tests_dir = project_dir / "tests"
    if tests_dir.exists():
        ts_files = list(tests_dir.rglob("*.ts"))
        py_files = list(tests_dir.rglob("*.py"))
        rs_files = list(tests_dir.rglob("*.rs"))
        if rs_files and not py_files and not ts_files:
            return "rust"
        if ts_files and not py_files:
            return "typescript"
        if py_files:
            return "python"

    contracts_dir = project_dir / "contracts"
    if contracts_dir.exists():
        ts_files = list(contracts_dir.rglob("*.ts"))
        if ts_files:
            return "typescript"

    # Check pact.yaml again for explicit setting
    if pact_yaml.exists():
        cfg = load_project_config(str(project_dir))
        return cfg.language

    return "python"


def _find_test_dirs(project_dir: Path) -> list[str]:
    """Find directories containing contract test files."""
    tests_dir = project_dir / "tests"
    if not tests_dir.exists():
        return ["tests/"]

    # Return relative paths to test directories that contain test files
    dirs = set()
    for f in tests_dir.rglob("contract_test*"):
        if "__pycache__" not in str(f):
            dirs.add(str(f.parent.relative_to(project_dir)))
    for f in tests_dir.rglob("test_*"):
        if "__pycache__" not in str(f):
            dirs.add(str(f.parent.relative_to(project_dir)))
    for f in tests_dir.rglob("*.test.*"):
        if "__pycache__" not in str(f) and "node_modules" not in str(f):
            dirs.add(str(f.parent.relative_to(project_dir)))

    # Filter out any remaining __pycache__ or node_modules dirs
    dirs = {d for d in dirs if "__pycache__" not in d and "node_modules" not in d}

    if not dirs:
        return ["tests/"]

    # Simplify: if "tests" is in the set, all subdirectories of tests/ are redundant
    if "tests" in dirs:
        return ["tests/"]

    # Remove subdirectories that are already covered by a parent in the set
    sorted_dirs = sorted(dirs)
    result = []
    for d in sorted_dirs:
        if not any(d.startswith(parent + "/") for parent in result):
            result.append(d)

    return result


def generate_python_workflow(project_dir: Path, test_dirs: list[str]) -> dict:
    """Generate a GitHub Actions workflow dict for a Python pact project."""
    return {
        "name": "Pact Contract Verification",
        "on": {
            "pull_request": {
                "branches": ["main", "dev"],
            },
        },
        "jobs": {
            "verify-contracts": {
                "runs-on": "ubuntu-latest",
                "steps": [
                    {"uses": "actions/checkout@v4"},
                    {
                        "uses": "actions/setup-python@v5",
                        "with": {"python-version": "3.12"},
                    },
                    {
                        "name": "Install dependencies",
                        "run": _python_install_step(project_dir),
                    },
                    {
                        "name": "Run contract tests",
                        "run": _python_test_step(project_dir, test_dirs),
                    },
                    {
                        "name": "Lint (static errors only)",
                        "run": "pip install ruff\nruff check . --select E9,F\n",
                    },
                ],
            },
        },
    }


def _python_test_step(project_dir: Path, test_dirs: list[str]) -> str:
    """Discover components with pytest, then run each in a fresh interpreter."""
    # A caller may pass the full discovery result or an explicit subset.
    if test_dirs != ["tests/"] and sorted(test_dirs) == _find_test_dirs(project_dir):
        test_dirs = ["tests/"]

    # Actions evaluates expressions before the shell runs. Keep literal markers
    # in caller-supplied paths split across adjacent shell quotes.
    paths = shlex.join(test_dirs).replace("${{", "$''{{")
    return f"python - {paths} <<'PY'\n" + """\
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

tests = Path.cwd() / "tests"
sys.path.insert(0, str(Path.cwd() / "src"))

# Even for an explicit subset, start at tests/ so pytest applies its exclusions.
requested = [Path(arg).absolute() for arg in sys.argv[1:]]
roots = dict.fromkeys(str(tests if p.parent == tests else p) for p in requested)


class Components:
    def __init__(self):
        self.paths = set()

    def pytest_configure(self, config):
        self.xmlpath = config.getoption("--junitxml", default=None)

    @pytest.hookimpl(wrapper=True)
    def pytest_ignore_collect(self, collection_path):
        # Defer only components that pytest would actually collect.
        ignored = yield
        if ignored or collection_path.parent != tests:
            return ignored
        if requested and not any(collection_path.is_relative_to(p) for p in requested):
            return True
        if (collection_path / "contract_test.py").is_file():
            self.paths.add(collection_path)
            return True
        return ignored


components = Components()
options = ["-v", "--tb=short"]
result = pytest.main([*roots, *options], plugins=[components])
if not components.paths:
    sys.exit(result)
sys.stdout.flush()

# Keep the same collection root and configuration in every process. Only
# the component under test should be visible to the recursive collector.
runner = '''
import sys
from pathlib import Path

import pytest

component = Path(sys.argv[1])
src = Path.cwd() / "src"
sys.path[:0] = [str(src / component.name), str(src)]


@pytest.hookimpl(wrapper=True)
def pytest_ignore_collect(collection_path):
    ignored = yield
    if collection_path.parent == component.parent and collection_path != component:
        return True
    return ignored


sys.exit(pytest.main(sys.argv[2:], plugins=[sys.modules[__name__]]))
'''

# Keep the configured JUnit report and append each component's testsuite.
if components.xmlpath:
    report = Path(os.path.expandvars(components.xmlpath)).expanduser()
    suites = ET.parse(report)

with TemporaryDirectory() as tmp:
    for index, component in enumerate(sorted(components.paths)):
        args = [sys.executable, "-c", runner, str(component), "tests/", *options]
        if components.xmlpath:
            part = Path(tmp) / f"{index}.xml"
            args.append(f"--junitxml={part}")

        code = subprocess.run(args).returncode
        # An empty group is only an error when the entire suite is empty.
        if code != pytest.ExitCode.NO_TESTS_COLLECTED:
            if code or result == pytest.ExitCode.NO_TESTS_COLLECTED:
                result = code
        if components.xmlpath and part.is_file():
            suites.getroot().extend(ET.parse(part).getroot())

if components.xmlpath:
    suites.write(report, encoding="utf-8", xml_declaration=True)
sys.exit(result)
PY"""


def _python_install_step(project_dir: Path) -> str:
    """Generate the pip install command based on what's available."""
    if (project_dir / "pyproject.toml").exists():
        return 'pip install -e ".[dev]" 2>/dev/null || pip install -e . && pip install pytest'
    elif (project_dir / "requirements.txt").exists():
        return "pip install -r requirements.txt\npip install pytest"
    else:
        return "pip install pytest"


def generate_typescript_workflow(project_dir: Path, test_dirs: list[str]) -> dict:
    """Generate a GitHub Actions workflow dict for a TypeScript pact project."""
    test_path = " ".join(test_dirs)
    return {
        "name": "Pact Contract Verification",
        "on": {
            "pull_request": {
                "branches": ["main", "dev"],
            },
        },
        "jobs": {
            "verify-contracts": {
                "runs-on": "ubuntu-latest",
                "steps": [
                    {"uses": "actions/checkout@v4"},
                    {
                        "uses": "actions/setup-node@v4",
                        "with": {"node-version": "20"},
                    },
                    {
                        "name": "Install dependencies",
                        "run": _typescript_install_step(project_dir),
                    },
                    {
                        "name": "Run contract tests",
                        "run": f"npx vitest run {test_path} --reporter=verbose",
                    },
                    {
                        "name": "Lint (static errors only)",
                        "run": "npx eslint . --no-eslintrc --rule '{no-undef: error, no-unreachable: error}' --ext .ts,.tsx 2>/dev/null || true\n",
                    },
                ],
            },
        },
    }


def _typescript_install_step(project_dir: Path) -> str:
    """Generate the npm install command based on what's available."""
    if (project_dir / "package-lock.json").exists():
        return "npm ci"
    elif (project_dir / "package.json").exists():
        return "npm install"
    else:
        return "npm init -y\nnpm install vitest typescript"


def generate_rust_workflow(project_dir: Path, test_dirs: list[str]) -> dict:
    """Generate a GitHub Actions workflow dict for a Rust pact project."""
    return {
        "name": "Pact Contract Verification",
        "on": {
            "pull_request": {
                "branches": ["main", "dev"],
            },
        },
        "jobs": {
            "verify-contracts": {
                "runs-on": "ubuntu-latest",
                "steps": [
                    {"uses": "actions/checkout@v4"},
                    {
                        "uses": "dtolnay/rust-toolchain@stable",
                        "with": {"components": "clippy, rustfmt"},
                    },
                    {
                        "name": "Run contract tests",
                        "run": "cargo test --verbose",
                    },
                    {
                        "name": "Lint (clippy)",
                        "run": "cargo clippy -- -D warnings",
                    },
                    {
                        "name": "Format check",
                        "run": "cargo fmt -- --check",
                    },
                ],
            },
        },
    }


def generate_ci_workflow(
    project_dir: str | Path,
    output_path: str | None = None,
) -> None:
    """Generate and write a CI workflow for a pact-managed project.

    Args:
        project_dir: Root directory of the project.
        output_path: Override output file path. Defaults to
            .github/workflows/pact-verify.yml inside the project.
    """
    project_dir = Path(project_dir).resolve()

    language = detect_language(project_dir)
    # Python discovers the current component tree at verification time.
    test_dirs = ["tests/"] if language == "python" else _find_test_dirs(project_dir)

    if language == "rust":
        workflow = generate_rust_workflow(project_dir, test_dirs)
    elif language in ("typescript", "javascript"):
        workflow = generate_typescript_workflow(project_dir, test_dirs)
    else:
        workflow = generate_python_workflow(project_dir, test_dirs)

    if output_path:
        out = Path(output_path)
    else:
        out = project_dir / ".github" / "workflows" / "pact-verify.yml"

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        yaml.dump(workflow, f, default_flow_style=False, sort_keys=False)

    print(f"Generated CI workflow: {out}")
    print(f"  Language: {language}")
    print(f"  Test dirs: {', '.join(test_dirs)}")
    print("  Triggers: pull_request to main/dev")
    print("\nThe workflow is self-contained -- no pact installation required.")
