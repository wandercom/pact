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


def generate_python_workflow(project_dir: Path, test_dirs: list[str] | None = None) -> dict:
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


def _python_test_step(project_dir: Path, test_dirs: list[str] | None) -> str:
    """Discover components with pytest, then run each in a fresh interpreter."""
    # A caller may pass the full discovery result or an explicit subset.
    if test_dirs is None or sorted(test_dirs) == _find_test_dirs(project_dir):
        test_dirs = ["--discover"]

    # Actions evaluates expressions before the shell runs. Keep literal markers
    # in caller-supplied paths split across adjacent shell quotes.
    paths = shlex.join(d for d in test_dirs if d.strip()).replace("${{", "$''{{")
    return f"python - {paths} <<'PY'\n" + """\
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

project = Path.cwd()
tests = project / "tests"
# Keep the project root first for ordinary tests, as with python -m pytest.
sys.path.insert(1, str(project / "src"))

# Repeat _find_test_dirs in the checkout so renames take effect. Explicit
# targets bypass pytest's recursion exclusions until it looks inside them.
targets = sys.argv[1:]
if targets == ["--discover"]:
    dirs = {
        path.parent
        for pattern in ("contract_test*", "test_*", "*.test.*")
        for path in tests.rglob(pattern)
        if "__pycache__" not in str(path)
        and "node_modules" not in str(path.parent.relative_to(tests))
        and (pattern != "*.test.*" or "node_modules" not in str(path))
    }
    targets = sorted(
        str(d.relative_to(project)) for d in dirs if dirs.isdisjoint(d.parents)
    ) or ["tests/"]

roots = dict.fromkeys(
    "tests/" if Path(os.path.abspath(arg)).is_relative_to(tests) else arg
    for arg in targets
)


class DeferredComponent(pytest.Collector):
    def collect(self):
        # Queue only directories pytest actually descends into. Load their
        # conftest files and test modules in the component's own interpreter.
        components.paths.add(self.path)
        return ()


class Components:
    def __init__(self):
        self.paths = set()
        self.report = None

    @pytest.hookimpl(tryfirst=True)
    def pytest_collect_directory(self, path, parent):
        if path.parent != tests or not (path / "contract_test.py").is_file():
            return None
        # Leave a request for a specific file or subdirectory scoped to that path.
        is_target = parent.session.isinitpath
        if is_target(path, with_parents=True) and not is_target(path):
            return None
        return DeferredComponent.from_parent(parent, name=path.name, path=path)

    def pytest_configure(self, config):
        # Load suite configuration from tests/ first. Keep extra paths from addopts.
        if roots:
            del config.args[-len(roots):]
            for target in targets:
                path = Path(os.path.abspath(target))
                # Pytest parses these characters as node selectors in explicit paths.
                if ("::" in target or "[" in target) and tests in path.parents and path.is_dir():
                    self.paths.add(path)
                else:
                    config.args.append(target)
        xmlpath = config.getoption("--junitxml", default=None)
        if xmlpath:
            # Match pytest's lexical normalization, even across missing directories.
            path = os.path.expanduser(os.path.expandvars(xmlpath))
            self.report = Path(os.path.abspath(path))
            config.option.xmlpath = str(first)


# Keep the same collection root and configuration in every process.
runner = '''
import sys
from pathlib import Path

import pytest

target = Path(sys.argv[1])
tests = Path.cwd() / "tests"
src = Path.cwd() / "src"
sys.path.insert(1, str(src))
if target.parent == tests and (target / "contract_test.py").is_file():
    sys.path.insert(0, str(src / target.name))


@pytest.hookimpl(tryfirst=True)
def pytest_collect_directory(path, parent):
    if not path.is_relative_to(tests) or path not in target.parents:
        return None
    # Follow only the selected path, preserving package setup along the way.
    child_path = path / target.relative_to(path).parts[0]
    Root = pytest.Package if (path / "__init__.py").is_file() else pytest.Dir

    class SelectedTests(Root):
        def collect(self):
            child = self.ihook.pytest_collect_directory(path=child_path, parent=self)
            if child is not None:
                yield child

    return SelectedTests.from_parent(parent, path=path)


def pytest_configure(config):
    # Paths from addopts were already handled by the suite process.
    config.args = ["tests/"]
    if sys.argv[2]:
        config.option.xmlpath = sys.argv[2]


sys.exit(pytest.main(sys.argv[3:], plugins=[sys.modules[__name__]]))
'''

# Merge private reports so the configured destination only needs to be writable.
with TemporaryDirectory() as tmp:
    first = Path(tmp) / "suite.xml"
    components = Components()
    options = ["-v", "--tb=short"]
    result = pytest.main([*roots, *options], plugins=[components])
    sys.stdout.flush()
    # A setup or collection error can end the session before pytest writes XML.
    if result in (
        pytest.ExitCode.USAGE_ERROR, pytest.ExitCode.INTERNAL_ERROR, pytest.ExitCode.INTERRUPTED,
    ):
        if not first.is_file():
            sys.exit(result)
        components.paths.clear()
    if components.report:
        suites = ET.parse(first)

    for index, component in enumerate(sorted(components.paths, key=str)):
        part = Path(tmp) / f"{index}.xml"
        args = [
            sys.executable, "-c", runner, str(component),
            str(part) if components.report else "", "tests/", *options,
        ]

        code = subprocess.run(args).returncode
        # An empty group is only an error when the entire suite is empty.
        if code != pytest.ExitCode.NO_TESTS_COLLECTED:
            if code or result == pytest.ExitCode.NO_TESTS_COLLECTED:
                result = code
        if components.report and part.is_file():
            suites.getroot().extend(ET.parse(part).getroot())

    if components.report:
        components.report.parent.mkdir(parents=True, exist_ok=True)
        suites.write(components.report, encoding="utf-8", xml_declaration=True)
        print(f"JUnit report written to {components.report}")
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
        workflow = generate_python_workflow(project_dir)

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
