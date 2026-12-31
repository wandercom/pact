"""CI workflow generator for pact-managed projects.

Reads a project's .pact/ directory and contracts to detect language, then
emits a self-contained GitHub Actions workflow that runs contract tests
and static error checks on pull requests.
"""

from __future__ import annotations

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
                        "run": _python_test_step(test_dirs),
                    },
                    {
                        "name": "Lint (static errors only)",
                        "run": "pip install ruff\nruff check . --select E9,F\n",
                    },
                ],
            },
        },
    }


def _python_test_step(test_dirs: list[str]) -> str:
    """Keep pytest discovery but give each test directory a fresh import cache."""
    # Keep directory names literal even in GitHub Actions expressions.
    roots = repr(test_dirs or ["tests/"]).replace("$", r"\x24")
    return f"""python - <<'PY'
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

runner = '''
import sys
from pathlib import Path

import pytest

root, folder, anchor, report = map(Path, sys.argv[1:])
tests = Path("tests").absolute()
src = Path("src").absolute()
sys.path.insert(0, str(src))
if tests in folder.parents:
    # Nested suites such as goodhart/ use the enclosing component's implementation.
    component = folder
    while component.parent != tests and not (component / "contract_test.py").is_file():
        component = component.parent
    sys.path.insert(0, str(src / component.relative_to(tests)))


class Selection:
    failed = False
    collected = None

    def pytest_cmdline_main(self, config):
        config.args = [str(root)]
        # A nested conftest.py can itself raise a collection error.
        if root.is_dir() and (folder == root or not (folder / "conftest.py").is_file()):
            patterns = config.getini("python_files")
            if not any(
                "/" in pattern or path.match(pattern)
                for path in folder.glob("*.py") for pattern in patterns
            ):
                return 0

    @pytest.hookimpl(tryfirst=True)
    def pytest_ignore_collect(self, collection_path):
        # Let pytest apply its own exclusions on the way to this directory.
        if collection_path == folder or collection_path in folder.parents:
            return None
        if collection_path.parent != folder or collection_path.is_dir():
            return True

    def pytest_keyboard_interrupt(self):
        self.failed = True

    def pytest_sessionfinish(self, session):
        self.failed = self.failed or bool(session.testsfailed)
        self.collected = session.testscollected


selection = Selection()
args = [str(anchor), "-v", "--tb=short", "--continue-on-collection-errors"]
code = pytest.main(args, plugins=[selection])
# pytest.exit can request 5 even during collection or after a failure.
if selection.failed:
    code = code or 1
elif code == pytest.ExitCode.NO_TESTS_COLLECTED and selection.collected == 0:
    code = 0
if code:
    # A large exit code must not wrap to zero in the shell.
    sys.exit(code if 0 < code < 256 else 1)
report.write_text("ran" if selection.collected else "empty")
'''

roots = {{Path(p).absolute() for p in {roots}}}
status = 0
ran = False
with TemporaryDirectory() as temp:
    report = Path(temp) / "result"
    for root in sorted(roots):
        if roots.intersection(root.parents):
            continue
        groups = set() if root.is_dir() else {{root.parent}}
        for folder, children, names in root.walk(follow_symlinks=True):
            if folder.is_symlink() and any(folder.samefile(p) for p in folder.parents):
                children.clear()
                continue
            if any(name.endswith(".py") and (folder / name).is_file() for name in names):
                groups.add(folder)
        if not groups:
            continue
        # Avoid preloading test*/conftest.py from unrelated sibling components.
        anchor = Path(os.path.commonpath(groups)) if root.is_dir() else root
        preload = any(anchor.glob("test*/conftest.py"))
        for folder in sorted(groups):
            initial = anchor
            if preload:
                initial = next((p for p in folder.glob("*.py") if p.is_file()), folder)
            report.unlink(missing_ok=True)
            cmd = [sys.executable, "-c", runner, root, folder, initial, report]
            result = subprocess.run(cmd)
            if result.returncode:
                status = status or result.returncode
            elif not report.is_file():
                print("pytest exited before completing", folder, file=sys.stderr)
                status = status or 1
            elif report.read_text() == "ran":
                ran = True
if not status and not ran:
    print("No Python tests collected", file=sys.stderr)
    status = 5
sys.exit(status)
PY
"""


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
    # Python partitions the checkout at run time, including new *_test.py files.
    test_dirs = (
        _find_test_dirs(project_dir)
        if language in ("rust", "typescript", "javascript")
        else ["tests/"]
    )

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
