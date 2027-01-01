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
    """Run each component and its nested suites in one isolated pytest session."""
    # Keep directory names literal even in GitHub Actions expressions.
    roots = repr(test_dirs or ["tests/"]).replace("$", r"\x24")
    return f"""python - <<'PY'
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

runner = '''
import json
import sys
from importlib import reload
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest
from _pytest.pathlib import ImportPathMismatchError

root, component, report, *selected = map(Path, sys.argv[1:])
tests = Path("tests").absolute()
src = Path("src").absolute()
sys.path.insert(0, str(src))
if tests in component.parents:
    sys.path.insert(0, str(src / component.relative_to(tests)))

folders = set(map(Path, json.load(sys.stdin)))
branches = folders.union(parent for folder in folders for parent in folder.parents)
explicit = set(selected).union(parent for path in selected for parent in path.parents)


class Selection:
    loop_finished = False
    collected = None

    def __init__(self):
        self.module_files = {{}}
        self.isolated = {{}}

    def pytest_cmdline_main(self, config):
        config.args = [str(root)]
        if root.is_file():
            return
        # Skip metadata and helpers, but keep pytest's Python and doctest collectors.
        patterns = list(config.getini("python_files"))
        patterns += config.getoption("doctestglob", default=None) or ["test*.txt"]
        if config.getoption("doctestmodules", default=False):
            patterns.append("*.py")
        # Project collectors can select files outside the built-in globs.
        custom_collector = any(
            hook.plugin_name not in ("python", "doctest")
            for hook in config.pluginmanager.hook.pytest_collect_file.get_hookimpls()
        )
        support_files = ("__init__.py", "conftest.py", "contract_test_suite.json")
        files = [
            path for folder in folders for path in folder.iterdir()
            if path.is_file() and (
                any("/" in p or path.match(p) for p in patterns)
                or (custom_collector and path.name not in support_files)
            )
        ]
        # Importing a nested conftest can itself fail collection.
        if not files and not any(
            folder != tests and (folder / "conftest.py").is_file() for folder in folders
        ):
            self.collected = 0
            return 0

    def pytest_collectstart(self, collector):
        # Keep imports inside the collector so pytest reports collection errors.
        if isinstance(collector, pytest.Module) and collector.path.suffix == ".py":
            load = collector._getobj
            collector._getobj = lambda: self.load_test(collector, load)

    def load_test(self, collector, load):
        path = collector.path
        try:
            module = load()
        except collector.CollectError as exc:
            # Prepend and append reject a name bound to another file.
            if not isinstance(exc.__cause__, ImportPathMismatchError):
                raise
            module = sys.modules.get(exc.__cause__.args[0])
            if id(module) not in self.module_files:
                raise

        # Importlib can silently reuse a test (e.g. v1.0 and v1_0). Compare
        # the actual module and file, keeping aliases of one file together.
        if not isinstance(module, ModuleType):
            return module
        previous = self.module_files.setdefault(id(module), path)
        if previous == path or path.samefile(previous):
            return module

        plugins = collector.config.pluginmanager
        prefix = ""
        init = path.parent / "__init__.py"
        if path != init and init.is_file():
            # The first import may have left a namespace placeholder where
            # the second file needs its real package for relative imports.
            parent = sys.modules.get(getattr(module.__spec__, "parent", None))
            origin = getattr(getattr(parent, "__spec__", None), "origin", None)
            if origin and Path(origin).is_dir():
                parent = reload(parent)
                origin = parent.__spec__.origin
            if not origin or not init.samefile(origin):
                parent = self.load_file(plugins, init)
            prefix = parent.__name__ + "."
        return self.load_file(plugins, path, prefix)

    def load_file(self, plugins, path, prefix=""):
        # Load the exact file under a distinct name, retaining pytest's
        # assertion rewriting and the component's session fixtures.
        info = path.stat()
        key = info.st_dev, info.st_ino
        if key in self.isolated:
            return self.isolated[key]
        name = prefix + "_pact_test_" + str(len(self.isolated))
        while name in sys.modules:
            name += "_"
        hook = plugins.rewrite_hook
        spec = spec_from_file_location(
            name, path, loader=hook if hasattr(hook, "exec_module") else None,
            submodule_search_locations=[] if path.name == "__init__.py" else None,
        )
        module = module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            plugins.consider_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        self.isolated[key] = module
        return module

    @pytest.hookimpl(tryfirst=True)
    def pytest_ignore_collect(self, collection_path):
        # Let pytest apply its own exclusions within this component's tree.
        if collection_path.is_dir():
            if collection_path not in branches:
                return True
            # Explicit nested selections also bypass pytest's norecursedirs.
            if collection_path in explicit:
                return False
        elif collection_path.parent not in folders:
            return True

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtestloop(self):
        result = yield
        self.loop_finished = True
        return result

    def pytest_keyboard_interrupt(self):
        self.loop_finished = False

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_sessionfinish(self, session, exitstatus):
        # Only normalize an empty run after the test loop and finish hooks return.
        # pytest.exit can request 5 during collection, execution or shutdown.
        result = yield
        if self.loop_finished and not session.testsfailed:
            self.collected = session.testscollected
            if (
                not self.collected
                and exitstatus == session.exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED
            ):
                session.exitstatus = pytest.ExitCode.OK
        return result


selection = Selection()
# A directory argument preloads test*/conftest.py before pytest_ignore_collect.
anchor = root
if root.is_dir() and any(root.glob("test*/conftest.py")):
    anchor = next(
        (path for folder in sorted(folders) for path in folder.iterdir() if path.is_file()),
        component,
    )
args = [str(anchor), "-v", "--tb=short", "--continue-on-collection-errors"]
code = pytest.main(args, plugins=[selection])
if selection.collected is None:
    code = code or 1
if code:
    # A large exit code must not wrap to zero in the shell.
    sys.exit(code if 0 < code < 256 else 1)
report.write_text("ran" if selection.collected else "empty")
'''

tests = Path("tests").absolute()
shared_conftest = any((path / "conftest.py").is_file() for path in (tests, tests.parent))
roots = {{Path(p).absolute() for p in {roots}}}
status = 0
ran = False
with TemporaryDirectory() as temp:
    report = Path(temp) / "result"
    for root in sorted(roots):
        if roots.intersection(root.parents):
            continue
        groups = {{}} if root.is_dir() else {{root.parent: [root.parent]}}
        components = set()
        for folder, children, names in root.walk(follow_symlinks=True):
            if folder.is_symlink() and any(folder.samefile(p) for p in folder.parents):
                children.clear()
                continue
            if "contract_test.py" in names or "contract_test_suite.json" in names:
                components.add(folder)
            if not names or names == ["contract_test_suite.json"]:
                continue
            # Ordinary suites can share session fixtures from a common conftest.
            # Keep independent suites and component imports isolated.
            component = folder
            while component != root and component not in components:
                if component.parent == tests and (
                    not shared_conftest or (Path("src") / component.name).is_dir()
                ):
                    break
                component = component.parent
            groups.setdefault(component, []).append(folder)

        for component, folders in sorted(groups.items()):
            # Explicit paths such as tests/build bypass pytest's norecursedirs.
            target = component if component in roots or component in components else root
            selected = [path for path in roots if component in path.parents]
            report.unlink(missing_ok=True)
            cmd = [sys.executable, "-c", runner, target, component, report, *selected]
            result = subprocess.run(cmd, input=json.dumps(folders, default=str), text=True)
            if result.returncode:
                status = status or result.returncode
            elif not report.is_file():
                print("pytest exited before completing", component, file=sys.stderr)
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
    test_dirs = _find_test_dirs(project_dir)

    if language == "rust":
        workflow = generate_rust_workflow(project_dir, test_dirs)
    elif language in ("typescript", "javascript"):
        workflow = generate_typescript_workflow(project_dir, test_dirs)
    else:
        # Keep explicit selections and discover additional tests in the checkout.
        if "tests/" not in test_dirs:
            test_dirs.append("tests/")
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
