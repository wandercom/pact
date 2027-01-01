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
    # A recursive suite must stay recursive, even if a new component would
    # make _find_test_dirs return a narrower set of directories at run time.
    discovered = _find_test_dirs(project_dir)
    if test_dirs is None:
        test_dirs = discovered
    discover = test_dirs == discovered and discovered != ["tests/"]

    # Actions evaluates expressions before the shell runs. Keep literal markers
    # in caller-supplied paths split across adjacent shell quotes.
    paths = shlex.join(d for d in test_dirs if d.strip()).replace("${{", "$''{{")
    mode = "discover" if discover else "selected"

    # This setup runs in both the suite and component interpreters.
    setup = """\
import json
import sys
from importlib.machinery import PathFinder
from pathlib import Path

import pytest

project = Path.cwd()
tests = project / "tests"
src = project / "src"
# Like python -m pytest, keep the original root on sys.path across chdir().
if sys.path[0] == "":
    sys.path[0] = str(project)
project_entry = sys.path[0]
sys.path.insert(1, str(src))


def is_component(path):
    return path.parent == tests and (path / "contract_test.py").is_file()


class Suite:
    def __init__(self, explicit, target=None):
        self.target = target
        self.explicit = {project / path for path in explicit}
        self.parents = {parent for path in self.explicit for parent in path.parents}

    @pytest.hookimpl(wrapper=True)
    def pytest_collection(self, session):
        # When a new test adds a broader root, pytest removes overlapping
        # arguments. Keep originally explicit directories out of ignore hooks.
        if not self.explicit:
            return (yield)
        initial = session.isinitpath

        def is_target(path, *, with_parents=False):
            return (
                path in self.explicit or (with_parents and path in self.parents)
                or initial(path, with_parents=with_parents)
            )

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(session, "isinitpath", is_target)
            return (yield)

    def use_source(self, directory):
        if not directory or not is_component(directory):
            return None
        impl = src / directory.name
        # Pytest may prepend pythonpath and conftest directories. Retain
        # their priority and leave explicitly shared imports alone.
        index = next((i for i, p in enumerate(sys.path) if p is project_entry), 0)
        if not impl.is_dir() or str(impl) in sys.path[:index]:
            return None
        sys.path.insert(index, str(impl))
        return str(impl)

    def take_imports(self, source, previous):
        # Only set aside the top-level imports this path would supply and
        # their submodules. Qualified imports from src remain shared.
        earlier = sys.path[:sys.path.index(source)]
        loaded = sys.modules.keys() - previous
        local = {
            name for name in loaded
            if "." not in name and PathFinder.find_spec(name, [source])
            and not PathFinder.find_spec(name, earlier)
        }
        return {
            name: sys.modules.pop(name) for name in loaded
            if name.partition(".")[0] in local
        }

    @pytest.hookimpl(wrapper=True)
    def pytest_load_initial_conftests(self, early_config):
        # The suite and each component need the same startup hooks. Scope
        # imports to the conftest pytest is loading, including test* subdirs.
        manager = early_config.pluginmanager
        self.initial = set(sys.modules)
        self.local = {}
        load = manager._importconftest

        def load_conftest(conftestpath, *args, **kwargs):
            source = self.use_source(conftestpath.parent)
            if not source:
                return load(conftestpath, *args, **kwargs)
            saved = self.take_imports(source, self.initial)
            before = set(sys.modules)
            try:
                return load(conftestpath, *args, **kwargs)
            finally:
                local = self.take_imports(source, before)
                if conftestpath.parent == self.target:
                    self.local.update(local)
                sys.path.remove(source)
                sys.modules.update(saved)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(manager, "_importconftest", load_conftest)
            return (yield)

    def pytest_sessionstart(self):
        source = self.use_source(self.target)
        if source:
            self.take_imports(source, self.initial)
            sys.modules.update(self.local)
"""
    return f"python - {mode} {paths} <<'PY'\n" + """\
import os
import subprocess
import xml.etree.ElementTree as ET
from tempfile import TemporaryDirectory
""" + setup + """
# Keep existing suite roots even when their test filenames change. Discover
# additions and renames in the checkout without requiring removed paths.
requested = sys.argv[2:]
targets = requested
original = []
if sys.argv[1] == "discover":
    original = [arg for arg in requested if Path(arg).is_dir()]
    dirs = {
        path.parent
        for pattern in ("contract_test*", "test_*", "*.test.*")
        for path in tests.rglob(pattern)
        if "__pycache__" not in str(path)
        and "node_modules" not in str(path.parent.relative_to(tests))
        and (pattern != "*.test.*" or "node_modules" not in str(path))
    }
    dirs.update(project / arg for arg in original)
    targets = sorted(
        str(d.relative_to(project)) for d in dirs if dirs.isdisjoint(d.parents)
    ) or ["tests/"]


def literal_directory(arg):
    path = Path(os.path.abspath(arg))
    return ("::" in arg or "[" in arg) and tests in path.parents and path.is_dir()


# Let pytest choose the original suite config. After a rename, use the whole
# updated suite so a surviving component cannot take over configuration.
roots = requested if original == requested else targets
roots = ["tests/" if literal_directory(arg) else arg for arg in roots]


class DeferredComponent(pytest.Collector):
    def collect(self):
        # Queue only directories pytest actually descends into.
        components.paths.add(self.path)
        return ()


class Components(Suite):
    def __init__(self):
        super().__init__(set(original) - set(targets))
        self.paths = set()
        self.report = None

    @pytest.hookimpl(tryfirst=True)
    def pytest_collect_directory(self, path, parent):
        if not is_component(path):
            return None
        # Leave a request for a specific file or subdirectory scoped to that path.
        is_target = parent.session.isinitpath
        if path not in self.parents and is_target(path, with_parents=True) and not is_target(path):
            return None
        return DeferredComponent.from_parent(parent, name=path.name, path=path)

    def pytest_configure(self, config):
        self.inipath = config.inipath
        # Keep extra paths supplied by addopts.
        if roots != targets:
            del config.args[-len(roots):]
            for target in targets:
                if literal_directory(target):
                    self.paths.add(Path(os.path.abspath(target)))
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
""" + setup + """
target = Path(sys.argv[1])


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
    # A target outside the config root gets its node IDs from the initial
    # path. Keep that path unless pytest would parse it as a node selector.
    path = str(target.relative_to(project))
    config.args = ["tests/" if "::" in path or "[" in path else path]
    if sys.argv[2]:
        config.option.xmlpath = sys.argv[2]


suite = Suite(json.loads(sys.argv[3]), target)
sys.exit(pytest.main(sys.argv[4:], plugins=[sys.modules[__name__], suite]))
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

    if components.paths and components.inipath:
        options.extend(["-c", str(components.inipath)])
    for index, component in enumerate(sorted(components.paths, key=str)):
        part = Path(tmp) / f"{index}.xml"
        nested = [str(p) for p in components.explicit if component in p.parents]
        args = [
            sys.executable, "-c", runner, str(component),
            str(part) if components.report else "", json.dumps(nested),
            *roots, *options,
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
