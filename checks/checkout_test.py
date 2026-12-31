"""Offline checks for the install and test commands advertised by a checkout."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parent.parent


def _checkout(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    root.mkdir()
    for filename in ("Makefile", "pyproject.toml"):
        shutil.copyfile(ROOT / filename, root / filename)
    return root


def _run(root: Path, *command: str, **environment: str) -> subprocess.CompletedProcess[str]:
    # PYTHONPATH cannot escape a path separator inside a directory name.
    # Give those entries relative names for the lifetime of the child process.
    with tempfile.TemporaryDirectory(dir=root) as links:
        paths = sys.path.copy()
        for index, entry in enumerate(paths):
            if os.pathsep in entry:
                link = Path(links) / str(index)
                link.symlink_to(Path(entry).absolute())
                paths[index] = os.path.relpath(link, root)
        return subprocess.run(
            command, cwd=root, capture_output=True,
            # Make can echo non-UTF-8 recipe bytes alongside the install command.
            encoding="utf-8", errors="surrogateescape",
            env={
                **environment,
                "HOME": str(root),
                "PATH": ".venv/bin" + os.pathsep + os.defpath,
                "PYTHONPATH": os.pathsep.join(paths),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "PYTEST_ADDOPTS": "-p no:cacheprovider",
                "PIP_NO_INDEX": "1",
            },
        )


def _dependencies(root: Path, *specs: str) -> set[str]:
    """Expand local extras, including extras that refer to other Pact extras."""
    manifest = (root / "pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(manifest)["project"]
    package = canonicalize_name(project["name"])
    optional = project["optional-dependencies"]
    pending = list(specs)
    selected: set[str] = set()
    expanded: set[str] = set()
    while pending:
        spec = pending.pop()
        req = Requirement(package + spec[1:] if spec.startswith(".") else spec)
        if req.marker and not req.marker.evaluate():
            continue
        name = canonicalize_name(req.name)
        if name == package:
            if name not in selected:
                pending.extend(project["dependencies"])
            for extra in req.extras - expanded:
                assert extra in optional, f"Unknown installation extra: {extra}"
                pending.extend(optional[extra])
                expanded.add(extra)
        selected.add(name)
    return selected


def _make_dependencies(root: Path, *targets: str) -> set[str]:
    # Let Make expand its default goal, prerequisites and variables without
    # creating a real environment or running any installer.
    result = _run(root, "make", "-n", *targets)
    assert result.returncode == 0, result.stderr
    specs: list[str] = []
    for line in result.stdout.splitlines():
        if "install" not in line:
            continue
        args = shlex.split(line, comments=True)
        if args and Path(args[0]).name in ("pip", "pip3"):
            args = args[1:]
        elif args[1:3] == ["-m", "pip"]:
            args = args[3:]
        else:
            continue
        if args[:1] == ["install"]:
            specs.extend(arg for arg in args[1:] if not arg.startswith("-"))
    assert specs, result.stdout
    return _dependencies(root, *specs)


def test_default_make_selects_anthropic(tmp_path):
    assert "anthropic" in _make_dependencies(_checkout(tmp_path, "fern"))


def test_cli_extra_selects_anthropic(tmp_path):
    assert "anthropic" in _dependencies(_checkout(tmp_path, "mint"), ".[cli]")


@pytest.mark.parametrize("client", ["anthropic", "openai", "google-genai"])
def test_plain_install_keeps_backend_clients_optional(tmp_path, client):
    assert client not in _dependencies(_checkout(tmp_path, "mint"), ".")


@pytest.mark.parametrize("client", ["anthropic", "openai"])
def test_make_dev_selects_backend_clients(tmp_path, client):
    assert client in _make_dependencies(_checkout(tmp_path, "reed"), "dev")


@pytest.mark.parametrize("dependency", [
    "pytest-asyncio", "tree-sitter", "tree-sitter-python",
    "tree-sitter-javascript", "tree-sitter-typescript", "mcp",
])
def test_make_dev_selects_suite_dependencies(tmp_path, dependency):
    assert dependency in _make_dependencies(_checkout(tmp_path, "cove"), "dev")


@pytest.mark.parametrize("filename, encoding", [
    ("pyproject.toml", "utf-8"),
    ("Makefile", "utf-8"),
    ("Makefile", "latin-1"),
])
def test_make_dev_with_non_ascii_text(tmp_path, filename, encoding):
    root = _checkout(tmp_path, "cove")
    with (root / filename).open("a", encoding=encoding) as stream:
        if filename == "Makefile":
            stream.write("\ndev: greeting\ngreeting:\n\t@echo Café\n")
        else:
            stream.write("\n# Café\n")
    assert "anthropic" in _make_dependencies(root, "dev")


def _prepared_checkout(tmp_path: Path, name: str) -> Path:
    root = _checkout(tmp_path, name)
    (root / "tests").mkdir()
    (root / "checks").mkdir()
    scripts = root / ".venv/bin"
    scripts.mkdir(parents=True)
    (scripts / "activate").touch()
    (scripts / "python").symlink_to(sys.executable)
    (scripts / "python3").symlink_to(sys.executable)
    (scripts / "pytest").symlink_to(Path(sys.executable).with_name("pytest"))
    # Record selection and actual calls separately. A collection error can
    # otherwise look just like a failing case to Make.
    (root / "conftest.py").write_text(
        "def pytest_collection_finish(session):\n"
        "    with open('collected', 'a') as log:\n"
        "        for item in session.items:\n"
        "            print(item.nodeid, file=log)\n"
        "\n"
        "def pytest_runtest_logreport(report):\n"
        "    if report.when == 'call':\n"
        "        with open('outcomes', 'a') as log:\n"
        "            print(report.nodeid, report.outcome, file=log)\n"
    )
    (root / "outcomes").touch()
    return root


@pytest.fixture
def elm(tmp_path: Path) -> Path:
    root = _prepared_checkout(tmp_path, "elm")
    (root / "tests/elm_test.py").write_text(
        "def test_alpha(): assert False\n"
        "def test_beta(): pass\n"
        "def test_gamma(): assert False\n"
    )
    return root


def test_make_test_reports_both_failures(elm):
    result = _run(elm, "make", "test")
    assert result.returncode != 0, result.stdout
    assert (elm / "outcomes").read_text().splitlines() == [
        "tests/elm_test.py::test_alpha failed",
        "tests/elm_test.py::test_beta passed",
        "tests/elm_test.py::test_gamma failed",
    ], result.stdout
    assert "test_alpha" in result.stdout
    assert "test_gamma" in result.stdout
    assert "2 failed" in result.stdout


def test_make_test_continues_across_directories_after_failures(elm):
    (elm / "checks/leaf_test.py").write_text("def test_delta(): assert False\n")
    result = _run(elm, "make", "test")
    assert result.returncode != 0, result.stdout
    assert sorted((elm / "outcomes").read_text().splitlines()) == [
        "checks/leaf_test.py::test_delta failed",
        "tests/elm_test.py::test_alpha failed",
        "tests/elm_test.py::test_beta passed",
        "tests/elm_test.py::test_gamma failed",
    ], result.stdout


def test_make_test_quick_stops_at_first_failure(elm):
    result = _run(elm, "make", "test-quick")
    assert result.returncode != 0, result.stdout
    assert (elm / "outcomes").read_text().splitlines() == [
        "tests/elm_test.py::test_alpha failed",
    ], result.stdout


def test_make_test_quick_runs_a_failing_check(tmp_path):
    root = _prepared_checkout(tmp_path, "birch")
    (root / "checks/birch_test.py").write_text("def test_birch(): assert False\n")
    result = _run(root, "make", "test-quick")
    assert result.returncode != 0, result.stdout
    assert (root / "outcomes").read_text().splitlines() == [
        "checks/birch_test.py::test_birch failed",
    ], result.stdout


def _assert_both_suites(root: Path, command: list[str], suite: str, check: str) -> None:
    (root / suite).write_text("def test_suite(): pass\n")
    (root / check).write_text("def test_check(): pass\n")
    result = _run(root, *command)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = [f"{check}::test_check", f"{suite}::test_suite"]
    assert sorted((root / "collected").read_text().splitlines()) == expected, result.stdout
    assert sorted((root / "outcomes").read_text().splitlines()) == [
        f"{node} passed" for node in expected
    ], result.stdout


@pytest.mark.parametrize("command", [
    pytest.param([sys.executable, "-m", "pytest"], id="pytest"),
    pytest.param(["make", "test"], id="make"),
])
def test_default_discovery_and_make_collect_both_suites_once(tmp_path, command):
    root = _prepared_checkout(tmp_path, "oak")
    _assert_both_suites(root, command, "tests/oak_test.py", "checks/fern_test.py")


def _suite_command(source: str) -> list[str]:
    if source == "CI":
        workflow_path = ROOT / ".github/workflows/ci.yml"
        workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        steps = workflow["jobs"]["test"]["steps"]
        body = "\n".join(step.get("run", "") for step in steps)
    else:
        docs = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
        section = docs.split(f"## {source}\n", 1)[1].split("\n## ", 1)[0]
        body = section.replace("`", "\n")

    # Replay only the suite command, never installation or release steps.
    for line in body.splitlines():
        if "pytest" not in line and "make test" not in line:
            continue
        args = shlex.split(line, comments=True)
        if args == ["make", "test"]:
            return args
        if not args:
            continue
        runner = Path(args[0]).name
        if runner == "pytest":
            return [sys.executable, "-m", "pytest", *args[1:]]
        if runner in ("python", "python3") and args[1:3] == ["-m", "pytest"]:
            return [sys.executable, *args[1:]]
    pytest.fail(f"No suite command found in {source}")


@pytest.mark.parametrize("source", ["CI", "Quick Reference", "Release Checklist"])
def test_ci_and_documented_commands_run_both_suites(tmp_path, source):
    root = _prepared_checkout(tmp_path, "pine")
    _assert_both_suites(root, _suite_command(source), "tests/test_pine.py", "checks/pine_test.py")


@pytest.mark.parametrize("locale_name, utf8", [
    ("en_US.US-ASCII", "0"),
    ("en_US.UTF-8", "1"),
])
def test_checkout_commands_across_locales(tmp_path, locale_name, utf8):
    # Python chooses its default encoding at startup. Keep the ASCII case
    # effective even on hosts that fall back to the C locale.
    # Keep checkout names containing "[" or "::" out of pytest's selectors.
    # ROOT resolves the link to find the checkout's actual files.
    check = tmp_path / "checkout_test.py"
    check.symlink_to(Path(__file__).resolve())
    result = _run(
        tmp_path, sys.executable, "-m", "pytest",
        f"{check.name}::test_ci_and_documented_commands_run_both_suites",
        f"{check.name}::test_make_dev_with_non_ascii_text",
        LC_ALL=locale_name, PYTHONUTF8=utf8, PYTHONCOERCECLOCALE="0",
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["Pact [dev]", "Pact::dev", "Pact dev"])
def test_make_test_runs_locale_checks_in_named_checkout(tmp_path, name):
    root = _prepared_checkout(tmp_path, name)
    (root / "tests/oak_test.py").write_text("def test_oak(): pass\n")
    (root / ".github/workflows").mkdir(parents=True)
    for filename in ("checks/checkout_test.py", ".github/workflows/ci.yml", "CLAUDE.md"):
        shutil.copyfile(ROOT / filename, root / filename)

    # Exercise the real locale checks through Make without recursing into this test.
    locale_check = test_checkout_commands_across_locales.__name__
    result = _run(
        root, "make", "test",
        f"PYTEST_ADDOPTS=-p no:cacheprovider -k 'test_oak or {locale_check}'",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted((root / "outcomes").read_text().splitlines()) == [
        f"checks/checkout_test.py::{locale_check}[en_US.US-ASCII-0] passed",
        f"checks/checkout_test.py::{locale_check}[en_US.UTF-8-1] passed",
        "tests/oak_test.py::test_oak passed",
    ], result.stdout


@pytest.mark.parametrize("name", ["Pact:dev", "Pact::dev", "Pact dev"])
def test_make_test_keeps_checkout_packages_on_pythonpath(tmp_path, monkeypatch, name):
    root = _prepared_checkout(tmp_path, name)
    packages = root / ".venv/site-packages"
    packages.mkdir()
    (packages / "oak_helper.py").write_text("VALUE = 42\n")
    monkeypatch.syspath_prepend(packages)
    (root / "tests/oak_test.py").write_text(
        "from oak_helper import VALUE\n"
        "def test_oak(): assert VALUE == 42\n"
    )
    result = _run(Path(os.path.relpath(root)), "make", "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (root / "outcomes").read_text().splitlines() == [
        "tests/oak_test.py::test_oak passed",
    ], result.stdout
