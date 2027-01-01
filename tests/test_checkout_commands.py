"""Exercise the checkout commands offline, with real pytest and a recording installer."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[1]


def _requirements(*specs):
    """Expand only this checkout's dependencies and requested extras, never the host's."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    selected = set()
    pending = list(specs)
    while pending:
        spec = pending.pop()
        if spec == "." or spec.startswith(".["):
            spec = project["name"] + spec[1:]
        req = Requirement(spec)
        if req in selected or (req.marker and not req.marker.evaluate()):
            continue
        selected.add(req)
        if req.name == project["name"]:
            pending.extend(project["dependencies"])
            for extra in req.extras:
                assert extra in project["optional-dependencies"]
                pending.extend(project["optional-dependencies"][extra])
    return selected


def _names(requirements):
    return {canonicalize_name(req.name) for req in requirements}


def test_cli_extra_includes_the_default_provider():
    assert Requirement("anthropic>=0.40") in _requirements(".[cli]")


@pytest.mark.parametrize("provider", ["anthropic", "openai", "google-genai"])
def test_plain_install_keeps_providers_optional(provider):
    assert provider not in _names(_requirements("."))


def _executable(path: Path, body: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A shebang splits on whitespace. Quote the interpreter in a shell launcher
    # and replace Python's "-c" with the invoked tool path in sys.argv.
    code = "import sys\nsys.argv.pop(0)\n" + textwrap.dedent(body)
    command = shlex.join([sys.executable, "-c", code])
    path.write_text(f'#!/bin/sh\nexec {command} "$0" "$@"\n', encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def checkout(tmp_path):
    for name in ("Makefile", "pyproject.toml"):
        shutil.copyfile(ROOT / name, tmp_path / name)

    # Start without .venv. The bootstrap creates only the tools the recipes use.
    tools = tmp_path / "bin"
    _executable(tools / "python3", """\
        import json
        import os
        import sys
        from pathlib import Path

        command = Path(sys.argv[0]).name
        args = sys.argv[1:]
        if command in ("python", "python3") and args[:1] == ["-m"]:
            command, *args = args[1:]
        if command == "venv":
            scripts = Path(args[-1]) / "bin"
            scripts.mkdir(parents=True)
            (scripts / "activate").touch()
            for name in ("python", "python3", "pip", "pytest"):
                (scripts / name).symlink_to(Path(sys.argv[0]).resolve())
        elif command == "pip" and args[:1] == ["install"]:
            with open("installs.jsonl", "a") as log:
                print(json.dumps([sys.argv[0], args[1:]]), file=log)
        elif command == "pytest":
            os.execv(sys.executable, [sys.executable, "-m", "pytest", *args])
        else:
            sys.exit(f"Unexpected checkout command: {sys.argv}")
    """)
    for name in ("python", "pip", "pytest"):
        (tools / name).symlink_to(tools / "python3")

    # Even quiet runs emit a report for each executed test, including duplicates.
    (tmp_path / "conftest.py").write_text(textwrap.dedent("""\
        def pytest_runtest_logreport(report):
            if report.when == "call":
                with open("outcomes", "a") as log:
                    print(report.nodeid.split("::")[-1], report.outcome, file=log)
    """))
    return tmp_path


def _make():
    executable = shutil.which("make") or shutil.which("gmake")
    if executable is None:
        pytest.skip("Neither make nor gmake is available on PATH")
    return executable


def _run(checkout, *command):
    return subprocess.run(
        command, cwd=checkout, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={
            "HOME": str(checkout),
            "PATH": str(checkout / "bin") + os.pathsep + os.environ.get("PATH", ""),
            "PIP_NO_INDEX": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
    )


def test_launcher_handles_spaces_in_interpreter_path(tmp_path, monkeypatch):
    interpreter = tmp_path / "python with spaces"
    interpreter.symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(interpreter))
    tool = tmp_path / "sample tool"
    _executable(tool, """\
        import json
        import sys
        print(json.dumps(sys.argv))
    """)
    result = _run(tmp_path, tool, "two words")
    assert result.returncode == 0, result.stdout
    assert json.loads(result.stdout) == [str(tool), "two words"]


def _installed(checkout, *targets):
    assert not (checkout / ".venv").exists()
    result = _run(checkout, _make(), *targets)
    assert result.returncode == 0, result.stdout
    log = checkout / "installs.jsonl"
    assert log.is_file(), result.stdout
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--editable", action="append", default=[])
    parser.add_argument("packages", nargs="*")
    editable = []
    packages = []
    for line in log.read_text().splitlines():
        installer, arguments = json.loads(line)
        # Both shims point to the same file, so compare their containing directories.
        bin_dir = (checkout / installer).parent
        assert bin_dir.samefile(checkout / ".venv" / "bin"), f"Installer outside .venv: {installer}"
        args = parser.parse_args(arguments)
        editable.extend(args.editable)
        packages.extend(args.packages)
    assert any(item == "." or item.startswith(".[") for item in editable), log.read_text()
    return _requirements(*editable, *packages)


@pytest.mark.parametrize("targets", [(), ("install",)], ids=["default", "install"])
def test_fresh_editable_install_includes_planner_and_async_tests(checkout, targets):
    selected = _installed(checkout, *targets)
    assert Requirement("anthropic>=0.40") in selected
    assert "pytest-asyncio" in _names(selected)


def test_dev_editable_install_includes_ci_dependencies(checkout):
    assert {
        "pytest-asyncio", "anthropic", "openai", "google-genai", "mcp", "httpx",
        "tree-sitter", "tree-sitter-python", "tree-sitter-javascript", "tree-sitter-typescript",
    } <= _names(_installed(checkout, "dev"))


def _sample(checkout, filename, **cases):
    path = checkout / filename
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(
        f"def test_{name}():\n    assert {passes}\n\n" for name, passes in cases.items()
    ))


def _command(target):
    if target == "pytest":
        return (sys.executable, "-m", "pytest")
    return (_make(), target)


def _assert_suite(checkout, command, *, passed=(), failed=()):
    result = _run(checkout, *command)
    if failed:
        assert result.returncode != 0, result.stdout
    else:
        assert result.returncode == 0, result.stdout
    outcomes = checkout / "outcomes"
    assert outcomes.is_file(), result.stdout
    expected = [f"test_{name} passed" for name in passed]
    expected.extend(f"test_{name} failed" for name in failed)
    assert sorted(outcomes.read_text().splitlines()) == sorted(expected), result.stdout
    if failed:
        for name in failed:
            assert f"test_{name}" in result.stdout, result.stdout
        if passed:
            assert f"{len(passed)} passed" in result.stdout, result.stdout


@pytest.mark.parametrize("target", ["pytest", "test", "test-quick"])
def test_only_quick_stops_at_the_first_failure(checkout, target):
    _sample(checkout, "tests/test_branch.py", ash=False, bud=True, cone=False)
    if target == "test-quick":
        _assert_suite(checkout, _command(target), failed=["ash"])
    else:
        _assert_suite(checkout, _command(target), passed=["bud"], failed=["ash", "cone"])


@pytest.mark.parametrize("target", ["pytest", "test", "test-quick"])
def test_both_directories_run_once(checkout, target):
    _sample(checkout, "tests/test_acorn.py", acorn=True)
    _sample(checkout, "checks/leaf_test.py", leaf=True)
    _assert_suite(checkout, _command(target), passed=["acorn", "leaf"])


@pytest.mark.parametrize("target", ["test", "test-quick"])
def test_make_with_only_checks(checkout, target):
    _sample(checkout, "checks/birch_test.py", red=False, blue=False)
    failures = ["red"] if target == "test-quick" else ["red", "blue"]
    _assert_suite(checkout, _command(target), failed=failures)


@pytest.mark.parametrize("source", ["CI", "Quick Reference", "Release Checklist"])
def test_full_suite_commands_run_both_directories_to_completion(checkout, source):
    if source == "CI":
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        steps = workflow["jobs"]["test"]["steps"]
        command, = [step["run"] for step in steps if step.get("name") == "Run tests"]
    else:
        docs = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
        section = docs.split(f"## {source}\n")[1].split("\n## ")[0]
        command, = re.findall(r"(?:^|`)((?:python3? -m )?pytest\b[^`\n]*)", section, re.M)

    _sample(checkout, "tests/test_seed.py", seed=True)
    _sample(checkout, "checks/needle_test.py", spruce=False, fir=False)
    args = shlex.split(command, comments=True)
    assert args[0] in ("python", "python3", "pytest")
    _assert_suite(checkout, args, passed=["seed"], failed=["spruce", "fir"])


@pytest.mark.parametrize("target", ["", "dev", "test", "test-quick"], ids=[
    "default", "dev", "test", "test-quick",
])
def test_make_wrapper_can_forward_through_inherited_path(checkout, monkeypatch, target):
    real_make = shutil.which("gmake") or _make()
    wrapper = checkout / "wrapper"
    inherited = checkout / "inherited"
    _executable(wrapper / "make", """\
        import os
        import sys
        from pathlib import Path
        Path("wrapped").touch()
        os.execvp("gmake", ["gmake", *sys.argv[1:]])
    """)
    _executable(inherited / "gmake", f"""\
        import os
        import sys
        from pathlib import Path
        Path("forwarded").write_text(" ".join(sys.argv[1:]))
        os.execv({real_make!r}, [{real_make!r}, *sys.argv[1:]])
    """)
    monkeypatch.setenv("PATH", str(inherited), prepend=os.pathsep)
    monkeypatch.setenv("PATH", str(wrapper), prepend=os.pathsep)

    _sample(checkout, "tests/test_alder.py", alder=True)
    if target == "":
        assert "anthropic" in _names(_installed(checkout))
    elif target == "dev":
        assert "openai" in _names(_installed(checkout, target))
    else:
        _assert_suite(checkout, _command(target), passed=["alder"])
    assert (checkout / "wrapped").is_file()
    assert (checkout / "forwarded").read_text() == target
