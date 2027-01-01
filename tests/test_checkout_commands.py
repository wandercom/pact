"""Exercise the checkout commands offline with recording installers and real pytest."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


_ROOT = Path(__file__).resolve().parents[1]
_DOCUMENTED_SUITES = ["Quick Reference", "Release Checklist"]
_SUITES = ["CI", *_DOCUMENTED_SUITES]


def _script(path: Path, body: str):
    path.write_text(f"#!/bin/sh\nset -eu\n{body}\n")
    path.chmod(0o755)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    for name in ("Makefile", "pyproject.toml"):
        shutil.copyfile(_ROOT / name, root / name)

    # Start without a venv. Only pytest is delegated to the real interpreter.
    tools = tmp_path / "bin"
    tools.mkdir()
    python = shlex.quote(sys.executable)
    _script(tools / "pip", r"""
[ "$1" = install ]
shift
printf '%s\000' "$@" >> pip.args
""")
    _script(tools / "pytest", f'exec {python} -m pytest "$@"')
    _script(tools / "python3", f"""
case "$1 $2" in
    "-m venv")
        mkdir -p "$3/bin"
        touch "$3/bin/activate"
        for name in python python3 pip pytest; do
            ln -s "$(dirname "$0")/$name" "$3/bin/$name"
        done
        ;;
    "-m pip") shift 2; exec pip "$@" ;;
    "-m pytest") exec {python} "$@" ;;
    *) exit 2 ;;
esac
""")
    (tools / "python").symlink_to("python3")
    return root


def _run(checkout: Path, *command: str) -> subprocess.CompletedProcess[str]:
    tools = str(checkout.parent / "bin")
    return subprocess.run(
        command, cwd=checkout, capture_output=True, text=True,
        env={
            "PATH": tools + os.pathsep + os.environ.get("PATH", os.defpath),
            "HOME": str(checkout),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "-p no:cacheprovider",
            "PIP_NO_INDEX": "1",
        },
    )


def _requirements(checkout: Path, *selections: str) -> set[Requirement]:
    """Expand just the extras requested from this checkout, plus direct requirements."""
    project = tomllib.loads((checkout / "pyproject.toml").read_text())["project"]
    pending = [*project["dependencies"], *selections]
    selected: set[Requirement] = set()
    while pending:
        spec = pending.pop()
        if spec.startswith("."):
            spec = project["name"] + spec[1:]
        requirement = Requirement(spec)
        if requirement in selected:
            continue
        selected.add(requirement)
        if canonicalize_name(requirement.name) == canonicalize_name(project["name"]):
            for extra in requirement.extras:
                assert extra in project["optional-dependencies"], f"Missing extra: {extra}"
                pending.extend(project["optional-dependencies"][extra])
    return selected


def _install(checkout: Path, *targets: str) -> set[Requirement]:
    result = _run(checkout, "make", *targets)
    assert result.returncode == 0, result.stdout + result.stderr
    args = (checkout / "pip.args").read_text().removesuffix("\0").split("\0")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-e", "--editable", action="append", default=[])
    options, direct = parser.parse_known_args(args)
    assert any(item.partition("[")[0] == "." for item in options.editable), args
    return _requirements(checkout, *options.editable, *direct)


def _names(requirements: set[Requirement]) -> set[str]:
    return {canonicalize_name(req.name) for req in requirements}


@pytest.mark.parametrize("targets", [(), ("install",)], ids=["default", "install"])
def test_fern_editable_install_supports_default_planner_and_async_tests(checkout, targets):
    selected = _install(checkout, *targets)
    assert Requirement("anthropic>=0.40") in selected
    assert "pytest-asyncio" in _names(selected)


def test_mint_cli_extra_supplies_anthropic(checkout):
    assert Requirement("anthropic>=0.40") in _requirements(checkout, ".[cli]")


@pytest.mark.parametrize("provider", ["anthropic", "openai", "google-genai"])
def test_mint_plain_install_keeps_providers_optional(checkout, provider):
    assert provider not in _names(_requirements(checkout))


def test_reed_dev_installs_ci_dependencies(checkout):
    selected = _install(checkout, "dev")
    assert {
        "pytest-asyncio", "anthropic", "openai", "google-genai", "mcp", "httpx",
        "tree-sitter", "tree-sitter-python", "tree-sitter-javascript", "tree-sitter-typescript",
    } <= _names(selected)


def _cases(checkout: Path, filename: str, **cases: bool):
    # Record execution inside each test body, independent of pytest's verbosity.
    path = checkout / filename
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(
        f"def {name}():\n"
        "    with open('ran', 'a') as log:\n"
        f"        print({name!r}, file=log)\n"
        f"    assert {passes}\n\n"
        for name, passes in cases.items()
    ))


def _suite_command(source: str) -> list[str]:
    if source == "CI":
        workflow = yaml.safe_load((_ROOT / ".github/workflows/ci.yml").read_text())
        steps = workflow["jobs"]["test"]["steps"]
        lines = [line for step in steps for line in step.get("run", "").splitlines()]
    elif source in _DOCUMENTED_SUITES:
        doc = (_ROOT / "CLAUDE.md").read_text()
        section = doc.split(f"## {source}\n", 1)[1].split("\n## ", 1)[0]
        lines = section.replace("`", "\n").splitlines()
    else:
        lines = [source]
    for line in lines:
        if re.match(r"^\s*((python3? -m )?pytest|make test)(\s|$)", line):
            return shlex.split(line, comments=True)
    pytest.fail(f"No full test command found in {source}")


def _run_cases(
    checkout: Path, *command: str, failure_report: tuple[str, ...] = (),
) -> list[str]:
    result = _run(checkout, *command)
    output = result.stdout + result.stderr
    if failure_report:
        assert result.returncode != 0, output
        for fragment in failure_report:
            assert fragment in output, output
    else:
        assert result.returncode == 0, output
    assert (checkout / "ran").is_file(), output
    return (checkout / "ran").read_text().splitlines()


@pytest.mark.parametrize("source", ["pytest", "make test", *_SUITES])
def test_elm_full_suite_continues_after_failure(checkout, source):
    _cases(checkout, "tests/test_elm.py", test_ash=False, test_bud=True, test_cone=False)
    ran = _run_cases(checkout, *_suite_command(source), failure_report=("2 failed", "1 passed"))
    assert ran == ["test_ash", "test_bud", "test_cone"]


def test_elm_quick_stops_at_ash(checkout):
    _cases(checkout, "tests/test_elm.py", test_ash=False, test_bud=True, test_cone=False)
    ran = _run_cases(
        checkout, "make", "test-quick", failure_report=("FAILED tests/test_elm.py::test_ash",),
    )
    assert ran == ["test_ash"]


@pytest.mark.parametrize("source", ["pytest", "make test", "make test-quick"])
def test_oak_both_directories_run_once(checkout, source):
    _cases(checkout, "tests/test_acorn.py", test_acorn=True)
    _cases(checkout, "checks/leaf_test.py", test_leaf=True)
    assert sorted(_run_cases(checkout, *source.split())) == ["test_acorn", "test_leaf"]


def test_birch_quick_reports_first_failure_with_only_checks(checkout):
    _cases(checkout, "checks/birch_test.py", test_red=False, test_blue=False)
    ran = _run_cases(
        checkout, "make", "test-quick", failure_report=("FAILED checks/birch_test.py::test_red",),
    )
    assert ran == ["test_red"]


@pytest.mark.parametrize("source", _SUITES)
def test_pine_full_suite_reports_failure_from_checks(checkout, source):
    _cases(checkout, "tests/test_seed.py", test_seed=True)
    _cases(checkout, "checks/needle_test.py", test_needle=False)
    ran = _run_cases(checkout, *_suite_command(source), failure_report=("1 failed", "1 passed"))
    assert sorted(ran) == ["test_needle", "test_seed"]


@pytest.mark.parametrize("target", [pytest.param("", id="default"), "dev", "test", "test-quick"])
def test_alder_make_wrapper_finds_inherited_helper(checkout, monkeypatch, target):
    real_make = shutil.which("gmake") or shutil.which("make")
    assert real_make is not None
    helpers = checkout.parent / "helpers"
    helpers.mkdir()
    _script(checkout.parent / "bin/make", 'exec gmake "$@"')
    _script(helpers / "gmake", f"""
echo "$*" >> forwarded
exec {shlex.quote(real_make)} "$@"
""")
    monkeypatch.setenv("PATH", str(helpers), prepend=os.pathsep)
    _cases(checkout, "tests/test_alder.py", test_alder=True)
    if target in ("test", "test-quick"):
        assert _run_cases(checkout, "make", target) == ["test_alder"]
    elif target == "dev":
        assert "openai" in _names(_install(checkout, target))
    else:
        assert "anthropic" in _names(_install(checkout))
    assert (checkout / "forwarded").read_text().splitlines() == [target]
