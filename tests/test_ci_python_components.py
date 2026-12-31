"""Run the generated Python verification step against unpackaged Pact projects."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from pact.ci import generate_ci_workflow


def _run_verification(project: Path) -> subprocess.CompletedProcess[str]:
    generate_ci_workflow(project)
    return _run_workflow(project)


def _run_workflow(project: Path) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load((project / ".github/workflows/pact-verify.yml").read_text())
    steps = workflow["jobs"]["verify-contracts"]["steps"]
    step = next(s for s in steps if s.get("name") == "Run contract tests")

    # Use the current interpreter without inheriting PYTHONPATH or pytest options.
    return subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=project,
        env={
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.defpath}",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )


def _write_module(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(f"def size(): return {size}\n")


def _write_test(path: Path, assertion: str, imports: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Record each attempt and its outcome across separate pytest processes.
    path.write_text(
        "from pathlib import Path\n"
        f"{imports}\n\n"
        "def test_size():\n"
        "    with Path(__file__).with_suffix('.runs').open('a') as log:\n"
        "        log.write('start\\n')\n"
        f"        assert {assertion}\n"
        "        log.write('pass\\n')\n"
    )


def _assert_passes_once(project: Path) -> None:
    tests = list((project / "tests").rglob("*.py"))
    result = _run_verification(project)
    assert result.returncode == 0, result.stdout
    for test in tests:
        runs = test.with_suffix(".runs")
        assert runs.is_file(), f"{test} did not run:\n{result.stdout}"
        assert runs.read_text() == "start\npass\n", test


def _write_birds(project: Path, rook_size: int = 4) -> None:
    _write_test(project / "tests/wren/contract_test.py", "len('wren') == 4")
    _write_test(project / "tests/rook/contract_test.py", f"len('rook') == {rook_size}")


def _write_helpers(project: Path) -> None:
    for component, size in (("cord", 3), ("bead", 8)):
        _write_module(project / "src" / component / "helper.py", size)
        _write_test(
            project / "tests" / component / "contract_test.py",
            f"helper.size() == {size}", "import helper",
        )


def test_same_module_and_test_names_in_two_components(tmp_path):
    _write_birds(tmp_path)
    _assert_passes_once(tmp_path)


def test_failing_rook_still_reports_passing_wren(tmp_path):
    _write_birds(tmp_path, rook_size=5)
    result = _run_verification(tmp_path)
    assert result.returncode != 0, result.stdout
    assert "import file mismatch" not in result.stdout
    assert "ERROR collecting" not in result.stdout
    assert "1 passed" in result.stdout
    assert "1 failed" in result.stdout
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/rook/contract_test.runs").read_text() == "start\n"


def test_direct_component_import(tmp_path):
    _write_module(tmp_path / "src/ripple/ripple.py", 6)
    _write_test(
        tmp_path / "tests/ripple/contract_test.py", "ripple.size() == 6", "import ripple",
    )
    _assert_passes_once(tmp_path)


def test_parent_source_directory_is_importable(tmp_path):
    _write_module(tmp_path / "src/cord/helper.py", 7)
    _write_test(
        tmp_path / "tests/cord/contract_test.py", "size() == 7", "from cord.helper import size",
    )
    _assert_passes_once(tmp_path)


def test_each_component_imports_its_own_helper(tmp_path):
    _write_helpers(tmp_path)
    _assert_passes_once(tmp_path)


@pytest.mark.parametrize("write_components", [_write_birds, _write_helpers])
def test_overview_and_both_contracts_run_exactly_once(tmp_path, write_components):
    write_components(tmp_path)
    _write_test(tmp_path / "tests/test_overview.py", "len('overview') == 8")
    _assert_passes_once(tmp_path)


def test_failing_overview_fails_verification(tmp_path):
    _write_birds(tmp_path)
    _write_test(tmp_path / "tests/test_overview.py", "len('overview') == 9")
    result = _run_verification(tmp_path)
    assert result.returncode != 0, result.stdout
    assert "ERROR collecting" not in result.stdout
    assert "1 failed" in result.stdout
    assert (tmp_path / "tests/test_overview.runs").read_text() == "start\n"


def test_component_config_cannot_hide_a_failing_contract(tmp_path):
    _write_birds(tmp_path, rook_size=5)
    _write_test(tmp_path / "tests/test_overview.py", "True")
    (tmp_path / "tests/rook/pytest.ini").write_text("[pytest]\npython_files = test_*.py\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    assert "1 failed" in result.stdout
    assert (tmp_path / "tests/rook/contract_test.runs").read_text() == "start\n"
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("path, config", [
    ("pytest.ini", "[pytest]\nnorecursedirs = rook\n"),
    ("tests/conftest.py", 'collect_ignore = ["rook"]\n'),
    (
        "tests/conftest.py",
        "def pytest_ignore_collect(collection_path):\n"
        "    return collection_path.name == 'rook'\n",
    ),
], ids=["norecursedirs", "collect_ignore", "pytest_ignore_collect"])
def test_recursive_discovery_respects_excluded_components(tmp_path, path, config):
    _write_birds(tmp_path, rook_size=5)
    _write_test(tmp_path / "tests/test_overview.py", "True")
    (tmp_path / path).write_text(config)

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert not (tmp_path / "tests/rook/contract_test.runs").exists()
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/test_overview.runs").read_text() == "start\npass\n"


def test_generated_workflow_discovers_renamed_components(tmp_path):
    _write_helpers(tmp_path)
    generate_ci_workflow(tmp_path)
    for folder in ("src", "tests"):
        (tmp_path / folder / "cord").rename(tmp_path / folder / "reed")
    _write_test(
        tmp_path / "tests/test_overview.py", "size() == 3", "from reed.helper import size",
    )

    result = _run_workflow(tmp_path)
    assert result.returncode == 0, result.stdout
    assert (tmp_path / "tests/reed/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/bead/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/test_overview.runs").read_text() == "start\npass\n"


def test_junit_reports_keep_earlier_failures(tmp_path):
    _write_birds(tmp_path, rook_size=5)
    _write_test(tmp_path / "tests/test_overview.py", "True")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --junitxml=reports/tests.xml\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    cases = [
        case
        for report in (tmp_path / "reports").glob("*.xml")
        for case in ET.parse(report).iter("testcase")
    ]
    assert len(cases) == 3, result.stdout
    assert sorted(case.attrib["classname"] for case in cases) == [
        "tests.rook.contract_test", "tests.test_overview", "tests.wren.contract_test",
    ]
    failures = [case for case in cases if case.find("failure") is not None]
    assert [case.attrib["classname"] for case in failures] == ["tests.rook.contract_test"]
