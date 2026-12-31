"""Run the generated Python verification step against unpackaged Pact projects."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from pact.adopt import generate_smoke_tests
from pact.ci import generate_ci_workflow, generate_python_workflow
from pact.schemas_testgen import CodebaseAnalysis, ExtractedFunction, SourceFile


def _run_verification(project: Path) -> subprocess.CompletedProcess[str]:
    generate_ci_workflow(project)
    return _run_workflow(project)


def _run_workflow(project: Path) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load((project / ".github/workflows/pact-verify.yml").read_text())
    return _run_step(project, workflow)


def _run_step(project: Path, workflow: dict) -> subprocess.CompletedProcess[str]:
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


def test_root_modules_keep_precedence_outside_the_component(tmp_path):
    (tmp_path / "measure.py").write_text("def size(): return 2\n")
    _write_module(tmp_path / "src/measure.py", 8)
    _write_module(tmp_path / "src/wren/measure.py", 4)
    _write_test(tmp_path / "tests/test_overview.py", "measure.size() == 2", "import measure")
    _write_test(tmp_path / "tests/wren/contract_test.py", "measure.size() == 4", "import measure")
    _write_test(tmp_path / "tests/rook/contract_test.py", "measure.size() == 2", "import measure")
    _assert_passes_once(tmp_path)


@pytest.mark.parametrize("component", ["flock::wing", "flock[0]"])
def test_component_names_are_literal_directories(tmp_path, component):
    _write_module(tmp_path / "src" / component / "helper.py", 4)
    _write_test(
        tmp_path / "tests" / component / "contract_test.py",
        "helper.size() == 4", "import helper",
    )
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    _assert_passes_once(tmp_path)


@pytest.mark.parametrize("directory", ["notes[0]", "notes::draft/checks"])
def test_literal_ordinary_directories_keep_suite_imports(tmp_path, directory):
    (tmp_path / "measure.py").write_text("def size(): return 2\n")
    _write_module(tmp_path / "src" / directory / "measure.py", 8)
    _write_test(
        tmp_path / "tests" / directory / "test_local.py",
        "measure.size() == 2", "import measure",
    )
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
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
    (
        "tests/conftest.py",
        "import pytest\n\n@pytest.hookimpl(tryfirst=True)\n"
        "def pytest_ignore_collect(collection_path):\n"
        "    return collection_path.name == 'rook'\n",
    ),
    (
        "tests/conftest.py",
        "import pytest\n\n@pytest.hookimpl(wrapper=True)\n"
        "def pytest_ignore_collect(collection_path):\n"
        "    yield\n"
        "    return collection_path.name == 'rook'\n",
    ),
], ids=["norecursedirs", "collect_ignore", "pytest_ignore_collect", "priority_hook", "wrapper"])
def test_recursive_discovery_respects_excluded_components(tmp_path, path, config):
    _write_birds(tmp_path, rook_size=5)
    _write_test(tmp_path / "tests/test_overview.py", "True")
    (tmp_path / path).write_text(config)

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert not (tmp_path / "tests/rook/contract_test.runs").exists()
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/test_overview.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("component", ["build", "dist", "venv", "wren"])
def test_discovered_contract_failure_is_not_hidden_by_smoke_tests(tmp_path, component):
    source = f"src/{component}/{component}.py"
    _write_module(tmp_path / source, 4)
    contract = tmp_path / "tests" / component / "contract_test.py"
    _write_test(contract, "size() == 5", f"from src.{component}.{component} import size")
    analysis = CodebaseAnalysis(
        root_path=str(tmp_path),
        source_files=[SourceFile(path=source, functions=[ExtractedFunction(name="size")])],
    )
    smoke = tmp_path / "tests/smoke"
    smoke.mkdir()
    for filename, code in generate_smoke_tests(analysis).items():
        (smoke / filename).write_text(code)

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    assert "2 passed" in result.stdout
    assert "1 failed" in result.stdout
    assert "ERROR collecting" not in result.stdout
    assert contract.with_suffix(".runs").read_text() == "start\n"


def test_nested_discovered_test_directory_keeps_its_explicit_target(tmp_path):
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    _write_test(tmp_path / "tests/pack/dist/test_lantern.py", "False")

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (tmp_path / "tests/pack/dist/test_lantern.runs").read_text() == "start\n"
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"


def test_ordinary_targets_keep_the_order_of_relative_path_strings(tmp_path):
    _write_test(tmp_path / "tests/pack-a/test_left.py", "True")
    _write_test(tmp_path / "tests/pack/leaf/test_right.py", "True")

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    left = result.stdout.index("test_left.py::test_size")
    right = result.stdout.index("test_right.py::test_size")
    assert left < right


@pytest.mark.parametrize("component", ["wren", "flock::wing"])
@pytest.mark.parametrize("hook", [
    "def pytest_ignore_collect(collection_path):\n"
    "    assert collection_path.name != {component!r}\n",
    "import pytest\n\n@pytest.hookimpl(wrapper=True)\n"
    "def pytest_ignore_collect(collection_path):\n"
    "    ignored = yield\n"
    "    return ignored or collection_path.name == {component!r}\n",
], ids=["ignore", "wrapper"])
def test_explicit_target_is_not_rechecked_by_recursive_ignore_hook(tmp_path, hook, component):
    contract = tmp_path / "tests" / component / "contract_test.py"
    _write_test(contract, "True")
    (tmp_path / "tests/conftest.py").write_text(hook.format(component=component))

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert contract.with_suffix(".runs").read_text() == "start\npass\n"


def test_root_discovery_keeps_default_pytest_exclusions(tmp_path):
    _write_test(tmp_path / "tests/test_overview.py", "True")
    _write_test(tmp_path / "tests/build/contract_test.py", "False")

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert not (tmp_path / "tests/build/contract_test.runs").exists()
    assert (tmp_path / "tests/test_overview.runs").read_text() == "start\npass\n"


def test_explicit_discovery_does_not_follow_unselected_directory_links(tmp_path):
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    _write_test(tmp_path / "linked/contract_test.py", "False")
    (tmp_path / "tests/rook").symlink_to(tmp_path / "linked", target_is_directory=True)

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert not (tmp_path / "linked/contract_test.runs").exists()
    assert (tmp_path / "tests/smoke/test_local.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("targets", [["tests/"], ["tests"], [""], [], ["tests/", "tests/build"]])
def test_caller_selected_root_respects_recursive_discovery(tmp_path, targets):
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    _write_test(tmp_path / "tests/build/contract_test.py", "False")
    _write_test(tmp_path / "other/test_outside.py", "False")
    (tmp_path / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n")

    result = _run_step(tmp_path, generate_python_workflow(tmp_path, targets))
    assert result.returncode == 0, result.stdout
    assert not (tmp_path / "tests/build/contract_test.runs").exists()
    assert not (tmp_path / "other/test_outside.runs").exists()
    assert (tmp_path / "tests/smoke/test_local.runs").read_text() == "start\npass\n"


def test_overlapping_component_targets_run_nested_tests_once(tmp_path):
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    _write_test(tmp_path / "tests/wren/checks/test_extra.py", "True")
    workflow = generate_python_workflow(tmp_path, ["tests/wren", "tests/wren/checks"])

    result = _run_step(tmp_path, workflow)
    assert result.returncode == 0, result.stdout
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/wren/checks/test_extra.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("component", ["wren", "flock::wing"])
def test_missing_explicit_target_stops_before_running_components(tmp_path, component):
    contract = tmp_path / "tests" / component / "contract_test.py"
    _write_test(contract, "True")
    workflow = generate_python_workflow(tmp_path, [f"tests/{component}", "tests/missing"])

    result = _run_step(tmp_path, workflow)
    assert result.returncode == 4, result.stdout
    assert not contract.with_suffix(".runs").exists()


@pytest.mark.parametrize("with_components", [False, True])
def test_addopts_target_runs_once_for_the_whole_suite(tmp_path, with_components):
    if with_components:
        _write_birds(tmp_path)
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    _write_test(tmp_path / "extra/test_more.py", "False")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = extra\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (tmp_path / "extra/test_more.runs").read_text() == "start\n"
    assert (tmp_path / "tests/smoke/test_local.runs").read_text() == "start\npass\n"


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


@pytest.mark.parametrize("path", ["build/../report.xml", "report.xml"])
def test_junit_report_uses_pytest_output_path(tmp_path, path):
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    (tmp_path / "pytest.ini").write_text(f"[pytest]\naddopts = --junitxml={path}\n")

    _assert_passes_once(tmp_path)
    cases = list(ET.parse(tmp_path / "report.xml").iter("testcase"))
    assert [case.attrib["name"] for case in cases] == ["test_size"]


def test_junit_output_can_be_a_write_only_sink(tmp_path):
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    (tmp_path / "report.xml").symlink_to(os.devnull)
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --junit-xml=report.xml\n")

    _assert_passes_once(tmp_path)
    assert (tmp_path / "report.xml").is_symlink()


@pytest.mark.parametrize("hook", ["pytest_configure(config)", "pytest_sessionstart(session)"])
def test_junit_does_not_mask_setup_errors(tmp_path, hook):
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --junitxml=report.xml\n")
    (tmp_path / "tests/conftest.py").write_text(
        f"import pytest\n\ndef {hook}:\n    raise pytest.UsageError('invalid suite')\n"
    )

    result = _run_verification(tmp_path)
    assert result.returncode == 4, result.stdout
    assert "invalid suite" in result.stdout
    assert "FileNotFoundError" not in result.stdout
    assert not (tmp_path / "tests/wren/contract_test.runs").exists()


def test_junit_uses_destination_selected_by_suite_configuration(tmp_path):
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    _write_test(tmp_path / "tests/test_overview.py", "True")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --junitxml=original.xml\n")
    (tmp_path / "tests/conftest.py").write_text(
        "def pytest_configure(config):\n    config.option.xmlpath = 'reports/result.xml'\n"
    )

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    report = tmp_path / "reports/result.xml"
    assert str(report) in result.stdout
    assert not (tmp_path / "original.xml").exists()
    assert len(list(ET.parse(report).iter("testcase"))) == 2
