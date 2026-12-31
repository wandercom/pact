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


@pytest.mark.parametrize("path", ["tests/test_overview.py", "tests/wren/contract_test.py"])
def test_project_root_stays_importable_after_chdir(tmp_path, path):
    (tmp_path / "measure.py").write_text("def size(): return 2\n")
    test = tmp_path / path
    test.parent.mkdir(parents=True)
    test.write_text(
        "def test_size(monkeypatch, tmp_path):\n"
        "    monkeypatch.chdir(tmp_path)\n"
        "    import measure\n"
        "    assert measure.size() == 2\n"
    )

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert result.stdout.count("::test_size PASSED") == 1, result.stdout


@pytest.mark.parametrize("with_overview", [False, True])
def test_configured_pythonpath_stays_ahead_of_component_sources(tmp_path, with_overview):
    _write_module(tmp_path / "vendor/measure.py", 2)
    _write_module(tmp_path / "src/wren/measure.py", 4)
    _write_test(tmp_path / "tests/wren/contract_test.py", "measure.size() == 2", "import measure")
    if with_overview:
        _write_test(tmp_path / "tests/test_overview.py", "True")
    (tmp_path / "pytest.ini").write_text("[pytest]\npythonpath = vendor\n")

    _assert_passes_once(tmp_path)


@pytest.mark.parametrize("directory", ["tests", "tests/wren"])
def test_conftest_preserves_configured_imports_and_module_state(tmp_path, directory):
    _write_module(tmp_path / "vendor/measure.py", 2)
    _write_module(tmp_path / "src/wren/measure.py", 4)
    test = tmp_path / "tests/wren/contract_test.py"
    _write_test(test, "measure.size() == 2 and measure.ready", "import measure")
    (tmp_path / "pytest.ini").write_text("[pytest]\npythonpath = vendor\n")
    (tmp_path / directory / "conftest.py").write_text("import measure\nmeasure.ready = True\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert test.with_suffix(".runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("pythonpath, module, filename", [
    ("src/wren vendor", "measure", "measure.py"),
    ("src/wren src/wren", "measure", "measure.py"),
    ("src", "wren", "__init__.py"),
])
def test_shared_source_imports_keep_component_setup(tmp_path, pythonpath, module, filename):
    _write_module(tmp_path / "src/wren" / filename, 4)
    _write_module(tmp_path / "vendor/measure.py", 2)
    (tmp_path / "pytest.ini").write_text(f"[pytest]\npythonpath = {pythonpath}\n")
    imports = f"import {module} as shared"
    paths = ["tests/smoke/test_local.py", "tests/wren/contract_test.py"]
    for path in paths:
        _write_test(tmp_path / path, "shared.size() == 4 and shared.ready", imports)
    (tmp_path / "tests/wren/conftest.py").write_text(f"{imports}\nshared.ready = True\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    for path in paths:
        assert (tmp_path / path).with_suffix(".runs").read_text() == "start\npass\n"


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


@pytest.mark.parametrize("filename", ["overview_test.py", "test_overview.py"])
def test_adding_a_component_keeps_the_original_failing_test(tmp_path, filename):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / filename).write_text("def test_overview(): assert False\n")
    generate_ci_workflow(tmp_path)
    (tests / "wren").mkdir()
    (tests / "wren/contract_test.py").write_text("def test_size(): assert True\n")

    result = _run_workflow(tmp_path)
    assert result.returncode == 1, result.stdout
    assert result.stdout.count("::test_overview FAILED") == 1, result.stdout
    assert result.stdout.count("::test_size PASSED") == 1, result.stdout


def test_adding_a_component_keeps_custom_file_patterns(tmp_path):
    _write_test(tmp_path / "tests/Case01.py", "False")
    (tmp_path / "pytest.ini").write_text("[pytest]\npython_files = Case*.py *_test.py\n")
    generate_ci_workflow(tmp_path)
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")

    result = _run_workflow(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (tmp_path / "tests/Case01.runs").read_text() == "start\n"
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"


def test_renamed_file_keeps_its_directory_in_the_suite(tmp_path):
    original = tmp_path / "tests/docs/test_overview.py"
    _write_test(original, "False")
    generate_ci_workflow(tmp_path)
    original.rename(original.with_name("overview_test.py"))
    _write_test(tmp_path / "tests/docs/nested/test_new.py", "True")

    result = _run_workflow(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (tmp_path / "tests/docs/overview_test.runs").read_text() == "start\n"
    assert (tmp_path / "tests/docs/nested/test_new.runs").read_text() == "start\npass\n"


def test_component_config_cannot_hide_a_failing_contract(tmp_path):
    _write_birds(tmp_path, rook_size=5)
    _write_test(tmp_path / "tests/test_overview.py", "True")
    (tmp_path / "tests/rook/pytest.ini").write_text("[pytest]\npython_files = test_*.py\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    assert "1 failed" in result.stdout
    assert (tmp_path / "tests/rook/contract_test.runs").read_text() == "start\n"
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("path", ["smoke/test_local.py", "wren/contract_test.py"])
def test_single_target_keeps_its_pytest_configuration(tmp_path, path):
    test = tmp_path / "tests" / path
    _write_test(test, "True")
    _write_test(test.parent / "check_size.py", "False")
    (test.parent / "pytest.ini").write_text("[pytest]\npython_files = *.py\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (test.parent / "check_size.runs").read_text() == "start\n"
    assert test.with_suffix(".runs").read_text() == "start\npass\n"


def test_config_selected_from_multiple_targets_applies_to_the_whole_suite(tmp_path):
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    _write_test(tmp_path / "tests/wren/check_size.py", "False")
    (tmp_path / "tests/smoke/pytest.ini").write_text("[pytest]\npython_files = *.py\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (tmp_path / "tests/wren/check_size.runs").read_text() == "start\n"
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/smoke/test_local.runs").read_text() == "start\npass\n"


def test_component_outside_config_root_keeps_its_pytest_node_id(tmp_path):
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    _write_test(tmp_path / "tests/wren/contract_test.py", "False")
    (tmp_path / "tests/smoke/pytest.ini").write_text(
        "[pytest]\naddopts = --deselect=contract_test.py::test_size\n"
    )

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert "1 deselected" in result.stdout
    assert not (tmp_path / "tests/wren/contract_test.runs").exists()
    assert (tmp_path / "tests/smoke/test_local.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("with_other_target", [False, True])
@pytest.mark.parametrize("path", ["smoke/test_local.py", "wren/contract_test.py"])
def test_target_conftest_can_define_a_suite_option(tmp_path, path, with_other_target):
    test = tmp_path / "tests" / path
    _write_test(test, "True")
    other = "rook/contract_test.py" if path.startswith("smoke/") else "smoke/test_local.py"
    if with_other_target:
        _write_test(tmp_path / "tests" / other, "True")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --use-stub\n")
    (test.parent / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--use-stub', action='store_true')\n"
    )

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert test.with_suffix(".runs").read_text() == "start\npass\n"
    if with_other_target:
        assert (tmp_path / "tests" / other).with_suffix(".runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("with_option", [False, True])
def test_component_conftests_import_their_own_helpers(tmp_path, with_option):
    _write_helpers(tmp_path)
    if with_option:
        (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --use-stub\n")
        (tmp_path / "tests/conftest.py").write_text(
            "def pytest_addoption(parser):\n"
            "    parser.addoption('--use-stub', action='store_true')\n"
        )
    for component, size in (("cord", 3), ("bead", 8)):
        (tmp_path / "tests" / component / "conftest.py").write_text(
            f"import helper\nassert helper.size() == {size}\n"
        )

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    for component in ("cord", "bead"):
        assert (tmp_path / "tests" / component / "contract_test.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("directory", ["tests", "tests/smoke"])
def test_suite_conftest_and_component_keep_separate_imports(tmp_path, directory):
    (tmp_path / "helper.py").write_text("def size(): return 2\n")
    _write_module(tmp_path / "src/wren/helper.py", 4)
    _write_test(tmp_path / "tests/smoke/test_local.py", "helper.size() == 2", "import helper")
    _write_test(tmp_path / "tests/wren/contract_test.py", "helper.size() == 4", "import helper")
    (tmp_path / directory / "conftest.py").write_text("import helper\nassert helper.size() == 2\n")
    (tmp_path / "tests/wren/conftest.py").write_text("import helper\nassert helper.size() == 4\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert (tmp_path / "tests/smoke/test_local.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"


def test_test_prefixed_component_conftest_has_its_source(tmp_path):
    _write_module(tmp_path / "src/test_wren/helper.py", 4)
    test = tmp_path / "tests/test_wren/contract_test.py"
    _write_test(test, "helper.size() == 4", "import helper")
    (test.parent / "conftest.py").write_text("import helper\nassert helper.size() == 4\n")

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    assert test.with_suffix(".runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("with_source", [False, True])
def test_explicit_component_setup_error_stops_the_suite(tmp_path, with_source):
    if with_source:
        _write_module(tmp_path / "src/wren/wren.py", 4)
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    (tmp_path / "tests/wren/conftest.py").write_text(
        "import pytest\n\ndef pytest_sessionstart(session):\n"
        "    raise pytest.UsageError('invalid component')\n"
    )

    result = _run_verification(tmp_path)
    assert result.returncode == 4, result.stdout
    assert "invalid component" in result.stdout
    assert not (tmp_path / "tests/wren/contract_test.runs").exists()
    assert not (tmp_path / "tests/smoke/test_local.runs").exists()


@pytest.mark.parametrize("with_source", [False, True])
def test_explicit_component_can_configure_the_suite_report(tmp_path, with_source):
    if with_source:
        _write_module(tmp_path / "src/wren/wren.py", 4)
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    (tmp_path / "tests/wren/conftest.py").write_text(
        "def pytest_configure(config):\n    config.option.xmlpath = 'report.xml'\n"
    )

    result = _run_verification(tmp_path)
    assert result.returncode == 0, result.stdout
    cases = ET.parse(tmp_path / "report.xml").iter("testcase")
    assert sorted(case.attrib["classname"] for case in cases) == [
        "tests.smoke.test_local", "tests.wren.contract_test",
    ]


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


def test_renaming_root_test_keeps_recursive_exclusions(tmp_path):
    original = tmp_path / "tests/test_overview.py"
    _write_test(original, "True")
    _write_test(tmp_path / "tests/build/contract_test.py", "False")
    generate_ci_workflow(tmp_path)
    original.rename(original.with_name("overview_test.py"))

    result = _run_workflow(tmp_path)
    assert result.returncode == 0, result.stdout
    assert not (tmp_path / "tests/build/contract_test.runs").exists()
    assert (tmp_path / "tests/overview_test.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("path", ["build/contract_test.py", "pack/dist/test_local.py"])
def test_new_root_test_does_not_hide_an_explicit_target(tmp_path, path):
    test = tmp_path / "tests" / path
    _write_test(test, "False")
    generate_ci_workflow(tmp_path)
    _write_test(tmp_path / "tests/test_overview.py", "True")

    result = _run_workflow(tmp_path)
    assert result.returncode == 1, result.stdout
    assert test.with_suffix(".runs").read_text() == "start\n"
    assert (tmp_path / "tests/test_overview.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("with_hook", [False, True])
def test_new_contract_does_not_hide_an_explicit_nested_target(tmp_path, with_hook):
    _write_test(tmp_path / "tests/wren/dist/test_nested.py", "False")
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    if with_hook:
        (tmp_path / "tests/wren/conftest.py").write_text(
            "import pytest\n\n@pytest.hookimpl(wrapper=True)\n"
            "def pytest_ignore_collect(collection_path):\n"
            "    yield\n"
            "    return collection_path.name == 'dist'\n"
        )
    generate_ci_workflow(tmp_path)
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")

    result = _run_workflow(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (tmp_path / "tests/wren/dist/test_nested.runs").read_text() == "start\n"
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/smoke/test_local.runs").read_text() == "start\npass\n"


@pytest.mark.parametrize("priority", ["", "import pytest\n@pytest.hookimpl(tryfirst=True)\n"])
def test_new_parent_does_not_recheck_explicit_target_with_ignore_hook(tmp_path, priority):
    _write_test(tmp_path / "tests/wren/contract_test.py", "True")
    (tmp_path / "tests/conftest.py").write_text(
        f"{priority}"
        "def pytest_ignore_collect(collection_path):\n"
        "    assert collection_path.name != 'wren'\n"
    )
    generate_ci_workflow(tmp_path)
    _write_test(tmp_path / "tests/test_overview.py", "True")

    result = _run_workflow(tmp_path)
    assert result.returncode == 0, result.stdout
    assert (tmp_path / "tests/wren/contract_test.runs").read_text() == "start\npass\n"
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


def test_discovery_marker_cannot_swallow_an_unknown_pytest_option(tmp_path):
    _write_test(tmp_path / "tests/smoke/test_local.py", "True")
    workflow = generate_python_workflow(tmp_path, ["--discover", "tests/smoke"])

    result = _run_step(tmp_path, workflow)
    assert result.returncode == 4, result.stdout
    assert "unrecognized arguments: --discover" in result.stdout
    assert not (tmp_path / "tests/smoke/test_local.runs").exists()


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


def test_rename_cannot_promote_the_remaining_component_config(tmp_path):
    _write_birds(tmp_path, rook_size=5)
    _write_test(tmp_path / "tests/rook/test_other.py", "True")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "tests/rook/pytest.ini").write_text("[pytest]\npython_files = test_*.py\n")
    generate_ci_workflow(tmp_path)
    (tmp_path / "tests/wren").rename(tmp_path / "tests/reed")

    result = _run_workflow(tmp_path)
    assert result.returncode == 1, result.stdout
    assert (tmp_path / "tests/rook/contract_test.runs").read_text() == "start\n"
    assert (tmp_path / "tests/rook/test_other.runs").read_text() == "start\npass\n"
    assert (tmp_path / "tests/reed/contract_test.runs").read_text() == "start\npass\n"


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
