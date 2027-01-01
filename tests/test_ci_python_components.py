"""Run the generated Python verification step against unpackaged projects."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from pact.ci import generate_ci_workflow
from pact.project import ProjectManager
from pact.schemas import ContractTestSuite


ABORT = "pytest.exit('sample unavailable', returncode=5)"


def _write(project: Path, path: str, code: str) -> None:
    target = project / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code)


def _case(name: str, marker: str, body: str = "pass") -> str:
    # Count executions in the test body, independent of collection and summary output.
    return (
        f"def {name}():\n"
        "    with open(__file__ + '.ran', 'a') as log:\n"
        f"        print({marker!r}, file=log)\n"
        f"    {body}\n"
    )


def _pair(project: Path, rook_expected: int = 4) -> None:
    for bird, expected in (("wren", 4), ("rook", rook_expected)):
        _write(
            project, f"tests/{bird}/contract_test.py",
            _case("test_size", bird, f"assert len({bird!r}) == {expected}"),
        )


def _metadata_only(project: Path) -> None:
    suite = ContractTestSuite(component_id="finch", contract_version=1)
    ProjectManager(project).save_test_suite(suite)


def _session_fixture(project: Path, path: str, body: str = "pass") -> None:
    _write(
        project, path,
        "import pytest\n\n"
        "@pytest.fixture(scope='session', autouse=True)\n"
        + _case("setup_project", "setup", body),
    )


def _run_step(project: Path, *expected: str) -> subprocess.CompletedProcess[str]:
    generate_ci_workflow(project)
    workflow = yaml.safe_load((project / ".github/workflows/pact-verify.yml").read_text())
    steps = workflow["jobs"]["verify-contracts"]["steps"]
    command = next(step["run"] for step in steps if step.get("name") == "Run contract tests")

    # Use this interpreter's pytest without inheriting PYTHONPATH, pytest options or plugins.
    env = {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.defpath}",
        "HOME": str(project),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", command],
        cwd=project, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    assert "import file mismatch" not in result.stdout.lower(), result.stdout
    ran = [line for log in project.rglob("*.ran") for line in log.read_text().splitlines()]
    assert sorted(ran) == sorted(expected), result.stdout
    return result


def test_step_waits_for_completion_without_a_timeout(tmp_path):
    _write(tmp_path, "tests/test_overview.py", _case("test_overview", "overview"))

    # Observe the real command without making the test depend on elapsed time.
    with patch.object(subprocess, "run", wraps=subprocess.run) as run:
        result = _run_step(tmp_path, "overview")

    assert result.returncode == 0, result.stdout
    assert run.call_args.kwargs.get("timeout") is None


def test_same_named_contracts_each_run_once(tmp_path):
    _pair(tmp_path)

    result = _run_step(tmp_path, "wren", "rook")
    assert result.returncode == 0, result.stdout
    assert "no tests ran" not in result.stdout


def test_failing_contract_does_not_stop_or_get_hidden_by_passing_contract(tmp_path):
    _pair(tmp_path, rook_expected=5)

    result = _run_step(tmp_path, "wren", "rook")
    assert result.returncode != 0, result.stdout
    assert "test_size PASSED" in result.stdout
    assert "assert 4 == 5" in result.stdout


def test_contract_imports_its_component_by_name(tmp_path):
    _write(tmp_path, "src/ripple/ripple.py", "def size(): return 7\n")
    _write(
        tmp_path, "tests/ripple/contract_test.py",
        "import ripple\n" + _case("test_size", "ripple", "assert ripple.size() == 7"),
    )

    result = _run_step(tmp_path, "ripple")
    assert result.returncode == 0, result.stdout


def test_contract_imports_from_shared_src(tmp_path):
    _write(tmp_path, "src/meadow/tones.py", "value = 'amber'\n")
    _write(
        tmp_path, "tests/petal/contract_test.py",
        "import meadow.tones\n"
        + _case("test_tone", "petal", "assert meadow.tones.value == 'amber'"),
    )

    result = _run_step(tmp_path, "petal")
    assert result.returncode == 0, result.stdout


def test_bare_import_prefers_own_component_over_shared_and_sibling_sources(tmp_path):
    _write(tmp_path, "src/helper.py", "def tone(): return 'gray'\n")
    for component, tone in (("cord", "amber"), ("bead", "teal")):
        _write(tmp_path, f"src/{component}/helper.py", f"def tone(): return {tone!r}\n")
        _write(
            tmp_path, f"tests/{component}/contract_test.py",
            "import helper\n" + _case("test_tone", component, f"assert helper.tone() == {tone!r}"),
        )

    result = _run_step(tmp_path, "cord", "bead")
    assert result.returncode == 0, result.stdout


def test_discovered_parent_runs_overview_and_both_contracts_once(tmp_path):
    _pair(tmp_path)
    _write(tmp_path, "tests/test_overview.py", _case("test_overview", "overview"))

    result = _run_step(tmp_path, "overview", "wren", "rook")
    assert result.returncode == 0, result.stdout


def test_component_and_smoke_tests_run_once_without_an_empty_metadata_group(tmp_path):
    _pair(tmp_path)
    _write(tmp_path, "tests/rook/test_notes.py", _case("test_notes", "notes"))
    _write(tmp_path, "tests/smoke/test_feather.py", _case("test_feather", "feather"))
    _metadata_only(tmp_path)

    result = _run_step(tmp_path, "wren", "rook", "notes", "feather")
    assert result.returncode == 0, result.stdout
    assert "collected 0 items" not in result.stdout
    assert "no tests ran" not in result.stdout


def test_exit_five_after_failure_preserves_assertion_abort_and_overview(tmp_path):
    _write(tmp_path, "tests/test_overview.py", _case("test_overview", "overview"))
    _write(tmp_path, "src/wren/wren.py", "def size(): return 4\n")
    _write(
        tmp_path, "tests/wren/contract_test.py",
        "import pytest\nimport wren\n"
        + _case("test_size", "wren", "assert wren.size() == 5")
        + _case("test_missing", "missing", ABORT),
    )

    result = _run_step(tmp_path, "overview", "wren", "missing")
    assert result.returncode != 0, result.stdout
    assert "test_overview PASSED" in result.stdout
    assert "assert 4 == 5" in result.stdout
    assert "sample unavailable" in result.stdout


def test_exit_five_without_an_assertion_is_still_an_abort(tmp_path):
    _write(
        tmp_path, "tests/rook/contract_test.py",
        "import pytest\n" + _case("test_missing", "missing", ABORT),
    )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "missing", "wren")
    assert result.returncode != 0, result.stdout
    assert "sample unavailable" in result.stdout


def test_exit_five_during_collection_is_not_an_empty_group(tmp_path):
    _write(
        tmp_path, "tests/rook/contract_test.py",
        f"import pytest\n{ABORT}\n" + _case("test_size", "rook"),
    )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "wren")
    assert result.returncode != 0, result.stdout
    assert "sample unavailable" in result.stdout


def test_collection_error_fails_step_but_other_component_still_runs(tmp_path):
    _write(
        tmp_path, "tests/rook/contract_test.py",
        "import missing_feather\n" + _case("test_size", "rook"),
    )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "wren")
    assert result.returncode != 0, result.stdout
    assert "No module named 'missing_feather'" in result.stdout


def test_failing_overview_is_not_hidden_by_passing_contract(tmp_path):
    _write(tmp_path, "tests/test_overview.py", _case("test_overview", "overview", "assert 2 == 3"))
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "overview", "wren")
    assert result.returncode != 0, result.stdout
    assert "assert 2 == 3" in result.stdout


def test_discovered_parent_keeps_nested_pytest_suffix_files(tmp_path):
    _write(tmp_path, "tests/test_overview.py", _case("test_overview", "overview"))
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(tmp_path, "tests/wren/goodhart/goodhart_test.py", _case("test_song", "song"))
    _write(tmp_path, "tests/smoke/feather_test.py", _case("test_feather", "feather"))

    result = _run_step(tmp_path, "overview", "wren", "song", "feather")
    assert result.returncode == 0, result.stdout


def test_metadata_without_any_tests_fails_verification(tmp_path):
    _metadata_only(tmp_path)

    result = _run_step(tmp_path)
    assert result.returncode != 0, result.stdout


def test_empty_tests_directory_fails_verification(tmp_path):
    (tmp_path / "tests").mkdir()

    result = _run_step(tmp_path)
    assert result.returncode != 0, result.stdout


def test_explicit_component_runs_despite_pytest_directory_exclusions(tmp_path):
    _write(tmp_path, "tests/build/contract_test.py", _case("test_size", "build", "assert 4 == 5"))
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "build", "wren")
    assert result.returncode != 0, result.stdout
    assert "assert 4 == 5" in result.stdout


def test_doctest_only_directory_is_collected_once(tmp_path):
    _write(
        tmp_path, "tests/notes/test_repl.txt",
        ">>> with open('repl.ran', 'a') as log:\n"
        "...     print('repl', file=log)\n"
        ">>> 2 + 3\n6\n",
    )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "repl", "wren")
    assert result.returncode != 0, result.stdout
    assert "test_repl.txt" in result.stdout


def test_exit_five_late_in_empty_session_is_still_an_abort(tmp_path):
    _write(tmp_path, "tests/rook/contract_test.py", "size = 4\n")
    _write(
        tmp_path, "tests/rook/conftest.py",
        "import pytest\n\n"
        "@pytest.hookimpl(trylast=True)\n"
        "def pytest_sessionfinish(session, exitstatus):\n"
        f"    {ABORT}\n",
    )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "wren")
    assert result.returncode != 0, result.stdout
    assert "sample unavailable" in result.stdout


def test_nested_tests_share_the_component_session_fixture(tmp_path):
    _write(
        tmp_path, "tests/wren/conftest.py",
        "import pytest\n\n"
        "@pytest.fixture(scope='session', autouse=True)\n"
        + _case("setup_wren", "setup"),
    )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(tmp_path, "tests/wren/goodhart/goodhart_test.py", _case("test_song", "song"))

    result = _run_step(tmp_path, "setup", "wren", "song")
    assert result.returncode == 0, result.stdout


def test_same_named_unpackaged_modules_share_the_component_session(tmp_path):
    _session_fixture(tmp_path, "tests/wren/conftest.py")
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(tmp_path, "tests/wren/first/test_size.py", _case("test_first", "first"))
    _write(tmp_path, "tests/wren/second/test_size.py", _case("test_second", "second"))

    result = _run_step(tmp_path, "setup", "wren", "first", "second")
    assert result.returncode == 0, result.stdout


def test_dotted_directory_does_not_mask_a_failing_package_module(tmp_path):
    _write(tmp_path, "pytest.ini", "")
    _write(tmp_path, "tests/__init__.py", "")
    _write(tmp_path, "tests/wren/__init__.py", "")
    _write(tmp_path, "tests/wren/v1_0/__init__.py", "")
    _write(tmp_path, "tests/test_overview.py", _case("test_overview", "overview"))
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(tmp_path, "tests/wren/v1.0/test_size.py", _case("test_first", "first"))
    _write(
        tmp_path, "tests/wren/v1_0/test_size.py",
        _case("test_second", "second", "assert 4 == 5"),
    )

    result = _run_step(tmp_path, "overview", "wren", "first", "second")
    assert result.returncode == 1, result.stdout
    assert "assert 4 == 5" in result.stdout


def test_package_with_same_filename_does_not_shadow_a_local_helper(tmp_path):
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(tmp_path, "tests/wren/alpha/__init__.py", "")
    _write(tmp_path, "tests/wren/alpha/helper.py", "tone = 'gray'\n")
    _write(tmp_path, "tests/wren/alpha/test_size.py", _case("test_first", "first"))
    _write(tmp_path, "tests/wren/zeta/helper.py", "tone = 'amber'\n")
    _write(
        tmp_path, "tests/wren/zeta/test_size.py",
        "import helper\n" + _case("test_second", "second", "assert helper.tone == 'amber'"),
    )

    result = _run_step(tmp_path, "wren", "first", "second")
    assert result.returncode == 0, result.stdout


def test_same_file_under_two_paths_is_imported_once(tmp_path):
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(
        tmp_path, "tests/wren/first/test_size.py",
        "open('imported', 'x').close()\n" + _case("test_size", "size"),
    )
    alias = tmp_path / "tests/wren/second/test_size.py"
    alias.parent.mkdir()
    alias.symlink_to("../first/test_size.py")

    result = _run_step(tmp_path, "wren", "size", "size")
    assert result.returncode == 0, result.stdout
    assert "first/test_size.py::test_size PASSED" in result.stdout
    assert "second/test_size.py::test_size PASSED" in result.stdout


@pytest.mark.parametrize("mode", ["prepend", "append", "importlib"])
def test_nested_modules_keep_distinct_identities_in_each_import_mode(tmp_path, mode):
    _write(tmp_path, "pytest.ini", f"[pytest]\naddopts = --import-mode={mode}\n")
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    for folder in ("v1.0", "v1_0"):
        _write(
            tmp_path, f"tests/wren/{folder}/test_size.py",
            "import sys\n"
            + _case("test_size", folder, "assert sys.modules[__name__].__file__ == __file__"),
        )

    result = _run_step(tmp_path, "wren", "v1.0", "v1_0")
    assert result.returncode == 0, result.stdout


def test_importlib_keeps_distinct_dotted_filenames_in_package_and_plain_directory(tmp_path):
    _write(tmp_path, "pytest.ini", "[pytest]\naddopts = --import-mode=importlib\n")
    _write(tmp_path, "tests/__init__.py", "")
    _write(tmp_path, "tests/wren/__init__.py", "")
    _write(tmp_path, "tests/wren/v1_0/__init__.py", "")
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(tmp_path, "tests/wren/v1.0/test_size.v1.py", _case("test_first", "first"))
    _write(tmp_path, "tests/wren/v1_0/test_size.v1.py", _case("test_second", "second"))

    result = _run_step(tmp_path, "wren", "first", "second")
    assert result.returncode == 0, result.stdout


def test_ignored_file_does_not_change_import_name(tmp_path):
    _write(
        tmp_path, "pytest.ini",
        "[pytest]\naddopts = --import-mode=importlib\nnorecursedirs = v1_0\n",
    )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(
        tmp_path, "tests/wren/v1.0/test_size.py",
        _case("test_size", "first", "assert __name__ == 'tests.wren.v1_0.test_size'"),
    )
    _write(tmp_path, "tests/wren/v1_0/test_size.py", _case("test_ignored", "ignored"))

    result = _run_step(tmp_path, "wren", "first")
    assert result.returncode == 0, result.stdout


def test_duplicate_file_is_not_replaced_by_a_same_named_package(tmp_path):
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(tmp_path, "tests/wren/first/test_size.py", _case("test_first", "first"))
    _write(tmp_path, "tests/wren/second/test_size/__init__.py", "")
    _write(
        tmp_path, "tests/wren/second/test_size.py",
        _case("test_second", "second", "assert len('wren') == 5"),
    )

    result = _run_step(tmp_path, "wren", "first", "second")
    assert result.returncode == 1, result.stdout
    assert "assert 4 == 5" in result.stdout


def test_importlib_does_not_depend_on_module_file_metadata(tmp_path):
    _write(tmp_path, "pytest.ini", "[pytest]\naddopts = --import-mode=importlib\n")
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(
        tmp_path, "tests/wren/test_metadata.py",
        "__file__ = []\n"
        "def test_metadata():\n"
        "    with open('metadata.ran', 'a') as log:\n"
        "        print('metadata', file=log)\n",
    )

    result = _run_step(tmp_path, "wren", "metadata")
    assert result.returncode == 0, result.stdout


def test_module_identity_does_not_require_hashable_objects(tmp_path):
    _write(
        tmp_path, "tests/wren/contract_test.py",
        "import sys\nfrom types import ModuleType\n\n"
        "class Suite(ModuleType):\n"
        "    __hash__ = None\n\n"
        "sys.modules[__name__].__class__ = Suite\n"
        + _case("test_contract", "contract"),
    )
    _write(
        tmp_path, "tests/wren/conftest.py",
        "from types import SimpleNamespace\nimport pytest\n\n"
        + _case("test_note", "note")
        + "test_note.__module__ = 'extra'\n\n"
        "class Notes(pytest.Module):\n"
        "    def _getobj(self):\n"
        "        return SimpleNamespace(__name__='extra', test_note=test_note)\n\n"
        "def pytest_collect_file(file_path, parent):\n"
        "    if file_path.name == 'extra.py':\n"
        "        return Notes.from_parent(parent, path=file_path)\n",
    )
    _write(tmp_path, "tests/wren/extra.py", "")

    result = _run_step(tmp_path, "contract", "note")
    assert result.returncode == 0, result.stdout


def test_importlib_collision_keeps_package_initialization(tmp_path):
    _write(tmp_path, "pytest.ini", "[pytest]\naddopts = --import-mode=importlib\n")
    _write(tmp_path, "tests/__init__.py", "")
    _write(tmp_path, "tests/wren/__init__.py", "")
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))
    _write(
        tmp_path, "tests/wren/v1_0/__init__.py",
        "open('initialized', 'x').close()\ntone = 'amber'\n",
    )
    for name in ("size", "color"):
        _write(tmp_path, f"tests/wren/v1.0/test_{name}.py", _case("test_plain", name))
        _write(
            tmp_path, f"tests/wren/v1_0/test_{name}.py",
            "from . import tone\n"
            + _case("test_package", f"package-{name}", "assert tone == 'amber'"),
        )

    result = _run_step(tmp_path, "wren", "size", "color", "package-size", "package-color")
    assert result.returncode == 0, result.stdout


def test_ordinary_tests_share_one_session_across_directories(tmp_path):
    _session_fixture(tmp_path, "tests/conftest.py", "open('session.started', 'x').close()")
    _write(tmp_path, "tests/test_overview.py", _case("test_overview", "overview"))
    _write(tmp_path, "tests/smoke/test_color.py", _case("test_color", "smoke"))
    _write(tmp_path, "tests/unit/test_size.py", _case("test_size", "unit"))

    result = _run_step(tmp_path, "setup", "overview", "smoke", "unit")
    assert result.returncode == 0, result.stdout


def test_project_collector_can_select_a_nonstandard_module(tmp_path):
    _write(tmp_path, "tests/__init__.py", "")
    _write(
        tmp_path, "tests/conftest.py",
        "import pytest\n\n"
        "def pytest_collect_file(file_path, parent):\n"
        "    if file_path.name == 'extra.py':\n"
        "        return pytest.Module.from_parent(parent, path=file_path)\n",
    )
    _metadata_only(tmp_path)
    _write(tmp_path, "tests/finch/extra.py", _case("test_note", "note", "assert 3 == 4"))
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "note", "wren")
    assert result.returncode != 0, result.stdout
    assert "assert 3 == 4" in result.stdout
    assert "collected 0 items" not in result.stdout


def test_component_sources_stay_isolated_without_contract_files(tmp_path):
    _session_fixture(tmp_path, "tests/conftest.py")
    for component, tone in (("cord", "amber"), ("bead", "teal")):
        _write(tmp_path, f"src/{component}/helper.py", f"tone = {tone!r}\n")
        _write(
            tmp_path, f"tests/{component}/test_tone.py",
            "import helper\n" + _case("test_tone", component, f"assert helper.tone == {tone!r}"),
        )

    result = _run_step(tmp_path, "setup", "cord", "setup", "bead")
    assert result.returncode == 0, result.stdout


def test_broken_component_conftest_does_not_block_ordinary_tests(tmp_path):
    _session_fixture(tmp_path, "conftest.py")
    _write(tmp_path, "tests/test_rook/conftest.py", "raise RuntimeError('broken rook setup')\n")
    _write(tmp_path, "tests/test_rook/contract_test.py", _case("test_size", "rook"))
    _write(tmp_path, "tests/smoke/test_color.py", _case("test_color", "smoke"))

    result = _run_step(tmp_path, "setup", "smoke")
    assert result.returncode != 0, result.stdout
    assert "broken rook setup" in result.stdout


def test_aborts_in_independent_directories_do_not_hide_each_other(tmp_path):
    for suite in ("smoke", "unit"):
        _write(
            tmp_path, f"tests/{suite}/test_missing.py",
            "import pytest\n" + _case("test_missing", suite, ABORT),
        )
    _write(tmp_path, "tests/wren/contract_test.py", _case("test_size", "wren"))

    result = _run_step(tmp_path, "smoke", "unit", "wren")
    assert result.returncode != 0, result.stdout
    assert "sample unavailable" in result.stdout
