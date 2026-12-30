"""Keep adoption faithful to the source layout and public Python API."""

import json
import sys
from types import ModuleType

import pytest

from pact.adopt import (
    _resolve_workers,
    build_decomposition_tree,
    generate_smoke_tests,
    link_existing_implementations,
)
from pact.project import ProjectManager
from pact.schemas_testgen import CodebaseAnalysis, ExtractedFunction, SourceFile


@pytest.fixture
def analysis(tmp_path):
    (tmp_path / "pyproject.toml").touch()
    source = tmp_path / "src/pkg/sub/mod.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "def public():\n"
        "    def nested(): pass\n"
        "    return nested\n"
        "def _private(): pass\n"
        "class Example:\n"
        "    def method(self): pass\n"
        "    def unlocated(self): pass\n"
    )
    functions = [
        ExtractedFunction(name="public", line_number=1),
        ExtractedFunction(name="nested", line_number=2),
        ExtractedFunction(name="_private", line_number=4),
        ExtractedFunction(name="method", is_method=True, line_number=6),
        ExtractedFunction(name="unlocated", is_method=True, line_number=0),
    ]
    return CodebaseAnalysis(
        root_path=str(tmp_path),
        source_files=[SourceFile(path="src/pkg/sub/mod.py", functions=functions)],
    )


def test_smoke_checks_only_public_module_functions(analysis, tmp_path, monkeypatch):
    module = ModuleType("pkg.sub.mod")
    exec((tmp_path / "src/pkg/sub/mod.py").read_text(), vars(module))
    monkeypatch.setitem(sys.modules, module.__name__, module)

    suite = generate_smoke_tests(analysis)["test_pkg_sub_mod.py"]
    checks = {}
    exec(suite, checks)
    assert {name for name in checks if name.startswith("test_")} == {
        "test_import_pkg_sub_mod",
        "test_public_is_callable",
    }
    checks["test_import_pkg_sub_mod"]()
    check = checks["test_public_is_callable"]
    check()
    module.public = 42
    with pytest.raises(AssertionError):
        check()


def test_package_depths(analysis):
    nodes = build_decomposition_tree(analysis).nodes
    assert nodes["src"].depth == 1
    assert nodes["src_pkg"].depth == 2
    assert nodes["src_pkg_sub"].depth == 3


def test_saved_source_path_is_project_relative(analysis, tmp_path):
    project = ProjectManager(tmp_path)
    link_existing_implementations(project, analysis, build_decomposition_tree(analysis))
    metadata = project.impl_dir("src_pkg_sub_mod") / "metadata.json"
    assert json.loads(metadata.read_text())["source_path"] == "src/pkg/sub/mod.py"


@pytest.mark.parametrize(("token", "expected"), [(" OfF ", 1), (" AuTo ", 2)])
def test_worker_tokens_and_fractional_budget(token, expected):
    assert _resolve_workers(
        token, eligible_files=4, budget_remaining=0.16, max_concurrent_agents=4
    ) == expected
