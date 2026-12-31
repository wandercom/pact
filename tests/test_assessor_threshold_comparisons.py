"""Compare assessment findings against known module metrics as thresholds change."""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier

import pytest

from pact import assessor
from pact.assessor import assess_codebase, render_assessment_markdown
from pact.cli import cmd_assess
from pact.schemas_assess import AssessmentCategory, AssessmentReport
from pact.schemas_tasks import FindingSeverity
from tests.test_assessor import _make_py


@pytest.fixture
def shallow_project(tmp_path: Path) -> Path:
    root = tmp_path / "shallow" / "sample"
    _make_py(root, "__init__.py", "")
    _make_py(root, "core.py", "".join(
        f"def task{i}():\n    value = {i}\n    value += 1\n    return value\n"
        for i in range(4)
    ))
    _make_py(root.parent, "tests/test_core.py", "def test_core(): pass\n")
    return root


def _rows(markdown: str) -> list[str]:
    heading = "## Top Modules by Fan-In"
    assert markdown.count(heading) == 1
    table = markdown.split(heading)[1].strip().splitlines()
    assert table[0] == "| Module | LOC | Public | Depth | Fan-In | Fan-Out |"
    assert table[1] == "|--------|-----|--------|-------|--------|---------|"
    return [line for line in table[2:] if line.startswith("|")]


def _check_shallow(report: AssessmentReport, depth: float):
    (core,) = report.module_metrics
    assert (core.path, core.loc, core.public_functions, core.interface_size) == (
        "core.py", 16, 4, 4,
    )
    assert (core.depth_ratio, core.fan_in, core.fan_out, core.imports) == (4.0, 0, 0, [])
    markdown = render_assessment_markdown(report)
    if depth == 5:
        (finding,) = report.findings
        assert finding.category == AssessmentCategory.shallow_module
        assert finding.severity == FindingSeverity.warning
        assert (finding.module_path, finding.metric_value) == ("core.py", 4.0)
        assert "## Warnings (1)" in markdown
    else:
        assert report.findings == []
        assert "No architectural findings." in markdown
    assert _rows(markdown) == ["| core.py | 16 | 4 | 4.0 | 0 | 0 |"]


def test_removing_last_warning_keeps_metrics_table(shallow_project):
    for depth in (5, 4):
        report = assess_codebase(shallow_project, thresholds={"shallow_depth_ratio": depth})
        _check_shallow(report, depth)


def test_json_metrics_survive_warning_removal(shallow_project, capsys):
    reports = []
    for depth in (5, 4):
        cmd_assess(argparse.Namespace(
            target_dir=str(shallow_project), language="python", json_output=True,
            thresholds=[f"shallow_depth_ratio={depth}"],
        ))
        reports.append(json.loads(capsys.readouterr().out))

    before, after = reports
    (warning,) = before["findings"]
    assert warning["category"] == "shallow_module"
    assert warning["severity"] == "warning"
    assert after["findings"] == []
    assert before["module_metrics"] == after["module_metrics"] == [{
        "path": "core.py", "loc": 16, "public_functions": 4, "public_classes": 0,
        "interface_size": 4, "depth_ratio": 4.0, "fan_in": 0, "fan_out": 0, "imports": [],
    }]


def test_no_findings_still_shows_only_top_twenty_by_fan_in(tmp_path):
    root = tmp_path / "sample"
    for i in range(21):
        # Each module has exactly i importers, and test files have no test gaps.
        imports = "".join(f"import test_mod{j}\n" for j in range(i + 1, 21))
        _make_py(root, f"test_mod{i}.py", imports)
    report = assess_codebase(
        root, thresholds={"hub_fan_in_warning": 21, "hub_fan_in_error": 22},
    )
    assert report.findings == []
    assert len(report.module_metrics) == 21
    rows = _rows(render_assessment_markdown(report))
    assert [row.split("|")[1].strip() for row in rows] == [
        f"test_mod{i}.py" for i in range(20, 0, -1)
    ]


@dataclass(frozen=True)
class _Readers:
    init: str | None
    targets: tuple[str, ...]
    reader: str = "from sample import core\n"
    init_loc: int = 0  # Small initializers have no metrics row.
    core: str = "def item(): return 1\n"
    leaf: str = ""


_CHILD = ("core.py",)
_PACKAGE = ("__init__.py",)
_UPPER = "from sample import core\ncore.upper()\n"
_ITEM = "from sample import core\ncore.item()\n"
_FALLBACK = (
    "try:\n    import tomllib as {name}\n"
    "except ImportError:\n    import json as {name}\n"
)
_CASES = {
    "empty": _Readers("", _CHILD),
    "namespace_package": _Readers(None, _CHILD),
    "runtime": _Readers(
        "from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    core = 'runtime'\n",
        _PACKAGE, _UPPER, init_loc=3,
    ),
    "type_only": _Readers(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    core = 'runtime'\n",
        _CHILD, _ITEM, init_loc=3,
    ),
    "named_runtime_guard": _Readers(
        "from typing import TYPE_CHECKING\n"
        "if (runtime := not TYPE_CHECKING):\n    core = 'runtime'\n",
        _PACKAGE, _UPPER, init_loc=3,
    ),
    "named_type_only_guard": _Readers(
        "from typing import TYPE_CHECKING\n"
        "if (checking := TYPE_CHECKING):\n    core = 'runtime'\n",
        _CHILD, _ITEM, init_loc=3,
    ),
    "qualified_runtime_guard": _Readers(
        "import typing as t\nif not t.TYPE_CHECKING:\n    core = 'runtime'\n",
        _PACKAGE, _UPPER, init_loc=3,
    ),
    "aliased_type_only_guard": _Readers(
        "from typing import TYPE_CHECKING as TC\nif TC:\n    core = 'runtime'\n",
        _CHILD, _ITEM, init_loc=3,
    ),
    "platform": _Readers(
        "import sys\nif sys.platform == 'win32':\n    core = 'windows'\n"
        "else:\n    core = 'unix'\n",
        ("__init__.py", "leaf.py"), "from sample import core, leaf\n",
        init_loc=5, leaf="def item(): return 2\n",
    ),
    "fallback_as_core": _Readers(
        _FALLBACK.format(name="core"), _PACKAGE, "from sample import core\ncore.loads\n",
        init_loc=4, core="def loads(text): return text\n",
    ),
    "fallback_as_parser": _Readers(
        _FALLBACK.format(name="parser"), _CHILD, "from sample import core\ncore.loads\n",
        init_loc=4, core="def loads(text): return text\n",
    ),
    "annotation": _Readers("core: str\n", _CHILD),
    "comprehension": _Readers("values = [core for core in range(3)]\n", _CHILD),
    "reexport": _Readers("from . import core as core\n", _CHILD),
    "relative_only": _Readers("", _CHILD, "from . import core as local\n"),
    "relative_and_absolute": _Readers(
        "", _CHILD, "from . import core as local\nfrom sample import core\n",
    ),
}


def _reader_project(parent: Path, case: _Readers) -> Path:
    root = parent / "sample"
    if case.init is not None:
        _make_py(root, "__init__.py", case.init)
    _make_py(root, "core.py", case.core)
    if case.leaf:
        _make_py(root, "leaf.py", case.leaf)
    for i in range(6):
        _make_py(root, f"read{i}.py", case.reader)
    return root


def _hubs(report: AssessmentReport):
    return sorted(
        (f.module_path, f.metric_value, f.severity)
        for f in report.findings if f.category == AssessmentCategory.hub_dependency
    )


def _check_readers(report: AssessmentReport, case: _Readers, threshold: float):
    # Only the six readers have outgoing edges. Each child defines one function.
    modules = {"core.py": (len(case.core.splitlines()), 1)}
    if case.leaf:
        modules["leaf.py"] = (len(case.leaf.splitlines()), 1)
    if case.init_loc:
        modules["__init__.py"] = (case.init_loc, 0)
    metrics = {m.path: m for m in report.module_metrics}
    assert len(metrics) == len(report.module_metrics) == len(modules) + 6
    rows = []
    for path, (loc, public) in modules.items():
        fan_in = 6 if path in case.targets else 0
        module = metrics[path]
        assert (module.loc, module.interface_size, module.depth_ratio) == (
            loc, public, loc,
        ), path
        assert (module.fan_in, module.fan_out, module.imports) == (fan_in, 0, []), path
        rows.append(f"| {path} | {loc} | {public} | {loc}.0 | {fan_in} | 0 |")

    loc = len(case.reader.splitlines())
    for i in range(6):
        reader = metrics[f"read{i}.py"]
        assert (reader.loc, reader.interface_size, reader.depth_ratio) == (
            loc, 0, loc,
        ), reader.path
        assert reader.imports == sorted(case.targets), reader.path
        assert (reader.fan_in, reader.fan_out) == (0, len(case.targets)), reader.path
        rows.append(f"| read{i}.py | {loc} | 0 | {loc}.0 | 0 | {len(case.targets)} |")

    expected = [
        (path, 6, FindingSeverity.warning) for path in case.targets
        if threshold == 5 and path in modules
    ]
    assert _hubs(report) == sorted(expected)
    assert sorted(_rows(render_assessment_markdown(report))) == sorted(rows)


@pytest.mark.parametrize("name", _CASES)
def test_six_readers_across_hub_thresholds(tmp_path, name):
    case = _CASES[name]
    root = _reader_project(tmp_path, case)
    metrics = []
    for threshold in (8, 5):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        metrics.append([m.model_dump() for m in report.module_metrics])
        _check_readers(report, case, threshold)
    assert metrics[0] == metrics[1]


@pytest.mark.parametrize("source, expected", [
    ("from . import core as local\n", ["nested/core.py"]),
    ("from .. import core as parent\n", ["core.py"]),
    ("from .core import item\n", ["nested/core.py"]),
    ("from sample.nested import core\n", ["nested/core.py"]),
    ("from . import read as self\n", []),
])
def test_nested_import_uses_reader_package(tmp_path, source, expected):
    root = tmp_path / "sample"
    for package in (root, root / "nested"):
        _make_py(package, "__init__.py", "")
        _make_py(package, "core.py", "def item(): return 1\n")
    _make_py(root, "nested/read.py", source)

    metrics = {m.path: m for m in assess_codebase(root).module_metrics}
    reader = metrics["nested/read.py"]
    assert reader.imports == expected
    assert (reader.fan_in, reader.fan_out) == (0, len(expected))
    for path in ("core.py", "nested/core.py"):
        assert metrics[path].fan_in == expected.count(path)


@pytest.mark.parametrize("init, targets", [
    ("core: str = 'runtime'\n", _PACKAGE),
    ("core = 'runtime'\ndel core\n", _CHILD),
    ("core = 'old'\ndel core\ncore = None\n", _PACKAGE),
    ("from . import core as core\ncore = 0\n", _PACKAGE),
    ("core = ''\n", _PACKAGE),
    ("core = -1\n", _PACKAGE),
    ("core = 10 ** 100\n", _PACKAGE),
    ("CORE = 'different name'\n", _CHILD),
])
def test_small_initializer_uses_final_binding(tmp_path, init, targets):
    case = _Readers(init, targets)
    root = _reader_project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)


def test_linked_initializer_supplies_package_value(tmp_path):
    case = _CASES["named_runtime_guard"]
    root = _reader_project(tmp_path, case)
    init = root / "__init__.py"
    source = init.rename(root / "initializer.txt")
    init.symlink_to(source.name)

    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)


def test_unreadable_reader_does_not_lose_other_dependencies(tmp_path, monkeypatch):
    case = _CASES["runtime"]
    root = _reader_project(tmp_path, case).resolve()
    read_text = Path.read_text

    def interrupted(path, *args, **kwargs):
        if path == root / "read2.py":
            raise OSError("read interrupted")
        return read_text(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", interrupted)
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    metrics = {m.path: m for m in report.module_metrics}
    assert metrics["read2.py"].imports == []
    assert metrics["__init__.py"].fan_in == 5
    assert metrics["core.py"].fan_in == 0
    assert _hubs(report) == [("__init__.py", 5, FindingSeverity.warning)]
    _check_readers(assess_codebase(root), case, 8)


def test_assessment_does_not_execute_package(tmp_path):
    marker = tmp_path / "executed"
    code = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    case = _Readers(
        code + "core = 'runtime'\n", _PACKAGE, code + _UPPER, init_loc=3,
        core=code + "def item(): return 1\n",
    )
    root = _reader_project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    assert not marker.exists()
    _check_readers(report, case, 5)


def _assess(root, settings, gate=None):
    original = settings.copy() if settings is not None else None
    if gate is not None:
        gate.wait()
    report = assess_codebase(root, thresholds=settings)
    assert settings == original
    saved = report.model_dump_json(), render_assessment_markdown(report)
    return report, saved, settings, original


@pytest.mark.parametrize("seed", range(10))
def test_threshold_sequence(tmp_path, shallow_project, seed):
    rng = random.Random(seed)
    defaults = assessor.DEFAULT_THRESHOLDS.copy()
    # Always exercise both original failures, varying the other eight packages.
    others = [name for name in _CASES if name != "empty"]
    names = ["empty", *rng.sample(others, 8)]
    roots = {name: _reader_project(tmp_path / name, _CASES[name]) for name in names}
    roots["shallow"] = shallow_project
    actions = [
        (name, action) for name in roots
        for action in ("custom", "default", "reset", "repeat", "concurrent")
    ]
    rng.shuffle(actions)
    current: dict[str, dict[str, float] | None] = dict.fromkeys(roots)
    completed = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, action in actions:
            if name == "shallow":
                key, default, custom = "shallow_depth_ratio", 5, 4
            else:
                key, default, custom = "hub_fan_in_warning", 8, 5
            root = roots[name]
            if action == "concurrent":
                gate = Barrier(2)
                first = pool.submit(_assess, root, None, gate)
                second = pool.submit(_assess, root, {key: custom}, gate)
                results = [(default, first.result()), (custom, second.result())]
            else:
                if action == "custom":
                    current[name] = {key: custom}
                elif action == "default":
                    current[name] = {key: default}
                elif action == "reset":
                    current[name] = None
                settings = current[name]
                value = default if settings is None else settings[key]
                results = [(value, _assess(root, settings))]
                if action == "repeat":
                    results.append((value, _assess(root, settings)))
            assert assessor.DEFAULT_THRESHOLDS == defaults
            completed.append((name, results))

    # Run all 50 actions before comparing each result to its fixture's known values.
    assert len(completed) == 50
    assert sum(len(results) for _, results in completed) == 70
    for name, results in completed:
        for value, (report, saved, settings, original) in results:
            assert settings == original
            assert (report.model_dump_json(), render_assessment_markdown(report)) == saved
            assert report.root_path == str(roots[name].resolve())
            if name == "shallow":
                _check_shallow(report, value)
            else:
                _check_readers(report, _CASES[name], value)
