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


@pytest.mark.parametrize("signature", [b"", b"\xef\xbb\xbf"])
@pytest.mark.parametrize("name", ["named_runtime_guard", "named_type_only_guard"])
def test_initializer_utf8_signature_preserves_guard(tmp_path, name, signature):
    case = _CASES[name]
    root = _reader_project(tmp_path, case)
    init = root / "__init__.py"
    init.write_bytes(signature + init.read_bytes())

    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)


@pytest.mark.parametrize("source", [
    b"# coding: latin-1\nif '\xe9' == '\\xe9': core = 'runtime'\n",
    b"#!/usr/bin/python\r# coding: LATIN_1\rif '\xe9' == '\\xe9': core = 'runtime'\r",
    b"#!/usr/bin/python\n# -*- coding: CP1252 -*-\nif '\x80' == '\\u20ac': core = 'runtime'\n",
    b"\xef\xbb\xbf# coding=UTF_8\r\nif '\xef\xbb\xbf' == '\\ufeff': core = 'runtime'\r\n",
])
def test_python_encoding_declaration_preserves_literals(tmp_path, source):
    case = _Readers("", _PACKAGE, _UPPER, init_loc=1)
    root = _reader_project(tmp_path, case)
    (root / "__init__.py").write_bytes(source)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


def test_signed_readers_and_child_keep_metrics_and_import_sites(tmp_path):
    case = _CASES["empty"]
    root = _reader_project(tmp_path, case)
    for path in root.glob("*.py"):
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())

    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)
    (scattered,) = [f for f in report.findings if f.category == AssessmentCategory.scattered_logic]
    assert scattered.related_modules == [f"read{i}.py" for i in range(6)]


@pytest.mark.parametrize("size", [49, 50, 51])
def test_signed_initializer_size_uses_bytes_but_reads_binding(tmp_path, size):
    case = _Readers("", _PACKAGE, init_loc=1 if size >= 50 else 0)
    root = _reader_project(tmp_path, case)
    source = b"\xef\xbb\xbfcore = None\n#"
    (root / "__init__.py").write_bytes(source.ljust(size, b"x"))
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("available", [True, False])
def test_initializer_read_failure_does_not_invent_a_child_import(tmp_path, monkeypatch, available):
    case = _CASES["named_runtime_guard"]
    root = _reader_project(tmp_path, case).resolve()
    init = root / "__init__.py"
    init.write_bytes(b"\xef\xbb\xbf" + init.read_bytes())
    read_text = Path.read_text
    reads = 0

    def interrupted(path, *args, **kwargs):
        nonlocal reads
        if path == init:
            reads += 1
            if not available or reads > 1:
                raise OSError("initializer unavailable")
        return read_text(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", interrupted)
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    metrics = {m.path: m for m in report.module_metrics}
    assert metrics["__init__.py"].loc == (3 if available else 0)
    assert metrics["__init__.py"].fan_in == 6
    assert metrics["core.py"].fan_in == 0
    for i in range(6):
        assert metrics[f"read{i}.py"].imports == ["__init__.py"]
    assert _hubs(report) == [("__init__.py", 6, FindingSeverity.warning)]
    _check_readers(assess_codebase(root), case, 8)


def test_assessment_uses_one_source_version_per_report(tmp_path, monkeypatch):
    case = _Readers(_CASES["named_type_only_guard"].init, _CHILD, init_loc=3)
    root = _reader_project(tmp_path, case).resolve()
    init = root / "__init__.py"
    read_text = Path.read_text

    def changing(path, *args, **kwargs):
        source = read_text(path, *args, **kwargs)
        if path == init:
            init.write_text("core = 'runtime'\n# replacement initializer with a metrics row\n")
        return source

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", changing)
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)
    changed = _Readers("", _PACKAGE, init_loc=1)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), changed, 5)


@pytest.mark.parametrize("name, targets, reader", [
    ("parser", _CHILD, _ITEM),
    ("core", _PACKAGE, _UPPER),
])
def test_complementary_platform_guards(tmp_path, name, targets, reader):
    init = (
        "import sys\n"
        f"if sys.platform == 'win32':\n    {name} = 'windows'\n"
        f"if sys.platform != 'win32':\n    {name} = 'unix'\n"
    )
    case = _Readers(init, targets, reader, init_loc=5)
    root = _reader_project(tmp_path, case)
    for threshold in (5, 8):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        _check_readers(report, case, threshold)


@pytest.mark.parametrize("init, targets", [
    (
        "from sys import platform as plat\nimport sys as s\n"
        "if 'win32' != plat: core = 'unix'\nif s.platform == 'win32': core = 'windows'\n",
        _PACKAGE,
    ),
    (
        "from sys import platform\nif platform in ('linux', 'darwin'): core = 'unix'\n"
        "if platform not in ('linux', 'darwin'): core = 'other'\n",
        _PACKAGE,
    ),
    (
        "import sys\nif sys.version_info < (3, 14): core = 'old'\n"
        "if sys.version_info >= (3, 14): core = 'new'\n",
        _PACKAGE,
    ),
    (
        "import sys\nif sys.platform.startswith('win'): core = 'windows'\n"
        "if not sys.platform.startswith('win'): core = 'unix'\n",
        _PACKAGE,
    ),
    (
        "import sys\nif sys.platform == 'win32' or sys.platform == 'linux': core = 'primary'\n"
        "if not (sys.platform == 'win32' or sys.platform == 'linux'): core = 'other'\n",
        _PACKAGE,
    ),
    (
        "import sys\nif sys.platform == 'win32': core = 'windows'\n"
        "elif sys.platform != 'win32': core = 'unix'\n",
        _PACKAGE,
    ),
    (
        "import sys\nif (flag := sys.platform == 'win32'): core = 'windows'\n"
        "other = 1\nif not flag: core = 'unix'\n",
        _PACKAGE,
    ),
    (
        "import sys\nflag = bool(sys.argv)\nif not flag: core = 'empty'\n"
        "if flag: core = 'nonempty'\n",
        _PACKAGE,
    ),
    (
        "from typing import TYPE_CHECKING\nimport sys\n"
        "if not TYPE_CHECKING and sys.platform == 'win32': core = 'windows'\n"
        "if sys.platform != 'win32': core = 'unix'\n",
        _PACKAGE,
    ),
    (
        "import sys\ncore = 'runtime'\nif sys.platform == 'win32':\n"
        "    if sys.platform != 'win32': del core\n",
        _PACKAGE,
    ),
    (
        "import sys\nif sys.platform == 'win32': flag = 1\nelse: flag = 2\n"
        "if flag in (1, 2): core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "import sys\ntry:\n    if sys.platform == 'win32': raise ImportError\n"
        "except ImportError:\n    core = 'windows'\n"
        "if sys.platform != 'win32': core = 'unix'\n",
        _PACKAGE,
    ),
    (
        "import sys\nif sys.platform == 'win32': core = 'windows'\n"
        "if sys.platform != 'win32': core = 'unix'\ndel core\n",
        _CHILD,
    ),
    (
        "import sys\nflag = sys.platform == 'win32'\nif flag: core = 'windows'\n"
        "flag = not flag\nif not flag: del core\n",
        _CHILD,
    ),
])
def test_correlated_guards_follow_runtime_values(tmp_path, init, targets):
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    for threshold in (5, 8):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        _check_readers(report, case, threshold)


@pytest.mark.parametrize("first, second", [
    ("p in {}", "p not in {}"),
    ("p in set()", "p not in set()"),
    ("p in {'win32', 'linux'}", "p not in {'linux', 'win32'}"),
    ("p in {'win32': True}", "p not in {'win32': True}"),
    ("p != 'linux'", "p != 'win32'"),
    ("p == 'win32'", "p not in ['win32']"),
    ("p in ('linux', 'win32')", "p not in ['win32', 'linux', 'win32']"),
    ("p in ('linux', 'win32')", "p != 'win32' and p != 'linux'"),
    ("p == 'linux' or p == 'win32'", "p not in ['win32', 'linux']"),
    ("p in ('a', 'b')", "p not in ('a',)"),
    ("sys.version_info[1] in {0, -1}", "sys.version_info[1] not in {0, -1}"),
    ("sys.version_info[1] in {-1: 0, 1: 1}", "sys.version_info[1] not in {-1: 1, 1: 0}"),
    ("len(sys.argv) > 0", "len(sys.argv) <= 0"),
    ("sys.version_info[:2] >= (3, 12)", "sys.version_info[:2] < (3, 12)"),
    ("p == os.name", "os.name != p"),
    ("p == 'win32' or p == 'linux'", "p != 'win32' and p != 'linux'"),
    ("flag is True", "flag is False"),
    ("flag", "flag == False"),
    ("flag == 0", "flag"),
    ("1 == flag", "not flag"),
    ("flag in {False}", "flag"),
])
def test_complementary_comparisons(tmp_path, first, second):
    init = (
        "import os, sys\np = sys.platform\nflag = p == 'win32'\n"
        f"if {first}: core = None\nif {second}: core = 0\n"
    )
    case = _Readers(init, _PACKAGE, init_loc=5)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("condition", [
    "sys.platform == sys.platform",
    "sys.platform is sys.platform",
    "sys.platform is not None",
    "sys.platform != ''",
    "sys.version_info >= (3, 12)",
    "sys.version_info[:2] >= (3, 12)",
    "sys.version_info.major >= 3",
    "sys.version_info[0] >= 3",
    "not sys.version_info[:0]",
    "not sys.version_info[2:2]",
    "sys.version_info[:] == sys.version_info",
    "flag in [1, 0]",
    "flag != -1",
    "flag is not None",
    "flag != ''",
    "flag != 9999999999999999999999999999999",
    "(3, 12) <= sys.version_info",
    "sys.platform == 'win32' or sys.platform != 'win32'",
    "not (flag and not flag)",
    "{'value'}",
    "{'value': 0}",
    "10 in range(999999999999999999999999999)",
])
def test_true_runtime_guards(tmp_path, condition):
    init = f"import sys\nflag = sys.platform == 'win32'\nif {condition}: core = 'runtime'\n"
    case = _Readers(init, _PACKAGE, _UPPER, init_loc=3)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("body", [
    "flag = (core := 'windows') if sys.platform == 'win32' else None\n"
    "if sys.platform != 'win32': core = 'unix'\n",
    "try:\n    if sys.platform == 'win32': core = 'windows'\nexcept ImportError: pass\n"
    "if sys.platform != 'win32': core = 'unix'\n",
    "try:\n    raise ImportError\nexcept ImportError:\n"
    "    if sys.platform == 'win32': core = 'windows'\nif sys.platform != 'win32': core = 'unix'\n",
    "try:\n    if sys.platform == 'win32': core = 'windows'\n    raise ImportError\n"
    "except ImportError:\n    if sys.platform != 'win32': core = 'unix'\n",
    "match sys.platform:\n    case 'win32': core = 'windows'\n"
    "if sys.platform != 'win32': core = 'unix'\n",
    "values = [(core := 'runtime') for i in (0, 1) if i == 1]\n",
    "for n in [0]:\n    if sys.platform == 'win32': core = 'windows'\n"
    "if sys.platform != 'win32': core = 'unix'\n",
    "from contextlib import nullcontext\nwith nullcontext():\n"
    "    if sys.platform == 'win32': core = 'windows'\nif sys.platform != 'win32': core = 'unix'\n",
    "flag: str | None = (core := 'windows') if sys.platform == 'win32' else None\n"
    "if sys.platform != 'win32': core = 'unix'\n",
    "if sys.platform == 'win32' or (core := 'unix'):\n"
    "    if sys.platform == 'win32': core = 'windows'\n",
    "if sys.platform == 'win32' and (core := 'windows'): pass\n"
    "if sys.platform != 'win32': core = 'unix'\n",
    "a = sys.platform == 'win32'\nb = sys.version_info >= (3, 14)\n"
    "if a and b: core = 'both'\nif not a: core = 'unix'\nif not b: core = 'old'\n",
    "class _Marker: pass\nif _Marker: core = 'runtime'\n",
    "def _marker(): pass\nif _marker: core = 'runtime'\n",
    "import typing\nclass _Local:\n    TYPE_CHECKING = True\n"
    "typing = _Local\nif typing.TYPE_CHECKING: core = 'runtime'\n",
    "flag = sys.platform == 'win32' and (core := 'windows')\nif not flag: core = 'unix'\n",
    "flag = sys.platform != 'win32' or (core := 'windows')\n"
    "if sys.platform != 'win32': core = 'unix'\n",
    "def _choose(): return 1\nx = y = _choose()\n"
    "if x: core = 'yes'\nif not y: core = 'no'\n",
    "if sys.platform == 'win32': title = 'windows'\nfor index in range(64):\n"
    "    if index == 63: core = 'runtime'\n",
    "a = [(val := x) for x in range(64)]\nfor index in range(10):\n"
    "    if index == 4: core = 'runtime'\n",
    "for i in range(64): pass\nfor n in range(3):\n    if n == 1: core = 'runtime'\n",
    "core = 'runtime'\nif sys.platform == 'linux':\n    if sys.platform == 'win32': del core\n",
    "if sys.platform == 'win32': core = 'win'\nif sys.platform != 'win32': core = 'other'\n"
    "if sys.platform == 'darwin' and sys.platform == 'linux': del core\n",
    "config = {'name': sys.platform}\nif config['name'] == 'win32': core = 'windows'\n"
    "if config['name'] != 'win32': core = 'unix'\n",
    "from typing import TYPE_CHECKING\nflags = {'type': TYPE_CHECKING}\n"
    "if not flags['type']: core = 'runtime'\n",
    "flags = {'first': False}\nflags['first'] = True\nif flags['first']: core = 'runtime'\n",
    "flags = alias = {'first': False}\nalias['first'] = True\n"
    "if flags['first']: core = 'runtime'\n",
    "flags = {'first': False}\nif sys.platform == 'win32': flags['first'] = True\n"
    "if flags['first'] == (sys.platform == 'win32'): core = 'runtime'\n",
])
def test_guarded_values_survive_control_flow(tmp_path, body):
    init = "import sys\n" + body
    case = _Readers(init, _PACKAGE, _UPPER, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("body, targets", [
    ("flags = [False]\nflags[0] = True\nif flags[0]: core = 'runtime'", _PACKAGE),
    ("flags = [True]\nflags[0] = False\nif flags[0]: core = 'unreachable'", _CHILD),
    ("flags = alias = [0]\nalias[-1] += 1\nif flags[0] == 1: core = 'runtime'", _PACKAGE),
    ("flags = [[False]]\nflags[0][0] = True\nif flags[0][0]: core = 'runtime'", _PACKAGE),
    ("flags = [1]\ndel flags[False]\nif not flags: core = 'runtime'", _PACKAGE),
    ("flags = [False]\nflags[:] = (True,)\nif flags[0]: core = 'runtime'", _PACKAGE),
    ("flags = [1, 0, 2]\nflags[::-2] = [0, 0]\nif not any(flags): core = 0", _PACKAGE),
    ("flags = [1, 1]\ndel flags[::2]\nif len(flags) == 1: core = None", _PACKAGE),
    (
        "flags = [False]\nif sys.platform == 'win32': flags[0] = True\n"
        "if flags[0] == (sys.platform == 'win32'): core = 'runtime'",
        _PACKAGE,
    ),
    (
        "flags = [0]\ntry:\n    flags[0] = 1\n    flags[999999999999999999999] = 2\n"
        "except IndexError:\n    if flags[0]: core = 'runtime'",
        _PACKAGE,
    ),
    ("try:\n    [][0] = 1\nexcept IndexError: core = 'runtime'", _PACKAGE),
    ("try:\n    [1][None] = 0\nexcept TypeError: core = 'runtime'", _PACKAGE),
    ("try:\n    [1][::0] = []\nexcept ValueError: core = 'runtime'", _PACKAGE),
    ("try:\n    [1][::2] = []\nexcept ValueError: core = 'runtime'", _PACKAGE),
    ("*items, flag = [0, 1, 2]\nif flag == 2 and items == [0, 1]: core = 0", _PACKAGE),
    ("[first, *rest] = [True]\nif first and not rest: core = 'runtime'", _PACKAGE),
    ("try:\n    a, b = [0]\nexcept ValueError: core = 'runtime'", _PACKAGE),
    ("try:\n    a, b = 0\nexcept TypeError: core = 'runtime'", _PACKAGE),
    ("try:\n    [1][::0] = 0\nexcept ValueError: core = 'runtime'", _PACKAGE),
    ("try:\n    [1][::0] = 0\nexcept ValueError: pass\nexcept TypeError: core = 0", _CHILD),
    ("try:\n    [1]['x':] = []\nexcept TypeError: core = 'runtime'", _PACKAGE),
    ("try:\n    [1][None]\nexcept TypeError: core = 'runtime'", _PACKAGE),
    ("flags = [False]\nflags[1:] += [True]\nif flags[-1]: core = 'runtime'", _PACKAGE),
    (
        "i = -1\nflags = [0, 0]\nflags[(i := i + 1)] += 1\n"
        "if i == 0 and flags[0]: core = 'runtime'",
        _PACKAGE,
    ),
    ("flags = [False] * 2\nflags[1] = True\nif any(flags): core = 0", _PACKAGE),
    ("flags = [*range(2), True]\nif flags[-1]: core = 'runtime'", _PACKAGE),
    ("flags = []\nflags.extend(range(3))\nif flags[1]: core = 'runtime'", _PACKAGE),
    ("flags = [False]\nflags[:] = range(3)\nif flags[-1] == 2: core = 0", _PACKAGE),
    ("flags = [v for v in (False,)]\nflags[0] = True\nif flags[0]: core = 0", _PACKAGE),
    ("flags = [1]\nflags.clear()\nif not flags: core = 0", _PACKAGE),
    ("flags = [True]\nif flags.pop(): core = 0", _PACKAGE),
    ("try:\n    [].pop()\nexcept IndexError: core = 0", _PACKAGE),
    ("flags = [0]\nflags.insert(0, True)\nif flags[0]: core = 0", _PACKAGE),
    ("flags = [0, 1]\nflags.remove(0)\nif flags[0]: core = 0", _PACKAGE),
    ("flags = [0, 1]\nflags.reverse()\nif flags[0]: core = 0", _PACKAGE),
    ("flags = [1, 0]\nflags.sort()\nif flags[1]: core = 0", _PACKAGE),
    ("flags = [1, 0]\nflags.sort(reverse=True)\nif flags[1]: core = 0", _CHILD),
    ("flags = [1, 0]\nflags.sort(reverse=None)\nif flags[1]: core = 0", _PACKAGE),
    ("flags = []\nflags.sort(key=0)\nif not flags: core = 0", _PACKAGE),
    ("flags = [1]\nb = flags.copy()\nflags.clear()\nif b[0]: core = 0", _PACKAGE),
    ("flags = [None]\nflags[0] = flags\nif flags[0] is flags: core = 0", _PACKAGE),
    ("flags = [None]\nflags[0] = flags\nif flags[0] is not flags: core = 0", _CHILD),
    ("flags = [0, 1]\nflags[0] += flags.pop()\nif flags == [1]: core = 0", _PACKAGE),
    ("flags = []\n_ = [flags.append(True) for i in (0,)]\nif flags: core = 0", _PACKAGE),
    (
        "nested = [0]\nfor i in range(1200): nested = [nested]\n"
        "flags = [0]\nflags[0] = True\nif flags[0]: core = 0",
        _PACKAGE,
    ),
    (
        "try:\n    [0].pop(99999999999999999999999999)\n"
        "except OverflowError: core = 0\nexcept Exception: pass",
        _PACKAGE,
    ),
    (
        "try:\n    flags = [1] * 99999999999999999999999999\n"
        "except OverflowError: core = 0\nexcept Exception: pass",
        _PACKAGE,
    ),
    ("a, *middle, b = range(5)\nif a == 0 and middle == [1, 2, 3] and b == 4: core = 0", _PACKAGE),
])
def test_list_bindings_and_failures(tmp_path, body, targets):
    init = "import sys\n" + body + "\n"
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("statement, error", [
    ("list([], [])", "TypeError"),
    ("[].append()", "TypeError"),
    ("[].extend()", "TypeError"),
    ("[1].pop(0, 0)", "TypeError"),
    ("[1].clear(None)", "TypeError"),
    ("[1].remove(0)", "ValueError"),
    ("[1].sort(key=0)", "TypeError"),
    ("[0].Sort()", "AttributeError"),
    ("[1][::0.0]", "TypeError"),
    ("[1][::0.0] = []", "TypeError"),
    ("[1] * 1.5", "TypeError"),
    ("[1] * None", "TypeError"),
    ("for i in enumerate(): pass", "TypeError"),
    ("for i in enumerate([1], 0, start=1): pass", "TypeError"),
    ("for i in enumerate([1], **None): pass", "TypeError"),
    ("for i in range(**None): pass", "TypeError"),
    ("for i in reversed(): pass", "TypeError"),
    ("for i in reversed(1, 2): pass", "TypeError"),
])
def test_list_and_loop_argument_fallbacks(tmp_path, statement, error):
    init = f"try:\n    {statement}\nexcept {error}: core = 0\nexcept Exception: pass\n"
    case = _Readers(init, _PACKAGE, init_loc=4)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("definition", [
    "def _identity[core](value: core) -> core: return value\n",
    "class _Values[core](list[core]): pass\n",
])
@pytest.mark.parametrize("targets", [_CHILD, _PACKAGE])
def test_type_parameters_are_local_to_definition(tmp_path, definition, targets):
    init = "label = 'generic definitions'\n" + definition
    if targets == _PACKAGE:
        init += "core = 'runtime'\n"
    reader = definition + "from sample import core\n"
    case = _Readers(init, targets, reader, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


def test_unrelated_branches_preserve_earlier_guard(tmp_path):
    middle = "".join(f"if sys.version_info[1] == {i}: other = {i}\n" for i in range(24))
    init = (
        "import sys\nif sys.platform == 'win32': core = 'windows'\n"
        f"{middle}if sys.platform != 'win32': core = 'unix'\n"
    )
    case = _Readers(init, _PACKAGE, _UPPER, init_loc=27)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("before, between", [(4, 0), (0, 12), (0, 24)])
def test_distinct_names_do_not_erase_child_shadowing(tmp_path, before, between):
    unrelated = [
        f"if sys.version_info[1] == {i}: other{i} = {i}\n"
        for i in range(before + between)
    ]
    init = (
        "import sys\n" + "".join(unrelated[:before])
        + "if sys.platform == 'win32': core = 'windows'\n"
        + "".join(unrelated[before:])
        + "if sys.platform != 'win32': core = 'unix'\n"
    )
    case = _Readers(init, _PACKAGE, _UPPER, init_loc=3 + before + between)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("count", [3, 4, 5, 8, 16])
@pytest.mark.parametrize("cleanup, target", [("", "__init__.py"), ("del core\n", "core.py")])
def test_independent_child_guards_keep_binding_and_order(tmp_path, count, cleanup, target):
    guards = "".join(f"if sys.argv[{i}:{i + 1}]: flag{i} = {i}\n" for i in range(count))
    init = (
        "import sys\nif sys.platform == 'win32': core = 'windows'\n"
        f"{guards}if sys.platform != 'win32': core = 'unix'\n{cleanup}"
    )
    root = _reader_project(tmp_path, _Readers(init, (target,)))
    for i in range(count):
        _make_py(root, f"flag{i}.py", "def name(): return 1\n")
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    metrics = {m.path: m for m in report.module_metrics}
    for i in range(6):
        assert metrics[f"read{i}.py"].imports == [target]
    assert metrics["__init__.py"].fan_in == (6 if target == "__init__.py" else 0)
    assert metrics["core.py"].fan_in == (6 if target == "core.py" else 0)
    assert _hubs(report) == [(target, 6, FindingSeverity.warning)]


@pytest.mark.parametrize("size", [0, 1, 63, 64, 65, 66, 1024, 10**27])
@pytest.mark.parametrize("comprehension", [False, True])
def test_last_iteration_can_bind_package_name(tmp_path, size, comprehension):
    if comprehension:
        init = f"names = [(core := 'runtime') for index in range({size}) if index == {size - 1}]\n"
    else:
        init = f"for index in range({size}):\n    if index == {size - 1}: core = 'runtime'\n"
    case = _Readers(init, _PACKAGE if size else _CHILD, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("init, targets", [
    ("for n in range(40, -80, -1):\n    if n == -79: core = 'runtime'\n", _PACKAGE),
    ("for n in range(40, -80, -1):\n    if n == -69: core = 'runtime'\n", _PACKAGE),
    ("for n in range(100):\n    if +69 == n: core = 'runtime'\n", _PACKAGE),
    ("for n in range(0, 100, 2):\n    if +69 == n: core = 'never'\n", _CHILD),
    (
        "for i in range(10000000000):\n    if i == 69:\n        core = 'runtime'\n"
        "        break\n",
        _PACKAGE,
    ),
    ("for i in range(200): pass\nelse:\n    if i == 199: core = 'runtime'\n", _PACKAGE),
    (f"for name in {['a'] * 65 + ['last']}:\n    if name == 'last': core = 'runtime'\n", _PACKAGE),
    (
        "try:\n    for i in range(0, 9, 0): pass\nexcept ValueError: core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "try:\n    for i in range(0, 0, 1): core = 0\nexcept ValueError: core = 1\n",
        _CHILD,
    ),
])
def test_loop_tail_and_invalid_steps(tmp_path, init, targets):
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("body, targets", [
    ("for key in {'ready': 1}:\n    if key == 'ready': core = 'runtime'", _PACKAGE),
    ("for key in {'ready'}:\n    if key == 'ready': core = 'runtime'", _PACKAGE),
    ("for key in list((1, 2)):\n    if key == 2: core = 'runtime'", _PACKAGE),
    ("for i in range(len(range(3))):\n    if i == 2: core = 'runtime'", _PACKAGE),
    ("for i in range(-10): core = 'unreachable'", _CHILD),
    ("for i in []: core = 'unreachable'\nelse: core = 'runtime'", _PACKAGE),
    ("try:\n    for i in None: pass\nexcept TypeError: core = 'runtime'", _PACKAGE),
    (f"for n in {[0] * 64 + [1, 0]}:\n    if n: core = 'runtime'", _PACKAGE),
    ("target = 75\nfor n in range(100):\n    if n == target: core = 'runtime'", _PACKAGE),
    ("for n in range(1000):\n    if n == 1000 - 2: core = 'runtime'", _PACKAGE),
    (
        "for n in range(10):\n    for i in range(10):\n"
        "        if n == i == 9: core = 'runtime'",
        _PACKAGE,
    ),
    ("i = 0\nwhile i < 3:\n    i += 1\n    if i == 2: core = 'runtime'", _PACKAGE),
    ("i = 0\nwhile i < 3:\n    i += 1\nelse:\n    if i == 3: core = 'runtime'", _PACKAGE),
    ("i = 0\nwhile i < 3:\n    i += 1\n    if i == 3: break\nelse: core = 0", _CHILD),
    ("i = 0\nwhile (i := i + 1) < 3:\n    continue\nif i == 3: core = 0", _PACKAGE),
    ("while False: core = 'unreachable'", _CHILD),
    ("while False: pass\nelse: core = None", _PACKAGE),
    ("flags = [0, 1]\nwhile flags:\n    if flags.pop(): core = 'runtime'", _PACKAGE),
    (
        "flags = [0, 0]\nfor flag in flags:\n"
        "    if flag: core = 'runtime'\n    flags[1] = 1",
        _PACKAGE,
    ),
    (
        "flags = alias = [0]\nfor flag in flags:\n"
        "    if flag: core = 'runtime'\n    else: alias.append(1)",
        _PACKAGE,
    ),
    (
        "flags = [0, 1]\nfor flag in flags:\n"
        "    if flag: core = 'unreachable'\n    flags.clear()",
        _CHILD,
    ),
    (
        "flags = [0, 1]\nfor flag in flags:\n"
        "    if flag: core = 'runtime'\n    flags = []",
        _PACKAGE,
    ),
    ("for n in [i for i in range(3)]:\n    if n == 2: core = 'runtime'", _PACKAGE),
    ("for i, flag in enumerate([False, True]):\n    if flag: core = 0", _PACKAGE),
    ("for a, b in zip([0, 1], [1, 1]):\n    if a == b: core = 0", _PACKAGE),
    ("for n in reversed(range(3)):\n    if n == 1: core = 0", _PACKAGE),
    ("import sys\nfor key in sys.platform: core = 'runtime'", _PACKAGE),
    ("import sys\nfor key in sys.version_info: core = 'runtime'", _PACKAGE),
    ("for i, v in enumerate(['seed'], start=-1):\n    if i == -1: core = 0", _PACKAGE),
    ("for i, v in enumerate(iterable=['a'], start=2):\n    if i == 2: core = 0", _PACKAGE),
    ("for i, v in enumerate(start=1, iterable=['a']):\n    if i == 1: core = 0", _PACKAGE),
    ("for a, b in zip([1, 2], [3, 4], strict=True):\n    if b == 4: core = 0", _PACKAGE),
    ("for a, b in zip([1, 2], [3], strict=False):\n    if b == 3: core = 0", _PACKAGE),
    (
        "try:\n    for a, b in zip([1, 2], [3], strict=True):\n        last = b\n"
        "except ValueError:\n    if last == 3: core = 0",
        _PACKAGE,
    ),
    (
        "try:\n    [(last := b) for a, b in zip([0, 1], [2], strict=True)]\n"
        "except ValueError:\n    if last == 2: core = 0",
        _PACKAGE,
    ),
    (
        "for a, b in zip([1, 2], [3], strict=True):\n"
        "    if b == 3:\n        core = 0\n        break",
        _PACKAGE,
    ),
    (
        "try:\n    for a, b in zip([1], [2, 3], strict=True): break\n"
        "except ValueError: core = 0",
        _CHILD,
    ),
    ("for i in range(2 ** 10):\n    if i == 100: core = 0", _PACKAGE),
    ("for i in range(*(0, 4)):\n    if i == 1: core = 0", _PACKAGE),
    ("for i in range(4):\n    if i % 2 == 0: core = 0", _PACKAGE),
    ("i = 1\nwhile i < 10:\n    i *= 2\n    if i == 8: core = 0", _PACKAGE),
    (
        "for i, (a, b) in enumerate(zip([1, 2], [1, 2])):\n"
        "    if i == 1 and a == b: core = 0",
        _PACKAGE,
    ),
    ("for n in range(1000000):\n    if n == 1000000 - 2: core = 'runtime'", _PACKAGE),
    ("step = 8000\nfor n in range(10000):\n    if n == step: core = 'runtime'", _PACKAGE),
    ("for i in range(10000000):\n    if i in [666, 888]: core = 'runtime'", _PACKAGE),
    ("for n in range(10000000):\n    if n > 9999 and n < 10001: core = 0", _PACKAGE),
    ("for n in range(100000):\n    if 100.5 < n < 101.5: core = 0", _PACKAGE),
    ("for n in range(10000000):\n    if n < 0: break\nelse: core = 0", _PACKAGE),
    ("core = 'runtime'\nfor i in range(0, 10000000, 2):\n    if i == 9999999: del core", _PACKAGE),
    ("for n in range(0, 10000000, 2):\n    if n == 9999999: core = 0", _CHILD),
    ("try:\n    for i in range(): pass\nexcept TypeError: core = 0", _PACKAGE),
    ("try:\n    for i in range(1, 4, 0.5): pass\nexcept TypeError: core = 0", _PACKAGE),
    ("try:\n    for i in range(0, 10, []): pass\nexcept TypeError: core = 0", _PACKAGE),
    (
        "try:\n    n = len(range(99999999999999999999999999))\nexcept OverflowError: core = 0",
        _PACKAGE,
    ),
    ("if range(100)[-1] == 99: core = 'runtime'", _PACKAGE),
])
def test_loop_bindings_follow_iteration_order(tmp_path, body, targets):
    init = "label = 'package loop'\n" + body + "\n"
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


def test_long_conditional_expression_keeps_binding(tmp_path):
    choices = "".join(f"'{i}' if sys.platform == 'platform{i}' else " for i in range(400))
    init = f"import sys\ncore = {choices}'other'\n"
    case = _Readers(init, _PACKAGE, _UPPER, init_loc=2)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


def test_long_negation_chain_keeps_binding(tmp_path):
    init = "if " + "not " * 1100 + "False: other = 1\nelse: core = 'runtime'\n"
    case = _Readers(init, _PACKAGE, _UPPER, init_loc=2)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("targets", [_PACKAGE, _CHILD])
def test_star_imported_typing_name_does_not_abort_scan(tmp_path, targets):
    code = "from typing import *\nalias = Any\nlabel = 'typing names'\n"
    init = code + ("core = 'runtime'\n" if targets == _PACKAGE else "")
    case = _Readers(
        init, targets, code + "from sample import core\n", init_loc=len(init.splitlines()),
    )
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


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


@pytest.mark.parametrize("init, targets", [
    (
        "try:\n    from .missing import parser\n"
        "except ImportError:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "try:\n    from . import missing\n"
        "except ModuleNotFoundError:\n    pass\n"
        "except ImportError:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "try:\n    raise ImportError('unavailable')\n"
        "except ValueError:\n    pass\n"
        "except ImportError:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "try:\n    raise ModuleNotFoundError\n"
        "except (ImportError, ValueError):\n    core = 'runtime'\n"
        "except Exception:\n    pass\n",
        _PACKAGE,
    ),
    (
        "error = ImportError('unavailable')\ntry:\n    raise error\n"
        "except ValueError:\n    pass\nexcept ImportError:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "for flag in [True]:\n    core = 'runtime'\n"
        "    if True:\n        break\nelse:\n    del core\n",
        _PACKAGE,
    ),
    (
        "for flag in [True]:\n    core = 'runtime'\n"
        "    if False:\n        break\nelse:\n    del core\n",
        _CHILD,
    ),
    (
        "core = 'runtime'\nfor index in range(10):\n"
        "    if index == 4:\n        break\nelse:\n    del core\n",
        _PACKAGE,
    ),
    (
        "core = 'runtime'\nfor index in range(100000000000000000000000):\n"
        "    try:\n        if index == 0:\n            break\n"
        "    finally:\n        label = 'done'\nelse:\n    del core\n",
        _PACKAGE,
    ),
    (
        "match 'runtime':\n    case core if False:\n        del core\n",
        _PACKAGE,
    ),
    (
        "import typing as first, typing as second\n"
        "if first is second:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "import typing as first, typing as second\n"
        "if first is not second:\n    core = 'runtime'\n",
        _CHILD,
    ),
    (
        "other: (core := 'runtime')\nlabel = 'an eager annotation'\n",
        _PACKAGE,
    ),
    (
        "core: (other := 'runtime')\nlabel = 'an eager annotation'\n",
        _CHILD,
    ),
])
def test_initializer_control_flow(tmp_path, init, targets):
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    for threshold in (8, 5):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        _check_readers(report, case, threshold)


@pytest.mark.parametrize("exports, target", [
    ("", "__init__.py"),
    ("__all__ = ['core']\n", "__init__.py"),
    ("__all__ = ('other',)\n", "core.py"),
    ("__all__ = []\n", "core.py"),
    ("__all__ = ['other'] + []\n", "core.py"),
    ("__all__ = []\n__all__ += ['other']\n", "core.py"),
    ("names = ['core']\n__all__ = [*names]\n", "__init__.py"),
    ("__all__ = []\n__all__.append('core')\n", "__init__.py"),
    ("__all__ = []\n__all__.extend(('core',))\n", "__init__.py"),
    ("__all__ = names = []\nnames.append('core')\n", "__init__.py"),
    ("__all__ = names = []\nnames += ['other']\n", "core.py"),
    ("__all__ = ['other']\n__all__[0] = 'core'\n", "__init__.py"),
    ("__all__ = ['core']\n__all__[-1] = 'other'\n", "core.py"),
    ("__all__ = ['core']\ndel __all__[:]\n", "core.py"),
])
def test_local_star_import_respects_exports(tmp_path, exports, target):
    init = "from .defaults import *\nlabel = 'application defaults'\n"
    root = _reader_project(tmp_path, _Readers(init, (target,)))
    _make_py(root, "defaults.py", "core = 'runtime'\nother = 0\n" + exports)

    for threshold in (8, 5):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        metrics = {m.path: m for m in report.module_metrics}
        assert metrics["__init__.py"].imports == ["defaults.py"]
        assert metrics["defaults.py"].fan_in == 1
        for i in range(6):
            assert metrics[f"read{i}.py"].imports == [target]
        assert metrics["__init__.py"].fan_in == (6 if target == "__init__.py" else 0)
        assert metrics["core.py"].fan_in == (6 if target == "core.py" else 0)
        expected = [(target, 6, FindingSeverity.warning)] if threshold == 5 else []
        assert _hubs(report) == expected


def test_child_reexport_through_ordinary_module(tmp_path):
    init = "from .bridge import exported as core\n"
    root = _reader_project(tmp_path, _Readers(init, _CHILD, _ITEM))
    _make_py(root, "bridge.py", "from . import core as exported\n")

    for threshold in (8, 5):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        metrics = {m.path: m for m in report.module_metrics}
        # The bridge itself is the seventh importer. The small initializer has no row.
        assert metrics["bridge.py"].imports == ["core.py"]
        assert metrics["core.py"].fan_in == 7
        for i in range(6):
            assert metrics[f"read{i}.py"].imports == ["core.py"]
        expected = [("core.py", 7, FindingSeverity.warning)] if threshold == 5 else []
        assert _hubs(report) == expected


def test_cached_import_uses_reassigned_package_attribute(tmp_path):
    init = "from . import core\ncore = 'runtime'\nimport sample.core as core\n"
    root = _reader_project(tmp_path, _Readers(init, _PACKAGE, _UPPER))
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    metrics = {m.path: m for m in report.module_metrics}
    assert metrics["__init__.py"].imports == ["core.py"]
    assert metrics["core.py"].fan_in == 1
    assert metrics["__init__.py"].fan_in == 6
    for i in range(6):
        assert metrics[f"read{i}.py"].imports == ["__init__.py"]
    assert _hubs(report) == [("__init__.py", 6, FindingSeverity.warning)]


def test_long_reexport_chain_keeps_child_identity(tmp_path):
    init = "from .bridge0 import exported as core\n"
    root = _reader_project(tmp_path, _Readers(init, _CHILD, _ITEM))
    for i in range(319):
        _make_py(root, f"bridge{i}.py", f"from .bridge{i + 1} import exported\n")
    _make_py(root, "bridge319.py", "from . import core as exported\n")

    report = assess_codebase(root)
    metrics = {m.path: m for m in report.module_metrics}
    for i in range(320):
        assert metrics[f"bridge{i}.py"].imports == ["core.py"]
    for i in range(6):
        assert metrics[f"read{i}.py"].imports == ["core.py"]
    assert metrics["core.py"].fan_in == 326
    assert _hubs(report) == [("core.py", 326, FindingSeverity.error)]


def test_circular_readers_see_package_during_initialization(tmp_path):
    init = (
        "core = 'runtime'\n"
        "from . import read0, read1, read2, read3, read4, read5\n"
        "del core\n"
    )
    root = _reader_project(tmp_path, _Readers(init, _PACKAGE, _UPPER))
    _make_py(root, "later.py", _ITEM)

    for threshold in (8, 5):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        metrics = {m.path: m for m in report.module_metrics}
        assert metrics["__init__.py"].imports == [f"read{i}.py" for i in range(6)]
        for i in range(6):
            assert metrics[f"read{i}.py"].imports == ["__init__.py"]
        assert metrics["later.py"].imports == ["core.py"]
        assert metrics["__init__.py"].fan_in == 6
        assert metrics["core.py"].fan_in == 1
        expected = [("__init__.py", 6, FindingSeverity.warning)] if threshold == 5 else []
        assert _hubs(report) == expected


@pytest.mark.parametrize("guard", [
    "from typing_extensions import TYPE_CHECKING\nif TYPE_CHECKING:",
    "import typing_extensions as t\nif t.TYPE_CHECKING:",
    "from typing_extensions import *\nif TYPE_CHECKING:",
])
def test_local_typing_extensions_supplies_guard(tmp_path, guard):
    _make_py(tmp_path, "typing_extensions.py", "TYPE_CHECKING = True\n")
    init = guard + "\n    core = 'runtime'\n"
    _reader_project(tmp_path, _Readers(init, _PACKAGE, _UPPER))
    for threshold in (8, 5):
        report = assess_codebase(tmp_path, thresholds={"hub_fan_in_warning": threshold})
        metrics = {m.path: m for m in report.module_metrics}
        assert metrics["sample/__init__.py"].imports == ["typing_extensions.py"]
        for i in range(6):
            assert metrics[f"sample/read{i}.py"].imports == ["sample/__init__.py"]
        assert metrics["sample/__init__.py"].fan_in == 6
        assert metrics["sample/core.py"].fan_in == 0
        expected = [("sample/__init__.py", 6, FindingSeverity.warning)] if threshold == 5 else []
        assert _hubs(report) == expected


@pytest.mark.parametrize("name, source, init", [
    (
        "typing", "TYPE_CHECKING = True\n",
        "from typing import TYPE_CHECKING\nif not TYPE_CHECKING: core = 'runtime'\n",
    ),
    (
        "typing_extensions", "TYPE_CHECKING = True\n",
        "import typing_extensions as t\nif not t.TYPE_CHECKING: core = 'runtime'\n",
    ),
    (
        "sys", "platform = ''\n",
        "from sys import platform\nif platform: core = 'runtime'\n",
    ),
    (
        "json", "def dumps(obj): return 'json'\n",
        "import json as core\nlabel = 'absolute import of the standard library'\n",
    ),
])
def test_package_child_does_not_shadow_absolute_import(tmp_path, name, source, init):
    root = _reader_project(tmp_path, _Readers(init, _PACKAGE))
    _make_py(root, f"{name}.py", source)
    for threshold in (5, 8):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        metrics = {m.path: m for m in report.module_metrics}
        assert metrics[f"{name}.py"].fan_in == 0
        assert metrics["__init__.py"].imports == []
        assert metrics["__init__.py"].fan_in == 6
        assert metrics["core.py"].fan_in == 0
        for i in range(6):
            assert metrics[f"read{i}.py"].imports == ["__init__.py"]
        expected = [("__init__.py", 6, FindingSeverity.warning)] if threshold == 5 else []
        assert _hubs(report) == expected


@pytest.mark.parametrize("init, targets", [
    (
        "import typing as t\nt.TYPE_CHECKING = True\nif t.TYPE_CHECKING: core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "import typing as t\nfrom types import SimpleNamespace\n"
        "t = SimpleNamespace(TYPE_CHECKING=True)\nif t.TYPE_CHECKING: core = 'runtime'\n",
        _PACKAGE,
    ),
    ("import sample as package\npackage.core = 'runtime'\n", _PACKAGE),
    ("import sys\nsys.modules[__name__].core = 'runtime'\n", _PACKAGE),
    ("import sample as package\ncore = 'runtime'\ndel package.core\n", _CHILD),
])
def test_initializer_attribute_writes(tmp_path, init, targets):
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)


@pytest.mark.parametrize("body, targets", [
    ("globals()['core'] = 'runtime'", _PACKAGE),
    ("locals()['core'] = 'runtime'", _PACKAGE),
    ("globals().setdefault('core', 'runtime')", _PACKAGE),
    ("globals().update(core='runtime')", _PACKAGE),
    ("globals().update({'core': None})", _PACKAGE),
    ("defaults = {'core': None}\nglobals().update({**defaults})", _PACKAGE),
    ("if 'core' not in globals(): core = 'runtime'", _PACKAGE),
    ("if 'core' not in vars(): core = 'runtime'", _PACKAGE),
    ("import sample\nvars(sample)['core'] = 'runtime'", _PACKAGE),
    ("import sample\nif not hasattr(sample, 'core'): core = 'runtime'", _PACKAGE),
    ("import sys\nsetattr(sys.modules[__name__], 'core', 'runtime')", _PACKAGE),
    ("core = 'runtime'\ndel globals()['core']", _CHILD),
    ("import sample\ncore = 'runtime'\ndelattr(sample, 'core')", _CHILD),
    ("import typing as t\nif not getattr(t, 'TYPE_CHECKING', True): core = 'x'", _PACKAGE),
    ("import typing as t\nif hasattr(t, 'TYPE_CHECKING'): core = 'x'", _PACKAGE),
    ("import typing as t\nif not vars(t)['TYPE_CHECKING']: core = 'x'", _PACKAGE),
    ("import typing as t\nif not t.__dict__['TYPE_CHECKING']: core = 'x'", _PACKAGE),
    ("from typing import TYPE_CHECKING as TC\nif not globals()['TC']: core = 'x'", _PACKAGE),
    ("import sys\nif getattr(sys, 'nonexistent', 0) == 0: core = 'runtime'", _PACKAGE),
    (
        "import sys\nif getattr(sys, 'platform') == 'win32': core = 'win'\n"
        "if sys.platform != 'win32': core = 'other'",
        _PACKAGE,
    ),
    (
        "import typing\nclass _Flags:\n    TYPE_CHECKING: bool = True\n"
        "typing = _Flags\nif typing.TYPE_CHECKING: core = 'runtime'",
        _PACKAGE,
    ),
    (
        "import typing as t\ngetattr = lambda *args: True\n"
        "if not getattr(t, 'TYPE_CHECKING'): core = 'never'",
        _CHILD,
    ),
])
def test_explicit_module_namespace_access(tmp_path, body, targets):
    init = "label = 'package namespace'\n" + body + "\n"
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("init", [
    "try:\n    import sys as core\nexcept ImportError:\n    pass\n",
    "try:\n    import json as core\nexcept ImportError:\n    pass\n",
    "try:\n    from typing import TYPE_CHECKING\nexcept ImportError:\n"
    "    TYPE_CHECKING = True\nif not TYPE_CHECKING: core = 'runtime'\n",
    "try:\n    from sys import made_up\nexcept ImportError:\n    core = 'runtime'\n",
    "try:\n    import sys.nonexistent as unused\nexcept ImportError:\n    core = 'runtime'\n",
    "try:\n    import typing.nonexistent\nexcept ImportError:\n    core = 'runtime'\n",
    "try:\n    import sys\n    from . import missing\nexcept ModuleNotFoundError:\n"
    "    pass\nexcept ImportError:\n    core = 'runtime'\n",
    "try:\n    import sys\n    raise ValueError\nexcept ImportError:\n    pass\n"
    "except Exception:\n    core = 'runtime'\n",
    "try:\n    from typing import TYPE_CHECKING as TC\nexcept ImportError:\n    pass\n"
    "else:\n    if not TC: core = 'runtime'\n",
])
def test_only_reachable_import_fallbacks_affect_bindings(tmp_path, init):
    case = _Readers(init, _PACKAGE, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    for threshold in (5, 8):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
        _check_readers(report, case, threshold)


@pytest.mark.parametrize("statement, error, targets", [
    ("from json import missing", "ImportError", _PACKAGE),
    ("from json import Loads", "ImportError", _PACKAGE),
    ("from json import loads", "ImportError", _CHILD),
    ("from tomllib import missing", "ImportError", _PACKAGE),
    ("from tomllib import loads as parser", "ImportError", _CHILD),
    ("from os import made_up", "ImportError", _PACKAGE),
    ("from math import missing", "ImportError", _PACKAGE),
    ("from pathlib import nonexistent", "ImportError", _PACKAGE),
    ("from pathlib import Path", "ImportError", _CHILD),
    ("from types import nonexistent", "ImportError", _PACKAGE),
    ("from json.decoder import nonexistent", "ImportError", _PACKAGE),
    ("from os.path import nonexistent", "ImportError", _PACKAGE),
    ("from collections import Counter", "ImportError", _CHILD),
    ("from collections.abc import Iterable", "ImportError", _CHILD),
    ("from importlib import resources", "ImportError", _CHILD),
    ("import urllib.Parse", "ModuleNotFoundError", _PACKAGE),
    ("import json.missing", "ModuleNotFoundError", _PACKAGE),
    ("import json.decoder", "ImportError", _CHILD),
    ("from json import tool", "ImportError", _CHILD),
    ("import os.path", "ImportError", _CHILD),
])
def test_standard_library_fallback_checks_imported_name(tmp_path, statement, error, targets):
    init = f"try:\n    {statement}\nexcept {error}:\n    core = 'runtime'\n"
    case = _Readers(init, targets, init_loc=4)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("name", [
    "ast", "collections", "collections.abc", "operator", "functools",
    "enum", "abc", "itertools", "importlib", "tokenize",
])
def test_missing_library_member_triggers_fallback(tmp_path, name):
    init = f"try:\n    from {name} import nonexistent\nexcept ImportError:\n    core = 0\n"
    case = _Readers(init, _PACKAGE, init_loc=4)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("name", [
    "json.decoder", "json.tool", "os.path", "collections.abc", "importlib.util",
    "importlib.resources", "urllib.parse", "xml.etree.ElementTree", "unittest.mock",
])
def test_existing_library_submodule_does_not_trigger_fallback(tmp_path, name):
    init = f"try:\n    import {name} as core\nexcept ImportError:\n    pass\n"
    case = _Readers(init, _PACKAGE, init_loc=4)
    root = _reader_project(tmp_path, case)
    _check_readers(assess_codebase(root, thresholds={"hub_fan_in_warning": 5}), case, 5)


@pytest.mark.parametrize("init, targets", [
    ("try:\n    value = 1 / 0\nexcept ZeroDivisionError:\n    core = 'runtime'\n", _PACKAGE),
    ("try:\n    assert False\nexcept AssertionError:\n    core = 'runtime'\n", _PACKAGE),
    ("try:\n    assert True\nexcept AssertionError:\n    core = 'runtime'\n", _CHILD),
    ("try:\n    core\nexcept NameError:\n    core = 'runtime'\n", _PACKAGE),
    ("try:\n    parser = missing\nexcept NameError:\n    core = 'runtime'\n", _PACKAGE),
    ("try:\n    parser = missing.upper()\nexcept NameError:\n    core = 'runtime'\n", _PACKAGE),
    (
        "import sys\ntry:\n    value = sys.absent\nexcept AttributeError:\n    core = 'x'\n",
        _PACKAGE,
    ),
    ("import sample\ntry:\n    sample.core\nexcept AttributeError:\n    core = 'x'\n", _PACKAGE),
    (
        "from types import SimpleNamespace\nholder = SimpleNamespace()\n"
        "try:\n    holder.value\nexcept AttributeError:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "errors = ()\ntry:\n    try:\n        raise ValueError\n"
        "    except errors[0]:\n        pass\nexcept IndexError:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    ("try:\n    del missing\nexcept NameError:\n    core = 'runtime'\n", _PACKAGE),
    ("try:\n    {}['core']\nexcept KeyError:\n    core = None\n", _PACKAGE),
    (
        "import sys\ntry:\n    sys.version_info[5]\nexcept IndexError:\n    core = None\n",
        _PACKAGE,
    ),
    ("try:\n    core = 'x'.upper()\nexcept ImportError:\n    pass\n", _PACKAGE),
    (
        "class _Missing(ImportError): pass\ntry:\n    raise _Missing()\n"
        "except TypeError:\n    pass\nexcept ImportError:\n    core = 'runtime'\n",
        _PACKAGE,
    ),
    (
        "class _Missing(ImportError): pass\ntry:\n    raise ImportError\n"
        "except _Missing:\n    core = 'wrong handler'\nexcept ImportError:\n    pass\n",
        _CHILD,
    ),
    (
        "try:\n    core = 'runtime'\n    value = (1,)[2]\n    del core\n"
        "except IndexError:\n    pass\n",
        _PACKAGE,
    ),
])
def test_initializer_exception_paths(tmp_path, init, targets):
    case = _Readers(init, targets, init_loc=len(init.splitlines()))
    root = _reader_project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)
