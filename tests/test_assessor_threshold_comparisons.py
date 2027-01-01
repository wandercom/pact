"""Compare assessment reports across thresholds on the same Python sources."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from pact import assessor
from pact.assessor import assess_codebase, render_assessment_markdown
from pact.schemas_assess import AssessmentCategory, AssessmentReport, ModuleMetrics
from pact.schemas_tasks import FindingSeverity
from tests.test_assessor import _make_py


@pytest.fixture
def shallow_project(tmp_path: Path) -> Path:
    root = tmp_path / "depth" / "sample"
    _make_py(root, "__init__.py", "")
    _make_py(root, "core.py", "".join(
        f"def part{i}():\n    value = {i}\n    value += 1\n    return value\n"
        for i in range(4)
    ))
    _make_py(root.parent, "tests/test_core.py", "def test_core(): pass\n")
    return root


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    root = tmp_path / "imports" / "sample"
    _make_py(root, "__init__.py", "")
    _make_py(root, "core.py", "def item():\n    return 1\n")
    return root


def _module_rows(markdown: str) -> list[str]:
    heading = "## Top Modules by Fan-In"
    assert markdown.count(heading) == 1
    table = markdown.split(heading)[1].strip().splitlines()
    assert table[:2] == [
        "| Module | LOC | Public | Depth | Fan-In | Fan-Out |",
        "|--------|-----|--------|-------|--------|---------|",
    ]
    return [line for line in table[2:] if line.startswith("|")]


def _check_depth(report: AssessmentReport, warning: bool):
    assert report.module_metrics == [
        ModuleMetrics(
            path="core.py", loc=16, public_functions=4, interface_size=4, depth_ratio=4.0,
        ),
    ]
    markdown = render_assessment_markdown(report)
    if warning:
        (finding,) = report.findings
        assert finding.category == AssessmentCategory.shallow_module
        assert finding.severity == FindingSeverity.warning
        assert (finding.module_path, finding.metric_value) == ("core.py", 4.0)
        assert "## Warnings (1)" in markdown
        assert "No architectural findings." not in markdown
    else:
        assert report.findings == []
        assert "No architectural findings." in markdown
        assert "## Warnings" not in markdown
    assert _module_rows(markdown) == ["| core.py | 16 | 4 | 4.0 | 0 | 0 |"]


def test_lowering_depth_threshold_keeps_the_module_row(shallow_project):
    before = assess_codebase(shallow_project, thresholds={"shallow_depth_ratio": 5})
    after = assess_codebase(shallow_project, thresholds={"shallow_depth_ratio": 4})
    _check_depth(before, warning=True)
    _check_depth(after, warning=False)


def test_json_metrics_survive_the_last_warning(shallow_project, monkeypatch, capsys):
    from pact.cli import main

    def assess_json(depth):
        monkeypatch.setattr("sys.argv", [
            "pact", "assess", str(shallow_project), "--json", "--threshold",
            f"shallow_depth_ratio={depth}",
        ])
        main()
        return json.loads(capsys.readouterr().out)

    before = assess_json(5)
    after = assess_json(4)
    assert len(before["findings"]) == 1
    assert after["findings"] == []
    assert before["module_metrics"] == after["module_metrics"] == [{
        "path": "core.py", "loc": 16, "public_functions": 4, "public_classes": 0,
        "interface_size": 4, "depth_ratio": 4.0, "fan_in": 0, "fan_out": 0, "imports": [],
    }]


@pytest.mark.parametrize("quiet", [False, True])
def test_markdown_keeps_twenty_highest_fan_in_modules(tmp_path, quiet):
    root = tmp_path / "sample"
    # Each module imports all later ones, so module i has exactly i readers.
    names = [f"test_part{i:02d}" for i in range(21)]
    for i, name in enumerate(names):
        imports = "".join(f"import {other}\n" for other in names[i + 1:])
        _make_py(root, f"{name}.py", imports + "value = 1\n")
    thresholds = {"hub_fan_in_warning": 21.0, "hub_fan_in_error": 22.0} if quiet else None
    report = assess_codebase(root, thresholds=thresholds)
    assert bool(report.findings) == (not quiet)
    rows = _module_rows(render_assessment_markdown(report))
    assert [(row.split("|")[1].strip(), int(row.split("|")[5])) for row in rows] == [
        (f"test_part{i:02d}.py", i) for i in range(20, 0, -1)
    ]


def _write_readers(root: Path, source: str):
    for i in range(6):
        _make_py(root, f"read{i}.py", source)


def _check_readers(
    report: AssessmentReport,
    targets: list[str],
    fan_in: dict[str, int],
    warning: bool,
    prefix: str = "",
):
    # A short initializer can be a dependency without having a metrics row.
    expected: dict[str, tuple[int, int, list[str]]] = {
        path: (count, 0, []) for path, count in fan_in.items()
    }
    for i in range(6):
        expected[f"{prefix}read{i}.py"] = (0, len(targets), sorted(targets))
    assert len(report.module_metrics) == len(expected)
    assert {
        m.path: (m.fan_in, m.fan_out, m.imports) for m in report.module_metrics
    } == expected
    hubs = [
        (f.module_path, f.metric_value, f.severity)
        for f in report.findings if f.category == AssessmentCategory.hub_dependency
    ]
    assert sorted(hubs) == sorted(
        (path, 6, FindingSeverity.warning)
        for path, count in fan_in.items() if warning and count == 6
    )


def _compare_readers(
    root: Path,
    source: str,
    targets: list[str],
    fan_in: dict[str, int],
    prefix: str = "",
):
    _write_readers(root / prefix, source)
    before = assess_codebase(root, thresholds={"hub_fan_in_warning": 8})
    after = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(before, targets, fan_in, warning=False, prefix=prefix)
    _check_readers(after, targets, fan_in, warning=True, prefix=prefix)
    assert before.module_metrics == after.module_metrics
    at_limit = assess_codebase(root, thresholds={"hub_fan_in_warning": 6})
    _check_readers(at_limit, targets, fan_in, warning=True, prefix=prefix)


@pytest.mark.parametrize("source", [
    pytest.param("from sample import core\n", id="absolute"),
    pytest.param("from . import core as local\n", id="relative"),
    pytest.param("from sample import core\nfrom . import core as local\n", id="both"),
])
def test_unbound_child_counts_once_per_reader(sample, source):
    _compare_readers(sample, source, ["core.py"], {"core.py": 6})


def test_relative_import_levels_distinguish_same_named_children(sample):
    _make_py(sample, "box/__init__.py", "")
    _make_py(sample, "box/core.py", "def item():\n    return 2\n")
    _compare_readers(
        sample, "from .. import core\nfrom . import core as local\n",
        ["core.py", "box/core.py"], {"core.py": 6, "box/core.py": 6}, prefix="box/",
    )


@pytest.mark.parametrize("initializer", [
    pytest.param("core: str\n", id="annotation"),
    pytest.param("[core for core in range(2)]\n", id="comprehension"),
    pytest.param("from . import core as core\n", id="direct-reexport"),
    pytest.param("from . import core\ncore = core or None\n", id="short-circuit-reexport"),
])
def test_short_initializer_leaves_child_as_target(sample, initializer):
    _make_py(sample, "__init__.py", initializer)
    _compare_readers(sample, "from sample import core\n", ["core.py"], {"core.py": 6})


@pytest.mark.parametrize("package", ["sample", "."])
@pytest.mark.parametrize("setup, condition", [
    pytest.param("", "not TYPE_CHECKING", id="negated"),
    pytest.param("", "(runtime := not TYPE_CHECKING)", id="assignment-expression"),
    pytest.param("flags = {'type': TYPE_CHECKING}\n", "not flags.get('type')", id="lookup"),
])
def test_runtime_guard_binds_package_value(sample, package, setup, condition):
    _make_py(sample, "__init__.py", (
        "from typing import TYPE_CHECKING\n"
        f"{setup}if {condition}:\n"
        "    core = 'runtime'\n"
    ))
    _compare_readers(
        sample, f"from {package} import core\ncore.upper()\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )


@pytest.mark.parametrize("mode, call, target, fan_in", [
    ("runtime", "upper", "__init__.py", {"__init__.py": 6, "core.py": 0}),
    ("Runtime", "item", "core.py", {"__init__.py": 0, "core.py": 6}),
])
def test_boolean_operand_selects_package_value(sample, mode, call, target, fan_in):
    _make_py(sample, "core.py", "def item(): return 1")
    _make_py(sample, "__init__.py", (
        "from typing import TYPE_CHECKING\n"
        f"mode = TYPE_CHECKING or '{mode}'\n"
        "if mode == 'runtime':\n"
        "    core = mode\n"
    ))
    _compare_readers(sample, f"from sample import core\ncore.{call}()", [target], fan_in)


@pytest.mark.parametrize("expression, condition", [
    ("not TYPE_CHECKING and 'runtime'", "mode == 'runtime'"),
    ("'' and (enabled := False)", "enabled and mode == ''"),
    ("TYPE_CHECKING or 42 or (enabled := False)", "enabled and mode == 42"),
    ("sys.platform or 'runtime'", "mode == 'darwin'"),
    ("sys.argv and b''", "mode == b''"),
])
def test_short_circuit_keeps_possible_runtime_binding(sample, expression, condition):
    _make_py(sample, "__init__.py", (
        "import sys\n"
        "from typing import TYPE_CHECKING\n"
        "enabled = True\n"
        f"mode = {expression}\n"
        f"if {condition}:\n"
        "    core = 'runtime'\n"
    ))
    _compare_readers(
        sample, "from sample import core\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )


@pytest.mark.parametrize("condition", [
    "sys.platform and TYPE_CHECKING",
    "not (sys.platform or 'runtime')",
    "(sys.platform or 'runtime') is False",
    "(sys.platform or 'runtime') is None",
    "(sys.platform and TYPE_CHECKING) is True",
    "(TYPE_CHECKING or {'type': TYPE_CHECKING}).get('type')",
    "({'type': TYPE_CHECKING} or {}).get('type')",
    "({} or {'type': TYPE_CHECKING}).get('type')",
    "(None and 'runtime') is not None",
    "(TYPE_CHECKING or 0) is False",
    "(-42 or 'unused') == 'unused'",
])
def test_short_circuit_rules_out_package_binding(sample, condition):
    _make_py(sample, "__init__.py", (
        "import sys\n"
        "from typing import TYPE_CHECKING\n"
        f"if {condition}:\n"
        "    core = 'unreachable'\n"
    ))
    _compare_readers(
        sample, "from . import core\ncore.item()\n",
        ["core.py"], {"__init__.py": 0, "core.py": 6},
    )


@pytest.mark.parametrize("setup, use, check", [
    pytest.param(
        "def configure():\n    global core\n    core = 'runtime'\n"
        "run = custom or configure\n",
        "run()\n", "", id="helper",
    ),
    pytest.param(
        "space = custom or globals()\n",
        "space['core'] = 'runtime'\n", "", id="namespace",
    ),
    pytest.param(
        "enabled = False\n"
        "pending = custom or ((enabled := True) for _ in (1,))\n",
        "next(pending)\n", "if enabled:\n    core = 'runtime'\n", id="generator",
    ),
    pytest.param(
        "enabled = False\n"
        "pending = custom or ((enabled := True) for _ in (1,))\n",
        "for _ in pending:\n    pass\n", "if enabled:\n    core = 'runtime'\n", id="iteration",
    ),
    pytest.param(
        "flags = {}\noptions = custom or flags\n",
        "options['run'] = True\n", "if flags:\n    core = 'runtime'\n", id="empty-mapping",
    ),
    pytest.param(
        "flags = {'run': False}\noptions = custom or flags\n",
        "options['run'] = True\n", "if flags['run']:\n    core = 'runtime'\n", id="mapping",
    ),
    pytest.param(
        "flags = {'run': False}\noptions = custom or flags\n",
        "options.update(run=True)\n", "if flags['run']:\n    core = 'runtime'\n", id="update",
    ),
    pytest.param(
        "flags = {'run': False}\noptions = custom or flags\n",
        "options.clear()\n", "if not flags:\n    core = 'runtime'\n", id="clear",
    ),
    pytest.param(
        "flags = {'run': False}\noptions = custom or flags\n",
        "options.pop('run')\n", "if not flags:\n    core = 'runtime'\n", id="pop",
    ),
    pytest.param(
        "flags = {'run': False}\noptions = custom or flags\n",
        "del options['run']\n", "if not flags:\n    core = 'runtime'\n", id="delete",
    ),
])
def test_short_circuit_fallback_has_effects_only_when_used(sample, setup, use, check):
    source = "import sys\ncustom = getattr(sys, 'custom', None)\n" + setup
    _make_py(sample, "__init__.py", source + check)
    _compare_readers(
        sample, "from sample import core\n",
        ["core.py"], {"__init__.py": 0, "core.py": 6},
    )
    _make_py(sample, "__init__.py", source + use + check)
    _compare_readers(
        sample, "from sample import core\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )


@pytest.mark.parametrize("fallback, mutation", [
    ("['value']", "clear()"),
    ("['value'] or []", "pop()"),
    ("{1}", "clear()"),
])
def test_short_circuit_container_can_change_before_guard(sample, fallback, mutation):
    _make_py(sample, "__init__.py", (
        "import sys\n"
        f"options = getattr(sys, 'custom', None) or {fallback}\n"
        f"options.{mutation}\n"
        "if not options:\n"
        "    core = 'runtime'\n"
    ))
    _compare_readers(
        sample, "from sample import core\ncore.upper()\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )


@pytest.mark.parametrize("package", ["sample", "."])
def test_type_checking_only_binding_leaves_child_as_target(sample, package):
    _make_py(sample, "__init__.py", (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    core = 'runtime'\n"
    ))
    _compare_readers(
        sample, f"from {package} import core\ncore.item()\n",
        ["core.py"], {"__init__.py": 0, "core.py": 6},
    )


@pytest.mark.parametrize("package", ["sample", "."])
def test_missing_inspect_name_binds_core_on_import_error(sample, package):
    _make_py(sample, "__init__.py", (
        "try:\n"
        "    from inspect import getargspec\n"
        "except ImportError:\n"
        "    core = 'runtime'\n"
    ))
    _compare_readers(
        sample, f"from {package} import core\ncore.upper()\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )


@pytest.mark.parametrize("package", ["sample", "."])
@pytest.mark.parametrize("alias, target, fan_in", [
    ("core", "__init__.py", {"__init__.py": 6, "core.py": 0}),
    ("parser", "core.py", {"__init__.py": 0, "core.py": 6}),
])
def test_import_fallback_uses_the_bound_alias(sample, package, alias, target, fan_in):
    _make_py(sample, "core.py", "def loads(text):\n    return text\n")
    _make_py(sample, "__init__.py", (
        "try:\n"
        f"    import tomllib as {alias}\n"
        "except ImportError:\n"
        f"    import json as {alias}\n"
    ))
    _compare_readers(sample, f"from {package} import core\ncore.loads\n", [target], fan_in)


@pytest.mark.parametrize("initializer, fan_in", [
    pytest.param(
        "import sys\n"
        "if sys.platform == 'win32':\n"
        "    core = 'winter'\n"
        "else:\n"
        "    core = 'summer'\n",
        {"__init__.py": 6, "core.py": 0, "leaf.py": 6}, id="both-branches",
    ),
    pytest.param("core = 'winter'\n", {"core.py": 0, "leaf.py": 6}, id="short"),
])
def test_resolve_each_name_in_one_import(sample, initializer, fan_in):
    _make_py(sample, "__init__.py", initializer)
    _make_py(sample, "leaf.py", "value = 1\n")
    _compare_readers(sample, "from sample import core, leaf\n", ["__init__.py", "leaf.py"], fan_in)


@pytest.mark.parametrize("package", ["sample", "."])
def test_child_importing_itself_adds_no_edge(sample, package):
    _make_py(sample, "core.py", f"from {package} import core\ndef item(): return 1\n")
    _compare_readers(sample, "from sample import core\n", ["core.py"], {"core.py": 6})


def test_later_value_replaces_direct_child_export(sample):
    _make_py(sample, "__init__.py", "from . import core as core\ncore = 'winter'\n")
    _compare_readers(
        sample, "from sample import core\ncore.upper()\n", ["__init__.py"], {"core.py": 0},
    )


def test_possible_runtime_value_is_not_resolved_by_executing_package(sample, monkeypatch):
    monkeypatch.syspath_prepend(str(sample.parent))
    marker = sample.parent / "executed"
    _make_py(sample, "__init__.py", (
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "if '--winter' in sys.argv:\n"
        "    core = 'winter'\n"
    ))
    _compare_readers(
        sample, "from sample import core\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )
    assert not marker.exists()


@pytest.mark.parametrize("module", ["child", "reader"])
def test_assessment_does_not_execute_source_modules(sample, module, monkeypatch):
    monkeypatch.syspath_prepend(str(sample.parent))
    marker = sample.parent / "executed"
    side_effect = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    source = "from sample import core\n"
    if module == "child":
        _make_py(sample, "core.py", side_effect + "def item():\n    return 1\n")
    else:
        source = side_effect + source
    _compare_readers(sample, source, ["core.py"], {"core.py": 6})
    assert not marker.exists()


@pytest.mark.parametrize("seed", range(10))
def test_threshold_sequence(shallow_project, sample, seed):
    _write_readers(sample, "from sample import core\n")
    projects = {
        shallow_project: ("shallow_depth_ratio", 5.0, 4.0),
        sample: ("hub_fan_in_warning", 8.0, 5.0),
    }
    actions = [
        (root, action) for root in projects
        for action in ("lower", "raise", "reset", "repeat", "concurrent")
    ] * 5
    random.Random(seed).shuffle(actions)
    defaults = assessor.DEFAULT_THRESHOLDS.copy()
    settings: dict[Path, dict[str, float] | None] = {root: None for root in projects}
    callers = []
    reports = []
    barrier = Barrier(2)

    def together(root, options):
        barrier.wait()
        if options is None:
            return assess_codebase(root)
        return assess_codebase(root, thresholds=options)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for step, (root, action) in enumerate(actions):
            key, high, low = projects[root]
            if action == "lower":
                settings[root] = {key: low}
            elif action == "raise":
                settings[root] = {key: high}
            elif action == "reset":
                settings[root] = None

            # Repeat reuses the same caller dictionary. Concurrent calls use
            # contrasting thresholds on the very same files.
            options = settings[root]
            if action == "concurrent":
                custom = {key: low}
                callers.append((custom, custom.copy()))
                default_run = pool.submit(together, root, None)
                custom_run = pool.submit(together, root, custom)
                results = [(default_run.result(), high), (custom_run.result(), low)]
            else:
                if options is not None:
                    callers.append((options, options.copy()))
                threshold = high if options is None else options[key]
                results = [(assess_codebase(root, thresholds=options), threshold)]

            for report, threshold in results:
                reports.append((root, threshold, report, report.model_dump_json()))
            context = (seed, step, action)
            assert assessor.DEFAULT_THRESHOLDS == defaults, context
            for supplied, original in callers:
                assert supplied == original, context
            for _, _, previous, snapshot in reports:
                assert previous.model_dump_json() == snapshot, context

    # Finish every action before checking the saved results against the two projects.
    for root, threshold, report, snapshot in reports:
        if root == shallow_project:
            _check_depth(report, warning=threshold == 5)
        else:
            _check_readers(report, ["core.py"], {"core.py": 6}, warning=threshold == 5)
            rows = _module_rows(render_assessment_markdown(report))
            assert rows[0] == "| core.py | 2 | 1 | 2.0 | 6 | 0 |"
            assert sorted(rows[1:]) == [
                f"| read{i}.py | 1 | 0 | 1.0 | 0 | 1 |" for i in range(6)
            ]
        assert report.model_dump_json() == snapshot


@pytest.mark.parametrize("source", [
    "import sample.core\n",
    "from sample import core\n",
    "from sample.core import item\n",
])
def test_checkout_name_does_not_hide_real_package(tmp_path, source):
    root = tmp_path / "sample"
    _make_py(root, "core.py", "def item(): return 1\n")
    _make_py(root, "sample/__init__.py", "")
    _make_py(root, "sample/core.py", "def item(): return 2\n")
    _compare_readers(root, source, ["sample/core.py"], {"core.py": 0, "sample/core.py": 6})


@pytest.mark.parametrize("package", ["sample", "."])
def test_initializer_reads_its_current_value_before_deleting_it(sample, package):
    _make_py(sample, "__init__.py", (
        "core = 'runtime'\n"
        f"from {package} import core as saved\n"
        "del core\n"
    ))
    _make_py(sample, "core.py", "from sample import saved\n")
    _write_readers(sample, "from sample import core\n")
    for threshold in (8, 5):
        report = assess_codebase(sample, thresholds={"hub_fan_in_warning": threshold})
        modules = {m.path: m for m in report.module_metrics}
        assert modules["__init__.py"].imports == []
        assert modules["__init__.py"].fan_in == 1
        assert modules["core.py"].imports == ["__init__.py"]
        assert modules["core.py"].fan_in == 6
        for i in range(6):
            assert modules[f"read{i}.py"].imports == ["core.py"]
        assert not any(f.category == AssessmentCategory.tight_coupling for f in report.findings)
        hubs = [
            (f.module_path, f.metric_value, f.severity)
            for f in report.findings if f.category == AssessmentCategory.hub_dependency
        ]
        assert hubs == ([] if threshold == 8 else [("core.py", 6, FindingSeverity.warning)])


@pytest.mark.parametrize("initializer", [
    pytest.param(
        "ready = False\n"
        "try:\n"
        "    if not ready:\n"
        "        ready = True\n"
        "        from inspect import getargspec\n"
        "except ImportError:\n"
        "    if ready:\n"
        "        core = 'runtime'\n",
        id="nested-import-failure",
    ),
    pytest.param(
        "ready = False\n"
        "try:\n"
        "    try:\n"
        "        ready = True\n"
        "        from inspect import getargspec\n"
        "    except ValueError:\n"
        "        pass\n"
        "except ImportError:\n"
        "    if ready:\n"
        "        core = 'runtime'\n",
        id="outer-import-handler",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "configure()\n",
        id="called-helper",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "run = configure or None\n"
        "run()\n",
        id="short-circuit-helper",
    ),
    pytest.param(
        "namespace = globals() or {}\n"
        "namespace['core'] = 'runtime'\n",
        id="short-circuit-namespace",
    ),
    pytest.param(
        "namespace = [] or globals()\n"
        "namespace['core'] = 'runtime'\n",
        id="short-circuit-empty-list",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "run = () or ([1] and configure)\n"
        "run()\n",
        id="short-circuit-nested-containers",
    ),
    pytest.param(
        "enabled = False\n"
        "pending = ((enabled := True) for _ in (0,)) or None\n"
        "next(pending)\n"
        "if enabled:\n"
        "    core = 'runtime'\n",
        id="short-circuit-generator",
    ),
    pytest.param(
        "from typing import TYPE_CHECKING\n"
        "enabled = True\n"
        "mode = TYPE_CHECKING or 'runtime'\n"
        "if mode == 'other' == (enabled := False):\n"
        "    pass\n"
        "if enabled:\n"
        "    core = mode\n",
        id="short-circuit-comparison",
    ),
    pytest.param(
        "enabled = True\n"
        "pending = ((enabled := False) for _ in (1,))\n"
        "if enabled:\n"
        "    core = 'runtime'\n",
        id="unconsumed-generator",
    ),
    pytest.param(
        "enabled = False\n"
        "pending = ((enabled := True) for _ in (1,))\n"
        "next(pending)\n"
        "if enabled:\n"
        "    core = 'runtime'\n",
        id="consumed-generator",
    ),
    pytest.param(
        "for value in ('runtime',):\n"
        "    core = value\n"
        "    break\n"
        "else:\n"
        "    del core\n",
        id="for-break",
    ),
    pytest.param(
        "while True:\n"
        "    core = 'runtime'\n"
        "    if core:\n"
        "        break\n"
        "else:\n"
        "    del core\n",
        id="while-break",
    ),
])
def test_reachable_initializer_value_keeps_readers(sample, initializer):
    _make_py(sample, "__init__.py", initializer)
    _compare_readers(
        sample, "from sample import core\ncore.upper()\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )


@pytest.mark.parametrize("initializer", [
    pytest.param(
        "import typing as t\n"
        "flags = t or None\n"
        "if flags.TYPE_CHECKING:\n"
        "    core = 'type only'\n",
        id="short-circuit-typing-alias",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n",
        id="uncalled-helper",
    ),
    pytest.param(
        "def configure():\n"
        "    core = 'local variable'\n"
        "configure()\n",
        id="local-variable",
    ),
    pytest.param(
        "from typing import TYPE_CHECKING\n"
        "def configure():\n"
        "    global core\n"
        "    if not TYPE_CHECKING:\n"
        "        return\n"
        "    core = 'type only'\n"
        "configure()\n",
        id="helper-returns-before-write",
    ),
    pytest.param(
        "ready = True\n"
        "try:\n"
        "    if ready:\n"
        "        ready = False\n"
        "        from inspect import getargspec\n"
        "except ImportError:\n"
        "    if ready:\n"
        "        core = 'unreachable'\n",
        id="flag-cleared-before-failure",
    ),
    pytest.param(
        "enabled = False\n"
        "pending = ((enabled := True) for _ in (1,))\n"
        "if enabled:\n"
        "    core = 'runtime'\n",
        id="deferred-assignment",
    ),
    pytest.param(
        "for value in ('runtime',):\n"
        "    core = value\n"
        "else:\n"
        "    del core\n",
        id="normal-completion",
    ),
    pytest.param(
        "ready = False\n"
        "while True:\n"
        "    if ready:\n"
        "        break\n"
        "    ready = True\n"
        "else:\n"
        "    core = 'unreachable'\n",
        id="break-on-second-iteration",
    ),
])
def test_initializer_does_not_leave_a_package_value(sample, initializer):
    _make_py(sample, "__init__.py", initializer)
    _compare_readers(
        sample, "from sample import core\ncore.item()\n",
        ["core.py"], {"__init__.py": 0, "core.py": 6},
    )


@pytest.mark.parametrize("earlier, later, target, initializer_count, child_count", [
    ("", "", "core.py", 0, 7),
    ("", "core = 'replacement'\nimport sample.core as again\n", "__init__.py", 6, 1),
    (
        "import sys\n"
        "if sys.platform == 'win32':\n"
        "    import sample.core as first\n",
        "", "core.py", 0, 7,
    ),
])
def test_first_child_load_installs_package_attribute(
    sample, earlier, later, target, initializer_count, child_count,
):
    _make_py(sample, "__init__.py", (
        "core = 'initial package value'\n"
        f"{earlier}"
        "import sample.core as loaded\n"
        f"{later}"
    ))
    _write_readers(sample, "from sample import core\n")
    for threshold in (8, 5):
        report = assess_codebase(sample, thresholds={"hub_fan_in_warning": threshold})
        modules = {m.path: m for m in report.module_metrics}
        assert modules["__init__.py"].imports == ["core.py"]
        assert modules["__init__.py"].fan_in == initializer_count
        assert modules["core.py"].fan_in == child_count
        for i in range(6):
            assert modules[f"read{i}.py"].imports == [target]
        hubs = [
            (f.module_path, f.metric_value, f.severity)
            for f in report.findings if f.category == AssessmentCategory.hub_dependency
        ]
        count = max(initializer_count, child_count)
        assert hubs == ([] if threshold == 8 else [(target, count, FindingSeverity.warning)])


@pytest.mark.parametrize("fallback, call, target, fan_in", [
    ("core", "upper", "__init__.py", {"__init__.py": 6, "core.py": 0}),
    ("parser", "item", "core.py", {"__init__.py": 0, "core.py": 6}),
])
def test_failed_attribute_lookup_reaches_its_handler(sample, fallback, call, target, fan_in):
    # Python 3.12 has no inspect.getargspec, so the handler supplies the name it assigns.
    _make_py(sample, "core.py", "def item(): return 1\n")
    _make_py(sample, "__init__.py", (
        "import inspect\n"
        "try:\n"
        "    spec = inspect.getargspec\n"
        "except AttributeError:\n"
        f"    {fallback} = 'runtime'\n"
    ))
    _compare_readers(sample, f"from sample import core\ncore.{call}()\n", [target], fan_in)


# A comment long enough for every initializer below to have a metrics row.
_MEASURED = "# This package initializer is measured as a module.\n"

# Python leaves `core` bound to a package value after importing each of these.
_PACKAGE_VALUES = [
    pytest.param(
        "data = {}\n"
        "try:\n"
        "    value = data['missing']\n"
        "except KeyError:\n"
        "    core = 'runtime'\n",
        id="missing-key",
    ),
    pytest.param(
        "try:\n"
        "    text = unicode\n"
        "except NameError:\n"
        "    core = str\n",
        id="missing-name",
    ),
    pytest.param(
        "try:\n"
        "    first, second = (1,)\n"
        "except ValueError:\n"
        "    core = 'runtime'\n",
        id="failed-unpacking",
    ),
    pytest.param(
        "import inspect\n"
        "try:\n"
        "    spec: inspect.getargspec\n"
        "except AttributeError:\n"
        "    core = 'runtime'\n",
        id="failed-annotation",
    ),
    pytest.param(
        "import inspect\n"
        "try:\n"
        "    try:\n"
        "        inspect.getargspec\n"
        "    except ValueError:\n"
        "        pass\n"
        "except AttributeError:\n"
        "    core = 'runtime'\n",
        id="inner-handler-does-not-match",
    ),
    pytest.param(
        "def probe():\n"
        "    raise KeyError\n"
        "try:\n"
        "    try:\n"
        "        probe()\n"
        "    except ValueError:\n"
        "        pass\n"
        "except Exception:\n"
        "    core = 'runtime'\n",
        id="helper-failure-passes-inner-handler",
    ),
    pytest.param(
        "import inspect\n"
        "core = 'runtime'\n"
        "try:\n"
        "    inspect.getargspec\n"
        "    del core\n"
        "except AttributeError:\n"
        "    pass\n",
        id="failure-before-deletion",
    ),
    pytest.param(
        "import inspect\n"
        "core = 'runtime'\n"
        "def probe():\n"
        "    global core\n"
        "    inspect.getargspec\n"
        "    del core\n"
        "try:\n"
        "    probe()\n"
        "except AttributeError:\n"
        "    pass\n",
        id="helper-fails-before-deletion",
    ),
    pytest.param(
        "import contextlib\n"
        "core = 'runtime'\n"
        "with contextlib.suppress(ValueError):\n"
        "    int('x')\n"
        "    del core\n",
        id="suppressed-failure-before-deletion",
    ),
    pytest.param(
        "ready = False\n"
        "for step in range(3):\n"
        "    if ready:\n"
        "        core = 'runtime'\n"
        "    ready = True\n",
        id="second-pass-of-for",
    ),
    pytest.param(
        "again = True\n"
        "ready = False\n"
        "while again:\n"
        "    if ready:\n"
        "        core = 'runtime'\n"
        "        again = False\n"
        "    ready = True\n",
        id="second-pass-of-while",
    ),
    pytest.param(
        "enabled = True\n"
        "unused = [enabled := False for _ in ()]\n"
        "if enabled:\n"
        "    core = 'runtime'\n",
        id="empty-comprehension-assigns-nothing",
    ),
    pytest.param(
        "flag = False\n"
        "unused = [(core := 'runtime') for flag in (True,) if flag]\n",
        id="comprehension-variable-hides-flag",
    ),
    pytest.param(
        "import collections\n"
        "pending = ((core := 'runtime') for _ in (1,))\n"
        "collections.deque(pending, maxlen=0)\n",
        id="generator-handed-to-a-consumer",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "callbacks = [configure]\n"
        "for callback in callbacks:\n"
        "    callback()\n",
        id="helper-called-from-a-list",
    ),
    pytest.param(
        "def now(function):\n"
        "    function()\n"
        "    return function\n"
        "@now\n"
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n",
        id="helper-called-by-its-decorator",
    ),
    pytest.param(
        "def keep(function):\n"
        "    return lambda: None\n"
        "core = 'runtime'\n"
        "@keep\n"
        "def clear():\n"
        "    global core\n"
        "    del core\n"
        "clear()\n",
        id="decorator-replaces-the-deleting-helper",
    ),
    pytest.param(
        "class Config:\n"
        "    def setup(self):\n"
        "        global core\n"
        "        core = 'runtime'\n"
        "Config().setup()\n",
        id="method",
    ),
    pytest.param(
        "class Config:\n"
        "    global core\n"
        "    core = 'runtime'\n",
        id="class-suite-global",
    ),
    pytest.param(
        "marks = False\n"
        "def check(*marks):\n"
        "    global core\n"
        "    if marks:\n"
        "        core = 'runtime'\n"
        "check(1)\n",
        id="variadic-parameter-hides-flag",
    ),
    pytest.param(
        "flags = {'run': False}\n"
        "def enable():\n"
        "    flags['run'] = True\n"
        "for step in (enable,):\n"
        "    step()\n"
        "if flags['run']:\n"
        "    core = 'runtime'\n",
        id="mapping-changed-by-an-indirect-call",
    ),
    pytest.param(
        "inner = {'run': False}\n"
        "flags = {'inner': inner}\n"
        "inner['run'] = True\n"
        "if flags['inner']['run']:\n"
        "    core = 'runtime'\n",
        id="mapping-read-through-its-holder",
    ),
    pytest.param("globals().update(core='runtime')\n", id="namespace-update"),
    pytest.param("vars()['core'] = 'runtime'\n", id="vars"),
    pytest.param("exec(\"core = 'runtime'\")\n", id="exec"),
    pytest.param(
        "import sys\n"
        "sys.modules[__name__].core = 'runtime'\n",
        id="module-object-attribute",
    ),
    pytest.param(
        "import sample\n"
        "sample.core = 'runtime'\n",
        id="attribute-set-on-the-package",
    ),
    pytest.param(
        "import sample\n"
        "setattr(sample, 'core', 'runtime')\n",
        id="setattr-on-the-package",
    ),
    pytest.param(
        "def clear():\n"
        "    global core\n"
        "    del core\n"
        "pending = (clear() for _ in (1,))\n"
        "core = 'first'\n"
        "list(pending)\n"
        "core = 'second'\n"
        "list(pending)\n",
        id="spent-generator-deletes-nothing",
    ),
    pytest.param(
        "ready = False\n"
        "match 1:\n"
        "    case value if (ready := True) and False:\n"
        "        pass\n"
        "    case _:\n"
        "        if ready:\n"
        "            core = 'runtime'\n",
        id="false-guard-falls-through",
    ),
    pytest.param("count: (core := int) = 1\n", id="assignment-in-annotation"),
    pytest.param(
        "try:\n"
        "    from ._speedups import setup\n"
        "except ImportError:\n"
        "    def setup():\n"
        "        global core\n"
        "        core = 'runtime'\n"
        "setup()\n",
        id="helper-defined-only-in-the-fallback",
    ),
    pytest.param(
        "import sys\n"
        "def configure():\n"
        "    pass\n"
        "if len(sys.argv) < 99:\n"
        "    def configure():\n"
        "        global core\n"
        "        core = 'runtime'\n"
        "configure()\n",
        id="helper-redefined-on-one-path",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "class Hooks:\n"
        "    run = configure\n"
        "Hooks.run()\n",
        id="helper-called-through-a-class-attribute",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "steps = [configure for _ in (1,)]\n"
        "steps[0]()\n",
        id="helper-collected-by-a-comprehension",
    ),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "table = {'first': configure}\n"
        "table[str(2)] = print\n"
        "table['first']()\n",
        id="helper-kept-in-a-changed-mapping",
    ),
]

# Python leaves `core` unbound after importing each of these.
_UNBOUND = [
    pytest.param(
        "try:\n"
        "    ready = True\n"
        "except Exception:\n"
        "    core = 'unreachable'\n",
        id="suite-cannot-fail",
    ),
    pytest.param(
        "import contextlib\n"
        "with contextlib.suppress(ValueError):\n"
        "    int('x')\n"
        "    other = 'skipped'\n",
        id="suppressed-failure-binds-nothing",
    ),
    pytest.param(
        "ready = False\n"
        "for step in range(3):\n"
        "    if ready:\n"
        "        core = 'unreachable'\n",
        id="flag-never-set-in-loop",
    ),
    pytest.param("unused = [(core := 'unreachable') for _ in ()]\n", id="empty-comprehension"),
    pytest.param(
        "def configure():\n"
        "    global core\n"
        "    core = 'runtime'\n"
        "callbacks = [configure]\n",
        id="helper-listed-but-never-called",
    ),
    pytest.param(
        "class Config:\n"
        "    core = 'class attribute'\n",
        id="class-suite-local",
    ),
    pytest.param(
        "flags = {'run': False}\n"
        "def enable():\n"
        "    flags['run'] = True\n"
        "if flags['run']:\n"
        "    core = 'unreachable'\n",
        id="mapping-helper-never-called",
    ),
    pytest.param("found = globals().get('core')\n", id="namespace-read"),
    pytest.param(
        "try:\n"
        "    from ._speedups import setup\n"
        "except ImportError:\n"
        "    def setup():\n"
        "        global other\n"
        "        other = 'runtime'\n"
        "setup()\n",
        id="fallback-helper-binds-another-name",
    ),
]


@pytest.mark.parametrize("initializer", _PACKAGE_VALUES)
def test_indirectly_reached_package_value_keeps_readers(sample, initializer):
    _make_py(sample, "__init__.py", _MEASURED + initializer)
    _compare_readers(
        sample, "from sample import core\n",
        ["__init__.py"], {"__init__.py": 6, "core.py": 0},
    )


@pytest.mark.parametrize("initializer", _UNBOUND)
def test_unreached_binding_leaves_child_as_target(sample, initializer):
    _make_py(sample, "__init__.py", _MEASURED + initializer)
    _compare_readers(
        sample, "from sample import core\ncore.item()\n",
        ["core.py"], {"__init__.py": 0, "core.py": 6},
    )


@pytest.mark.parametrize("first, target, initializer_count", [
    ("from . import leaf\n", "__init__.py", 6),
    ("", "core.py", 0),
])
def test_sibling_may_already_have_loaded_the_child(sample, first, target, initializer_count):
    # Only the first load of a child installs it on the package. Once leaf.py
    # has loaded it, the later import leaves the replacement value in place.
    _make_py(sample, "leaf.py", "import sample.core\n")
    _make_py(sample, "__init__.py", (
        f"{_MEASURED}{first}"
        "core = 'replacement'\n"
        "import sample.core\n"
    ))
    _write_readers(sample, "from sample import core\n")
    for threshold in (9, 5):
        report = assess_codebase(sample, thresholds={"hub_fan_in_warning": threshold})
        modules = {m.path: m for m in report.module_metrics}
        assert modules["__init__.py"].fan_in == initializer_count
        for i in range(6):
            assert modules[f"read{i}.py"].imports == [target]
        hubs = [
            f.module_path for f in report.findings
            if f.category == AssessmentCategory.hub_dependency
        ]
        assert hubs == ([] if threshold == 9 else [target])
