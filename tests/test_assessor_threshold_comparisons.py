"""Threshold changes must preserve module metrics and runtime import targets."""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import pytest

from pact.assessor import DEFAULT_THRESHOLDS, assess_codebase, render_assessment_markdown
from pact.schemas_assess import AssessmentCategory
from pact.schemas_tasks import FindingSeverity

ORIGINAL_DEFAULTS = DEFAULT_THRESHOLDS.copy()


class Readers(NamedTuple):
    initializer: str
    targets: tuple[str, ...] = ("core.py",)
    reader: str = "from sample import core\n"
    core: str = "def item():\n    return 1\n"


TYPE_IMPORT = "from typing import TYPE_CHECKING\n"
FALLBACK = (
    "try:\n"
    "    import tomllib as {}\n"
    "except ImportError:\n"
    "    import json as {}\n"
)
LOADS = "def loads(data):\n    return data\n"
READ_LOADS = "from sample import core\nparse = core.loads\n"
CASES = {
    "empty": Readers(""),
    "runtime": Readers(
        TYPE_IMPORT + "if not TYPE_CHECKING:\n    core = 'runtime'\n",
        ("__init__.py",),
        "from sample import core\ncore.upper()\n",
    ),
    "typing_only": Readers(
        TYPE_IMPORT + "if TYPE_CHECKING:\n    core = 'runtime'\n",
        reader="from sample import core\ncore.item()\n",
    ),
    "platform": Readers(
        "import sys\n"
        "if sys.platform == 'win32':\n"
        "    core = 'windows'\n"
        "else:\n"
        "    core = 'unix'\n",
        ("__init__.py", "leaf.py"),
        "from sample import core, leaf\n",
    ),
    "fallback_core": Readers(
        FALLBACK.format("core", "core"), ("__init__.py",), READ_LOADS, LOADS,
    ),
    "fallback_parser": Readers(
        FALLBACK.format("parser", "parser"), ("core.py",), READ_LOADS, LOADS,
    ),
    "annotation": Readers("core: str\n"),
    "comprehension": Readers("values = [core for core in range(3)]\n"),
    "reexport": Readers("from . import core as core\n"),
    "duplicate": Readers("", reader="from . import core as local\nfrom sample import core\n"),
    "relative_only": Readers("", reader="from . import core as local\n"),
}


def _project(parent: Path, case: Readers | None) -> Path:
    root = parent / "sample"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text(case.initializer if case else "")
    if case is None:
        (root / "core.py").write_text("".join(
            f"def calculate{i}():\n    x = 1\n    y = 2\n    return x + y\n"
            for i in range(4)
        ))
        (parent / "tests").mkdir()
        (parent / "tests/test_core.py").write_text("def test_core():\n    assert True\n")
    else:
        (root / "core.py").write_text(case.core)
        if "leaf.py" in case.targets:
            (root / "leaf.py").write_text("value = 1\n")
        for i in range(6):
            (root / f"read{i}.py").write_text(case.reader)
    return root


def _rows(report):
    markdown = render_assessment_markdown(report)
    assert markdown.count("## Top Modules by Fan-In") == 1
    return markdown.split("## Top Modules by Fan-In")[1].strip().splitlines()[2:]


def _check_depth(report, threshold):
    (core,) = report.module_metrics
    assert (core.path, core.loc, core.public_functions, core.interface_size) == ("core.py", 16, 4, 4)
    assert (core.depth_ratio, core.fan_in, core.fan_out, core.imports) == (4.0, 0, 0, [])
    if threshold == 5:
        (finding,) = report.findings
        assert finding.category == AssessmentCategory.shallow_module
        assert finding.severity == FindingSeverity.warning
        assert (finding.module_path, finding.metric_value) == ("core.py", 4.0)
    else:
        assert report.findings == []
        assert "No architectural findings." in render_assessment_markdown(report)
    assert _rows(report) == ["| core.py | 16 | 4 | 4.0 | 0 | 0 |"]


def test_removing_only_warning_keeps_metrics(tmp_path):
    root = _project(tmp_path, None)
    before = assess_codebase(root, thresholds={"shallow_depth_ratio": 5})
    after = assess_codebase(root, thresholds={"shallow_depth_ratio": 4})
    assert json.loads(before.model_dump_json())["module_metrics"] == json.loads(
        after.model_dump_json()
    )["module_metrics"]
    _check_depth(before, 5)
    _check_depth(after, 4)


def _check_readers(report, case, threshold):
    modules = {m.path: m for m in report.module_metrics}
    rows = _rows(report)
    expected = []
    for i in range(6):
        reader = modules[f"read{i}.py"]
        assert reader.imports == list(case.targets)
        assert (reader.fan_in, reader.fan_out) == (0, len(case.targets))
        lines = len(case.reader.splitlines())
        expected.append(f"| read{i}.py | {lines} | 0 | {lines:.1f} | 0 | {len(case.targets)} |")

    def check_target(path, lines, public):
        count = 6 if path in case.targets else 0
        module = modules[path]
        assert (module.fan_in, module.fan_out, module.imports) == (count, 0, [])
        expected.append(f"| {path} | {lines} | {public} | {lines:.1f} | {count} | 0 |")

    check_target("core.py", 2, 1)
    if len(case.initializer) >= 50:
        check_target("__init__.py", len(case.initializer.splitlines()), 0)
    if "leaf.py" in case.targets:
        check_target("leaf.py", 1, 0)
    assert sorted(rows) == sorted(expected)
    hubs = sorted(
        (f.module_path, f.metric_value, f.severity)
        for f in report.findings if f.category == AssessmentCategory.hub_dependency
    )
    assert hubs == [
        (path, 6, FindingSeverity.warning) for path in case.targets if threshold == 5
    ]


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize("threshold", [8, 5])
def test_reader_dependencies(tmp_path, case, threshold):
    root = _project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
    _check_readers(report, case, threshold)


@pytest.mark.parametrize("case", [
    Readers(
        "import sys\n"
        "match sys.platform:\n"
        "    case 'win32':\n"
        "        core = 'windows'\n"
        "    case _:\n"
        "        core = 'unix'\n",
        ("__init__.py",),
        "from sample import core\ncore.upper()\n",
    ),
    Readers(
        TYPE_IMPORT + "match 1:\n    case _ if TYPE_CHECKING:\n        core = 'typing'\n",
        reader="from sample import core\ncore.item()\n",
    ),
], ids=["platform", "typing_only"])
@pytest.mark.parametrize("threshold", [8, 5])
def test_match_reader_dependencies(tmp_path, case, threshold):
    root = _project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": threshold})
    _check_readers(report, case, threshold)


@pytest.mark.parametrize("case", [
    Readers(
        TYPE_IMPORT + "match TYPE_CHECKING:\n    case False:\n        core = 'runtime'\n",
        ("__init__.py",),
        "from sample import core\ncore.upper()\n",
    ),
    Readers(
        TYPE_IMPORT + "match TYPE_CHECKING:\n    case True:\n        core = 'typing'\n",
        reader="from sample import core\ncore.item()\n",
    ),
], ids=["runtime", "typing_only"])
def test_match_type_checking(tmp_path, case):
    root = _project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)


@pytest.mark.parametrize(("source", "target"), [
    ("match TYPE_CHECKING:\n    case 0:\n        core = 1\n", "__init__.py"),
    ("match 0:\n    case False:\n        core = 1\n", "core.py"),
    ("match None:\n    case None:\n        core = 1\n", "__init__.py"),
    ("match -2:\n    case -1 | -2:\n        core = 1\n", "__init__.py"),
    ("match '':\n    case '':\n        core = 1\n", "__init__.py"),
    ("match 'False':\n    case False:\n        core = 1\n", "core.py"),
    ("match TYPE_CHECKING:\n    case core if core:\n        pass\n", "__init__.py"),
    ("match [False]:\n    case [False]:\n        core = 1\n", "__init__.py"),
    ("match TYPE_CHECKING:\n    case bool():\n        core = 1\n", "__init__.py"),
    ("match TYPE_CHECKING:\n    case bool(False):\n        core = 1\n", "__init__.py"),
    (
        "match TYPE_CHECKING:\n"
        "    case {}:\n        from . import core\n"
        "    case False:\n        core = 'runtime'\n"
        "    case _:\n        from . import core\n",
        "__init__.py",
    ),
    ("for unused in ():\n    from . import core\n", "core.py"),
    ("try:\n    core = 1\nexcept Exception:\n    import sample.core\n", "__init__.py"),
    (
        "match TYPE_CHECKING:\n    case []:\n        pass\n    case False:\n        core = 1\n",
        "__init__.py",
    ),
    (
        "match TYPE_CHECKING:\n"
        "    case (False as flag) | (True as flag) if not flag:\n        core = 1\n",
        "__init__.py",
    ),
    (
        "import sys\nif sys.platform == 'win32':\n    flag = True\nelse:\n    flag = False\n"
        "match flag:\n    case True:\n        core = 1\n    case False:\n        core = 2\n",
        "__init__.py",
    ),
    (
        "import typing as t\nmatch t.TYPE_CHECKING:\n"
        "    case True:\n        pass\n"
        "    case False as flag if not flag:\n        core = 1\n"
        "    case _:\n        pass\n",
        "__init__.py",
    ),
    (
        "match TYPE_CHECKING:\n"
        "    case False if TYPE_CHECKING:\n        pass\n"
        "    case False:\n        core = 1\n",
        "__init__.py",
    ),
    (
        "match TYPE_CHECKING:\n"
        "    case False:\n        pass\n"
        "    case _:\n        core = 1\n",
        "core.py",
    ),
    ("if TYPE_CHECKING == 0:\n    core = 1\n", "__init__.py"),
    ("if 0.0 != TYPE_CHECKING:\n    core = 1\n", "core.py"),
    ("if TYPE_CHECKING == '':\n    core = 1\n", "core.py"),
    ("if TYPE_CHECKING == 0 == False:\n    core = 1\n", "__init__.py"),
    ("if TYPE_CHECKING < 1:\n    core = 1\n", "__init__.py"),
    ("if TYPE_CHECKING in (False,):\n    core = 1\n", "__init__.py"),
    ("flag = True\nflag |= False\nif flag:\n    core = 1\n", "__init__.py"),
    ("for i in (1,):\n    core = 1\n", "__init__.py"),
    ("for i in []:\n    core = 1\n", "core.py"),
    ("for core in range(2, -1, -1):\n    pass\n", "__init__.py"),
    ("for core in range(0):\n    pass\n", "core.py"),
    ("for core in range(100000000000000000000):\n    pass\n", "__init__.py"),
    ("for i in ():\n    pass\nelse:\n    core = 1\n", "__init__.py"),
    ("for i in [1]:\n    break\nelse:\n    core = 1\n", "core.py"),
    ("for i in [1]:\n    continue\n    core = 1\n", "core.py"),
    ("for flag in [False]:\n    if not flag:\n        core = 1\n", "__init__.py"),
    ("for core in [*('val',)]:\n    pass\n", "__init__.py"),
    ("items = ['runtime']\nfor core in items:\n    pass\n", "__init__.py"),
    ("for i in range(2):\n    if i == 1:\n        core = 1\n", "__init__.py"),
    ("for i in (1, 2):\n    if i:\n        core = 1\n", "__init__.py"),
    (
        "for i in (1,):\n    try:\n        break\n    finally:\n        core = 1\n",
        "__init__.py",
    ),
    ("range = lambda n: []\nfor core in range(1):\n    pass\n", "core.py"),
    ("try:\n    core = 'runtime'\nexcept ImportError:\n    pass\n", "__init__.py"),
    ("try:\n    pass\nexcept Exception:\n    core = 1\n", "core.py"),
    ("try:\n    raise ImportError\nexcept ImportError:\n    core = 1\n", "__init__.py"),
    ("try:\n    core = int('bad')\nexcept ValueError:\n    pass\n", "core.py"),
    ("try:\n    core = 1\n    int('bad')\nexcept ValueError:\n    pass\n", "__init__.py"),
    ("try:\n    core = []\nexcept ImportError:\n    pass\n", "__init__.py"),
    (
        "try:\n    raise ValueError\n"
        "except TypeError:\n    pass\nexcept ValueError:\n    core = 1\n",
        "__init__.py",
    ),
    (
        "try:\n    import json as core\n"
        "except Exception:\n    core = 1\nexcept ImportError:\n    pass\n",
        "__init__.py",
    ),
    (
        "try:\n    raise ModuleNotFoundError\n"
        "except (ImportError, ValueError):\n    core = 1\nexcept Exception:\n    pass\n",
        "__init__.py",
    ),
])
def test_reachable_package_bindings(tmp_path, source, target):
    case = Readers(TYPE_IMPORT + source, (target,))
    root = _project(tmp_path, case)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    _check_readers(report, case, 5)


def test_small_initializer_supplies_value_without_execution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = _project(tmp_path, Readers("core = 'runtime'\nopen('marker', 'w').close()\n"))
    report = assess_codebase(root)
    assert not (tmp_path / "marker").exists()
    modules = {m.path: m for m in report.module_metrics}
    assert modules["core.py"].fan_in == 0
    for i in range(6):
        assert modules[f"read{i}.py"].imports == ["__init__.py"]


def test_child_importing_itself_has_no_edge(tmp_path):
    root = _project(tmp_path, Readers("", core="from sample import core\n"))
    modules = {m.path: m for m in assess_codebase(root).module_metrics}
    assert modules["core.py"].imports == []
    assert modules["core.py"].fan_out == 0
    assert modules["core.py"].fan_in == 6


def test_clean_table_keeps_twenty_highest_fan_in_modules(tmp_path):
    root = tmp_path / "sample"
    root.mkdir()
    for i in range(21):
        source = "import test_part20\n" if i == 0 else "value = 1\n"
        (root / f"test_part{i:02}.py").write_text(source)
    report = assess_codebase(root)
    assert report.findings == []
    rows = _rows(report)
    assert len(rows) == 20
    assert rows[0] == "| test_part20.py | 1 | 0 | 1.0 | 1 | 0 |"


def test_seeded_threshold_actions(tmp_path):
    projects = {"depth": None, **CASES}
    roots = {name: _project(tmp_path / name, case) for name, case in projects.items()}
    assert DEFAULT_THRESHOLDS == ORIGINAL_DEFAULTS
    saved = []
    completed = 0

    def run(name, settings):
        original = settings.copy() if settings is not None else None
        report = assess_codebase(roots[name], thresholds=settings)
        assert settings == original
        assert DEFAULT_THRESHOLDS == ORIGINAL_DEFAULTS
        return name, settings, original, report, report.model_dump_json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in range(10):
            rng = random.Random(seed)
            names = list(projects) * 4 + rng.choices(list(projects), k=2)
            rng.shuffle(names)
            current: dict[str, dict[str, float] | None] = dict.fromkeys(projects)
            actions = ["change", "reset", "repeat", "concurrent", "change"] * 10
            rng.shuffle(actions)
            for name, action in zip(names, actions, strict=True):
                key, high, low = (
                    ("shallow_depth_ratio", 5, 4) if name == "depth"
                    else ("hub_fan_in_warning", 8, 5)
                )
                if action == "concurrent":
                    first = pool.submit(run, name, None)
                    second = pool.submit(run, name, {key: low})
                    saved.extend([first.result(), second.result()])
                else:
                    if action == "change":
                        current[name] = {key: high if current[name] == {key: low} else low}
                    elif action == "reset":
                        current[name] = None
                    saved.append(run(name, current[name]))
                completed += 1

    assert completed == 500
    assert len(saved) == 600
    assert DEFAULT_THRESHOLDS == ORIGINAL_DEFAULTS
    for name, settings, original, report, snapshot in saved:
        assert settings == original
        assert report.model_dump_json() == snapshot
        case = projects[name]
        if case is None:
            _check_depth(report, (settings or {}).get("shallow_depth_ratio", 5))
        else:
            _check_readers(report, case, (settings or {}).get("hub_fan_in_warning", 8))


@pytest.mark.parametrize(("initializer", "reader", "extra", "targets"), [
    (
        "core = 'package value'  # supplied by the initializer\n",
        "from sample import core\n",
        {"sample.py": "value = 1\n"},
        ["__init__.py"],
    ),
    (
        "",
        "from sample.helpers import core\n",
        {"helpers.py": "core = 1\n", "helpers/core.py": "value = 1\n"},
        ["helpers.py"],
    ),
    (
        "ready = True\n",
        "ready = False\nfrom . import ready\nif ready:\n    from . import core\n",
        {},
        ["__init__.py", "core.py"],
    ),
    (
        "ready = False\n",
        "ready = True\nfrom . import ready\nif ready:\n    from . import core\n",
        {},
        ["__init__.py"],
    ),
    (
        "try:\n    core = 1\n    import optional_backend\nexcept ImportError:\n    pass\n",
        "from sample import core\n",
        {},
        ["__init__.py"],
    ),
    (
        "try:\n    import json as core\nexcept ImportError:\n    raise\n",
        "from sample import core\n",
        {},
        ["__init__.py"],
    ),
    (
        TYPE_IMPORT + "if TYPE_CHECKING is False and not TYPE_CHECKING:\n    core = 1\n",
        "from sample import core\n",
        {},
        ["__init__.py"],
    ),
    (
        "from contextlib import nullcontext\nwith nullcontext(1) as core:\n    pass\n",
        "from sample import core\n",
        {},
        ["__init__.py"],
    ),
    (
        "import sys\nif sys.platform == 'win32':\n    from . import win as core\n"
        "else:\n    from . import unix as core\n",
        "from sample import core\n",
        {"win.py": "value = 1\n", "unix.py": "value = 2\n"},
        ["unix.py", "win.py"],
    ),
])
def test_runtime_import_targets(tmp_path, initializer, reader, extra, targets):
    root = _project(tmp_path, Readers(initializer, reader=reader))
    for name, source in extra.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(source)
    report = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})
    modules = {m.path: m for m in report.module_metrics}
    for i in range(6):
        assert modules[f"read{i}.py"].imports == targets
    assert sorted(
        f.module_path for f in report.findings if f.category == AssessmentCategory.hub_dependency
    ) == [name for name in targets if name in modules]


def test_initializer_import_before_rebinding(tmp_path):
    root = _project(tmp_path, Readers("from . import core\ncore = 'now a package attribute'\n"))
    modules = {m.path: m for m in assess_codebase(root).module_metrics}
    assert modules["__init__.py"].imports == ["core.py"]
    assert modules["core.py"].fan_in == 1
    assert modules["__init__.py"].fan_in == 6


def test_repeated_initializer_import_before_rebinding(tmp_path):
    root = _project(tmp_path, Readers(
        "for i in (1, 2):\n    from . import core\n    core = 'runtime'\n",
    ))
    modules = {m.path: m for m in assess_codebase(root).module_metrics}
    assert modules["__init__.py"].imports == ["core.py"]
    assert modules["core.py"].fan_in == 1
    assert modules["__init__.py"].fan_in == 6
