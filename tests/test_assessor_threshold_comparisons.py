"""Compare architectural reports across changes to caller-owned thresholds."""

from __future__ import annotations

import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from pact.assessor import DEFAULT_THRESHOLDS, assess_codebase, render_assessment_markdown
from pact.cli import cmd_assess
from pact.schemas_assess import AssessmentCategory, AssessmentReport
from pact.schemas_tasks import FindingSeverity
from tests.test_assessor import _make_py


def _project(parent: Path, readers: int) -> Path:
    root = parent / "sample"
    _make_py(root, "__init__.py", "")
    _make_py(root, "core.py", "".join(
        f"def item{i}():\n    x = {i}\n    y = x + 1\n    return y\n"
        for i in range(4)
    ))
    _make_py(parent / "tests", "test_core.py", (
        "from sample.core import item0\n\ndef test_item():\n    assert item0() == 1\n"
    ))
    for i in range(readers):
        if readers == 9:
            source = "from sample.core import item0\nvalue = item0()\n"
        else:
            source = "from sample import core\nvalue = core.item0()\n"
        _make_py(root, f"read{i}.py", source)
    return root


def _command(root, options, capsys):
    cmd_assess(argparse.Namespace(
        target_dir=str(root), language="python", thresholds=options, json_output=True,
    ))
    return capsys.readouterr().out


def _check_last_warning(before, after):
    (finding,) = before.findings
    assert finding.category == AssessmentCategory.shallow_module
    assert finding.severity == FindingSeverity.warning
    assert after.findings == []


def test_last_warning_removed_keeps_markdown_metrics(tmp_path):
    root = _project(tmp_path, 0)
    before = assess_codebase(root)
    after = assess_codebase(root, thresholds={"shallow_depth_ratio": 4})
    _check_last_warning(before, after)
    assert "No architectural findings" in render_assessment_markdown(after)
    for report in (before, after):
        lines = render_assessment_markdown(report).splitlines()
        assert "## Top Modules by Fan-In" in lines
        assert lines.count("| core.py | 16 | 4 | 4.0 | 0 | 0 |") == 1


def test_last_warning_removed_keeps_json_metrics(tmp_path, capsys):
    root = _project(tmp_path, 0)
    before = AssessmentReport.model_validate_json(_command(root, [], capsys))
    output = _command(root, ["shallow_depth_ratio=4"], capsys)
    after = AssessmentReport.model_validate_json(output)
    _check_last_warning(before, after)
    (core,) = before.module_metrics
    assert (core.path, core.loc, core.interface_size) == ("core.py", 16, 4)
    assert (core.depth_ratio, core.fan_in, core.fan_out) == (4.0, 0, 0)
    assert after.module_metrics == before.module_metrics


def test_package_submodule_fan_in_is_independent_of_threshold(tmp_path):
    root = _project(tmp_path, 6)
    for thresholds in (None, {"hub_fan_in_warning": 5}):
        report = assess_codebase(root, thresholds=thresholds)
        metrics = {m.path: m for m in report.module_metrics}
        assert metrics["core.py"].fan_in == 6
        for i in range(6):
            reader = metrics[f"read{i}.py"]
            assert reader.imports == ["core.py"]
            assert reader.fan_out == 1


def test_lower_threshold_adds_one_package_hub_warning(tmp_path):
    root = _project(tmp_path, 6)
    assert DEFAULT_THRESHOLDS["hub_fan_in_warning"] == 8
    before = assess_codebase(root)
    after = assess_codebase(root, thresholds={"hub_fan_in_warning": 5})

    def hubs(report):
        return [
            (f.module_path, f.metric_value, f.severity) for f in report.findings
            if f.category == AssessmentCategory.hub_dependency
        ]

    assert hubs(before) == []
    assert hubs(after) == [("core.py", 6, FindingSeverity.warning)]


@pytest.mark.parametrize(("initializer", "target"), [
    (
        'import sys\nif sys.platform == "win32":\n    core = "windows"\nelse:\n    core = "unix"\n',
        "__init__.py",
    ),
    ('from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    core = "unused"\n', "core.py"),
])
def test_conditional_package_binding(tmp_path, initializer, target):
    root = tmp_path / "sample"
    _make_py(root, "__init__.py", initializer)
    _make_py(root, "core.py", "def item(): return 1\n")
    for i in range(6):
        use = "core.upper()" if target == "__init__.py" else "core.item()"
        _make_py(root, f"read{i}.py", f"from sample import core\nvalue = {use}\n")

    for thresholds in (None, {"hub_fan_in_warning": 5}):
        report = assess_codebase(root, thresholds=thresholds)
        metrics = {m.path: m for m in report.module_metrics}
        for path in ("__init__.py", "core.py"):
            assert metrics[path].fan_in == (6 if path == target else 0)
        for i in range(6):
            assert metrics[f"read{i}.py"].imports == [target]
        hubs = [
            (f.module_path, f.severity) for f in report.findings
            if f.category == AssessmentCategory.hub_dependency
        ]
        assert hubs == ([(target, FindingSeverity.warning)] if thresholds else [])


@pytest.mark.parametrize(("alias", "target"), [
    ("parser", "core.py"),
    ("core", "__init__.py"),
])
def test_package_import_fallback(tmp_path, alias, target):
    root = tmp_path / "sample"
    _make_py(root, "__init__.py", (
        f"try:\n    import tomllib as {alias}\nexcept ImportError:\n    import json as core\n"
    ))
    _make_py(root, "core.py", "def loads(text): return text\n")
    for i in range(6):
        _make_py(root, f"read{i}.py", "from sample import core\nvalue = core.loads\n")

    for limit in (8, 5):
        report = assess_codebase(root, thresholds={"hub_fan_in_warning": limit})
        metrics = {m.path: m for m in report.module_metrics}
        for path in ("__init__.py", "core.py"):
            assert metrics[path].fan_in == (6 if path == target else 0)
        for i in range(6):
            assert metrics[f"read{i}.py"].imports == [target]
        hubs = [
            (f.module_path, f.severity) for f in report.findings
            if f.category == AssessmentCategory.hub_dependency
        ]
        assert hubs == ([(target, FindingSeverity.warning)] if limit == 5 else [])


@pytest.mark.parametrize("option", ["hub_fan_in_warning", "hub_fan_in_warning=bad"])
def test_invalid_threshold_allows_retry(tmp_path, capsys, option):
    root = _project(tmp_path, 0)
    assert _command(root, [option], capsys).startswith("Invalid threshold")
    output = _command(root, ["shallow_depth_ratio=4"], capsys)
    assert AssessmentReport.model_validate_json(output).findings == []


def _stable(report):
    return report.model_dump(exclude={"assessed_at"})


def _interrupt(root, settings):
    with patch("pact.assessor._parse_module", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            assess_codebase(root, thresholds=settings)


def test_interrupted_assessment_allows_retry(tmp_path):
    root = _project(tmp_path, 0)
    defaults = DEFAULT_THRESHOLDS.copy()
    settings = {"shallow_depth_ratio": 4}
    before = assess_codebase(root, thresholds=settings)
    _interrupt(root, settings)
    assert _stable(assess_codebase(root, thresholds=settings)) == _stable(before)
    assert settings == {"shallow_depth_ratio": 4}
    assert DEFAULT_THRESHOLDS == defaults


def _concurrent(root, settings):
    barrier = Barrier(2)

    def read(overrides):
        barrier.wait(timeout=5)
        return assess_codebase(root, thresholds=overrides)

    with ThreadPoolExecutor(max_workers=2) as pool:
        current, default = pool.map(read, (settings, None))
    return current, default


def _actions(seed):
    choices = [
        ("hub_fan_in_warning", 15, [5, 9, 10]),
        ("shallow_depth_ratio", 15, [3.5, 5, 4]),
        ("hub_fan_in_error", 10, [9, 12, 15]),
        ("scattered_import_warning", 10, [6, 9, 10]),
        ("scattered_import_info", 8, [5, 7, 10]),
        ("shallow_min_interface", 7, [3, 4, 5]),
        ("reset", 7, [None]),
        ("repeat", 6, [None]),
        ("invalid", 6, ["hub_fan_in_warning", "hub_fan_in_warning=bad"]),
        ("interrupt", 5, [None]),
        ("concurrent", 6, [None]),
        ("duplicate", 5, [5, 9, 10]),
    ]
    rng = random.Random(seed)
    for _ in range(50):
        draw = rng.randrange(100)
        for name, weight, values in choices:
            draw -= weight
            if draw < 0:
                yield name, rng.choice(values)
                break


def test_seeded_threshold_comparisons(tmp_path, capsys):
    start = time.monotonic()
    defaults = DEFAULT_THRESHOLDS.copy()
    count = 0
    for seed in range(10):
        root = _project(tmp_path / str(seed), (9, 0, 6)[seed % 3])
        baseline = assess_codebase(root)
        saved = baseline.model_dump()
        seen = {(): _stable(baseline)}
        prior = []
        settings = {}
        for name, value in _actions(seed):
            if name in defaults:
                settings[name] = value
            elif name == "reset":
                settings.clear()
            options = [f"{k}={v}" for k, v in settings.items()]
            if name == "invalid":
                assert _command(root, options + [value], capsys).startswith("Invalid threshold")
            elif name == "duplicate":
                settings["hub_fan_in_warning"] = value
                options += ["hub_fan_in_warning=12", f"hub_fan_in_warning={value}"]

            before = settings.copy()
            if name == "interrupt":
                _interrupt(root, settings)
            if name == "concurrent":
                expected = _stable(assess_codebase(root, thresholds=settings))
                report, default = _concurrent(root, settings)
                assert _stable(default) == seen[()]
                assert _stable(report) == expected
            else:
                report = assess_codebase(root, thresholds=settings)

            data = _stable(report)
            if name in defaults or name in {"duplicate", "repeat"}:
                parsed = AssessmentReport.model_validate_json(_command(root, options, capsys))
                assert _stable(parsed) == data
            assert settings == before
            assert DEFAULT_THRESHOLDS == defaults
            assert baseline.model_dump() == saved
            assert report.module_metrics == baseline.module_metrics
            key = tuple(sorted(settings.items()))
            assert seen.setdefault(key, data) == data
            prior.append((report, report.model_dump()))
            count += 1
        for report, snapshot in prior:
            assert report.model_dump() == snapshot

    assert count == 500
    assert time.monotonic() - start < 30
