"""Project-level control of optional indexing during analysis and previews."""

from __future__ import annotations

import asyncio
import codecs
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from pact.adopt import adopt_codebase
from pact.codebase_analyzer import analyze_codebase
from pact.schemas_testgen import CodebaseAnalysis, ToolIndex
from pact.test_gen import run_test_gen
from tests.test_test_gen_sequences import OUTPUT, _plan


@pytest.fixture
def index_builder(monkeypatch):
    builder = Mock(return_value=ToolIndex(kindex_context="sample index"))
    monkeypatch.setattr("pact.tool_index.build_tool_index", builder)
    return builder


@pytest.fixture
def disabled_project(tmp_path: Path) -> Path:
    (tmp_path / "pact.yaml").write_text("tool_index_enabled: false\n")
    return tmp_path


def _saved_analysis(project: Path) -> CodebaseAnalysis:
    return CodebaseAnalysis.model_validate_json((project / OUTPUT / "analysis.json").read_text())


def test_disabled_index_preserves_python_coverage(disabled_project, index_builder):
    (disabled_project / "fold.py").write_text("def fold(values): return sum(values)\n")
    (disabled_project / "test_fold.py").write_text(
        "from fold import fold\n\n"
        "def test_fold():\n"
        "    assert fold([2, 3]) == 5\n"
    )

    analysis = analyze_codebase(disabled_project)

    assert analysis.total_functions == 1
    source, = analysis.source_files
    assert source.path == "fold.py"
    assert [func.name for func in source.functions] == ["fold"]
    assert [file.path for file in analysis.test_files] == ["test_fold.py"]
    entry, = analysis.coverage.entries
    assert entry.file_path == "fold.py"
    assert entry.function_name == "fold"
    assert entry.covered
    assert entry.test_count == 1
    assert analysis.coverage.covered_count == 1
    assert analysis.coverage.coverage_ratio == 1.0
    index_builder.assert_not_called()
    assert analysis.tool_index is None


def test_disabled_typescript_adoption_respects_include(disabled_project, index_builder):
    lib = disabled_project / "lib"
    lib.mkdir()
    (lib / "compass.ts").write_text("export function turn(): number { return 90; }\n")
    (disabled_project / "outside.ts").write_text("export function wait(): void {}\n")

    result = asyncio.run(adopt_codebase(
        disabled_project, language="typescript", include=["lib"], dry_run=True,
    ))

    assert result.dry_run
    assert result.total_functions == 1
    analysis = _saved_analysis(disabled_project)
    assert analysis.language == "typescript"
    source, = analysis.source_files
    assert source.path == "lib/compass.ts"
    function, = source.functions
    assert function.name == "turn"
    assert "export" in function.decorators
    index_builder.assert_not_called()
    assert analysis.tool_index is None


def test_disabled_test_gen_preview_plans_uncovered_function(disabled_project, index_builder):
    (disabled_project / "sort_jars.py").write_text("def sort_jars(jars): return sorted(jars)\n")

    result = asyncio.run(run_test_gen(disabled_project, dry_run=True))

    assert result.dry_run
    assert result.contracts_generated == result.tests_generated == 0
    assert _plan(disabled_project) == {"sort_jars": {"sort_jars"}}
    analysis = _saved_analysis(disabled_project)
    entry, = analysis.coverage.entries
    assert entry.file_path == "sort_jars.py"
    assert entry.function_name == "sort_jars"
    assert not entry.covered
    index_builder.assert_not_called()
    assert analysis.tool_index is None


@pytest.mark.parametrize("setting, calls", [
    ("tool_index_enabled: true\n", 1),
    ("tool_index_enabled: null\n", 1),
    ("", 1),
    ("tool_index_enabled: false\n", 0),
    ("tool_index_enabled: OFF\n", 0),
    ('tool_index_enabled: "false"\n', 1),
    ("tool_index_enabled: 0\n", 1),
])
def test_test_gen_reads_utf8_config_in_ascii_locale(tmp_path, setting, calls):
    project = tmp_path / "bell"
    project.mkdir()
    (project / "bell.py").write_text("def ring(): return 1\n")
    (project / "pact.yaml").write_text(
        setting + "readiness:\n  notes: café\n", encoding="utf-8",
    )

    # Set the locale at interpreter startup without changing pytest's own locale.
    script = textwrap.dedent("""\
        from unittest.mock import patch
        from pact.cli import main
        from pact.schemas_testgen import ToolIndex

        index = ToolIndex(kindex_context="sample index")
        with patch("pact.tool_index.build_tool_index", return_value=index) as builder:
            main()
        print(builder.call_count)
    """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, "test-gen", "bell", "--dry-run", "--json"],
        cwd=tmp_path,
        env={
            "LC_ALL": "en_US.US-ASCII",
            "PYTHONCOERCECLOCALE": "0",
            "PYTHONUTF8": "0",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True, text=True,
    )

    assert result.returncode == 0, result.stderr
    output, count = result.stdout.strip().rsplit("\n", 1)
    assert json.loads(output)["dry_run"] is True
    assert _plan(project) == {"bell": {"ring"}}
    assert int(count) == calls
    expected = ToolIndex(kindex_context="sample index") if calls else None
    assert _saved_analysis(project).tool_index == expected


def test_index_setting_still_accepts_local_encoding(tmp_path, monkeypatch, index_builder):
    # Simulate a Latin-1 locale even on hosts with only UTF-8 locales installed.
    monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "latin-1")
    config = tmp_path / "pact.yaml"
    config.write_text("tool_index_enabled: true\nreadiness:\n  notes: café\n", encoding="latin-1")

    enabled = analyze_codebase(tmp_path)
    index_builder.assert_called_once()
    assert enabled.tool_index == index_builder.return_value

    config.write_text("tool_index_enabled: false\nreadiness:\n  notes: café\n", encoding="latin-1")
    disabled = analyze_codebase(tmp_path)
    index_builder.assert_called_once()
    assert disabled.tool_index is None


@pytest.mark.parametrize("config, calls", [
    ('tool_index_enabled: true\nreadiness:\n  notes: "ﾃｽﾄ表"\n', 1),
    ('readiness:\n  notes: "ﾃｽﾄ表"\ntool_index_enabled: false  # See "#42"\n', 0),
    ('tool_index_enabled: null\nreadiness:\n  notes: "bell"\n', 1),
], ids=["enabled", "disabled", "automatic"])
def test_index_setting_prefers_shift_jis_locale(
    tmp_path, monkeypatch, index_builder, config, calls,
):
    # Simulate ja_JP.SJIS on CI. As UTF-8, the note ends in an escaped quote.
    monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "shift_jis")
    (tmp_path / "bell.py").write_text("def ring(): return 1\n")
    (tmp_path / "pact.yaml").write_bytes(config.encode("shift_jis"))

    analysis = analyze_codebase(tmp_path)

    assert analysis.total_functions == 1
    assert index_builder.call_count == calls
    assert analysis.tool_index == (index_builder.return_value if calls else None)


@pytest.mark.parametrize("config, calls", [
    (codecs.BOM_UTF8 + b"tool_index_enabled: false\n", 0),
    ("tool_index_enabled: true\n".encode("utf-16"), 1),
    ("tool_index_enabled: true\nreadiness:\n  notes: 漢字\n".encode("utf-8"), 1),
    (codecs.BOM_UTF8 + b"language: python\ntool_index_enabled: true  # caf\xe9\n", 1),
    (codecs.BOM_UTF8 + b"language: python\ntool_index_enabled: null  # caf\xe9\n", 1),
], ids=["utf8-bom", "utf16", "utf8", "latin1-enabled", "latin1-automatic"])
def test_index_setting_reads_yaml_in_latin1_locale(
    tmp_path, monkeypatch, index_builder, config, calls,
):
    # Latin-1 accepts every byte, including BOMs and YAML-invalid control characters.
    monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "latin-1")
    (tmp_path / "pact.yaml").write_bytes(config)

    analysis = analyze_codebase(tmp_path)

    assert index_builder.call_count == calls
    assert analysis.tool_index == (index_builder.return_value if calls else None)


def test_disabled_project_ignores_enabled_working_directory(tmp_path, monkeypatch, index_builder):
    enabled = tmp_path / "enabled"
    enabled.mkdir()
    (enabled / "pact.yaml").write_text("tool_index_enabled: true\n")
    drift = tmp_path / "drift"
    drift.mkdir()
    (drift / "pact.yaml").write_text("tool_index_enabled: false\n")
    (drift / "drift.py").write_text("def drift(): return 1\n")
    monkeypatch.chdir(enabled)

    analysis = analyze_codebase(drift)

    assert analysis.root_path == str(drift.resolve())
    assert analysis.total_functions == 1
    index_builder.assert_not_called()
    assert analysis.tool_index is None


def test_index_setting_is_reread_for_each_analysis(tmp_path, index_builder):
    (tmp_path / "bell.py").write_text("def ring(): return 1\n")
    config = tmp_path / "pact.yaml"

    config.write_text("tool_index_enabled: null\n")
    automatic = analyze_codebase(tmp_path)
    index_builder.assert_called_once()
    assert automatic.tool_index == index_builder.return_value

    config.write_text("tool_index_enabled: false\n")
    disabled = analyze_codebase(tmp_path)
    assert index_builder.call_count == 1
    assert disabled.tool_index is None

    config.write_text("tool_index_enabled: true\n")
    index_builder.return_value = ToolIndex(kindex_context="fresh index")
    enabled = analyze_codebase(tmp_path)
    assert index_builder.call_count == 2
    assert enabled.tool_index == index_builder.return_value


@pytest.mark.parametrize("config", [None, "language: python\n"], ids=["no-file", "no-key"])
def test_missing_setting_keeps_automatic_indexing(tmp_path, index_builder, config):
    if config is not None:
        (tmp_path / "pact.yaml").write_text(config)
    (tmp_path / "bell.py").write_text("def ring(): return 1\n")

    analysis = analyze_codebase(tmp_path)

    index_builder.assert_called_once()
    assert analysis.tool_index == index_builder.return_value


def test_config_removed_before_open_keeps_automatic_indexing(tmp_path, index_builder):
    config = tmp_path.resolve() / "pact.yaml"
    config.write_text("tool_index_enabled: null\n")
    (tmp_path / "bell.py").write_text("def ring(): return 1\n")
    original_open = open

    def remove_before_open(path, *args, **kwargs):
        if path == config:
            config.unlink(missing_ok=True)
        return original_open(path, *args, **kwargs)

    with patch("builtins.open", remove_before_open), patch("io.open", remove_before_open):
        analysis = analyze_codebase(tmp_path)

    assert not config.exists()
    index_builder.assert_called_once_with(tmp_path.resolve(), "python", function_names=["ring"])
    assert analysis.tool_index == index_builder.return_value


def test_enabled_index_failure_preserves_analysis(tmp_path, index_builder):
    (tmp_path / "pact.yaml").write_text("tool_index_enabled: true\n")
    (tmp_path / "bell.py").write_text("def ring(): return 1\n")
    index_builder.side_effect = OSError("cannot create temporary index")

    analysis = analyze_codebase(tmp_path)

    index_builder.assert_called_once()
    assert analysis.tool_index is None
    entry, = analysis.coverage.entries
    assert entry.function_name == "ring"
