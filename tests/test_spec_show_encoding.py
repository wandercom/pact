"""Local report-only CLI diagnostics for fabricated build-spec files."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


def show(path: Path, *options):
    env = {"HOME": str(path.parent), "PATH": "/usr/bin:/bin"}
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    return subprocess.run([sys.executable, "-m", "pact.cli", "spec", "show", str(path), *options],
                          cwd=path.parent, env=env, capture_output=True, check=False)


@pytest.mark.parametrize("suffix", ["json", "yaml", "yml"])
@pytest.mark.parametrize("options", [(), ("--json",)])
def test_non_utf8_spec_show_has_useful_diagnostic(tmp_path, suffix, options):
    path = tmp_path / f"fabricated.{suffix}"
    raw = b"task: SYNTHETIC_MARKER\xff\n"
    path.write_bytes(raw)
    result = show(path, *options)
    assert result.returncode == 1
    assert result.stdout == b""
    assert b"Unable to read build spec" in result.stderr
    assert b"UTF-8" in result.stderr
    assert b"Traceback" not in result.stderr
    assert b"SYNTHETIC_MARKER" not in result.stderr
    assert path.read_bytes() == raw
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


@pytest.mark.parametrize("suffix,text", [("json", '{"task":"fabricated-sample"}'),
                                         ("yaml", "task: fabricated-sample\n")])
def test_valid_utf8_spec_show_unchanged(tmp_path, suffix, text):
    path = tmp_path / f"fabricated.{suffix}"
    path.write_text(text, encoding="utf-8")
    result = show(path, "--json")
    assert result.returncode == 0 and result.stderr == b""
    assert json.loads(result.stdout)["task"] == "fabricated-sample"
    result = show(path)
    assert result.returncode == 0 and result.stderr == b""
    assert yaml.safe_load(result.stdout)["task"] == "fabricated-sample"
    assert path.read_text(encoding="utf-8") == text
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]
