"""Typed YAML keys in inspected and reapplied build specs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import pytest
import yaml

from pact.cli import cmd_spec
from pact.readiness import BuildSpecError, load_build_spec


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "pact.yaml").write_bytes(b"budget: 10\n")
    return root


@pytest.fixture(params=[
    ('{1.0e+3: numeric, "1.0e+3": text}', (), 1000.0, "1.0e+3"),
    ('{inner: {"1.0e+3": text, 1.0e+3: numeric}}', ("inner",), 1000.0, "1.0e+3"),
    ('[{1.0e+3: numeric, "1.0e+3": text}]', (0,), 1000.0, "1.0e+3"),
    ('{1: numeric, "1": text}', (), 1, "1"),
    ('{true: numeric, "true": text}', (), True, "true"),
    ('{null: numeric, "null": text}', (), None, "null"),
], ids=["exponent", "nested-reversed", "list", "integer", "boolean", "null"])
def key_pair(project, request):
    custom, path, key, spelling = request.param
    tracked = project / "build_spec.yaml"
    tracked.write_text("config: {custom: %s}\n" % custom, encoding="utf-8")
    return tracked, path, key, spelling


def _mapping(config, path):
    value = config["custom"]
    for step in path:
        value = value[step]
    return value


def _assert_keys(mapping, key, spelling):
    assert mapping == {key: "numeric", spelling: "text"}
    # Python considers True, 1 and 1.0 equal as dictionary keys.
    assert {type(k) for k in mapping} == {type(key), str}


def test_inspect_key_types(key_pair, capsys):
    tracked, path, key, spelling = key_pair
    spec = load_build_spec(tracked)
    _assert_keys(_mapping(spec.config, path), key, spelling)

    cmd_spec(argparse.Namespace(
        spec_command="show", spec_file=str(tracked), json_output=True,
    ))
    # JSON object names are strings. Keep both pairs even when names coincide.
    shown = json.loads(capsys.readouterr().out, object_pairs_hook=tuple)
    pairs = dict(dict(shown)["config"])["custom"]
    for step in path:
        pairs = dict(pairs)[step] if isinstance(step, str) else pairs[step]
    assert sorted(value for _, value in pairs) == ["numeric", "text"]
    if isinstance(key, float):
        assert dict(pairs) == {"1000.0": "numeric", spelling: "text"}


def test_apply_key_types_twice(project, key_pair, capsys):
    tracked, path, key, spelling = key_pair
    original = tracked.read_bytes()
    config = project / "pact.yaml"
    snapshots = []
    for _ in range(2):
        cmd_spec(argparse.Namespace(
            spec_command="apply", project_dir=str(project), spec_file=str(tracked),
        ))
        assert "Applied build spec" in capsys.readouterr().out
        assert tracked.read_bytes() == original
        snapshots.append(config.read_bytes())
        saved = yaml.safe_load(snapshots[-1])
        assert saved["budget"] == 10
        _assert_keys(_mapping(saved, path), key, spelling)
    assert snapshots[1] == snapshots[0]


@pytest.mark.parametrize("first,second", [
    ("42", "42.0"),
    ("true", "1"),
])
def test_equal_yaml_keys_refused(project, first, second):
    tracked = project / "build_spec.yaml"
    tracked.write_text(
        "config: {custom: {%s: first, %s: second}}\n" % (first, second),
        encoding="utf-8",
    )
    with pytest.raises(BuildSpecError) as error:
        load_build_spec(tracked)
    for token in (first, second):
        assert re.search(r"(?<![\w.])" + re.escape(token) + r"(?![\w.])", str(error.value), re.I)
