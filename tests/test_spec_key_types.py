"""Typed YAML keys in inspected and reapplied build specs."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

import pytest
import yaml

from pact.cli import cmd_spec
from pact.readiness import (
    BuildSpec,
    BuildSpecError,
    apply_build_spec,
    dump_build_spec,
    load_build_spec,
)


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
    output = capsys.readouterr().out
    mapping = _mapping(json.loads(output)["config"], path)
    assert mapping[spelling] == "text"
    assert sorted(mapping.values()) == ["numeric", "text"]

    # Also check the raw pairs so a repeated name cannot hide an extra entry.
    shown = json.loads(output, object_pairs_hook=tuple)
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


def test_yaml_merge_overrides_equivalent_keys(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text(
        "config:\n"
        "  defaults: &defaults {0x2a: inherited, 1.0e+3: original, label: first}\n"
        '  custom: {42: override, <<: [*defaults, {label: second}], 1000.0: changed, "42": text}\n'
    )
    spec = load_build_spec(tracked)
    assert spec.config["defaults"][42] == "inherited"
    expected = {42: "override", 1000.0: "changed", "label": "first", "42": "text"}
    assert spec.config["custom"] == expected
    apply_build_spec(project, spec, source_path=tracked)
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["custom"] == expected


def test_merge_cannot_hide_different_key_types(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text("config: {custom: {<<: {true: inherited}, 1: explicit}}\n")
    with pytest.raises(BuildSpecError) as error:
        load_build_spec(tracked)
    assert "true" in str(error.value)
    assert "'1'" in str(error.value)


@pytest.mark.parametrize("text,first,second", [
    ("config: {custom: {42: first, 42: second}}", "42", "42"),
    ("config: {custom: {0x2a: first, 42: second}}", "0x2a", "42"),
    ("config: {custom: {<<: {42: first, 42: second}}}", "42", "42"),
    ("config: {custom: {<<: {a: first}, <<: {b: second}}}", "<<", "<<"),
    ('{"config":{"custom":{"alias":1,"alias":2}}}', "alias", "alias"),
])
def test_explicit_duplicates_refused(project, text, first, second):
    tracked = project / "build_spec.yaml"
    tracked.write_text(text)
    with pytest.raises(BuildSpecError) as error:
        load_build_spec(tracked)
    assert first in str(error.value)
    assert second in str(error.value)
    if first == second:
        assert str(error.value).count(first) >= 2


def test_role_timeout_keys_and_values(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text(
        'config: {role_timeouts: {&key 1.0e+3: 2.0e+2, "1.0e+3": 3e2}, ledger_dir: *key}\n'
    )
    spec = load_build_spec(tracked)
    timeouts = spec.config["role_timeouts"]
    assert timeouts == {1000.0: 200, "1.0e+3": 300}
    assert {type(k) for k in timeouts} == {float, str}
    assert all(type(v) is int for v in timeouts.values())
    assert spec.config["ledger_dir"] == "1.0e+3"
    apply_build_spec(project, spec, source_path=tracked)
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["role_timeouts"] == timeouts


def test_dump_normalizes_values_and_preserves_keys(project):
    spec = BuildSpec(
        config={"custom": {1: Path("example"), "1": Decimal("1.20")}},
        metadata={"items": [Path("sample"), Decimal("2.30")]},
    )
    dumped = yaml.safe_load(dump_build_spec(spec))
    assert dumped["config"]["custom"] == {1: "example", "1": "1.20"}
    assert dumped["metadata"]["items"] == ["sample", "2.30"]
    apply_build_spec(project, spec)
    assert yaml.safe_load((project / "build_spec.yaml").read_bytes()) == dumped
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["custom"] == dumped["config"]["custom"]
