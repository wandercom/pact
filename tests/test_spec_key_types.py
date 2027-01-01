"""Typed YAML keys in inspected and reapplied build specs."""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import IntEnum
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pytest
import yaml
from pydantic import BaseModel

from pact.cli import cmd_spec
from pact.config import GlobalConfig, load_project_config, resolve_environment
from pact.readiness import (
    BuildSpec,
    BuildSpecError,
    ReadinessLevel,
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


@pytest.mark.parametrize("key", [ReadinessLevel.BASIC, "basic"], ids=["enum", "text"])
def test_apply_metadata_label_twice(project, key):
    spec = BuildSpec(metadata={"labels": {key: "sample"}})
    expected = {"labels": {"basic": "sample"}}
    assert json.loads(spec.model_dump_json())["metadata"] == expected
    tracked = project / "build_spec.yaml"
    apply_build_spec(project, spec)
    original = tracked.read_bytes()
    assert load_build_spec(tracked).metadata == expected
    apply_build_spec(project, spec)
    assert tracked.read_bytes() == original
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["budget"] == 10


@pytest.mark.parametrize("key,spelling", [
    (Path("sample"), "sample"),
    (Decimal("1.20"), "1.20"),
    (("item", 2), "item,2"),
    ((), ""),
    (float("inf"), "inf"),
    (float("-inf"), "-inf"),
    (float("nan"), "nan"),
])
def test_metadata_key_uses_inspected_spelling(project, key, spelling):
    spec = BuildSpec(metadata={"labels": {key: "sample"}})
    expected = {"labels": {spelling: "sample"}}
    assert json.loads(spec.model_dump_json())["metadata"] == expected
    apply_build_spec(project, spec)
    assert load_build_spec(project / "build_spec.yaml").metadata == expected


def test_existing_project_keeps_native_infinity_key(project):
    config = project / "pact.yaml"
    config.write_text('custom: {.inf: number, "inf": text}\n')
    apply_build_spec(project, BuildSpec())
    assert yaml.safe_load(config.read_bytes())["custom"] == {float("inf"): "number", "inf": "text"}


def test_timestamp_key_with_offset_seconds_reloads(project):
    key = datetime(2022, 1, 1, tzinfo=timezone(timedelta(seconds=75)))
    apply_build_spec(project, BuildSpec(metadata={"labels": {key: "sample"}}))
    labels = load_build_spec(project / "build_spec.yaml").metadata["labels"]
    assert labels == {"2022-01-01T00:00:00+00:01:15": "sample"}


def test_clock_change_keys_remain_distinct(project):
    local = datetime(2022, 11, 6, 1, 30, tzinfo=ZoneInfo("America/Chicago"))
    utc = local.astimezone(timezone.utc)
    labels = {local: "local", utc: "utc"}
    assert len(labels) == 2
    apply_build_spec(project, BuildSpec(metadata={"labels": labels}))
    saved = load_build_spec(project / "build_spec.yaml").metadata["labels"]
    assert saved == {local.isoformat(): "local", utc: "utc"}


def test_numeric_enum_and_text_keys_stay_distinct(project):
    class Count(IntEnum):
        ZERO = 0

    spec = BuildSpec(config={"custom": {Count.ZERO: "numeric", "0": "text"}})
    apply_build_spec(project, spec)
    _assert_keys(load_build_spec(project / "build_spec.yaml").config["custom"], 0, "0")
    _assert_keys(yaml.safe_load((project / "pact.yaml").read_bytes())["custom"], 0, "0")


def test_normalized_key_conflict_leaves_project_unchanged(project):
    labels = {Path("sample"): "first", "sample": "second"}
    with pytest.raises(BuildSpecError) as error:
        apply_build_spec(project, BuildSpec(metadata={"labels": labels}))
    assert repr(Path("sample")) in str(error.value)
    assert str(error.value).count("sample") >= 2
    assert (project / "pact.yaml").read_bytes() == b"budget: 10\n"
    assert not (project / "build_spec.yaml").exists()


@pytest.mark.parametrize("mapping", [dict, OrderedDict])
def test_apply_programmatic_mapping_twice(project, mapping):
    spec = BuildSpec(config={"custom": mapping([(1, "numeric"), ("1", "text")])})
    shown = json.loads(spec.model_dump_json())["config"]["custom"]
    assert shown == {"int:1": "numeric", "1": "text"}
    snapshots = []
    for _ in range(2):
        apply_build_spec(project, spec)
        config = (project / "pact.yaml").read_bytes()
        tracked = (project / "build_spec.yaml").read_bytes()
        snapshots.append((config, tracked))
        assert yaml.safe_load(config)["budget"] == 10
        _assert_keys(yaml.safe_load(config)["custom"], 1, "1")
        _assert_keys(yaml.safe_load(tracked)["config"]["custom"], 1, "1")
    assert snapshots[1] == snapshots[0]


@pytest.mark.parametrize("token", ['"1.0e+3"', "1.0e+3"])
def test_environment_exponent_key(project, token):
    tracked = project / "build_spec.yaml"
    tracked.write_text(
        "config: {environment: {inherit_path: false, env_vars: {%s: alpha}}}\n" % token
    )
    spec = load_build_spec(tracked)
    apply_build_spec(project, spec, source_path=tracked)
    environment = resolve_environment(load_project_config(project), GlobalConfig())
    assert environment.env_vars == {"1.0e+3": "alpha"}
    assert environment.build_env("")["1.0e+3"] == "alpha"
    assert spec.config["environment"]["env_vars"] == environment.env_vars


def test_environment_distinct_spellings_and_merge(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text(
        "config:\n"
        "  environment:\n"
        "    env_vars: {<<: {1.0E+3: first, 1.0e+3: old}, 1.0e+3: second, -0.0e+9: third, 1.0e+999: huge}\n"
    )
    spec = load_build_spec(tracked)
    apply_build_spec(project, spec, source_path=tracked)
    environment = resolve_environment(load_project_config(project), GlobalConfig())
    assert environment.env_vars == {
        "1.0E+3": "first", "1.0e+3": "second", "-0.0e+9": "third", "1.0e+999": "huge",
    }


def test_environment_cannot_use_two_identical_names(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text('config: {environment: {env_vars: {1.0e+3: alpha, "1.0e+3": beta}}}\n')
    with pytest.raises(BuildSpecError) as error:
        load_build_spec(tracked)
    assert str(error.value).count("1.0e+3") >= 2


def test_alias_uses_field_key_type(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text(
        "config:\n"
        "  custom: &names {+1.0E+03: alpha}\n"
        "  environment: {env_vars: *names}\n"
        "  role_models: *names\n"
        "  role_timeouts: {1.0e+3: 2.0e+2}\n"
    )
    spec = load_build_spec(tracked)
    assert spec.config["custom"] == {1000.0: "alpha"}
    assert spec.config["environment"]["env_vars"] == {"+1.0E+03": "alpha"}
    assert spec.config["role_models"] == {"+1.0E+03": "alpha"}
    assert spec.config["role_timeouts"] == {"1.0e+3": 200}


def test_nested_programmatic_container(project):
    items = deque([OrderedDict([(False, Path("example")), ("false", Decimal("1.20"))])])
    spec = BuildSpec(config={"custom": items}, metadata={"items": items})
    shown = json.loads(spec.model_dump_json())
    assert shown["metadata"]["items"] == [{"bool:false": "example", "false": "1.20"}]
    apply_build_spec(project, spec)
    expected = [{False: "example", "false": "1.20"}]
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["custom"] == expected
    assert load_build_spec(project / "build_spec.yaml").metadata["items"] == expected


def test_programmatic_records_keep_nested_keys(project):
    @dataclass
    class Record:
        data: dict

    class Model(BaseModel):
        data: dict

    pair = {1: "numeric", "1": "text"}
    spec = BuildSpec(config={"custom": [Record(pair), Model(data=pair)]})
    assert json.loads(spec.model_dump_json())["config"]["custom"] == [
        {"data": {"int:1": "numeric", "1": "text"}},
        {"data": {"int:1": "numeric", "1": "text"}},
    ]
    apply_build_spec(project, spec)
    expected = [{"data": pair}, {"data": pair}]
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["custom"] == expected
    assert load_build_spec(project / "build_spec.yaml").config["custom"] == expected


def test_environment_text_override_of_inherited_name(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text(
        'config: {environment: {env_vars: {<<: {1.0e+3: alpha}, "1.0e+3": beta}}}\n'
    )
    assert load_build_spec(tracked).config["environment"]["env_vars"] == {"1.0e+3": "beta"}


def test_recursive_merge_keeps_one_explicit_entry(project):
    tracked = project / "build_spec.yaml"
    tracked.write_text("config: {custom: &k {<<: *k, a: ab}}\n")
    spec = load_build_spec(tracked)
    assert spec.config["custom"] == {"a": "ab"}
    apply_build_spec(project, spec, source_path=tracked)
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["custom"] == {"a": "ab"}


@pytest.mark.parametrize("mapping", [
    "{<<: {&k foo: first, *k : second}}",
    "{<<: {entry: {foo: first, foo: second}}, entry: override}",
])
def test_merge_source_rejects_hidden_duplicates(project, mapping):
    tracked = project / "build_spec.yaml"
    tracked.write_text("config: {custom: %s}\n" % mapping)
    with pytest.raises(BuildSpecError) as error:
        load_build_spec(tracked)
    assert str(error.value).count("foo") >= 2


def test_ordered_mapping_unrepresentable_keys_leave_project_unchanged(project):
    custom = OrderedDict([(float("nan"), "first"), (float("nan"), "second")])
    assert len(custom) == 2
    with pytest.raises(BuildSpecError) as error:
        apply_build_spec(project, BuildSpec(config={"custom": custom}))
    assert str(error.value).lower().count("nan") >= 2
    assert (project / "pact.yaml").read_bytes() == b"budget: 10\n"
    assert not (project / "build_spec.yaml").exists()
