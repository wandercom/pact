"""Tracked build specs, interrupted applications, and revision sequences."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import random
import threading

import pytest
import yaml

import pact.readiness as readiness
from pact.cli import cmd_init, cmd_spec
from pact.config import GlobalConfig, load_project_config, resolve_environment
from pact.ledger import load_all_ledger_assertions
from pact.production_templates import production_dir
from pact.readiness import BuildSpecError, apply_build_spec, load_build_spec


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "pact.yaml").write_bytes(b"budget: 10\n")
    return root


def _files(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _apply(project, source, capsys):
    cmd_spec(argparse.Namespace(
        spec_command="apply", project_dir=str(project), spec_file=str(source),
    ))
    assert "Applied build spec" in capsys.readouterr().out


def _show(project, capsys):
    before = _files(project)
    cmd_spec(argparse.Namespace(
        spec_command="show", spec_file=str(project / "build_spec.yaml"), json_output=True,
    ))
    result = json.loads(capsys.readouterr().out)
    assert _files(project) == before
    return result


def _check_rate(project, shown):
    assert shown["config"]["register_check_rate"] == 0.00001
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["register_check_rate"] == 0.00001
    assert load_project_config(project).register_check_rate == 0.00001


def test_json_supplementary_characters(project, tmp_path, capsys):
    source = tmp_path / "revision.json"
    raw = br'{"task":"Sort \ud83d\udcda","sops":"Check \ud83d\ude80"}'
    source.write_bytes(raw)
    tracked = project / "build_spec.yaml"
    for path in (source, tracked, tracked):
        _apply(project, path, capsys)
        assert tracked.read_bytes() == raw
        shown = _show(project, capsys)
        assert shown["task"] == "Sort 📚"
        assert shown["sops"] == "Check 🚀"
        assert (project / "task.md").read_bytes() == "Sort 📚".encode()
        assert (project / "sops.md").read_bytes() == "Check 🚀".encode()


def test_json_rate_and_label(project, tmp_path, capsys):
    source = tmp_path / "revision.json"
    raw = b'{"config":{"register_check_rate":1e-5},"metadata":{"label":"1e-5"}}'
    source.write_bytes(raw)
    tracked = project / "build_spec.yaml"
    for path in (source, tracked, tracked):
        _apply(project, path, capsys)
        assert tracked.read_bytes() == raw
        shown = _show(project, capsys)
        _check_rate(project, shown)
        assert shown["metadata"]["label"] == "1e-5"


@pytest.mark.parametrize("token,expected", [
    ("NaN", "NaN"),
    ("Infinity", "Infinity"),
    ("-Infinity", "-Infinity"),
    ('"NaN"', "NaN"),
    ("1.25", 1.25),
    ('["Infinity",1e-5]', ["Infinity", 0.00001]),
])
def test_tracked_yaml_metadata_label(project, capsys, token, expected):
    tracked = project / "build_spec.yaml"
    raw = ('{"task":"Sort","metadata":{"label":%s}}' % token).encode()
    tracked.write_bytes(raw)
    assert _show(project, capsys)["metadata"] == {"label": expected}
    _apply(project, tracked, capsys)
    assert (project / "task.md").read_bytes() == b"Sort"
    assert tracked.read_bytes() == raw
    assert _show(project, capsys)["metadata"] == {"label": expected}


def test_yaml_constants_and_nested_exponents(project, capsys):
    tracked = project / "build_spec.yaml"
    raw = (
        br'{"metadata":{"labels":[NaN,154e003,{"other":-Infinity}]},"task":"Sort \ud83d\udcda",'
        br'"config":{"custom":[Infinity,1.0e+3],"register_check_rate":1e-5}}'
    )
    tracked.write_bytes(raw)
    shown = _show(project, capsys)
    assert shown["metadata"]["labels"] == ["NaN", "154e003", {"other": "-Infinity"}]
    assert shown["task"] == "Sort 📚"
    assert shown["config"]["custom"] == ["Infinity", 1000.0]
    _apply(project, tracked, capsys)
    assert tracked.read_bytes() == raw
    assert yaml.safe_load((project / "pact.yaml").read_bytes())["custom"] == ["Infinity", 1000.0]
    _check_rate(project, shown)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_tracked_yaml_rejects_nonfinite_rate(project, token):
    tracked = project / "build_spec.yaml"
    tracked.write_text('{"metadata":{"label":NaN},"config":{"register_check_rate":%s}}' % token)
    with pytest.raises(BuildSpecError, match="Expected a finite number"):
        load_build_spec(tracked)


@pytest.mark.parametrize("directory", ["154e003", '"154e003"'])
def test_ledger_directory_and_rate(project, tmp_path, monkeypatch, capsys, directory):
    monkeypatch.chdir(tmp_path)
    ledger = tmp_path / "154e003"
    ledger.mkdir()
    (ledger / "ledger_assertions_shapes.yaml").write_text("assertions: [{requires_method: sort}]\n")
    tracked = project / "build_spec.yaml"
    raw = ('{"config":{"ledger_dir":%s,"register_check_rate":1e-5}}' % directory).encode()
    tracked.write_bytes(raw)
    shown = _show(project, capsys)
    assert shown["config"]["ledger_dir"] == "154e003"
    _apply(project, tracked, capsys)
    assert tracked.read_bytes() == raw
    config = load_project_config(project)
    assert config.ledger_dir == "154e003"
    assert load_all_ledger_assertions(config.ledger_dir) == {"shapes": [{"requires_method": "sort"}]}
    _check_rate(project, shown)


@pytest.mark.parametrize("directory", ["154e003", '"154e003"'])
def test_environment_path_directory(project, capsys, directory):
    tracked = project / "build_spec.yaml"
    raw = ('{"config":{"environment":{"inherit_path":false,"extra_path_dirs":[%s]}}}' % directory).encode()
    tracked.write_bytes(raw)
    for _ in range(2):
        shown = _show(project, capsys)
        assert shown["config"]["environment"]["extra_path_dirs"] == ["154e003"]
        _apply(project, tracked, capsys)
        assert tracked.read_bytes() == raw
        environment = resolve_environment(load_project_config(project), GlobalConfig())
        assert environment.extra_path_dirs == ["154e003"]
        assert environment.build_env("")["PATH"] == "154e003"


@pytest.mark.parametrize("task,directory", [
    ("1e3", "154e003"),
    ('"1e3"', '"154e003"'),
    ("NaN", "154e003"),
    ("Infinity", "154e003"),
    ("-Infinity", "154e003"),
])
def test_flow_yaml_text_and_rate(project, capsys, task, directory):
    tracked = project / "build_spec.yaml"
    raw = (
        r'{"task":%s,"config":{"production_artifact_dir":%s,"register_check_rate":1e-5},'
        r'"sops":"Check \ud83d\ude80"}' % (task, directory)
    ).encode()
    tracked.write_bytes(raw)
    shown = _show(project, capsys)
    expected = task.strip('"')
    assert shown["task"] == expected
    assert shown["config"]["production_artifact_dir"] == "154e003"
    assert shown["sops"] == "Check 🚀"
    _apply(project, tracked, capsys)
    assert tracked.read_bytes() == raw
    assert (project / "task.md").read_bytes() == expected.encode()
    assert (project / "sops.md").read_bytes() == "Check 🚀".encode()
    config = load_project_config(project)
    assert config.production_artifact_dir == "154e003"
    assert production_dir(project, config.production_artifact_dir) == project.resolve() / "154e003"
    _check_rate(project, shown)


INVALID = [
    ("yaml", "task: ["),
    ("yaml", "version: '2'\n"),
    ("yaml", "readiness:\n  securty: strict\n"),
    ("txt", "task: Draw squares\n"),
]


@pytest.mark.parametrize("suffix,text", INVALID)
def test_invalid_revision_preserves_crlf(project, tmp_path, capsys, suffix, text):
    source = tmp_path / "revision.json"
    raw = b'{\r\n  "task": "Draw\\r\\ncircles",\r\n  "config": {"budget": 25}\r\n}\r\n'
    source.write_bytes(raw)
    _apply(project, source, capsys)
    tracked = project / "build_spec.yaml"
    before = _files(project)
    invalid = tmp_path / f"invalid.{suffix}"
    invalid.write_text(text)
    with pytest.raises(SystemExit) as error:
        _apply(project, invalid, capsys)
    assert error.value.code
    assert "Applied build spec" not in capsys.readouterr().out
    assert _files(project) == before
    assert _show(project, capsys)["task"] == "Draw\r\ncircles"
    _apply(project, tracked, capsys)
    assert _files(project) == before
    assert tracked.read_bytes() == raw
    assert (project / "task.md").read_bytes() == b"Draw\r\ncircles"


def _revision(project):
    (project / "pact.yaml").write_bytes(b"budget: 10\r\n")
    (project / "task.md").write_bytes(b"Draw circles\r\n")
    (project / "sops.md").write_bytes(b"Check circles\r\n")
    (project / "build_spec.yaml").write_bytes(
        b"task: Draw circles\r\nsops: Check circles\r\nconfig: {budget: 10}\r\n"
    )
    source = project.parent / "revision.yaml"
    source.write_bytes(b"task: Sort shapes\nsops: Check edges\nconfig: {budget: 25}\n")
    return source


def _check_revision(project, source, names):
    assert set(_files(project)) == names
    assert (project / "build_spec.yaml").read_bytes() == source.read_bytes()
    assert (project / "task.md").read_bytes() == b"Sort shapes"
    assert (project / "sops.md").read_bytes() == b"Check edges"
    assert load_project_config(project).budget == 25


def _interrupt(project, source, target, monkeypatch, capsys):
    original = os.fsync
    failed = False

    def fail_once(fd):
        nonlocal failed
        if not failed and any(os.path.samestat(os.fstat(fd), p.stat())
                              for p in project.glob(f".{target}.*.tmp")):
            failed = True
            raise OSError("simulated sync failure")
        original(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_once)
        with pytest.raises(BuildSpecError, match="Unable to apply build spec"):
            _apply(project, source, capsys)
    assert failed
    assert "Applied build spec" not in capsys.readouterr().out


@pytest.mark.parametrize("target", ["build_spec.yaml", "sops.md"])
def test_sync_failure_restores_crlf_and_allows_retry(project, monkeypatch, capsys, target):
    source = _revision(project)
    before = _files(project)
    _interrupt(project, source, target, monkeypatch, capsys)
    assert _files(project) == before
    _apply(project, source, capsys)
    _check_revision(project, source, set(before))


def test_duplicate_applications(project, tmp_path, capsys):
    source = tmp_path / "revision.json"
    raw = br'{"task":"Sort \ud83d\udcda","config":{"register_check_rate":1e-5}}'
    source.write_bytes(raw)
    _apply(project, source, capsys)
    expected = _files(project)
    assert expected[Path("build_spec.yaml")] == raw
    assert expected[Path("task.md")] == "Sort 📚".encode()
    for _ in range(2):
        _apply(project, source, capsys)
        assert _files(project) == expected

    start = threading.Barrier(2)

    def worker():
        start.wait()
        spec = load_build_spec(source)
        apply_build_spec(project, spec, source_path=source)

    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(worker) for _ in range(2)]
        for worker_result in workers:
            worker_result.result()
    assert _files(project) == expected
    for _ in range(2):
        shown = _show(project, capsys)
        assert shown["task"] == "Sort 📚"
        _check_rate(project, shown)
        _apply(project, project / "build_spec.yaml", capsys)
        assert _files(project) == expected


def _run_sequence(project, tmp_path, monkeypatch, capsys, seed):
    rng = random.Random(seed)
    tracked = project / "build_spec.yaml"
    actions = ["json", "yaml", "sparse", "crlf", "show", "reapply", "invalid",
               "interrupt", "duplicate", "rate"] * 5
    rng.shuffle(actions)
    first = actions.index("yaml")
    actions[0], actions[first] = actions[first], actions[0]
    expected = _files(project)
    config = {"budget": 10}
    revision = {}
    for step, action in enumerate(actions, 1):
        try:
            before = _files(project)
            if action == "invalid":
                suffix, text = rng.choice(INVALID)
                source = tmp_path / f"bad.{suffix}"
                source.write_text(text)
                with pytest.raises(SystemExit) as error:
                    _apply(project, source, capsys)
                assert error.value.code
                assert "Applied build spec" not in capsys.readouterr().out
            elif action == "interrupt":
                source = tmp_path / "broken.yaml"
                source.write_text("task: Fold\nsops: Check folds\nconfig: {budget: 99}\n")
                _interrupt(project, source, rng.choice(["build_spec.yaml", "sops.md"]),
                           monkeypatch, capsys)
            elif action == "reapply":
                _apply(project, tracked, capsys)
            elif action != "show":
                source = tmp_path / "revision.json"
                revision = {
                    "task": f"Sort 📚 {step}",
                    "sops": f"Check 🚀 {step}",
                    "config": {"budget": rng.randrange(1, 90)},
                }
                if action == "sparse":
                    key = rng.choice(list(revision))
                    revision = {key: revision[key]}
                if action == "crlf":
                    revision["task"] += "\r\nNext"
                if action == "rate":
                    revision["config"]["register_check_rate"] = 1e-5
                    revision["metadata"] = {"label": "1e-5"}
                if action == "yaml":
                    source = source.with_suffix(".yaml")
                    text = yaml.safe_dump(revision, allow_unicode=True)
                else:
                    text = json.dumps(revision, indent=2).replace("1e-05", "1e-5")
                    if action == "crlf":
                        text = text.replace("\n", "\r\n")
                raw = text.encode()
                source.write_bytes(raw)
                _apply(project, source, capsys)
                expected[Path("build_spec.yaml")] = raw
                for field in ("task", "sops"):
                    if field in revision:
                        expected[Path(f"{field}.md")] = revision[field].encode()
                config.update(revision.get("config", {}))
                if action == "duplicate":
                    once = _files(project)
                    _apply(project, source, capsys)
                    assert _files(project) == once
            if action in {"invalid", "interrupt", "show", "reapply"}:
                assert _files(project) == before

            shown = _show(project, capsys)
            for field in ("task", "sops"):
                assert shown[field] == revision.get(field, "")
            assert shown["config"] == revision.get("config", {})
            assert shown["metadata"] == revision.get("metadata", {})
            actual = _files(project)
            assert actual.keys() == expected.keys()
            for path, content in expected.items():
                if path != Path("pact.yaml"):
                    assert actual[path] == content
            persisted = yaml.safe_load(actual[Path("pact.yaml")])
            defaults = readiness.ReadinessProfile().model_dump(mode="json")
            assert persisted == {**config, "readiness": defaults}
            loaded = load_project_config(project)
            assert loaded.budget == config["budget"]
            if "register_check_rate" in config:
                assert loaded.register_check_rate == config["register_check_rate"]
        except Exception as exc:
            raise AssertionError(f"seed {seed}, action {step} ({action}): {exc}") from exc


@pytest.mark.parametrize("seed", range(10))
def test_revision_sequence(project, tmp_path, monkeypatch, capsys, seed):
    _run_sequence(project, tmp_path, monkeypatch, capsys, seed)


def test_failed_duplicate_cannot_undo_success(project, monkeypatch):
    source = _revision(project)
    names = set(_files(project))
    original = readiness._atomic_write_text
    at_sops = threading.Event()
    resume = threading.Event()
    original_flock = fcntl.flock

    def observe_lock(fd, operation):
        if operation == fcntl.LOCK_EX and at_sops.is_set():
            try:
                return original_flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                resume.set()
        return original_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", observe_lock)

    def interrupt(path, content):
        if path.name == "sops.md" and not at_sops.is_set():
            at_sops.set()
            resume.wait()
            raise OSError("interrupted SOP write")
        original(path, content)

    monkeypatch.setattr(readiness, "_atomic_write_text", interrupt)
    spec = load_build_spec(source)

    def losing_writer():
        try:
            with pytest.raises(BuildSpecError, match="interrupted SOP write"):
                apply_build_spec(project, spec, source_path=source)
        finally:
            at_sops.set()

    def winning_writer():
        try:
            apply_build_spec(project, spec, source_path=source)
        finally:
            resume.set()

    # Let an unlocked writer finish before rollback. If the second writer
    # waits for the first writer's lock, let rollback release that lock.
    with ThreadPoolExecutor(max_workers=2) as pool:
        loser = pool.submit(losing_writer)
        at_sops.wait()
        winner = pool.submit(winning_writer)
        winner.result()
        loser.result()
    _check_revision(project, source, names)


def test_init_uses_original_tracked_input(tmp_path, monkeypatch):
    monkeypatch.setattr("pact.cli._kindex_prompt_and_index", lambda path: None)
    monkeypatch.setattr("pact.cli._kindex_fetch_context", lambda path: None)
    tracked = tmp_path / "build_spec.yaml"
    raw = b"task: Sort shapes\r\nconfig: {budget: 25}\r\n"
    tracked.write_bytes(raw)
    cmd_init(argparse.Namespace(project_dir=str(tmp_path), spec=str(tracked), budget=10))
    assert tracked.read_bytes() == raw
    assert (tmp_path / "task.md").read_bytes() == b"Sort shapes"
    assert load_project_config(tmp_path).budget == 25


def test_yaml_implicit_float_and_integer_fields(project, capsys):
    tracked = project / "build_spec.yaml"
    tracked.write_text("config:\n  production_artifact_dir: 1.0e+3\n  max_implementation_attempts: 2e0\n")
    _apply(project, tracked, capsys)
    config = load_project_config(project)
    assert config.production_artifact_dir == "1.0e+3"
    assert list(range(config.max_implementation_attempts)) == [0, 1]


@pytest.mark.parametrize("entry", [
    '"max_implementation_attempts":2.5e0',
    '"register_check_rate":Infinity',
    '"register_check_rate":1e999',
])
def test_invalid_numeric_revision(project, tmp_path, entry):
    source = tmp_path / "bad.json"
    source.write_text('{"config":{' + entry + '}}')
    before = _files(project)
    with pytest.raises(BuildSpecError):
        load_build_spec(source)
    assert _files(project) == before


def test_yaml_nonfinite_rate(tmp_path):
    source = tmp_path / "bad.yaml"
    source.write_text("config:\n  register_check_rate: Infinity\n")
    with pytest.raises(BuildSpecError):
        load_build_spec(source)


def test_unencodable_sops_leave_project_untouched(project, tmp_path):
    source = tmp_path / "bad.json"
    source.write_bytes(br'{"task":"Sort","sops":"\ud800"}')
    before = _files(project)
    with pytest.raises(BuildSpecError):
        apply_build_spec(project, load_build_spec(source), source_path=source)
    assert _files(project) == before
    with pytest.raises(BuildSpecError):
        apply_build_spec(project, readiness.BuildSpec(task="Sort", sops="\ud800"))
    assert _files(project) == before


def test_yaml_aliases_sets_and_pairs(project, tmp_path, capsys):
    source = tmp_path / "collections.yaml"
    source.write_text(
        "config:\n"
        "  cycle: &items [*items]\n"
        "  labels: !!set {1e3: null}\n"
        "  pairs: !!pairs [{label: 2e3}]\n"
    )
    _apply(project, source, capsys)
    saved = yaml.safe_load((project / "pact.yaml").read_bytes())
    assert saved["cycle"][0] is saved["cycle"]
    assert saved["labels"] == {"1e3"}
    assert saved["pairs"] == [["label", "2e3"]]
