"""Test-gen fingerprints across case-only module renames and incomplete runs."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from pact.test_gen import run_test_gen
from tests.test_test_gen_sequences import (
    OUTPUT,
    _check_saved,
    _check_unchanged,
    _generate,
    _imports,
    _outputs,
    _plan,
    bell_outputs as bell_outputs,
    project as project,
)


QUIET = b"def test_quiet():\r\n    assert True\r\n"


@pytest.fixture(autouse=True)
def stage_pricing(monkeypatch):
    # Both author stubs record 1,000 input tokens, or $0.003 per stage.
    monkeypatch.setattr("pact.budget.pricing_for_model", lambda model: (3.0, 15.0))


def _redirect_bell(project, monkeypatch, directory):
    # Change only filesystem lookup. Keep the spelling in paths and manifest keys.
    aliases = {
        project / OUTPUT / folder / "Bell": project / OUTPUT / folder / directory
        for folder in ("contracts", "tests")
    }
    fspath = Path.__fspath__

    def lookup(path):
        if path.parent in aliases:
            return fspath(aliases[path.parent] / path.name)
        return fspath(aliases.get(path, path))

    monkeypatch.setattr(Path, "__fspath__", lookup)


@pytest.fixture
def bell_alias(project, bell_outputs, monkeypatch):
    alias = _outputs(project, "Bell")
    if not alias[0].exists():
        _redirect_bell(project, monkeypatch, "bell")
    for original, other in zip(bell_outputs, alias, strict=True):
        assert original.samefile(other)
    return alias


def _check_manifest(project, *paths):
    output = project / OUTPUT
    assert json.loads((output / ".generated.json").read_text()) == {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def _rename_with_budget(project, old, new):
    (project / f"{old}.py").rename(project / f"{new}.py")
    result = asyncio.run(run_test_gen(project, budget=0.005))
    assert result.contracts_generated == result.tests_generated == 1
    assert _plan(project) == {new: {"ring"}, "drum": {"tap"}}
    contract, suite, code = _outputs(project, new)
    assert json.loads(contract.read_text())["component_id"] == new
    assert json.loads(suite.read_text())["generated_code"] == code.read_text()
    assert _imports(code) == {(new, "ring")}
    assert not any(path.exists() for path in _outputs(project, "drum"))


@pytest.fixture
def renamed_bell(project, bell_alias):
    (project / "drum.py").write_text("def tap(): return 2\n")
    _rename_with_budget(project, "bell", "Bell")
    return bell_alias


@pytest.fixture
def renamed_back(project, renamed_bell):
    _rename_with_budget(project, "Bell", "bell")
    return _outputs(project, "bell")


def test_budget_stop_records_only_the_new_spelling(project, renamed_bell):
    _check_manifest(project, *renamed_bell)


def test_second_budget_stop_restores_only_the_original_spelling(project, renamed_back):
    _check_manifest(project, *renamed_back)


def test_full_retry_after_two_case_renames(project, renamed_back):
    result = asyncio.run(run_test_gen(project, budget=1.0))
    _check_saved(project, result, {"bell": {"ring"}, "drum": {"tap"}})
    _check_manifest(project, *renamed_back, *_outputs(project, "drum"))


def test_empty_plan_after_two_case_renames_removes_all_outputs(project, renamed_back):
    (project / "bell.py").unlink()
    (project / "drum.py").unlink()
    result = asyncio.run(run_test_gen(project, budget=1.0))
    _check_manifest(project)
    assert not any(path.exists() for path in renamed_back)
    _check_saved(project, result, {})


def test_cleanup_after_two_case_renames_preserves_handwritten_test(project, renamed_back):
    contract, suite, code = renamed_back
    code.write_bytes(QUIET)
    (project / "bell.py").unlink()
    result = asyncio.run(run_test_gen(project, budget=1.0))
    assert code.read_bytes() == QUIET
    assert not contract.exists()
    assert not suite.exists()
    assert result.contracts_generated == result.tests_generated == 1
    assert _plan(project) == {"drum": {"tap"}}
    drum = _outputs(project, "drum")
    assert _imports(drum[2]) == {("drum", "tap")}
    _check_manifest(project, *drum)


def _write_duplicate_records(project, bell_alias, matching, stale_first):
    # Get both sets of fingerprints from clean runs, independent of rename handling.
    previous = project / ".pact" / "previous"
    previous.mkdir()
    (previous / "Bell.py").write_bytes((project / "bell.py").read_bytes())
    _generate(previous, {"Bell": {"ring"}})

    manifest = OUTPUT / ".generated.json"
    current = json.loads((project / manifest).read_text())
    stale = json.loads((previous / manifest).read_text())
    if matching == "Bell":
        for path in bell_alias:
            path.write_bytes((previous / path.relative_to(project)).read_bytes())
        current, stale = stale, current
    records = stale | current if stale_first else current | stale
    (project / manifest).write_text(json.dumps(records))


@pytest.mark.parametrize("matching", ["bell", "Bell"])
@pytest.mark.parametrize("stale_first", [False, True])
def test_duplicate_records_use_the_matching_fingerprint(project, bell_alias, matching, stale_first):
    _write_duplicate_records(project, bell_alias, matching, stale_first)
    (project / "bell.py").write_text("def chime(): return 3\n")
    result = asyncio.run(run_test_gen(project, budget=1.0))
    _check_saved(project, result, {"bell": {"chime"}})
    _check_manifest(project, *_outputs(project, "bell"))


def test_duplicate_records_cannot_authorize_an_edited_test(project, bell_alias):
    _write_duplicate_records(project, bell_alias, matching="bell", stale_first=True)
    _, _, code = _outputs(project, "bell")
    code.write_bytes(QUIET)
    with pytest.raises(FileExistsError, match="contract_test.py"):
        asyncio.run(run_test_gen(project, budget=1.0))
    assert code.read_bytes() == QUIET


def test_budget_stop_keeps_records_for_distinct_directories(project, bell_outputs, monkeypatch):
    upper = _outputs(project, "Bell")
    if upper[0].exists():
        # Give Bell its own directories on case-insensitive volumes.
        _redirect_bell(project, monkeypatch, "separate")
    (project / "drum.py").write_text("def tap(): return 2\n")
    _rename_with_budget(project, "bell", "Bell")
    for original, other in zip(bell_outputs, upper, strict=True):
        assert not original.parent.samefile(other.parent)
    _check_unchanged(bell_outputs)
    _check_manifest(project, *bell_outputs, *upper)


def test_interrupted_rename_updates_only_the_written_contract(project, bell_alias):
    (project / "bell.py").rename(project / "Bell.py")
    contract, suite, code = bell_alias
    before = {path: path.read_bytes() for path in (suite, code)}
    replace = Path.replace

    def interrupt(path, target):
        if target == suite:
            raise OSError("interrupted write")
        return replace(path, target)

    with patch.object(Path, "replace", interrupt):
        with pytest.raises(OSError, match="interrupted write"):
            asyncio.run(run_test_gen(project, budget=1.0))
    assert json.loads(contract.read_text())["component_id"] == "Bell"
    _check_unchanged(before)
    _, old_suite, old_code = _outputs(project, "bell")
    _check_manifest(project, contract, old_suite, old_code)


def test_case_rename_refuses_to_overwrite_edited_test(project, bell_alias):
    (project / "bell.py").rename(project / "Bell.py")
    _, _, code = bell_alias
    code.write_bytes(QUIET)
    with pytest.raises(FileExistsError, match="contract_test.py"):
        asyncio.run(run_test_gen(project, budget=1.0))
    assert code.read_bytes() == QUIET


def test_case_rename_refuses_link_even_with_matching_bytes(project, bell_alias):
    (project / "bell.py").rename(project / "Bell.py")
    _, _, code = bell_alias
    target = code.rename(project / "saved.txt")
    before = target.read_bytes()
    code.symlink_to(target)
    with pytest.raises(FileExistsError, match="contract_test.py"):
        asyncio.run(run_test_gen(project, budget=1.0))
    assert code.is_symlink()
    assert target.read_bytes() == before
