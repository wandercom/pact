"""Malformed boundary fields must reach verification without losing the contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pact.boundary_register import cite_record
from pact.contracts import validate_all_contracts, validate_boundary_register
from pact.project import ProjectManager
from pact.schemas import ComponentContract
from tests.test_boundary_register import _contract, _equal_entry, _suite, _tree, _write_register
from tests.test_boundary_register_evidence_and_roles import _entry, _side


def _field(root: Path, name: str) -> dict:
    entry = _equal_entry(root)
    entry["id"] = name
    entry["sides"][1]["party"] = "lantern"
    return entry


def _write_lantern(project: ProjectManager, entries: list[dict]) -> ComponentContract:
    contract = _contract("lantern")
    contract.functions[0].name = "glow"
    # Write the generated JSON before any model has validated the embedded entries.
    data = contract.model_dump(mode="json")
    data["boundary_identifiers"] = entries
    path = project.contract_dir("lantern") / "interface.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return contract


def _verify(root: Path, source: str, entries: list[dict]) -> list[str]:
    if source == "register":
        _write_register(root, entries)
        return validate_boundary_register({}, root)

    project = ProjectManager(root)
    original = _write_lantern(project, entries)
    contracts = project.load_all_contracts()
    assert "lantern" in contracts
    contract = contracts["lantern"]
    assert contract.component_id == "lantern"
    assert contract.functions == original.functions
    assert [e.id for e in contract.boundary_identifiers] == [e["id"] for e in entries]

    suite = _suite("lantern")
    suite.test_cases[0].function = "glow"
    gate = validate_all_contracts(_tree("lantern"), contracts, {"lantern": suite}, root)
    assert not gate.passed, gate.details
    return [e for e in gate.details if not e.startswith("[warning]")]


@pytest.mark.parametrize("source", ["contract", "register"])
class TestBoundaryFieldTypes:
    def test_list_entry_kind(self, tmp_path, source):
        entry = _field(tmp_path, "beam")
        entry["kind"] = ["field"]

        errors = _verify(tmp_path, source, [entry])

        assert any("boundary[beam]" in e and "kind" in e for e in errors), errors

    def test_mapping_relation(self, tmp_path, source):
        entry = _field(tmp_path, "shade")
        entry["relation"] = {"value": "equal"}

        errors = _verify(tmp_path, source, [entry])

        assert any("boundary[shade]" in e and "relation" in e for e in errors), errors

    def test_list_consumer_role(self, tmp_path, source):
        entry = _field(tmp_path, "tint")
        entry["sides"][1]["role"] = ["consumes"]

        errors = _verify(tmp_path, source, [entry])

        assert any("boundary[tint]" in e and "side[1" in e and "role" in e for e in errors), errors

    def test_mapping_denial_role(self, tmp_path, source, capsys):
        subject = _side(tmp_path, "presents")
        subject["party"] = "lantern"
        denial = _side(tmp_path, "denies", "green-reader")
        denial["party"] = "external:palette"
        denial["role"] = {"value": "denies"}
        entry = _entry("absent", [subject, denial])
        entry["id"] = "quiet"

        errors = _verify(tmp_path, source, [entry])

        assert any("boundary[quiet]" in e and "side[1" in e and "role" in e for e in errors), errors
        captured = capsys.readouterr()
        assert "Traceback" not in captured.out + captured.err
        assert not any("Traceback" in e for e in errors), errors

    def test_list_record_kind(self, tmp_path, source):
        entry = _field(tmp_path, "hue")
        side = entry["sides"][0]
        backup = tmp_path / "backup.txt"
        backup.write_text(side["value"] + "\n", encoding="utf-8")
        record = cite_record(tmp_path, kind="file", path=backup.name, value=side["value"])
        record["kind"] = ["file"]
        side["records"].append(record)

        errors = _verify(tmp_path, source, [entry])

        assert any(
            "boundary[hue]" in e and "side[0" in e and "record[1]" in e and "kind" in e
            for e in errors
        ), errors

    def test_verification_continues_after_malformed_entry(self, tmp_path, source):
        first = _field(tmp_path, "dawn")
        first["kind"] = ["field"]
        valid = _field(tmp_path, "noon")
        last = _field(tmp_path, "dusk")
        last["sides"][1]["records"] = []

        errors = _verify(tmp_path, source, [first, valid, last])

        assert any("boundary[dawn]" in e and "kind" in e for e in errors), errors
        assert not any("boundary[noon]" in e for e in errors), errors
        assert any("boundary[dusk]" in e and "UNVERIFIED" in e for e in errors), errors


def test_boundary_verify_rejects_only_contract_with_malformed_role(tmp_path, monkeypatch, capsys):
    from pact.cli import main

    entry = _field(tmp_path, "tint")
    entry["sides"][1]["role"] = ["consumes"]
    _write_lantern(ProjectManager(tmp_path), [entry])
    monkeypatch.setattr("sys.argv", ["pact", "boundary", "verify", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "boundary[tint]" in out
    assert "role" in out
    assert "PASSED" not in out
