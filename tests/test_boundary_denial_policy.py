"""Each denial must cite its own policy and exclude the subject from the whole record."""

from pathlib import Path

import pytest

from pact.boundary_register import verify_entries
from pact.contracts import validate_boundary_register
from tests.test_boundary_register import _file_record, _obs_record, _write, _write_register
from tests.test_boundary_register_evidence_and_roles import _entry, _side


def _denial(*records: dict) -> dict:
    return {
        "party": "gate",
        "role": "denies",
        "value": "cedar-access",
        "records": list(records),
    }


def _verify(root: Path, *records: dict) -> list[str]:
    subject = _side(root, "presents", "blue-reader")
    return verify_entries([_entry("absent", [subject, _denial(*records)])], root)


def _observation(root: Path, text: str) -> dict:
    _write(root, "policies.txt", text)
    return _obs_record(root, "policies.txt", command="cat policies.txt")


def _assert_missing_policy(errors: list[str], path: str, index: int = 0) -> None:
    assert any(
        "boundary[reader-access]" in e and "side[1 gate/denies]" in e
        and f"record[{index}]" in e and path in e and "'cedar-access'" in e
        and "isolation violated" not in e
        for e in errors
    ), errors


def test_unrelated_observation_cannot_prove_denial(tmp_path: Path):
    record = _observation(tmp_path, "maple-access\n")

    errors = _verify(tmp_path, record)

    _assert_missing_policy(errors, "policies.txt")


@pytest.mark.parametrize("text, missing", [("cedar-access\n", False), ("maple-access\n", True)])
def test_duplicate_presenters_naming_one_subject_still_check_policy(tmp_path: Path, text, missing):
    subject = _side(tmp_path, "presents", "blue-reader")
    backup = dict(subject, party="backup")
    denial = _denial(_observation(tmp_path, text))
    _write_register(tmp_path, [_entry("absent", [subject, backup, denial])])

    errors = validate_boundary_register({}, tmp_path)

    assert any("exactly one 'presents'" in e and "found 2" in e for e in errors), errors
    if missing:
        assert any(
            "boundary[reader-access] side[2 gate/denies] record[0]" in e
            and "observation 'policies.txt' does not contain 'cedar-access' as a token" in e
            for e in errors
        ), errors
    assert len(errors) == (2 if missing else 1), errors


@pytest.mark.parametrize("values", [
    [], [""], [["blue-reader"]], ["blue-reader", None], ["blue-reader", ["blue-reader"]],
    ["blue-reader", "blue-reader", "Blue-reader"],
])
def test_missing_or_ambiguous_subject_only_checks_denial_record_shape(tmp_path: Path, values):
    record = _observation(tmp_path, "blue-reader Blue-reader\n")
    presenters = [
        {"party": f"reader-{i}", "role": "presents", "value": value, "records": [record]}
        for i, value in enumerate(values)
    ]
    denial = _denial(dict(record, path="missing.txt"), {"kind": "unknown"})

    errors = verify_entries([_entry("absent", [*presenters, denial])], tmp_path)

    error, = [e for e in errors if "gate/denies]" in e]
    assert "record[1]" in error and "record kind" in error


@pytest.mark.parametrize("field, value, reason", [
    pytest.param("path", "bad\0path", "record path", id="nul"),
    pytest.param("path", "bad\ud800path", "record path", id="surrogate"),
    pytest.param("path", "/\ud800", "must be relative", id="absolute"),
    pytest.param("path", "../\ud800", "must not contain", id="parent"),
    pytest.param("path", "missing/\ud800", "record file", id="missing-directory"),
    # YAML hex integers can exceed Python's decimal formatting limit.
    pytest.param("line", 1 << 16000, "beyond the end", id="huge-line"),
    pytest.param("line", -(1 << 16000), "1-based integer", id="negative-line"),
    pytest.param("sha256", 1 << 16000, "64 hex characters", id="invalid-digest"),
    pytest.param("observed_at", 1 << 16000, "RFC3339", id="invalid-timestamp"),
])
def test_bad_denial_field_does_not_interrupt_verification(tmp_path: Path, field, value, reason):
    subject = _side(tmp_path, "presents")
    observation = _observation(tmp_path, "maple-access\n")
    first = _file_record(tmp_path, "policies.txt", 1) if field == "line" else observation
    denial = _denial({**first, field: value}, observation)
    entry = _entry("absent", [subject, dict(subject, party="backup"), denial])

    errors = verify_entries([entry], tmp_path)

    assert any("exactly one 'presents'" in e and "found 2" in e for e in errors), errors
    assert any("side[2 gate/denies] record[0]" in e and reason in e for e in errors), errors
    assert any("side[2 gate/denies] record[1]" in e and "'cedar-access'" in e for e in errors), errors
    if field == "path":
        assert any(repr(value) in e for e in errors), errors


def test_denial_stat_failure_does_not_hide_later_records(tmp_path: Path, monkeypatch):
    subject = _side(tmp_path, "presents")
    _write(tmp_path, "rules.txt", "cedar-access\n")
    first = _file_record(tmp_path, "rules.txt", 1)
    denial = _denial(first, _observation(tmp_path, "maple-access\nblue-reader\n"))
    entry = _entry("absent", [subject, dict(subject, party="backup"), denial])
    is_file = Path.is_file

    def fail_for_rules(path):
        if path.name == "rules.txt":
            raise OSError("metadata unavailable")
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", fail_for_rules)
    errors = verify_entries([entry], tmp_path)

    assert any("record[0]" in e and "rules.txt" in e and "could not be read" in e for e in errors), errors
    assert any("record[1]" in e and "'cedar-access'" in e for e in errors), errors
    assert any("record[1]" in e and "isolation violated" in e and "blue-reader" in e for e in errors), errors


def test_denial_needs_policy_on_the_cited_line(tmp_path: Path):
    _write(tmp_path, "rules.txt", "maple-access\ncedar-access\n")
    record = _file_record(tmp_path, "rules.txt", 1)

    errors = _verify(tmp_path, record)

    _assert_missing_policy(errors, "rules.txt")
    assert any("line 1" in e for e in errors), errors


def test_longer_policy_name_does_not_establish_denial(tmp_path: Path):
    record = _observation(tmp_path, "cedar-access-extra\n")

    errors = _verify(tmp_path, record)

    _assert_missing_policy(errors, "policies.txt")


def test_valid_first_record_does_not_cover_unrelated_second_record(tmp_path: Path):
    _write(tmp_path, "rules.txt", "cedar-access\n")
    first = _file_record(tmp_path, "rules.txt", 1)
    second = _observation(tmp_path, "maple-access\n")

    errors = _verify(tmp_path, first, second)

    _assert_missing_policy(errors, "policies.txt", index=1)
    assert len(errors) == 1, errors


@pytest.mark.parametrize("kind", ["file", "observation"])
def test_denial_reports_both_missing_policy_and_forbidden_subject(tmp_path: Path, kind):
    _write(tmp_path, "rules.txt", "maple-access\nblue-reader\n")
    if kind == "file":
        record = _file_record(tmp_path, "rules.txt", 1)
    else:
        record = _obs_record(tmp_path, "rules.txt", command="cat rules.txt")

    errors = _verify(tmp_path, record)

    assert any(
        "boundary[reader-access]" in e and "side[1 gate/denies]" in e
        and "record[0]" in e and "rules.txt" in e
        and "isolation violated" in e and "blue-reader" in e
        for e in errors
    ), errors
    _assert_missing_policy(errors, "rules.txt")


def test_each_denying_side_must_establish_its_own_policy(tmp_path: Path):
    subject = _side(tmp_path, "presents")
    first = _side(tmp_path, "denies", "cedar-access")
    second = dict(first, party="backup", value="maple-access")

    errors = verify_entries([_entry("absent", [subject, first, second])], tmp_path)

    assert len(errors) == 1, errors
    error = errors[0]
    assert "boundary[reader-access]" in error
    assert "side[2 backup/denies]" in error
    assert "record[0]" in error and "denies.txt" in error
    assert "maple-access" in error


def test_denial_accepts_policy_token_on_cited_line_and_in_observation(tmp_path: Path):
    _write(tmp_path, "rules.txt", "maple-access\npolicy: cedar-access\n")
    record = _file_record(tmp_path, "rules.txt", 2)
    observation = _observation(tmp_path, 'blue-reader-extra\n{"policy": "cedar-access"}\n')

    assert _verify(tmp_path, record, observation) == []


def test_denial_checks_entire_second_record_for_subject(tmp_path: Path):
    first = _observation(tmp_path, "cedar-access\n")
    _write(tmp_path, "rules.txt", "cedar-access\nblue-reader\n")
    second = _file_record(tmp_path, "rules.txt", 1)

    error, = _verify(tmp_path, first, second)

    assert "isolation violated" in error and "blue-reader" in error
    assert "record[1]" in error and "rules.txt" in error


def test_denial_rejects_stale_digest_even_when_policy_still_matches(tmp_path: Path):
    _write(tmp_path, "rules.txt", "cedar-access\n")
    record = _file_record(tmp_path, "rules.txt", 1)
    _write(tmp_path, "rules.txt", "cedar-access\nmaple-access\n")

    errors = _verify(tmp_path, record)

    assert any("STALE" in e and "rules.txt" in e for e in errors), errors
