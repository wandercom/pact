"""Each denial must cite its own policy and exclude the subject from the whole record."""

from pathlib import Path

import pytest

from pact.boundary_register import verify_entries
from tests.test_boundary_register import _file_record, _obs_record, _write
from tests.test_boundary_register_evidence_and_roles import _entry, _side


def _verify(root: Path, *records: dict) -> list[str]:
    subject = _side(root, "presents", "blue-reader")
    denial = {
        "party": "gate",
        "role": "denies",
        "value": "cedar-access",
        "records": list(records),
    }
    return verify_entries([_entry("absent", [subject, denial])], root)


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
