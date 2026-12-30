"""Guard against partial evidence checks and roles that invalidate a boundary claim."""

from pathlib import Path

import pytest

from pact.boundary_register import cite_record, verify_entries


def _side(root: Path, role: str, value: str = "blue-reader", extra: str = "") -> dict:
    path = root / f"{role}.txt"
    path.write_text(f"{value}\n{extra}", encoding="utf-8")
    record = cite_record(root, kind="file", path=path.name, value=value, line=1)
    return {"party": path.stem, "role": role, "value": value, "records": [record]}


def _entry(relation: str, sides: list[dict]) -> dict:
    return {
        "id": "reader-access",
        "kind": "principal",
        "description": "Check which parties have reader access.",
        "relation": relation,
        "sides": sides,
    }


def test_denial_checks_beyond_clean_cited_line(tmp_path: Path):
    subject = _side(tmp_path, "presents")
    denial = _side(tmp_path, "denies", "green-reader", extra="blue-reader\n")

    error, = verify_entries([_entry("absent", [subject, denial])], tmp_path)

    assert "isolation violated" in error
    assert "blue-reader" in error
    assert "denies.txt" in error


@pytest.mark.parametrize(
    "relation, roles, expected",
    [
        ("equal", ("defines", "consumes", "denies"), "role 'denies' is only valid with relation 'absent'"),
        ("equal", ("defines", "grants"), "needs a side with role consumes or presents"),
        ("absent", ("presents", "denies", "defines"), "allows only presents and denies sides (got ['defines'])"),
    ],
)
def test_invalid_role_combinations(tmp_path: Path, relation, roles, expected):
    sides = [
        _side(tmp_path, role, "green-reader")
        if relation == "absent" and role == "denies"
        else _side(tmp_path, role)
        for role in roles
    ]

    error, = verify_entries([_entry(relation, sides)], tmp_path)

    assert expected in error


def test_equality_reports_stale_second_record(tmp_path: Path):
    authority = _side(tmp_path, "defines")
    consumer = _side(tmp_path, "consumes")
    second = tmp_path / "backup.txt"
    second.write_text("blue-reader\n", encoding="utf-8")
    consumer["records"].append(
        cite_record(tmp_path, kind="file", path=second.name, value=consumer["value"], line=1)
    )
    entry = _entry("equal", [authority, consumer])
    assert verify_entries([entry], tmp_path) == []

    second.write_text("blue-reader\ngreen-reader\n", encoding="utf-8")
    error, = verify_entries([entry], tmp_path)

    assert "STALE" in error
    assert "record[1]" in error
    assert second.name in error
