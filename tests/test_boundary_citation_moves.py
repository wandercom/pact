"""File citations follow whole tokens across edits without rewriting saved evidence."""

from __future__ import annotations

import random
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pytest

from pact.boundary_register import (
    CiteError,
    cite_record,
    load_register,
    register_path,
    verify_entries,
)
from pact.contracts import validate_boundary_register
from pact.project import ProjectManager
from tests.test_boundary_register import (
    OBSERVED_AT,
    _contract,
    _file_record,
    _obs_record,
    _write_register,
)
from tests.test_boundary_register_evidence_and_roles import _entry, _side


def _equal(root: Path, record: dict) -> dict:
    definition = _side(root, "defines", "reed")
    definition["party"] = "external:meadow"
    use = {"party": "reader", "role": "consumes", "value": "reed", "records": [record]}
    return _entry("equal", [definition, use])


def _verify_saved(root: Path, entry: dict, source: str = "register") -> list[str]:
    project = ProjectManager(root)
    if source == "register":
        _write_register(root, [entry])
        path = register_path(root)
        original = {}
    else:
        contract = _contract("reader", boundary_identifiers=[entry])
        path = project.save_contract(contract)
        original = {"reader": contract}

    saved = path.read_bytes()
    if source == "register":
        assert load_register(root) == ([entry], [])
    contracts = project.load_all_contracts()
    assert contracts == original
    before = deepcopy(entry)
    errors = verify_entries([entry], root)
    assert entry == before
    for _ in range(2):
        assert validate_boundary_register(contracts, root) == errors
        assert contracts == original
        assert path.read_bytes() == saved
    return errors


def _assert_file_record(path: Path, record: dict, line: int) -> None:
    expected = _file_record(path.parent, path.name, line)
    assert {key: record[key] for key in expected} == expected
    if b"\r" in path.read_bytes().replace(b"\r\n", b""):
        # The convention must survive serialization, whatever its field is called.
        assert record.keys() > expected.keys()
    else:
        assert record == expected


def _check_move(path: Path, lines: list[bytes], endings: list[bytes]) -> None:
    data = lines[0] + b"".join(
        ending + text for ending, text in zip(endings, lines[1:], strict=True)
    )
    path.write_bytes(data)
    matches = [number for number, text in enumerate(lines, 1) if text == b"reed"]
    first = cite_record(path.parent, kind="file", path=path.name, value="reed")
    _assert_file_record(path, first, matches[0])
    entry = _equal(path.parent, first)
    for line in matches:
        selected = cite_record(path.parent, kind="file", path=path.name, value="reed", line=line)
        _assert_file_record(path, selected, line)
        entry["sides"][1]["records"].append(selected)
    assert verify_entries([entry], path.parent) == []
    assert path.read_bytes() == data


@pytest.mark.parametrize("seed", range(10))
def test_citations_follow_reed_across_edits(tmp_path: Path, seed):
    rng = random.Random(seed)
    path = tmp_path / "use.txt"
    lines = [b"reed-extra", b"reed"]
    _check_move(path, lines, [b"\r"])

    lines.extend([b"grass", b"reed-extra", b"grass"])
    for step in range(50):
        if step == 25:
            lines.append(b"reed")
        old = rng.choice([i for i, text in enumerate(lines) if text == b"reed"])
        new = rng.choice([i for i, text in enumerate(lines) if text != b"reed"])
        lines[old], lines[new] = lines[new], lines[old]
        endings = rng.choices([b"\n", b"\r\n", b"\r"], k=len(lines) - 1)
        _check_move(path, lines, endings)


@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_ordinary_file_citations_keep_their_original_fields(tmp_path: Path, ending):
    _check_move(tmp_path / "use.txt", [b"reed-extra", b"reed"], [ending])


@pytest.mark.parametrize("data, line", [
    (b"reed-extra\rreed", 1),
    (b"grass\r\nreed\r\nstone\rreed", 3),
])
def test_explicit_line_cannot_borrow_a_token_after_cr(tmp_path: Path, data, line):
    (tmp_path / "use.txt").write_bytes(data)

    with pytest.raises(CiteError, match=f"line {line} does not contain"):
        cite_record(tmp_path, kind="file", path="use.txt", value="reed", line=line)


def test_verifier_rejects_a_longer_token_before_cr(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"reed-extra\rreed")
    entry = _equal(tmp_path, _file_record(tmp_path, "use.txt", 1))

    errors = verify_entries([entry], tmp_path)

    assert any("use.txt" in e and "line 1 does not contain 'reed'" in e for e in errors), errors


@pytest.fixture
def moved_use(tmp_path: Path) -> dict:
    path = tmp_path / "use.txt"
    path.write_bytes(b"reed")
    record = cite_record(tmp_path, kind="file", path=path.name, value="reed", line=1)
    entry = _equal(tmp_path, record)
    assert verify_entries([entry], tmp_path) == []
    path.write_bytes(b"grass\rreed")
    return entry


def test_cli_refuses_wrong_line_without_writing(tmp_path: Path, moved_use, monkeypatch, capsys):
    from pact.cli import main

    _write_register(tmp_path, [moved_use])
    register = register_path(tmp_path)
    saved = register.read_bytes()
    monkeypatch.setattr("sys.argv", [
        "pact", "boundary", "cite", "--kind", "file", "--path", "use.txt",
        "--value", "reed", "--line", "1", str(tmp_path),
    ])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Refusing to cite" in captured.err and "line 1" in captured.err
    assert '"sha256"' not in captured.err
    assert (tmp_path / "use.txt").read_bytes() == b"grass\rreed"
    assert register.read_bytes() == saved


@pytest.mark.parametrize("line, expected", [(None, 2), (4, 4)])
def test_first_and_later_matches_with_mixed_endings(tmp_path: Path, line, expected):
    path = tmp_path / "use.txt"
    path.write_bytes(b"grass\r\nreed\r\nstone\rreed")

    record = cite_record(tmp_path, kind="file", path=path.name, value="reed", line=line)

    _assert_file_record(path, record, expected)
    assert verify_entries([_equal(tmp_path, record)], tmp_path) == []


def test_marked_record_cannot_fall_back_to_the_old_line_number(tmp_path: Path):
    path = tmp_path / "use.txt"
    path.write_bytes(b"grass\r\nreed\r\nstone\rreed")
    record = cite_record(tmp_path, kind="file", path=path.name, value="reed", line=4)
    # Only the old LF count puts the final token on line 3.
    entry = _equal(tmp_path, dict(record, line=3))

    errors = _verify_saved(tmp_path, entry)

    assert any("use.txt" in e and "line 3" in e and "STALE" not in e for e in errors), errors


def test_moving_the_use_leaves_the_old_digest_stale(tmp_path: Path, moved_use):
    errors = _verify_saved(tmp_path, moved_use)

    assert any("STALE" in e and "use.txt" in e for e in errors), errors


@pytest.mark.parametrize("source", ["register", "contract"])
def test_current_digest_cannot_keep_the_old_use_line(tmp_path: Path, moved_use, source):
    moved_use["sides"][1]["records"] = [_file_record(tmp_path, "use.txt", 1)]

    errors = _verify_saved(tmp_path, moved_use, source)

    assert any("use.txt" in e and "line 1 does not contain 'reed'" in e for e in errors), errors


@pytest.mark.parametrize("source", ["register", "contract"])
def test_fresh_citation_verifies_after_the_use_moves(tmp_path: Path, moved_use, source):
    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed")
    _assert_file_record(tmp_path / "use.txt", record, 2)
    moved_use["sides"][1]["records"] = [record]

    assert _verify_saved(tmp_path, moved_use, source) == []


@pytest.fixture
def policy(tmp_path: Path) -> Path:
    path = tmp_path / "rules.txt"
    path.write_bytes(b"pine-rule\roak-rule")
    return path


def _verify_denial(root: Path, record: dict) -> list[str]:
    subject = _side(root, "presents", "finch")
    denial = {"party": "gate", "role": "denies", "value": "oak-rule", "records": [record]}
    return verify_entries([_entry("absent", [subject, denial])], root)


def _assert_missing_policy(errors: list[str]) -> None:
    assert any(
        "rules.txt" in e and "line 1 does not contain 'oak-rule'" in e
        for e in errors
    ), errors


@pytest.mark.parametrize("marked", [False, True])
def test_denial_cannot_cite_the_line_before_the_policy(tmp_path: Path, policy, marked):
    if marked:
        fresh = cite_record(tmp_path, kind="file", path=policy.name, value="oak-rule", line=2)
        record = dict(fresh, line=1)
    else:
        record = _file_record(tmp_path, policy.name, 1)

    errors = _verify_denial(tmp_path, record)

    _assert_missing_policy(errors)


def test_denial_accepts_fresh_policy_citation_after_cr(tmp_path: Path, policy):
    record = cite_record(tmp_path, kind="file", path=policy.name, value="oak-rule", line=2)

    _assert_file_record(policy, record, 2)
    assert _verify_denial(tmp_path, record) == []


def test_wrong_policy_line_and_forbidden_subject_are_both_reported(tmp_path: Path, policy):
    with policy.open("ab") as stream:
        stream.write(b"\nfinch")

    errors = _verify_denial(tmp_path, _file_record(tmp_path, policy.name, 1))

    _assert_missing_policy(errors)
    assert any(
        "rules.txt" in e and "isolation violated" in e and "finch" in e
        for e in errors
    ), errors


@pytest.mark.parametrize("source", ["register", "contract"])
@pytest.mark.parametrize("data", [
    b"heading\rleft reed\nright reed",
    b"heading\rreed\nreed",  # Identical text can still refer to two different lines.
])
def test_unmarked_line_with_two_matches_requires_a_fresh_citation(tmp_path: Path, source, data):
    path = tmp_path / "use.txt"
    path.write_bytes(data)
    entry = _equal(tmp_path, _file_record(tmp_path, path.name, 2))

    errors = _verify_saved(tmp_path, entry, source)

    assert any(
        "use.txt" in e and "line 2" in e and "STALE" not in e
        and any(hint in e.lower() for hint in (
            "fresh", "re-cite", "recite", "cite again", "boundary cite", "new citation",
        ))
        for e in errors
    ), errors


@pytest.mark.parametrize("source", ["register", "contract"])
@pytest.mark.parametrize("line", [2, 3])
def test_fresh_citation_disambiguates_each_saved_match(tmp_path: Path, line, source):
    path = tmp_path / "use.txt"
    path.write_bytes(b"heading\rleft reed\nright reed")

    record = cite_record(tmp_path, kind="file", path=path.name, value="reed", line=line)

    _assert_file_record(path, record, line)
    assert _verify_saved(tmp_path, _equal(tmp_path, record), source) == []


def test_observation_with_lone_cr_keeps_its_original_format(tmp_path: Path):
    path = tmp_path / "use.txt"
    path.write_bytes(b"grass\rreed")
    record = cite_record(
        tmp_path, kind="observation", path=path.name, value="reed",
        command="cat use.txt", now=datetime.fromisoformat(OBSERVED_AT),
    )

    assert record == _obs_record(tmp_path, path.name, command="cat use.txt")
    assert verify_entries([_equal(tmp_path, record)], tmp_path) == []
