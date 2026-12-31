"""File citations follow whole tokens across edits and mixed line endings."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

import pytest

from pact.boundary_register import CiteError, cite_record, register_path, verify_entries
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


def _marked(root: Path, path: str, line: int) -> dict:
    """An extra field on saved evidence must not change Pact's numbering."""
    return dict(_file_record(root, path, line), line_numbering="universal")


def _equal(root: Path, record: dict, value: str = "reed") -> dict:
    authority = dict(_side(root, "defines", value), party="external:marsh")
    consumer = {"party": "nest", "role": "consumes", "value": value, "records": [record]}
    return _entry("equal", [authority, consumer])


def _absent(root: Path, record: dict) -> dict:
    subject = dict(_side(root, "presents", "finch"), party="nest")
    denial = {"party": "external:marsh", "role": "denies", "value": "oak-rule", "records": [record]}
    return _entry("absent", [subject, denial])


def _verify_saved(root: Path, entry: dict) -> list[str]:
    """Load the two sources in separate projects so neither can cover for the other."""
    embedded = root / "embedded"
    embedded.mkdir()
    for path in root.glob("*.txt"):
        (embedded / path.name).write_bytes(path.read_bytes())

    _write_register(root, [entry])
    project = ProjectManager(embedded)
    contract = _contract("nest", requires=["external:marsh"], boundary_identifiers=[entry])
    interface = project.save_contract(contract)
    evidence = [register_path(root), interface, *root.glob("*.txt"), *embedded.glob("*.txt")]
    saved = {path: path.read_bytes() for path in evidence}

    errors = verify_entries([entry], root)
    for _ in range(2):
        assert validate_boundary_register({}, root) == errors
        contracts = project.load_all_contracts()
        assert contracts["nest"].boundary_identifiers == contract.boundary_identifiers
        assert validate_boundary_register(contracts, embedded) == errors
        for path, data in saved.items():
            assert path.read_bytes() == data
    return errors


def test_constrain_file_citation_verifies_with_lone_cr(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"grass\rreed")
    exported = _file_record(tmp_path, "use.txt", 1)

    assert _verify_saved(tmp_path, _equal(tmp_path, exported)) == []


@pytest.mark.parametrize("record_for", [_file_record, _marked])
def test_lone_cr_does_not_create_a_second_line(tmp_path: Path, record_for):
    (tmp_path / "use.txt").write_bytes(b"grass\rreed")
    record = record_for(tmp_path, "use.txt", 2)

    errors = _verify_saved(tmp_path, _equal(tmp_path, record))

    assert any("line 2 is beyond the end of 'use.txt'" in e for e in errors), errors


def test_lone_cr_file_citation_matches_constrain(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"grass\rreed")
    expected = _file_record(tmp_path, "use.txt", 1)

    assert cite_record(tmp_path, kind="file", path="use.txt", value="reed") == expected
    assert cite_record(tmp_path, kind="file", path="use.txt", value="reed", line=1) == expected
    with pytest.raises(CiteError, match="line 2 is outside"):
        cite_record(tmp_path, kind="file", path="use.txt", value="reed", line=2)


def test_lone_cr_inside_literal_is_preserved(tmp_path: Path):
    value = "grass\rreed"
    (tmp_path / "use.txt").write_bytes(b"grass\r\nreed\ngrass\rreed")

    record = cite_record(tmp_path, kind="file", path="use.txt", value=value)

    assert record == _file_record(tmp_path, "use.txt", 3)
    assert _verify_saved(tmp_path, _equal(tmp_path, record, value)) == []


@pytest.mark.parametrize("ending", [b"\r", b"\r\n", b"\r\r\n"])
def test_trailing_cr_does_not_extend_a_file_token(tmp_path: Path, ending):
    (tmp_path / "policy.txt").write_bytes(b"oak-rule" + ending)
    record = _file_record(tmp_path, "policy.txt", 1)
    assert cite_record(tmp_path, kind="file", path="policy.txt", value="oak-rule") == record

    value = "oak-rule\r"
    with pytest.raises(CiteError, match="does not occur as a token"):
        cite_record(tmp_path, kind="file", path="policy.txt", value=value)
    with pytest.raises(CiteError, match="line 1 does not contain"):
        cite_record(tmp_path, kind="file", path="policy.txt", value=value, line=1)

    entry = _absent(tmp_path, record)
    entry["sides"][1]["value"] = value
    errors = _verify_saved(tmp_path, entry)
    assert any(f"line 1 does not contain {value!r}" in e for e in errors), errors


def test_crlf_and_lf_twins_cite_the_same_lines(tmp_path: Path):
    for name, ending in [("lf.txt", b"\n"), ("crlf.txt", b"\r\n")]:
        data = ending.join([b"reed-extra", b"reed", b"stone", b"reed"])
        (tmp_path / name).write_bytes(data)
        first = cite_record(tmp_path, kind="file", path=name, value="reed")
        later = cite_record(tmp_path, kind="file", path=name, value="reed", line=4)

        assert first == _file_record(tmp_path, name, 2)
        assert later == _file_record(tmp_path, name, 4)
        assert verify_entries([_equal(tmp_path, first)], tmp_path) == []
        assert verify_entries([_equal(tmp_path, later)], tmp_path) == []
        assert (tmp_path / name).read_bytes() == data


@pytest.mark.parametrize("seed", range(10))
def test_citations_follow_moving_token(tmp_path: Path, seed):
    rng = random.Random(seed)
    source = tmp_path / "use.txt"
    parts = ["reed-extra", "reed"]
    source.write_bytes(b"reed-extra\rreed")
    first = cite_record(tmp_path, kind="file", path=source.name, value="reed")
    assert source.read_bytes() == b"reed-extra\rreed"
    assert first == _file_record(tmp_path, source.name, 1)

    # Count line endings before the token independently of the encoded text.
    parts.extend(["grass", "reed-extra", "grass"])
    for step in range(50):
        old = parts.index("reed")
        new = rng.choice([i for i in range(len(parts)) if i != old])
        parts[old], parts[new] = parts[new], parts[old]
        endings = rng.choices(["\n", "\r\n", "\r"], k=len(parts) - 1)
        text = "".join(part + end for part, end in zip(parts, [*endings, ""]))
        source.write_bytes(text.encode("utf-8"))

        number = 1 + sum(end != "\r" for end in endings[:new])
        expected = _file_record(tmp_path, source.name, number)
        auto = cite_record(tmp_path, kind="file", path=source.name, value="reed")
        explicit = cite_record(tmp_path, kind="file", path=source.name, value="reed", line=number)
        assert auto == expected, (step, text)
        assert explicit == expected, (step, text)
        assert source.read_bytes() == text.encode("utf-8")


def test_explicit_line_refuses_longer_token_before_cr(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"reed-extra\rgrass\nreed")

    with pytest.raises(CiteError, match="line 1 does not contain"):
        cite_record(tmp_path, kind="file", path="use.txt", value="reed", line=1)


def test_cli_refuses_wrong_line_without_writing(tmp_path: Path, monkeypatch, capsys):
    from pact.cli import main

    source = tmp_path / "use.txt"
    source.write_bytes(b"grass\rreed")
    expected = _file_record(tmp_path, source.name, 1)
    _write_register(tmp_path, [_equal(tmp_path, expected)])
    saved = register_path(tmp_path).read_bytes()
    args = [
        "pact", "boundary", "cite", "--kind", "file", "--path", source.name,
        "--value", "reed", "--line",
    ]
    monkeypatch.setattr("sys.argv", [*args, "1", str(tmp_path)])
    main()
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == expected

    monkeypatch.setattr("sys.argv", [*args, "2", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "Refusing to cite" in captured.err
    assert "line 2 is outside" in captured.err
    assert "sha256" not in captured.err
    assert captured.out == ""
    assert source.read_bytes() == b"grass\rreed"
    assert register_path(tmp_path).read_bytes() == saved


@pytest.mark.parametrize("requested, expected", [(None, 2), (3, 3)])
def test_first_and_later_match_with_mixed_endings(tmp_path: Path, requested, expected):
    source = tmp_path / "use.txt"
    source.write_bytes(b"grass\r\nreed\r\nstone\rreed")
    wanted = _file_record(tmp_path, source.name, expected)

    record = cite_record(tmp_path, kind="file", path=source.name, value="reed", line=requested)

    assert record == wanted
    assert _verify_saved(tmp_path, _equal(tmp_path, record)) == []


def _moved_use(root: Path, data: bytes = b"grass\rreed") -> dict:
    source = root / "use.txt"
    source.write_bytes(b"reed")
    original = cite_record(root, kind="file", path=source.name, value="reed")
    entry = _equal(root, original)
    assert verify_entries([entry], root) == []
    source.write_bytes(data)
    return entry


def test_move_invalidates_old_digest(tmp_path: Path):
    entry = _moved_use(tmp_path)
    errors = _verify_saved(tmp_path, entry)

    assert any("STALE" in e and "use.txt" in e for e in errors), errors


@pytest.mark.parametrize("record_for", [_file_record, _marked])
def test_current_digest_does_not_validate_previous_line(tmp_path: Path, record_for):
    entry = _moved_use(tmp_path, b"grass\r\nreed")
    record = record_for(tmp_path, "use.txt", 1)
    entry["sides"][1]["records"] = [record]

    errors = _verify_saved(tmp_path, entry)

    assert any("use.txt" in e and "line 1 does not contain 'reed'" in e for e in errors), errors


def test_marked_line_must_contain_a_whole_token(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"reed-extra\rgrass\nreed")
    record = _marked(tmp_path, "use.txt", 1)

    errors = _verify_saved(tmp_path, _equal(tmp_path, record))

    assert any("use.txt" in e and "line 1 does not contain 'reed'" in e for e in errors), errors


def test_fresh_citation_after_move_verifies(tmp_path: Path):
    entry = _moved_use(tmp_path)
    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed")
    assert record == _file_record(tmp_path, "use.txt", 1)
    entry["sides"][1]["records"] = [record]

    assert _verify_saved(tmp_path, entry) == []


@pytest.fixture
def policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy.txt"
    path.write_bytes(b"pine-rule\roak-rule")
    return path


@pytest.mark.parametrize("record_for", [_file_record, _marked])
def test_denial_requires_policy_on_the_cited_line(tmp_path: Path, policy, record_for):
    policy.write_bytes(b"pine-rule\roak-rule-extra\noak-rule")
    record = record_for(tmp_path, policy.name, 1)

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    assert any(
        "policy.txt" in e and "line 1 does not contain 'oak-rule'" in e for e in errors
    ), errors


def test_fresh_denial_cites_policy_after_cr(tmp_path: Path, policy):
    record = cite_record(tmp_path, kind="file", path=policy.name, value="oak-rule")

    assert record == _file_record(tmp_path, policy.name, 1)
    assert _verify_saved(tmp_path, _absent(tmp_path, record)) == []


@pytest.mark.parametrize("record_for", [_file_record, _marked])
def test_correct_policy_line_does_not_hide_forbidden_subject(tmp_path: Path, policy, record_for):
    with policy.open("ab") as stream:
        stream.write(b"\nfinch")
    record = record_for(tmp_path, policy.name, 1)

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    assert len(errors) == 1, errors
    error = errors[0]
    assert "policy.txt" in error and "isolation violated" in error and "finch" in error


def test_denial_reports_missing_policy_and_subject_on_another_line(tmp_path: Path, policy):
    policy.write_bytes(b"pine-rule\r\noak-rule\nfinch")
    record = _file_record(tmp_path, policy.name, 1)

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    assert any(
        "policy.txt" in e and "line 1 does not contain 'oak-rule'" in e for e in errors
    ), errors
    assert any(
        "policy.txt" in e and "isolation violated" in e and "finch" in e for e in errors
    ), errors


@pytest.mark.parametrize("data", [
    pytest.param(b"heading\rleft reed\nright reed", id="different-text"),
    pytest.param(b"heading\rreed\nreed", id="identical-text"),
])
def test_second_line_verifies_even_when_first_also_matches(tmp_path: Path, data):
    (tmp_path / "use.txt").write_bytes(data)
    record = _file_record(tmp_path, "use.txt", 2)

    errors = _verify_saved(tmp_path, _equal(tmp_path, record))

    assert errors == []


def test_second_policy_line_verifies_even_when_first_also_matches(tmp_path: Path):
    (tmp_path / "policy.txt").write_bytes(b"heading\roak-rule\noak-rule")
    record = _file_record(tmp_path, "policy.txt", 2)

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    assert errors == []


@pytest.mark.parametrize("data", [b"heading\rleft reed\nright reed", b"heading\rreed\nreed"])
@pytest.mark.parametrize("line", [1, 2])
def test_fresh_explicit_match_survives_reload(tmp_path: Path, data, line):
    (tmp_path / "use.txt").write_bytes(data)
    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed", line=line)

    assert record == _file_record(tmp_path, "use.txt", line)
    assert _verify_saved(tmp_path, _equal(tmp_path, record)) == []


@pytest.mark.parametrize("data, line", [
    (b"reed\rgrass", 1),
    (b"grass\rreed", 1),
    (b"heading\rreed\nreed-extra", 1),
    (b"reed-extra\rreed", 1),
    (b"grass\r\r\n\rreed", 2),
    (b"\r\n\nreed\r", 3),
])
@pytest.mark.parametrize("record_for", [_file_record, _marked])
def test_saved_line_verifies_with_or_without_extra_metadata(tmp_path: Path, data, line, record_for):
    (tmp_path / "use.txt").write_bytes(data)
    record = record_for(tmp_path, "use.txt", line)

    assert _verify_saved(tmp_path, _equal(tmp_path, record)) == []


@pytest.mark.parametrize("data", [b"reed\rgrass", b"reed\r"])
def test_lone_cr_after_match_keeps_file_record_shape(tmp_path: Path, data):
    (tmp_path / "use.txt").write_bytes(data)

    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed")

    assert record == _file_record(tmp_path, "use.txt", 1)


@pytest.mark.parametrize("data", [b"reed\r\ngrass", b"reed\ngrass"])
def test_ordinary_file_citation_is_unchanged(tmp_path: Path, data):
    (tmp_path / "use.txt").write_bytes(data)

    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed")

    assert (tmp_path / "use.txt").read_bytes() == data
    assert record == _file_record(tmp_path, "use.txt", 1)


def test_observation_with_lone_cr_is_unchanged(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"grass\rreed")
    command = "cat use.txt"

    record = cite_record(
        tmp_path, kind="observation", path="use.txt", value="reed",
        command=command, now=datetime.fromisoformat(OBSERVED_AT),
    )

    assert (tmp_path / "use.txt").read_bytes() == b"grass\rreed"
    assert record == _obs_record(tmp_path, "use.txt", command)
    assert _verify_saved(tmp_path, _equal(tmp_path, record)) == []
