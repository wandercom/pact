"""File citations follow whole tokens across edits and mixed line endings."""

from __future__ import annotations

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
    return dict(_file_record(root, path, line), line_numbering="universal")


def _equal(root: Path, record: dict) -> dict:
    authority = dict(_side(root, "defines", "reed"), party="external:marsh")
    consumer = {"party": "nest", "role": "consumes", "value": "reed", "records": [record]}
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


@pytest.mark.parametrize("seed", range(10))
def test_citations_follow_moving_token(tmp_path: Path, seed):
    rng = random.Random(seed)
    source = tmp_path / "use.txt"
    lines = ["reed-extra", "reed"]
    source.write_bytes(b"reed-extra\rreed")
    first = cite_record(tmp_path, kind="file", path=source.name, value="reed")
    assert source.read_bytes() == b"reed-extra\rreed"
    assert first == _marked(tmp_path, source.name, 2)

    # Keep the logical lines independent of the bytes used to join them.
    lines.extend(["grass", "reed-extra", "grass"])
    for step in range(50):
        old = lines.index("reed")
        new = rng.choice([i for i in range(len(lines)) if i != old])
        lines[old], lines[new] = lines[new], lines[old]
        endings = rng.choices(["\n", "\r\n", "\r"], k=len(lines) - 1)
        text = "".join(line + end for line, end in zip(lines, [*endings, ""]))
        source.write_bytes(text.encode("utf-8"))

        number = lines.index("reed") + 1
        expected = _file_record(tmp_path, source.name, number)
        if "\r" in endings:
            expected["line_numbering"] = "universal"
        auto = cite_record(tmp_path, kind="file", path=source.name, value="reed")
        explicit = cite_record(tmp_path, kind="file", path=source.name, value="reed", line=number)
        assert auto == expected, (step, text)
        assert explicit == expected, (step, text)
        assert source.read_bytes() == text.encode("utf-8")


def test_explicit_line_refuses_longer_token_before_cr(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"reed-extra\rreed")

    with pytest.raises(CiteError, match="line 1 does not contain"):
        cite_record(tmp_path, kind="file", path="use.txt", value="reed", line=1)


def test_cli_refuses_wrong_line_without_writing(tmp_path: Path, monkeypatch, capsys):
    from pact.cli import main

    source = tmp_path / "use.txt"
    source.write_bytes(b"grass\rreed")
    _write_register(tmp_path, [_equal(tmp_path, _marked(tmp_path, source.name, 2))])
    saved = register_path(tmp_path).read_bytes()
    monkeypatch.setattr("sys.argv", [
        "pact", "boundary", "cite", "--kind", "file", "--path", source.name,
        "--value", "reed", "--line", "1", str(tmp_path),
    ])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "Refusing to cite" in captured.err
    assert "sha256" not in captured.err
    assert captured.out == ""
    assert source.read_bytes() == b"grass\rreed"
    assert register_path(tmp_path).read_bytes() == saved


@pytest.mark.parametrize("requested, expected", [(None, 2), (4, 4)])
def test_first_and_later_match_with_mixed_endings(tmp_path: Path, requested, expected):
    source = tmp_path / "use.txt"
    source.write_bytes(b"grass\r\nreed\r\nstone\rreed")
    wanted = _marked(tmp_path, source.name, expected)

    record = cite_record(tmp_path, kind="file", path=source.name, value="reed", line=requested)

    assert record == wanted
    assert _verify_saved(tmp_path, _equal(tmp_path, record)) == []


def _moved_use(root: Path) -> dict:
    source = root / "use.txt"
    source.write_bytes(b"reed")
    original = cite_record(root, kind="file", path=source.name, value="reed")
    entry = _equal(root, original)
    assert verify_entries([entry], root) == []
    source.write_bytes(b"grass\rreed")
    return entry


def test_move_invalidates_old_digest(tmp_path: Path):
    entry = _moved_use(tmp_path)
    errors = _verify_saved(tmp_path, entry)

    assert any("STALE" in e and "use.txt" in e for e in errors), errors


@pytest.mark.parametrize("marked", [False, True], ids=["unmarked", "universal"])
def test_current_digest_does_not_validate_previous_line(tmp_path: Path, marked):
    entry = _moved_use(tmp_path)
    record = _file_record(tmp_path, "use.txt", 1)
    if marked:
        record["line_numbering"] = "universal"
    entry["sides"][1]["records"] = [record]

    errors = _verify_saved(tmp_path, entry)

    assert any("use.txt" in e and "line 1 does not contain 'reed'" in e for e in errors), errors


def test_marked_line_must_contain_a_whole_token(tmp_path: Path):
    (tmp_path / "use.txt").write_bytes(b"reed-extra\rreed")
    record = _marked(tmp_path, "use.txt", 1)

    errors = _verify_saved(tmp_path, _equal(tmp_path, record))

    assert any("use.txt" in e and "line 1 does not contain 'reed'" in e for e in errors), errors


def test_fresh_citation_after_move_verifies(tmp_path: Path):
    entry = _moved_use(tmp_path)
    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed")
    assert record == _marked(tmp_path, "use.txt", 2)
    entry["sides"][1]["records"] = [record]

    assert _verify_saved(tmp_path, entry) == []


@pytest.fixture
def policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy.txt"
    path.write_bytes(b"pine-rule\roak-rule")
    return path


@pytest.mark.parametrize("marked", [False, True], ids=["unmarked", "universal"])
def test_denial_requires_policy_on_the_cited_line(tmp_path: Path, policy, marked):
    record = _file_record(tmp_path, policy.name, 1)
    if marked:
        record["line_numbering"] = "universal"

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    assert any(
        "policy.txt" in e and "line 1 does not contain 'oak-rule'" in e for e in errors
    ), errors


def test_fresh_denial_cites_policy_after_cr(tmp_path: Path, policy):
    record = cite_record(tmp_path, kind="file", path=policy.name, value="oak-rule")

    assert record == _marked(tmp_path, policy.name, 2)
    assert _verify_saved(tmp_path, _absent(tmp_path, record)) == []


def test_correct_policy_line_does_not_hide_forbidden_subject(tmp_path: Path, policy):
    with policy.open("ab") as stream:
        stream.write(b"\nfinch")
    record = _marked(tmp_path, policy.name, 2)

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    assert len(errors) == 1, errors
    error = errors[0]
    assert "policy.txt" in error and "isolation violated" in error and "finch" in error


def test_denial_reports_missing_policy_and_subject_on_another_line(tmp_path: Path, policy):
    with policy.open("ab") as stream:
        stream.write(b"\nfinch")
    record = _file_record(tmp_path, policy.name, 1)

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    assert any(
        "policy.txt" in e and "line 1 does not contain 'oak-rule'" in e for e in errors
    ), errors
    assert any(
        "policy.txt" in e and "isolation violated" in e and "finch" in e for e in errors
    ), errors


def _assert_fresh_citation_requested(errors: list[str], path: str) -> None:
    hints = ("pact boundary cite", "re-cite", "recite", "fresh", "cite again")
    assert any(
        path in e and "STALE" not in e and any(hint in e.lower() for hint in hints)
        for e in errors
    ), errors


@pytest.mark.parametrize("data", [
    pytest.param(b"heading\rleft reed\nright reed", id="different-text"),
    pytest.param(b"heading\rreed\nreed", id="identical-text"),
])
def test_unmarked_line_with_two_possible_matches_needs_fresh_citation(tmp_path: Path, data):
    (tmp_path / "use.txt").write_bytes(data)
    record = _file_record(tmp_path, "use.txt", 2)

    errors = _verify_saved(tmp_path, _equal(tmp_path, record))

    _assert_fresh_citation_requested(errors, "use.txt")


def test_unmarked_denial_with_two_matching_policy_lines_needs_fresh_citation(tmp_path: Path):
    (tmp_path / "policy.txt").write_bytes(b"heading\roak-rule\noak-rule")
    record = _file_record(tmp_path, "policy.txt", 2)

    errors = _verify_saved(tmp_path, _absent(tmp_path, record))

    _assert_fresh_citation_requested(errors, "policy.txt")


@pytest.mark.parametrize("data", [b"heading\rleft reed\nright reed", b"heading\rreed\nreed"])
@pytest.mark.parametrize("line", [2, 3])
def test_fresh_explicit_match_survives_reload(tmp_path: Path, data, line):
    (tmp_path / "use.txt").write_bytes(data)
    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed", line=line)

    assert record == _marked(tmp_path, "use.txt", line)
    assert _verify_saved(tmp_path, _equal(tmp_path, record)) == []


@pytest.mark.parametrize("data, line", [
    (b"reed\rgrass", 1),
    (b"grass\rreed", 2),
    (b"heading\rreed\nreed-extra", 2),
])
def test_unambiguous_unmarked_line_still_verifies(tmp_path: Path, data, line):
    (tmp_path / "use.txt").write_bytes(data)
    record = _file_record(tmp_path, "use.txt", line)

    assert _verify_saved(tmp_path, _equal(tmp_path, record)) == []


@pytest.mark.parametrize("data", [b"reed\rgrass", b"reed\r"])
def test_lone_cr_after_match_still_marks_citation(tmp_path: Path, data):
    (tmp_path / "use.txt").write_bytes(data)

    record = cite_record(tmp_path, kind="file", path="use.txt", value="reed")

    assert record == _marked(tmp_path, "use.txt", 1)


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
