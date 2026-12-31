"""Recheck saved boundary evidence as edits move a rule between source lines."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from pact.boundary_register import cite_record, verify_entries
from pact.cli import cmd_boundary, main
from pact.project import ProjectManager
from tests.test_boundary_register import _contract, _file_record, _write_register

RULE = "shade.rule"
LONG = "shade.rule.extra"
SUBJECT = "amber"
ORIGINAL = b'RULE = "shade.rule"\n'
DECOY = b'EXTRA = "shade.rule.extra"'
COLOR = b'COLOR = "amber"\n'
ODDS = {
    "insert": 12, "drop": 8, "decoy": 8, "copy": 6, "rename": 6,
    "tail": 5, "crlf": 4, "cr": 3, "interrupt": 4, "remove": 3,
    "restore": 7, "refresh": 10, "pin": 4, "retry": 5, "wrong": 4,
    "mix": 4, "subject": 3, "repeat": 2, "parallel": 2,
}


def _lines(raw: bytes | None, value: str) -> list[int]:
    # The generated assignments quote every literal. Count source lines independently
    # of both the token matcher and the digest of the unmodified bytes.
    literal = f'"{value}"'.encode()
    return [n for n, row in enumerate((raw or b"").splitlines(), 1) if literal in row]


def _entry(root: Path, relation: str) -> dict:
    absent = relation == "absent"
    other = SUBJECT if absent else RULE
    (root / "input.py").write_bytes(f'ITEM = "{other}"\n'.encode())
    (root / "rules.py").write_bytes(ORIGINAL)
    anchor = cite_record(root, kind="file", path="input.py", value=other)
    saved = cite_record(root, kind="file", path="rules.py", value=RULE)
    return {
        "id": "rule", "kind": "config-key", "relation": relation,
        "description": "Check the rule against the input",
        "sides": [
            {"party": "external:input", "role": "presents" if absent else "defines",
             "value": other, "records": [anchor]},
            {"party": "local", "role": "denies" if absent else "consumes",
             "value": RULE, "records": [saved]},
        ],
    }


def _save(root: Path, entry: dict, embedded: bool = False) -> None:
    if embedded:
        contract = _contract("local", boundary_identifiers=[entry])
        path = ProjectManager(root).contract_dir("local") / "interface.json"
        path.write_text(contract.model_dump_json(indent=2))
    else:
        _write_register(root, [entry])


def _snapshot(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _cite(root: Path, capsys, value: str, line: int | None = None) -> dict | None:
    args = argparse.Namespace(
        project_dir=str(root), boundary_command="cite", kind="file", path="rules.py",
        value=value, line=line, record_command=None,
    )
    before = _snapshot(root)
    try:
        cmd_boundary(args)
    except SystemExit as exc:
        assert exc.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Refusing to cite" in captured.err
        record = None
    else:
        record = json.loads(capsys.readouterr().out)
        assert isinstance(record, dict)
    assert _snapshot(root) == before
    return record


def _verify(root: Path, entry: dict, capsys, action: str = "") -> list[str]:
    before = _snapshot(root)
    errors = verify_entries([entry], root)
    args = argparse.Namespace(project_dir=str(root), boundary_command="verify")
    if errors:
        with pytest.raises(SystemExit) as exc:
            cmd_boundary(args)
        assert exc.value.code == 1
        out = capsys.readouterr().out
        for error in errors:
            assert "boundary[rule]" in error and "rules.py" in error
            assert "side[1 local/" in error and "record[0]" in error
            assert error in out
    else:
        cmd_boundary(args)
        assert "PASSED: 1 entry verified" in capsys.readouterr().out

    if action == "repeat":
        assert verify_entries([entry], root) == errors
    elif action == "parallel":
        gate = Barrier(2)

        def reader():
            gate.wait(timeout=5)
            return verify_entries([entry], root)

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(reader) for _ in range(2)]
            assert [job.result() for job in jobs] == [errors, errors]
    assert _snapshot(root) == before
    return errors


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r"], ids=["lf", "crlf", "cr"])
class TestMovedRule:
    @pytest.mark.parametrize("relation", ["equal", "absent"])
    @pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit"])
    def test_refresh_cites_moved_rule(self, tmp_path, capsys, ending, relation, explicit):
        entry = _entry(tmp_path, relation)
        _save(tmp_path, entry)
        raw = b"# note" + ending + ORIGINAL
        (tmp_path / "rules.py").write_bytes(raw)
        line, = _lines(raw, RULE)

        record = _cite(tmp_path, capsys, RULE, line if explicit else None)

        assert record == _file_record(tmp_path, "rules.py", line)
        entry["sides"][1]["records"] = [record]
        _save(tmp_path, entry)
        assert _verify(tmp_path, entry, capsys) == []

    def test_refuses_previous_line(self, tmp_path, capsys, ending):
        entry = _entry(tmp_path, "equal")
        _save(tmp_path, entry)
        old_line = entry["sides"][1]["records"][0]["line"]
        (tmp_path / "rules.py").write_bytes(b"# note" + ending + ORIGINAL)

        assert _cite(tmp_path, capsys, RULE, old_line) is None

    def test_can_pin_a_later_match(self, tmp_path, capsys, ending):
        raw = DECOY + ending + ORIGINAL + ORIGINAL
        (tmp_path / "rules.py").write_bytes(raw)
        first, last = _lines(raw, RULE)

        assert _cite(tmp_path, capsys, RULE) == _file_record(tmp_path, "rules.py", first)
        assert _cite(tmp_path, capsys, RULE, last) == _file_record(tmp_path, "rules.py", last)

    @pytest.mark.parametrize("relation", ["equal", "absent"])
    @pytest.mark.parametrize("embedded", [False, True], ids=["register", "contract"])
    def test_rejects_current_record_for_longer_token(
        self, tmp_path, capsys, ending, relation, embedded,
    ):
        entry = _entry(tmp_path, relation)
        (tmp_path / "rules.py").write_bytes(DECOY + ending + ORIGINAL)
        # Both values are in this file. Pair a genuine citation with the wrong side.
        record = cite_record(tmp_path, kind="file", path="rules.py", value=LONG)
        assert record == _file_record(tmp_path, "rules.py", 1)
        entry["sides"][1]["records"] = [record]
        _save(tmp_path, entry, embedded)

        errors = _verify(tmp_path, entry, capsys)

        assert any("line 1" in e and repr(RULE) in e for e in errors), errors


@pytest.mark.parametrize("relation", ["equal", "absent"])
@pytest.mark.parametrize("edited", [
    pytest.param(b"# note\n" + ORIGINAL, id="moved"),
    pytest.param(ORIGINAL + b"# end\n", id="same-line"),
    pytest.param(ORIGINAL.replace(b"\n", b"\r\n"), id="line-ending-only"),
])
def test_stale_until_original_bytes_return(tmp_path, capsys, relation, edited):
    entry = _entry(tmp_path, relation)
    _save(tmp_path, entry)
    source = tmp_path / "rules.py"
    source.write_bytes(edited)
    errors = _verify(tmp_path, entry, capsys)
    assert any("STALE" in e for e in errors), errors

    source.write_bytes(ORIGINAL)
    assert _verify(tmp_path, entry, capsys) == []


@pytest.mark.parametrize("raw", [
    pytest.param(COLOR + ORIGINAL, id="before"),
    pytest.param(b'RULE = "shade.rule"  # "amber"\n', id="on-line"),
    pytest.param(ORIGINAL + COLOR, id="after"),
])
def test_denial_excludes_subject_from_whole_file(tmp_path, capsys, raw):
    entry = _entry(tmp_path, "absent")
    (tmp_path / "rules.py").write_bytes(raw)
    record = cite_record(tmp_path, kind="file", path="rules.py", value=RULE)
    entry["sides"][1]["records"] = [record]
    _save(tmp_path, entry)

    errors = _verify(tmp_path, entry, capsys)

    assert any("isolation violated" in e and SUBJECT in e for e in errors), errors


def test_missing_source_invalidates_saved_record(tmp_path, capsys):
    entry = _entry(tmp_path, "equal")
    _save(tmp_path, entry)
    (tmp_path / "rules.py").unlink()

    errors = _verify(tmp_path, entry, capsys)

    assert any("does not exist" in e for e in errors), errors


@pytest.mark.parametrize("raw, line", [
    pytest.param(ORIGINAL, 0, id="zero"),
    pytest.param(ORIGINAL, 99, id="past-end"),
    pytest.param(DECOY + b"\n" + ORIGINAL, 1, id="longer-token"),
    pytest.param(b'RULE = "shade.rule-old"\n', None, id="renamed"),
    pytest.param(b'RULE = "shade.', None, id="interrupted"),
    pytest.param(None, None, id="missing"),
])
def test_cite_refusal_leaves_evidence_alone(tmp_path, monkeypatch, capsys, raw, line):
    _save(tmp_path, _entry(tmp_path, "equal"))
    source = tmp_path / "rules.py"
    if raw is None:
        source.unlink()
    else:
        source.write_bytes(raw)
    args = ["pact", "boundary", "cite", "--kind", "file", "--path", source.name, "--value", RULE]
    if line is not None:
        args.extend(["--line", str(line)])
    monkeypatch.setattr("sys.argv", [*args, str(tmp_path)])
    before = _snapshot(tmp_path)

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Refusing to cite" in captured.err
    assert _snapshot(tmp_path) == before


def _edit(action: str, raw: bytes | None) -> bytes | None:
    data = raw or b""
    if action == "insert":
        return b"# note\n" + data
    if action == "drop":
        return b"".join(data.splitlines(keepends=True)[1:])
    if action == "decoy":
        return DECOY + b"\n" + data
    if action == "rename":
        return data.replace(b'"shade.rule"', b'"shade.rule-old"')
    if action in {"copy", "tail", "subject"}:
        if data and not data.endswith((b"\n", b"\r")):
            data += b"\n"
        return data + {"copy": ORIGINAL, "tail": b"# end\n", "subject": COLOR}[action]
    if action == "crlf":
        return b"".join(row + b"\r\n" for row in data.splitlines())
    if action == "cr":
        return b"# note\r" + data
    if action == "interrupt":
        return b'RULE = "shade.'
    if action == "remove":
        return None
    if action == "restore":
        return ORIGINAL
    return raw


@pytest.mark.parametrize("seed", range(10))
def test_seeded_citation_moves(tmp_path: Path, capsys, seed: int):
    actions = random.Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
    relation = "absent" if seed % 2 else "equal"
    embedded = seed % 4 >= 2
    entry = _entry(tmp_path, relation)
    saved = entry["sides"][1]["records"][0]
    _save(tmp_path, entry, embedded)
    source = tmp_path / "rules.py"
    raw: bytes | None = ORIGINAL
    differences = []
    for step, action in enumerate(["setup", *actions]):
        updated = _edit(action, raw)
        if updated != raw:
            raw = updated
            if raw is None:
                source.unlink()
            else:
                source.write_bytes(raw)

        matches = _lines(raw, RULE)
        requests: list[tuple[str, int | None]] = [(RULE, None)]
        if action == "pin":
            requests.append((RULE, matches[-1] if matches else 99))
        elif action == "retry":
            requests.append((RULE, saved["line"]))
        elif action == "wrong":
            requests.append((RULE, 0 if len(matches) % 2 else 99))
        elif action == "mix":
            requests.append((LONG, None))

        for value, number in requests:
            hits = _lines(raw, value)
            line = number if number is not None else (hits[0] if hits else None)
            wanted = None
            if line is not None and line in hits:
                wanted = _file_record(tmp_path, source.name, line)
            record = _cite(tmp_path, capsys, value, number)
            if record != wanted:
                differences.append((step, action, value, number, wanted, record))

        # Only the final request is the user's choice. A refusal keeps the old record.
        if action in {"refresh", "pin", "retry", "wrong", "mix"} and record is not None:
            saved = record
            entry["sides"][1]["records"] = [saved]
            _save(tmp_path, entry, embedded)

        reason = ""
        if raw is None:
            reason = "does not exist"
        elif saved["sha256"] != hashlib.sha256(raw).hexdigest():
            reason = "STALE"
        elif relation == "absent" and _lines(raw, SUBJECT):
            reason = "isolation violated"
        elif saved["line"] not in matches:
            reason = f"line {saved['line']}"

        errors = _verify(tmp_path, entry, capsys, action)
        if bool(errors) != bool(reason) or (reason and not any(reason in e for e in errors)):
            differences.append((step, action, saved, matches, reason, errors))

    # Finish the sequence even when an early edit exposes a bad citation.
    assert not differences, (seed, differences[:1])
