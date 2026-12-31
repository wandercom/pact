"""Offline interview edits, overlapping writers and recorded status."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import multiprocessing as mp
import os
import random
import re
import stat
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from pact import cli
from pact.budget import BudgetTracker
from pact.config import GlobalConfig, ProjectConfig
from pact.daemon import Daemon
from pact.project import InterviewConflict, ProjectManager
from pact.scheduler import Scheduler
from pact.schemas import AnswerSource, AuditedAnswer, InterviewResult
from tests.test_project import tmp_project as tmp_project
from tests.test_status_json import snapshot, write_json


AUTO = AnswerSource.CLI_APPROVE
USER = AnswerSource.USER_INTERACTIVE


def _args(project, **options):
    return argparse.Namespace(project_dir=str(project.project_dir), **options)


def _load(project: ProjectManager) -> InterviewResult:
    interview = project.load_interview()
    assert interview is not None
    return interview


def _audit(index, source):
    return AuditedAnswer(
        question_id=f"q_{index:03d}", answer="blue", source=source,
        confidence=0.5 if source == AUTO else 1.0,
        timestamp=f"2026-01-01T12:00:{index:02d}+00:00",
        matched_assumption="blue" if source == AUTO else None,
    )


def _details(audit):
    return (audit.answer, audit.source, audit.confidence, audit.timestamp, audit.matched_assumption)


def _approve_twice(project, capsys, interactive=False):
    capsys.readouterr()
    cli.cmd_approve(_args(project, interactive=interactive))
    output = capsys.readouterr().out
    committed = project.interview_path.read_bytes()
    original = project.interview_path.stat()
    cli.cmd_approve(_args(project, interactive=interactive))
    assert project.interview_path.read_bytes() == committed
    assert os.path.samestat(original, project.interview_path.stat())

    saved = InterviewResult.model_validate_json(committed)
    assert saved.approved
    rows = sorted(saved.audited_answers, key=lambda audit: audit.question_id)
    expected = []
    for question, audit in zip(saved.questions, rows, strict=True):
        assert saved.user_answers[question] == audit.answer
        label = "user" if audit.source == USER else f"auto, {audit.confidence:.1f}"
        expected.append(f'Q: "{question}" -> [{label}] "{audit.answer}"')
    assert [line.strip() for line in output.splitlines() if "-> [" in line] == expected
    return saved, rows


@pytest.mark.parametrize("legacy", [False, True], ids=["saved", "legacy"])
@pytest.mark.parametrize("sources", [(AUTO, USER), (USER, AUTO)], ids=["auto-first", "auto-last"])
@pytest.mark.parametrize("edit", [
    "remove_first", "remove_last", "insert_between", "insert_then_remove", "swap",
])
def test_audits_follow_surviving_questions(tmp_project, capsys, edit, sources, legacy):
    pm = tmp_project
    questions = {
        "remove_first": ["Ink?", "Finish?", "Ink?"],
        "remove_last": ["Ink?", "Finish?", "Ink?"],
        "insert_between": ["Ink?", "Ink?"],
        "insert_then_remove": ["Ink?", "Ink?"],
        "swap": ["Ink?", "Paper?"],
    }[edit]
    answers = {"Ink?": "blue"}
    if edit == "swap":
        answers["Paper?"] = "blue"
    first = _audit(0, sources[0])
    last = _audit(len(questions) - 1, sources[1])
    original = [_details(first), _details(last)]
    if legacy:
        # Only the fields present before occurrence identities were added.
        fields = {
            "question_id", "answer", "source", "confidence", "timestamp", "matched_assumption",
        }
        write_json(pm.interview_path, {
            "questions": questions, "user_answers": answers, "approved": False,
            "audited_answers": [a.model_dump(mode="json", include=fields) for a in (first, last)],
        })
    else:
        pm.save_interview(InterviewResult(
            questions=questions, user_answers=answers, audited_answers=[first, last],
        ))

    draft = _load(pm)
    if edit == "insert_then_remove":
        draft.questions.insert(1, "Finish?")
        pm.save_interview(draft)
        draft = _load(pm)
    if edit in ("remove_first", "insert_then_remove"):
        draft.questions.pop(0)
        expected = ["Finish?", "Ink?"]
        survivors = {1: original[1]}
    elif edit == "remove_last":
        draft.questions.pop()
        expected = ["Ink?", "Finish?"]
        survivors = {0: original[0]}
    elif edit == "insert_between":
        draft.questions.insert(1, "Finish?")
        expected = ["Ink?", "Finish?", "Ink?"]
        survivors = {0: original[0], 2: original[1]}
    else:
        draft.questions.reverse()
        expected = ["Paper?", "Ink?"]
        survivors = {0: original[1], 1: original[0]}
    pm.save_interview(draft)

    saved, rows = _approve_twice(pm, capsys)
    assert saved.questions == expected
    assert [a.question_id for a in rows] == [f"q_{i:03d}" for i in range(len(expected))]
    for index, details in survivors.items():
        assert _details(rows[index]) == details


def _edit_serialized_questions(pm, before, remove, history):
    # The editor only sees JSON strings, never the in-memory question IDs.
    write_json(pm.interview_path, {
        "questions": before, "user_answers": {"Ink?": "blue"},
        "audited_answers": [
            audit.model_dump(mode="json", exclude={"row_id"})
            for audit in (_audit(0, USER), _audit(len(before) - 1, AUTO))
        ],
    })
    if history == "saved":
        pm.save_interview(_load(pm))
    edited = json.loads(pm.interview_path.read_bytes())
    edited["questions"].pop(remove)
    if history == "legacy":
        # Apply a plain list to the original pre-migration draft.
        draft = _load(pm)
        draft.questions = edited["questions"]
        pm.save_interview(draft)
    else:
        # Edit the file before Pact gets to read the revised questions.
        write_json(pm.interview_path, edited)


@pytest.mark.parametrize("history", ["saved", "legacy"])
@pytest.mark.parametrize("remove_first", [True, False])
def test_serialized_edit_uses_unchanged_anchor(tmp_project, capsys, remove_first, history):
    before = ["Ink?", "Finish?", "Ink?"]
    after = before[1:] if remove_first else before[:-1]
    _edit_serialized_questions(tmp_project, before, 0 if remove_first else -1, history)
    saved, rows = _approve_twice(tmp_project, capsys)
    assert saved.questions == after
    survivor = _audit(2, AUTO) if remove_first else _audit(0, USER)
    assert _details(rows[after.index("Ink?")]) == _details(survivor)


@pytest.mark.parametrize("history", ["saved", "legacy", "before_first_load"])
def test_serialized_edit_does_not_guess_between_identical_rows(tmp_project, capsys, history):
    pm = tmp_project
    _edit_serialized_questions(pm, ["Ink?", "Ink?"], 0, history)
    # The ambiguity must survive another save as well as direct approval.
    draft = _load(pm)
    draft.questions.append("Finish?")
    pm.save_interview(draft)
    cli.cmd_approve(_args(pm))
    output = capsys.readouterr().out
    saved = _load(pm)
    assert saved.approved
    assert saved.user_answers["Ink?"] == "blue"
    audit = saved.audited_answers[0]
    assert audit.question_id == "q_000"
    assert audit.source.value == "unknown"
    assert audit.confidence == 0.0
    assert audit.timestamp not in (_audit(0, USER).timestamp, _audit(1, AUTO).timestamp)
    assert 'Q: "Ink?" -> [unknown] "blue"' in output
    committed = pm.interview_path.read_bytes()
    cli.cmd_approve(_args(pm))
    assert pm.interview_path.read_bytes() == committed


@pytest.mark.parametrize("edit", ["append", "prepend", "extend_from_reload"])
def test_copying_a_question_keeps_the_original_audit(tmp_project, edit):
    pm = tmp_project
    pm.save_interview(InterviewResult(
        questions=["Ink?"], user_answers={"Ink?": "blue"}, audited_answers=[_audit(0, AUTO)],
    ))
    draft = _load(pm)
    original_id = draft.question_rows[0].id
    if edit == "prepend":
        draft.questions.insert(0, draft.questions[0])
    elif edit == "extend_from_reload":
        draft.questions.extend(_load(pm).questions)
    else:
        draft.questions.append(draft.questions[0])
    pm.save_interview(draft)
    saved = _load(pm)
    assert saved.questions == ["Ink?", "Ink?"]
    original = 1 if edit == "prepend" else 0
    assert saved.question_rows[original].id == original_id
    assert saved.question_rows[1 - original].id != original_id
    assert len(saved.audited_answers) == 1
    audit = saved.audited_answers[0]
    assert audit.row_id == original_id
    assert audit.question_id == f"q_{original:03d}"
    assert _details(audit) == _details(_audit(0, AUTO))


@pytest.mark.parametrize("microsecond", [0, 1], ids=["same-instant", "one-microsecond-later"])
@pytest.mark.parametrize("edit", [
    "replace_question", "replace_answer", "remove_then_restore", "retain_answer_key",
])
def test_obsolete_audit_is_not_reused(tmp_project, capsys, edit, microsecond):
    pm = tmp_project
    original = _audit(0, AUTO)
    pm.save_interview(InterviewResult(
        questions=["Ink?"], user_answers={"Ink?": "blue"}, audited_answers=[original],
    ))
    draft = _load(pm)
    assert [_details(a) for a in draft.audited_answers] == [_details(original)]
    original_id = draft.question_rows[0].id
    if edit == "replace_question":
        draft.questions[0] = "Paper?"
        draft.user_answers = {"Paper?": "blue"}
    elif edit == "replace_answer":
        draft.user_answers["Ink?"] = "amber"
    else:
        draft.questions.clear()
        if edit == "remove_then_restore":
            draft.user_answers.clear()
        pm.save_interview(draft)
        draft = _load(pm)
        draft.questions.append("Ink?")
        if edit == "remove_then_restore":
            draft.user_answers["Ink?"] = "blue"
        assert draft.user_answers == {"Ink?": "blue"}
    expected = dict(draft.user_answers)
    pm.save_interview(draft)
    # Check the stored draft before loading can filter out an obsolete audit.
    assert json.loads(pm.interview_path.read_bytes()).get("audited_answers", []) == []

    # A new audit can share the previous one's timestamp.
    approved_at = datetime.fromisoformat(original.timestamp).replace(microsecond=microsecond)
    with patch.object(cli, "datetime") as clock:
        clock.now.return_value = approved_at
        saved, rows = _approve_twice(pm, capsys)
    assert saved.user_answers == expected
    assert [(a.source, a.confidence) for a in rows] == [(USER, 1.0)]
    assert rows[0].row_id == saved.question_rows[0].id
    if edit == "replace_answer":
        assert rows[0].row_id == original_id
    else:
        assert rows[0].row_id != original_id
    assert rows[0].timestamp == approved_at.isoformat()
    assert rows[0].matched_assumption is None


@pytest.mark.parametrize("interactive", [False, True])
def test_reused_default_is_automatic_for_both_rows(tmp_project, capsys, interactive):
    tmp_project.save_interview(InterviewResult(questions=["Ink?", "Ink?"], assumptions=["blue"]))
    with patch("builtins.input", return_value=""):
        saved, rows = _approve_twice(tmp_project, capsys, interactive)
    assert saved.questions == ["Ink?", "Ink?"]
    assert saved.user_answers == {"Ink?": "blue"}
    assert [(a.question_id, a.source, a.confidence) for a in rows] == [
        ("q_000", AUTO, 0.5), ("q_001", AUTO, 0.5),
    ]


@pytest.mark.parametrize("question_id", ["q_000", "q1"])
def test_saved_automatic_answer_keeps_provenance(tmp_project, capsys, question_id):
    audit = _audit(0, AUTO)
    audit.question_id = question_id
    tmp_project.save_interview(InterviewResult(
        questions=["Ink?"], user_answers={"Ink?": "blue"}, audited_answers=[audit],
    ))
    _, rows = _approve_twice(tmp_project, capsys)
    assert [_details(a) for a in rows] == [_details(_audit(0, AUTO))]
    assert rows[0].question_id in ("q_000", question_id)


def _draft():
    return InterviewResult(questions=["Ink?"], assumptions=["blue"])


@pytest.fixture
def paused(tmp_project):
    state = tmp_project.create_run()
    state.pause("Interview questions pending — waiting for user answers")
    tmp_project.save_state(state)
    tmp_project.save_interview(_draft())
    return tmp_project


@pytest.fixture
def dispatch(paused):
    path = paused.project_dir / ".pact" / "dispatch"
    os.mkfifo(path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb", buffering=0) as reader:
        yield reader


def _reported(capsys, command):
    """A command can print a diagnostic or supply it as the CLI exit message."""
    message = ""
    try:
        command()
    except SystemExit as exc:
        message = str(exc.code)
    output = capsys.readouterr()
    return output.out + output.err + message


def _assert_conflict(output):
    diagnostic = (
        r"\b(conflict|stale|chang|newer|modifi|updated|concurrent|already approved|"
        r"edited|out of date|superseded|no longer current)"
    )
    assert re.search(diagnostic, output, re.I), output
    assert "Interview complete" not in output
    assert "Interview approved." not in output
    assert "-> [" not in output


def _nonblocking(flock):
    # Nested writers must be free to run inside an input callback.
    def acquire(fd, operation):
        if operation & (fcntl.LOCK_EX | fcntl.LOCK_SH):
            operation |= fcntl.LOCK_NB
        return flock(fd, operation)

    return acquire


@contextmanager
def _during_prompt(callback):
    with (
        patch("builtins.input", callback),
        patch.object(fcntl, "flock", _nonblocking(fcntl.flock)),
    ):
        yield


def test_retry_notifies_waiting_daemon_without_rewriting(paused, dispatch):
    cli.cmd_approve(_args(paused, interactive=False))
    assert dispatch.read() == b"approved\n"
    winner = paused.interview_path.read_bytes()
    cli.cmd_approve(_args(paused, interactive=True))
    assert paused.interview_path.read_bytes() == winner
    assert dispatch.read() == b"approved\n"


@pytest.mark.parametrize("typed", ["amber", "blue"])
def test_stale_approval_signals_for_winning_answer(paused, dispatch, capsys, typed):
    winner = None
    original = None

    def answer_during_prompt(prompt):
        nonlocal winner, original
        assert "Ink?" in prompt and "blue" in prompt
        with patch("builtins.input", return_value=typed):
            cli.cmd_answer(_args(paused))
        winner = paused.interview_path.read_bytes()
        original = paused.interview_path.stat()
        assert json.loads(winner)["approved"] is True
        assert json.loads(winner)["user_answers"] == {"Ink?": typed}
        assert not dispatch.read()
        capsys.readouterr()
        return ""

    with _during_prompt(answer_during_prompt):
        cli.cmd_approve(_args(paused, interactive=True))
    assert paused.interview_path.read_bytes() == winner
    assert original is not None and os.path.samestat(original, paused.interview_path.stat())
    assert dispatch.read() == b"approved\n"
    assert "-> [auto" not in capsys.readouterr().out


@pytest.mark.parametrize("approved", [True, False], ids=["automatic-approval", "pending-edit"])
def test_stale_answer_reports_conflict(paused, capsys, approved):
    winner = None

    def commit_during_prompt(prompt):
        nonlocal winner
        assert "Ink?" in prompt
        if approved:
            cli.cmd_approve(_args(paused, interactive=False))
        else:
            draft = _load(paused)
            draft.user_answers["Ink?"] = "blue"
            draft.questions.append("Finish?")
            paused.save_interview(draft)
        winner = paused.interview_path.read_bytes()
        assert json.loads(winner)["approved"] is approved
        assert json.loads(winner)["user_answers"] == {"Ink?": "blue"}
        capsys.readouterr()
        return "amber"

    with _during_prompt(commit_during_prompt):
        output = _reported(capsys, lambda: cli.cmd_answer(_args(paused)))
    assert paused.interview_path.read_bytes() == winner
    _assert_conflict(output)
    if not approved:
        assert "already approved" not in output.lower()


@pytest.mark.parametrize("edit", ["insert", "change_default", "save_answer"])
def test_stale_approval_does_not_signal_for_pending_revision(paused, dispatch, capsys, edit):
    winner = None

    def revise_during_prompt(prompt):
        nonlocal winner
        assert "Ink?" in prompt
        draft = _load(paused)
        if edit == "insert":
            draft.questions.insert(0, "Finish?")
        elif edit == "change_default":
            draft.assumptions = ["amber"]
        else:
            draft.user_answers["Ink?"] = "amber"
        paused.save_interview(draft)
        winner = paused.interview_path.read_bytes()
        return ""

    with _during_prompt(revise_during_prompt):
        output = _reported(capsys, lambda: cli.cmd_approve(_args(paused, interactive=True)))
    assert not dispatch.read()
    assert paused.interview_path.read_bytes() == winner
    saved = _load(paused)
    assert not saved.approved
    if edit == "insert":
        assert saved.questions == ["Finish?", "Ink?"]
    elif edit == "change_default":
        assert saved.questions == ["Ink?"]
        assert saved.assumptions == ["amber"]
    else:
        assert saved.questions == ["Ink?"]
    assert saved.user_answers == ({"Ink?": "amber"} if edit == "save_answer" else {})
    _assert_conflict(output)
    assert "already approved" not in output.lower()


@pytest.mark.parametrize("command", [cli.cmd_approve, cli.cmd_answer])
@pytest.mark.parametrize("interruption", [KeyboardInterrupt, EOFError])
def test_interrupted_second_prompt(paused, dispatch, capsys, command, interruption):
    draft = _load(paused)
    draft.questions.append("Finish?")
    paused.save_interview(draft)
    before = paused.interview_path.read_bytes()
    args = _args(paused, interactive=True) if command is cli.cmd_approve else _args(paused)
    with patch("builtins.input", side_effect=["amber", interruption]) as prompt:
        try:
            command(args)
        except (interruption, SystemExit):
            pass
    assert prompt.call_count == 2
    assert paused.interview_path.read_bytes() == before
    assert not dispatch.read()
    output = capsys.readouterr().out
    assert "Interview complete" not in output
    assert "Interview approved." not in output


def test_open_reader_keeps_original_document_during_save(tmp_project):
    pm = tmp_project
    pm.save_interview(_draft())
    before = pm.interview_path.read_bytes()
    draft = _load(pm)
    draft.user_answers["Ink?"] = "amber"
    with pm.interview_path.open("rb") as reader:
        pm.save_interview(draft)
        assert reader.read() == before
    assert json.loads(pm.interview_path.read_bytes())["user_answers"] == {"Ink?": "amber"}


def test_deserialized_legacy_draft_cannot_replace_a_winner(tmp_project):
    pm = tmp_project
    write_json(pm.interview_path, {"questions": ["Ink?"], "assumptions": ["blue"]})
    stale = InterviewResult.model_validate_json(pm.interview_path.read_bytes())
    winner = _commit_amber(pm, approved=True)
    stale.user_answers["Ink?"] = "blue"
    stale.approved = True
    with pytest.raises(InterviewConflict):
        pm.save_interview(stale)
    assert pm.interview_path.read_bytes() == winner


def test_interview_replacement_preserves_shared_file_mode(tmp_project):
    pm = tmp_project
    pm.save_interview(_draft())
    pm.interview_path.chmod(0o664)
    draft = _load(pm)
    draft.user_answers["Ink?"] = "amber"
    pm.save_interview(draft)
    assert stat.S_IMODE(pm.interview_path.stat().st_mode) == 0o664
    assert _load(pm).user_answers == {"Ink?": "amber"}


def test_interrupted_replacement_leaves_draft_retryable(tmp_project):
    pm = tmp_project
    pm.save_interview(_draft())
    before = snapshot(pm.project_dir)
    draft = _load(pm)
    draft.user_answers["Ink?"] = "amber"
    with patch.object(os, "replace", side_effect=OSError("publication failed")):
        with pytest.raises(OSError, match="publication failed"):
            pm.save_interview(draft)
    assert snapshot(pm.project_dir) == before
    pm.save_interview(draft)
    assert _load(pm).user_answers == {"Ink?": "amber"}


def _write_from_code_root(code, audit, pipe):
    pm = ProjectManager(code, audit_dir=audit)
    acquire = _nonblocking(fcntl.flock)
    locked = False

    def observe(fd, operation):
        nonlocal locked
        acquire(fd, operation)
        if operation & fcntl.LOCK_EX:
            locked = True
        elif operation & fcntl.LOCK_UN:
            locked = False

    def pause_at_publish(rename):
        def publish(src, dst, **kwargs):
            if locked and Path(dst).name == pm.interview_path.name:
                pipe.send(None)
                pipe.recv()
            return rename(src, dst, **kwargs)

        return publish

    with pipe, patch.object(fcntl, "flock", observe):
        draft = _load(pm)
        draft.user_answers["Ink?"] = "amber"
        draft.approved = True
        with (
            patch.object(os, "replace", pause_at_publish(os.replace)),
            patch.object(os, "rename", pause_at_publish(os.rename)),
        ):
            pm.save_interview(draft)
        pipe.send(pm.interview_path.read_bytes())


def test_shared_audit_destination_serializes_approval(tmp_path, capsys):
    code, audit = tmp_path / "code", tmp_path / "audit"
    split = ProjectManager(code, audit_dir=audit)
    split.init()
    split.save_interview(_draft())
    direct = ProjectManager(audit)
    assert direct.interview_path == split.interview_path

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_write_from_code_root, args=(code, audit, child))
    flock = fcntl.flock
    waiting = contended = False
    winner = None

    def start_writer(prompt):
        nonlocal waiting, winner
        assert "Ink?" in prompt and "blue" in prompt
        worker.start()
        child.close()
        winner = parent.recv()
        waiting = winner is None
        return ""

    def finish_writer():
        nonlocal waiting, winner
        if waiting:
            waiting = False
            parent.send("commit")
            winner = parent.recv()

    def probe(fd, operation):
        nonlocal contended
        # Attempt the real lock while the other process is about to replace
        # the file. Only release that writer once we know the outcome.
        if waiting and operation & (fcntl.LOCK_EX | fcntl.LOCK_SH):
            try:
                return flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                contended = True
                finish_writer()
        return flock(fd, operation)

    with parent, child:
        try:
            with patch("builtins.input", start_writer), patch.object(fcntl, "flock", probe):
                cli.cmd_approve(_args(direct, interactive=True))
        finally:
            try:
                finish_writer()
            finally:
                if worker.pid is not None:
                    worker.join()
    assert worker.exitcode == 0
    assert contended, "the approval never waited on the other project's interview lock"
    assert direct.interview_path.read_bytes() == winner
    assert json.loads(winner)["user_answers"] == {"Ink?": "amber"}
    assert json.loads(winner)["approved"] is True
    assert "-> [auto" not in capsys.readouterr().out


def _check_status(pm, capsys, questions, answers, approved):
    before = snapshot(pm.project_dir)
    capsys.readouterr()
    cli.cmd_status(_args(pm, component_id=None, json_output=True))
    raw = capsys.readouterr().out
    assert snapshot(pm.project_dir) == before
    recorded = json.loads(raw)["interview"]
    cli.cmd_status(_args(pm, component_id=None, json_output=False))
    text = capsys.readouterr().out
    assert snapshot(pm.project_dir) == before

    if questions is None:
        assert recorded is None
        assert "Interview:" not in text
        return
    answered = sum(q in answers for q in questions)
    pending = len(questions) - answered
    assert recorded == {"questions": len(questions), "answered": answered, "approved": approved}
    for private in [*questions, *answers, *answers.values()]:
        assert private not in raw
    label = "approved" if approved else "not approved"
    counts = f"{len(questions)} questions, {answered} answered ({pending} pending)"
    assert f"Interview: {counts} — {label}" in text
    rows = [
        " ".join(line.split()) for line in text.splitlines()
        if line.strip().startswith(("[answered]", "[pending]"))
    ]
    assert rows == [
        f'[answered] "{q}" -> "{answers[q]}"' if q in answers else f'[pending] "{q}"'
        for q in questions
    ]


@pytest.mark.parametrize("replace_ink", [False, True])
def test_status_counts_current_occurrences(tmp_project, capsys, replace_ink):
    pm = tmp_project
    pm.save_state(pm.create_run())
    questions = ["Ink?", "Ink?", "Finish?"]
    answers = {"Ink?": "blue"}
    pm.save_interview(InterviewResult(questions=questions, user_answers=answers))
    if replace_ink:
        draft = _load(pm)
        draft.questions[:2] = ["Paper?"]
        pm.save_interview(draft)
        questions = ["Paper?", "Finish?"]
    assert _load(pm).user_answers == answers
    _check_status(pm, capsys, questions, answers, False)


def _commit_amber(pm, approved):
    other = ProjectManager(pm.project_dir)
    newer = other.load_interview() or _draft()
    newer.user_answers["Ink?"] = "amber"
    newer.approved = approved
    if not approved:
        newer.questions.append("Finish?")
    other.save_interview(newer)
    committed = other.interview_path.read_bytes()
    assert json.loads(committed)["user_answers"] == {"Ink?": "amber"}
    assert json.loads(committed)["approved"] is approved
    return committed


def _scheduler(pm):
    return Scheduler(pm, GlobalConfig(), ProjectConfig(), BudgetTracker(), event_bus=AsyncMock())


@pytest.fixture
def generation():
    generate = AsyncMock()
    with (
        patch.object(cli, "load_global_config", GlobalConfig),
        patch("pact.backends.create_backend", return_value=AsyncMock()),
        patch("pact.decomposer.run_interview", generate),
        patch("pact.scheduler.run_interview", generate),
        patch.object(fcntl, "flock", _nonblocking(fcntl.flock)),
    ):
        yield generate


@pytest.mark.parametrize("writer", ["cli", "scheduler"])
def test_generation_saves_current_draft(tmp_project, generation, writer):
    pm = tmp_project
    generation.return_value = _draft()
    pm.save_state(pm.create_run())
    if writer == "cli":
        asyncio.run(cli.cmd_interview(_args(pm)))
    else:
        state = asyncio.run(_scheduler(pm).run_once())
        assert state.phase == "interview"
        assert state.status == "paused"
    saved = _load(pm)
    assert saved.questions == ["Ink?"]
    assert saved.assumptions == ["blue"]
    assert not saved.approved


@pytest.mark.parametrize("writer", ["cli", "scheduler"])
@pytest.mark.parametrize("questions", [["Ink?"], []], ids=["pending", "empty"])
def test_generated_approval_depends_on_final_questions(tmp_project, generation, writer, questions):
    pm = tmp_project
    pm.save_state(pm.create_run())
    generation.return_value = InterviewResult(questions=questions, approved=bool(questions))
    if writer == "cli":
        assert asyncio.run(cli.cmd_interview(_args(pm))) == 0
    else:
        state = asyncio.run(_scheduler(pm).run_once())
        assert state.phase == ("interview" if questions else "shape")
        assert state.status == ("paused" if questions else "active")
    saved = _load(pm)
    assert saved.questions == questions
    assert saved.approved is (not questions)


@pytest.mark.parametrize("writer", ["cli", "scheduler"])
@pytest.mark.parametrize("approved", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_generation_cannot_replace_newer_interview(
    tmp_project, generation, capsys, writer, approved, missing,
):
    pm = tmp_project
    pm.save_state(pm.create_run())
    if not missing:
        pm.save_interview(_draft())
    winner = None

    async def generate(*args, **kwargs):
        nonlocal winner
        winner = _commit_amber(pm, approved)
        return InterviewResult(questions=["Paper?"], processing_register="unpublished")

    generation.side_effect = generate
    if writer == "cli":
        output = _reported(capsys, lambda: asyncio.run(cli.cmd_interview(_args(pm))))
        assert "Paper?" not in output
        assert "ready to decompose" not in output
    else:
        state = asyncio.run(_scheduler(pm).run_once())
        assert state.status != "failed", state.pause_reason
        if not approved:
            assert state.phase == "interview"
            assert state.status == "paused"
            assert pm.load_state().phase == "interview"
            assert not (state.interview_result and state.interview_result.approved)
        assert "unpublished" not in pm.state_path.read_text()
        assert "unpublished" not in json.dumps(pm.load_audit())
    assert winner is not None
    assert pm.interview_path.read_bytes() == winner


def _polling_daemon(pm, attempts=1):
    scheduler = _scheduler(pm)
    return Daemon(
        pm, scheduler, event_bus=scheduler.event_bus,
        poll_integrations=True, poll_interval=0, max_poll_attempts=attempts,
    )


def _poll(pm):
    daemon = _polling_daemon(pm)
    with patch("pact.human.context.check_for_human_response", return_value="blue") as response:
        result = asyncio.run(daemon._poll_integrations_loop())
    response.assert_awaited_once()
    return result


def test_poll_commits_when_draft_is_current(paused):
    assert _poll(paused) == "approved"
    saved = _load(paused)
    assert saved.approved
    assert saved.user_answers == {"Ink?": "blue"}


@pytest.mark.parametrize("replies", [["blue", "blue", "matte"], ["blue", "blue"]])
def test_poll_waits_for_distinct_replies(paused, replies):
    draft = _load(paused)
    draft.questions.append("Finish?")
    paused.save_interview(draft)
    daemon = _polling_daemon(paused, attempts=len(replies))
    with patch("pact.human.context.check_for_human_response", side_effect=replies) as poll:
        result = asyncio.run(daemon._poll_integrations_loop())
    assert poll.await_count == len(replies)
    saved = _load(paused)
    if "matte" in replies:
        assert result == "approved"
        assert saved.approved
        assert saved.user_answers == {"Ink?": "blue", "Finish?": "matte"}
    else:
        assert result is None
        assert not saved.approved
        assert saved.user_answers == {"Ink?": "blue"}


def test_poll_rechecks_version_after_partial_answer(paused):
    draft = _load(paused)
    draft.questions.append("Finish?")
    paused.save_interview(draft)
    daemon = _polling_daemon(paused, attempts=2)
    winner = None

    async def reply(event_bus):
        nonlocal winner
        current = _load(paused)
        if not current.user_answers:
            return "blue"
        assert current.user_answers == {"Ink?": "blue"}
        assert not current.approved
        current.user_answers["Ink?"] = "amber"
        current.questions.append("Paper?")
        paused.save_interview(current)
        winner = paused.interview_path.read_bytes()
        return "matte"

    with patch("pact.human.context.check_for_human_response", reply):
        assert asyncio.run(daemon._poll_integrations_loop()) is None
    assert winner is not None
    assert paused.interview_path.read_bytes() == winner


@pytest.mark.parametrize("phase,reason,signal", [
    ("implement", "Review required", "resume"),
    ("interview", "External dependency unavailable", "resume"),
    ("interview", "Interview questions pending", None),
])
def test_poll_without_interview_resumes_only_general_pauses(tmp_project, phase, reason, signal):
    state = tmp_project.create_run()
    state.phase = phase
    state.pause(reason)
    tmp_project.save_state(state)
    assert _poll(tmp_project) == signal
    assert not tmp_project.interview_path.exists()


@pytest.mark.parametrize("fifo", [None, "shutdown"])
def test_simultaneous_fifo_and_poll_prefer_a_signal(paused, fifo):
    daemon = _polling_daemon(paused)
    replied = asyncio.Event()

    async def read_fifo():
        await replied.wait()
        return fifo

    async def reply(event_bus):
        replied.set()
        return "blue"

    with (
        patch.object(daemon, "_fifo_read_async", read_fifo),
        patch("pact.human.context.check_for_human_response", reply),
    ):
        result = asyncio.run(daemon._wait_for_signal())
    assert _load(paused).approved
    assert result == (fifo or "approved")


@pytest.mark.parametrize("approved", [False, True])
def test_poll_cannot_approve_over_newer_interview(paused, approved):
    pm = paused
    flock = fcntl.flock
    held = set()
    read = started = False
    winner = None

    # Observe the document itself, so a versioned reader may use either
    # bytes or text. If it locks the read, publish as soon as it unlocks.
    def publish_if_ready():
        nonlocal started, winner
        if read and not held and not started:
            started = True
            winner = _commit_amber(pm, approved)

    def after_read(original):
        def observe(path, *args, **kwargs):
            nonlocal read
            data = original(path, *args, **kwargs)
            if path == pm.interview_path and not read:
                read = True
                publish_if_ready()
            return data

        return observe

    def observe_lock(fd, operation):
        flock(fd, operation)
        if operation & (fcntl.LOCK_EX | fcntl.LOCK_SH):
            held.add(fd)
        elif operation & fcntl.LOCK_UN:
            held.discard(fd)
            publish_if_ready()

    with (
        patch.object(Path, "read_text", after_read(Path.read_text)),
        patch.object(Path, "read_bytes", after_read(Path.read_bytes)),
        patch.object(fcntl, "flock", observe_lock),
    ):
        result = _poll(pm)
    assert winner
    assert pm.interview_path.read_bytes() == winner
    if not approved:
        assert result != "approved"
        saved = _load(pm)
        assert not saved.approved
        assert saved.questions == ["Ink?", "Finish?"]


def _overlapping_approvals(pm, typed):
    winner = None

    def accept_old_default(prompt):
        nonlocal winner
        if winner is None:
            with patch("builtins.input", return_value=typed):
                cli.cmd_approve(_args(pm, interactive=True))
            winner = pm.interview_path.read_bytes()
        return ""

    with _during_prompt(accept_old_default):
        cli.cmd_approve(_args(pm, interactive=True))
    assert winner is not None
    return winner


def _check_record(pm, questions, answers, sources, approved):
    if questions is None:
        assert not pm.interview_path.exists()
        assert pm.load_interview() is None
        return
    saved = _load(pm)
    assert saved.questions == questions
    assert saved.user_answers == answers
    assert saved.approved is approved
    assert sorted(
        (a.question_id, a.answer, a.source, a.confidence) for a in saved.audited_answers
    ) == [
        (f"q_{i:03d}", answers[questions[i]], source, 0.5 if source == AUTO else 1.0)
        for i, source in sorted(sources.items())
    ]


@pytest.mark.parametrize("seed", range(10))
def test_approval_user_sequence(tmp_project, capsys, seed):
    rng = random.Random(seed)
    pm = tmp_project
    pm.save_state(pm.create_run())
    questions = None
    answers = {}
    sources = {}
    approved = False
    default = "blue"

    # Every seed starts with a stale approval, duplicate defaults and an
    # audited revision in randomized order, then follows the record's state.
    starts = [
        ["duplicate", "interrupt", "auto", "retry", "missing"],
        ["single", "overlap", "retry", "missing"],
        ["audited", "append", "typed", "missing"],
    ]
    rng.shuffle(starts)
    prefix = [action for group in starts for action in group]
    failures = []
    for step in range(50):
        if step < len(prefix):
            action = prefix[step]
        elif questions is None:
            action = rng.choice(["duplicate", "single", "audited"])
        elif approved:
            action = rng.choice(["retry", "append", "missing"])
        elif len(sources) == len(questions):
            action = rng.choice(["append", "auto"])
        else:
            action = rng.choice(["append", "typed", "auto", "overlap", "interrupt"])

        unchanged = None
        if action == "missing":
            pm.interview_path.unlink(missing_ok=True)
            questions, answers, sources, approved = None, {}, {}, False
            rng.choice([cli.cmd_answer, cli.cmd_approve])(_args(pm))
        elif action in ("duplicate", "single", "audited"):
            questions = ["Ink?"] * (1 if action == "single" else 2)
            default = rng.choice(["blue", "green", "violet"])
            answers, sources, approved = {}, {}, False
            if action == "audited":
                answers = {"Ink?": "blue"}
                sources = dict(enumerate(rng.sample([AUTO, USER], 2)))
            pm.save_interview(InterviewResult(
                questions=list(questions), assumptions=[default], user_answers=dict(answers),
                audited_answers=[_audit(i, source) for i, source in sources.items()],
            ))
        elif action == "append":
            assert questions is not None
            question = f"Finish {step}?"
            draft = _load(pm)
            draft.approved = False
            draft.questions.append(question)
            draft.assumptions = [default] * len(draft.questions)
            pm.save_interview(draft)
            questions.append(question)
            approved = False
        elif action == "interrupt":
            unchanged = pm.interview_path.read_bytes()
            with patch("builtins.input", side_effect=KeyboardInterrupt) as prompt:
                try:
                    cli.cmd_approve(_args(pm, interactive=True))
                except (KeyboardInterrupt, SystemExit):
                    pass
            prompt.assert_called_once()
        elif action == "retry":
            unchanged = pm.interview_path.read_bytes()
            cli.cmd_approve(_args(pm, interactive=rng.choice([True, False])))
        else:
            assert questions is not None
            typed = rng.choice(["amber", "copper", default])
            if action == "overlap":
                unchanged = _overlapping_approvals(pm, typed)
            elif action == "typed":
                with patch("builtins.input", return_value=typed):
                    cli.cmd_approve(_args(pm, interactive=True))
            else:
                cli.cmd_approve(_args(pm, interactive=False))

            # The model tracks origin by row, independently of the shared value.
            for i, question in enumerate(questions):
                if i not in sources:
                    answers[question] = default if action == "auto" else typed
                    sources[i] = AUTO if action == "auto" else USER
            approved = True

        # Finish the trace even when an earlier observation disagrees.
        try:
            _check_record(pm, questions, answers, sources, approved)
        except AssertionError as exc:
            failures.append(f"step {step} ({action}), document: {exc}")
        if unchanged is not None:
            try:
                assert pm.interview_path.read_bytes() == unchanged
            except AssertionError as exc:
                failures.append(f"step {step} ({action}), changed bytes: {exc}")
        try:
            _check_status(pm, capsys, questions, answers, approved)
        except AssertionError as exc:
            failures.append(f"step {step} ({action}), status: {exc}")
    assert not failures, failures[0]
