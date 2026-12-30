"""Offline interview approval traces against persisted temporary projects."""

import argparse
import json
import os
import random
import signal
import time
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import pytest

from pact.cli import cmd_answer, cmd_approve, cmd_status
from pact.daemon import send_signal
from pact.project import ProjectManager
from pact.schemas import AnswerSource, AuditedAnswer, InterviewResult, RunState

ODDS = {
    "partial": 15, "missing": 5, "fresh": 10, "save": 8, "audited": 8,
    "duplicate": 6, "revise": 4, "approve": 12, "accept": 8, "type": 7,
    "interrupt": 6, "overlap": 6, "repeat": 5,
}
INK = "Ink?"
DEFAULTS = {
    INK: "blue",
    "Ink color?": "blue",
    "Page size?": "large page size",
    "Binding? [default: sewn]": "sewn",
    "Finish?": "Accepted as stated",
}


@pytest.fixture(autouse=True)
def offline():
    with patch("pact.daemon.send_signal", return_value=False), patch(
        "pact.daemon.check_daemon_health", return_value={"alive": False, "fifo_exists": False},
    ):
        yield


def start(path, kind):
    project = ProjectManager(path)
    project.save_state(RunState(id="sample", project_dir=str(path)))
    if kind == "missing":
        return project
    draft = InterviewResult(questions=[INK], assumptions=["blue"])
    if kind == "partial":
        draft.questions += ["Page size?", "Binding? [default: sewn]", "Finish?"]
        draft.assumptions.append("large page size")
        draft.user_answers[INK] = "dark green"
    if kind == "duplicate":
        draft.questions.append(INK)
    if kind == "audited":
        draft.user_answers[INK] = "blue"
        draft.audited_answers.append(AuditedAnswer(
            question_id="q_000", answer="blue", source=AnswerSource.CLI_APPROVE,
            confidence=0.5, timestamp="2026-01-01T00:00:00Z",
        ))
    project.save_interview(draft)
    assert project.load_interview() == draft
    return project


def contents(project):
    path = project.interview_path
    return path.read_bytes() if path.exists() else None


def check_status(project):
    before = contents(project), project.state_path.read_bytes()
    draft = project.load_interview()
    args = argparse.Namespace(project_dir=str(project.project_dir), component_id=None)
    with redirect_stdout(StringIO()) as output:
        cmd_status(args)
    lines = output.getvalue().splitlines()
    args.json_output = True
    with redirect_stdout(StringIO()) as output:
        cmd_status(args)
    raw = output.getvalue()
    summary = json.loads(raw)["interview"]
    assert before == (contents(project), project.state_path.read_bytes())
    if draft is None:
        assert summary is None and not any(line.startswith("Interview:") for line in lines)
        return

    questions = draft.questions
    answers = draft.user_answers
    n = sum(q in answers for q in questions)
    assert summary == {"questions": len(questions), "answered": n, "approved": draft.approved}
    assert all(value not in raw for value in [*questions, *answers, *answers.values()])
    rows = [
        f'  [answered] "{q}" -> "{answers[q]}"' if q in answers else f'  [pending]  "{q}"'
        for q in questions
    ]
    assert [line for line in lines if line.startswith(("  [answered]", "  [pending]"))] == rows
    flag = "approved" if draft.approved else "not approved"
    expected = f"Interview: {len(rows)} questions, {n} answered ({len(rows) - n} pending) — {flag}"
    assert [line for line in lines if line.startswith("Interview:")] == [expected]


def approve(project, mode):
    draft = project.load_interview()
    before = contents(project)
    args = argparse.Namespace(
        project_dir=str(project.project_dir), interactive=mode not in ("approve", "missing"),
    )
    gaps = [] if not draft else list(dict.fromkeys(
        q for q in draft.questions if q not in draft.user_answers
    ))
    prompts = []
    committed = {}

    def reply(prompt):
        q = gaps[len(prompts)]
        assert f"Q: {q}\n" in prompt
        prompts.append(q)
        if mode == "interrupt" and len(prompts) == min(2, len(gaps)):
            raise EOFError
        if mode == "overlap" and len(prompts) == 1:
            # Finish a second real approval while the first command waits for input.
            approve(project, "type")
            committed.update(project.load_interview().user_answers)
        return "  amber  " if mode in ("type", "interrupt") else ""

    with patch("builtins.input", reply), redirect_stdout(StringIO()) as output:
        if mode == "interrupt" and gaps and not draft.approved:
            with pytest.raises(EOFError):
                cmd_approve(args)
            assert prompts == gaps[:2]
            assert contents(project) == before
            return
        cmd_approve(args)

    if not draft or draft.approved:
        assert not prompts and contents(project) == before
        return
    saved = project.load_interview()
    assert saved.approved and saved.questions == draft.questions
    assert saved.user_answers.items() >= draft.user_answers.items()
    if committed:
        assert saved.user_answers == committed
        return

    assert prompts == (gaps if args.interactive else [])
    expected = dict(draft.user_answers)
    for q in gaps:
        expected[q] = "amber" if mode == "type" else DEFAULTS[q]
    assert saved.user_answers == expected
    rows = [line for line in output.getvalue().splitlines() if line.startswith("  Q:")]
    assert len(rows) == len(saved.audited_answers) == len(draft.questions)
    for q, audit, row in zip(draft.questions, saved.audited_answers, rows, strict=True):
        assert audit.answer == expected[q] and row.endswith(f'"{audit.answer}"')
        if draft.audited_answers or (q in gaps and mode != "type"):
            assert audit.source == AnswerSource.CLI_APPROVE
            assert "[auto," in row
            if q == INK:
                assert audit.confidence == 0.5
        else:
            assert audit.source == AnswerSource.USER_INTERACTIVE
            assert "[user]" in row


def edit(project, action):
    draft = project.load_interview()
    if not draft or draft.approved:
        return
    if action == "save":
        for q in draft.questions:
            if q not in draft.user_answers:
                draft.user_answers[q] = "violet"
                break
    elif INK in draft.user_answers and draft.questions.count(INK) == 1 and not draft.audited_answers:
        draft.questions[0] = "Ink color?"
    project.save_interview(draft)
    assert project.load_interview() == draft


@pytest.fixture
def deadline():
    def expired(signum, frame):
        pytest.fail("Approval exceeded 30 seconds")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(30)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("overlap", [False, True])
def test_approval_signals_after_answer(tmp_path, deadline, overlap):
    project = start(tmp_path, "fresh")
    state = project.load_state()
    state.pause("Waiting for interview approval")
    project.save_state(state)
    args = argparse.Namespace(project_dir=str(tmp_path), interactive=True)
    fifo = tmp_path / ".pact" / "dispatch"
    os.mkfifo(fifo)

    def answer(prompt):
        with patch("builtins.input", return_value="blue"):
            cmd_answer(args)
        return ""

    with os.fdopen(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK), "rb") as reader:
        if not overlap:
            answer(None)
        with patch("pact.daemon.send_signal", send_signal), patch("builtins.input", answer):
            cmd_approve(args)
        saved = project.load_interview()
        assert saved.approved and saved.user_answers == {INK: "blue"}
        assert reader.read() == b"approved\n"


def test_answer_committed_before_approval_write(tmp_path, deadline):
    project = start(tmp_path, "fresh")
    args = argparse.Namespace(project_dir=str(tmp_path), interactive=False)
    save = ProjectManager.save_interview

    def interleave(manager, draft, **kwargs):
        if draft.user_answers[INK] == "blue":
            with patch("builtins.input", return_value="amber"):
                cmd_answer(args)
        return save(manager, draft, **kwargs)

    with patch.object(ProjectManager, "save_interview", interleave):
        cmd_approve(args)
    assert project.load_interview().user_answers == {INK: "amber"}


def test_answer_cannot_replace_approval_during_prompt(tmp_path, deadline):
    project = start(tmp_path, "fresh")
    args = argparse.Namespace(project_dir=str(tmp_path), interactive=False)

    def approve_first(prompt):
        cmd_approve(args)
        return "amber"

    with patch("builtins.input", approve_first), pytest.raises(SystemExit) as error:
        cmd_answer(args)
    assert error.value.code != 0
    assert project.load_interview().user_answers == {INK: "blue"}


def test_changed_draft_reports_conflict(tmp_path, deadline):
    project = start(tmp_path, "fresh")
    draft = project.load_interview()
    draft.questions.append("Finish?")

    def revise(prompt):
        project.save_interview(draft)
        return ""

    with patch("builtins.input", revise), pytest.raises(SystemExit) as error:
        cmd_approve(argparse.Namespace(project_dir=str(tmp_path), interactive=True))
    assert error.value.code != 0
    assert project.load_interview() == draft


@pytest.mark.parametrize("second", [INK, "Finish?"])
def test_preserve_row_sources_with_equal_answers(tmp_path, second):
    project = start(tmp_path, "audited")
    draft = project.load_interview()
    draft.questions.append(second)
    draft.user_answers[second] = "blue"
    draft.audited_answers.append(AuditedAnswer(
        question_id="q_001", answer="blue", source=AnswerSource.USER_INTERACTIVE,
        confidence=1.0,
    ))
    project.save_interview(draft)
    draft = project.load_interview()
    expected = [(AnswerSource.CLI_APPROVE, 0.5), (AnswerSource.USER_INTERACTIVE, 1.0)]
    if second != INK:
        draft.questions.reverse()
        expected.reverse()
        project.save_interview(draft)

    cmd_approve(argparse.Namespace(project_dir=str(tmp_path), interactive=False))
    audits = project.load_interview().audited_answers
    assert [(a.source, a.confidence) for a in audits] == expected
    assert [a.question_id for a in audits] == ["q_000", "q_001"]


@pytest.mark.parametrize("insert_finish", [False, True])
@pytest.mark.parametrize("automatic_first", [True, False])
def test_repeated_row_sources_after_revision(tmp_path, insert_finish, automatic_first):
    project = start(tmp_path, "duplicate")
    draft = project.load_interview()
    draft.user_answers[INK] = "blue"
    expected = [(AnswerSource.CLI_APPROVE, 0.5), (AnswerSource.USER_INTERACTIVE, 1.0)]
    if not automatic_first:
        expected.reverse()
    for i, (source, confidence) in enumerate(expected):
        draft.audited_answers.append(AuditedAnswer(
            question_id=f"q_{i:03d}", answer="blue", source=source, confidence=confidence,
        ))
    project.save_interview(draft)
    draft = project.load_interview()
    if insert_finish:
        draft.questions.insert(1, "Finish?")
        project.save_interview(draft)

    args = argparse.Namespace(project_dir=str(tmp_path), interactive=False)
    cmd_approve(args)
    before = contents(project)
    cmd_approve(args)
    assert contents(project) == before
    saved = project.load_interview()
    assert saved.approved
    audits = [a for a in saved.audited_answers if a.question_text == INK]
    assert [a.question_id for a in audits] == ["q_000", "q_002" if insert_finish else "q_001"]
    assert [(a.source, a.confidence) for a in audits] == expected


def test_overlap_preserves_answer_committed_during_prompt(tmp_path, deadline):
    project = start(tmp_path, "fresh")
    approve(project, "overlap")
    assert project.load_interview().user_answers == {INK: "amber"}


def test_recorded_default_stays_automatic(tmp_path):
    approve(start(tmp_path, "audited"), "approve")


def test_repeated_default_stays_automatic(tmp_path):
    approve(start(tmp_path, "duplicate"), "approve")


def test_status_counts_repeated_rows(tmp_path):
    project = start(tmp_path, "duplicate")
    edit(project, "save")
    check_status(project)


def test_status_ignores_retired_answer(tmp_path):
    project = start(tmp_path, "fresh")
    edit(project, "save")
    edit(project, "revise")
    check_status(project)


@pytest.mark.parametrize("kind", ["fresh", "partial"])
def test_interrupted_approval_leaves_draft_unchanged(tmp_path, kind):
    approve(start(tmp_path, kind), "interrupt")


def test_repeated_approval_preserves_saved_answers(tmp_path):
    project = start(tmp_path, "partial")
    approve(project, "type")
    approve(project, "approve")


def test_missing_interview_stays_missing(tmp_path):
    project = start(tmp_path, "missing")
    approve(project, "missing")
    check_status(project)


def test_seeded_approval_sessions(tmp_path, deadline):
    started = time.monotonic()
    failures = []
    for seed in range(1, 11):
        root = tmp_path / str(seed)
        project = start(root / "0", "fresh")
        rng = random.Random(seed)
        actions = rng.choices(list(ODDS), weights=list(ODDS.values()), k=50)
        for step, action in enumerate(actions, 1):
            try:
                if action in ("fresh", "partial", "audited", "duplicate", "missing"):
                    project = start(root / str(step), action)
                    if action == "missing":
                        approve(project, action)
                elif action in ("save", "revise"):
                    edit(project, action)
                elif action == "repeat":
                    approve(project, "approve")
                    approve(project, "approve")
                else:
                    approve(project, action)
            except AssertionError as error:
                failures.append(f"seed {seed}, step {step}, {action}: {error}")
            try:
                check_status(project)
            except AssertionError as error:
                failures.append(f"seed {seed}, step {step}, status after {action}: {error}")
    assert time.monotonic() - started < 30
    assert not failures, "\n".join(failures)
