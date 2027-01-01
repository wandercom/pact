"""Offline polls of a copied monitor with a recording Pact command."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pact.lifecycle import format_run_summary
from pact.schemas import RunState


_RUNNING = "Daemon: running (PID 42424)"
_MISSING = "Daemon: not running"
_STALE = "Daemon: FIFO exists but process not found (stale?)"
_PENDING = "Interview questions pending"
_TIMED_OUT = " [DAEMON TIMED OUT — manual resume required]"
_APPROVED = (
    "Interview approved. Answer summary:\n"
    "No daemon running. Start with: pact daemon <project-dir>"
)

# Bash's kill is a builtin. Intercept it in the monitor itself. A simulated
# sleep lets a background fake daemon finish recording its call before resume.
_SHELL = r"""
kill() { echo "kill ${!#}" >> "$HOME/calls"; }
sleep() { wait; }
pact() { "$PYTHON" -BS "$HOME/pact.py" "$@"; }
"""

_PACT = r"""
import argparse
import json
import sys
from pathlib import Path

root = Path.home()
if sys.argv[1] not in ("log", "components"):
    with (root / "calls").open("a") as calls:
        print(sys.argv[1], file=calls)

parser = argparse.ArgumentParser()
parser.add_argument("command")
parser.add_argument("project_dir")
parser.add_argument("--tail", type=int, default=0)
parser.add_argument("--json", action="store_true")
args = parser.parse_args()
if Path(args.project_dir).resolve() != (root / "project").resolve():
    (root / "unexpected").write_text("Wrong project directory")
poll = int((root / "poll").read_text())
(
    statuses, logs, approval, restart_state, append_after, log_errors, component_state,
    resume_errors, component_pid,
) = json.loads((root / "scenario").read_text())
state_path = root / "project" / ".pact" / "state.json"

if args.command == "status":
    poll += 1
    (root / "poll").write_text(str(poll))
    # Mark the actual status boundary outside the monitor's command substitution.
    with (root / "output").open("a") as output:
        print("=== poll ===", file=output)
    if poll > len(statuses) or args.json:
        (root / "unexpected").write_text("Expected one plain status per poll")
        print("Daemon: not running\n[bad] completed")
    else:
        code, text = statuses[poll - 1]
        print(text)
        # A successful Pact run summary has a corresponding saved RunState.
        lines = text.splitlines()
        if not code and len(lines) > 1 and lines[1].startswith("["):
            run_id, status, *_ = lines[1].split()
            state_path.write_text(json.dumps({
                "id": run_id[1:-1], "status": status, "project_dir": args.project_dir,
            }))
        if not code and logs[poll]:
            print(f"\nAudit trail: {len(logs[poll])} entries")
            for entry in logs[poll][-5:]:
                print(f"  {entry['timestamp'][:19]} {entry['action']} — {entry['detail']}")
        raise SystemExit(code)
elif args.command == "daemon" and restart_state:
    # The replacement finishes before the simulated restart wait returns.
    if isinstance(restart_state, dict):
        state_path.parent.rename(root / "old-state")
        state_path.parent.mkdir()
        restart_state = restart_state["replacement"]
    state_path.write_text(restart_state)
elif args.command == "log":
    if poll in log_errors:
        raise SystemExit(1)
    audit = logs[poll]
    if poll == 1 and (root / "components-shown").exists():
        audit = logs[poll + 1]
    if poll == append_after:
        # An append after this snapshot is visible to any reread and the next poll.
        marker = root / "snapshot-read"
        if marker.exists():
            audit = logs[poll + 1]
        marker.touch()
    if not audit:
        print("No audit entries.")
    elif args.json:
        print(json.dumps(audit[-args.tail:]))
    else:
        for entry in audit[-args.tail:]:
            print(f"{entry['timestamp'][:19]}  {entry['action']:<20s}  {entry['detail']}")
        if not args.tail:
            print(f"\n{len(audit)} entries total")
elif args.command == "components":
    if poll == 1 and component_pid is not None:
        # Another caller can start a daemon while the component tree is printed.
        (state_path.parent / "daemon.pid").write_text(component_pid)
    if poll == 1 and component_state is not None:
        # Publish the next audit snapshot and saved state while printing the tree.
        state_path.write_text(component_state)
        (root / "components-shown").touch()
    print("sprig                  Sprig view               [+] tested       parent   4/4")
elif args.command == "approve":
    code, text = approval[str(poll)] if isinstance(approval, dict) else approval
    print(text)
    raise SystemExit(code)
elif args.command == "resume" and poll in resume_errors:
    print("OSError: transient audit-write error", file=sys.stderr)
    raise SystemExit(1)
"""


def _status(run_id, status, phase, daemon=_RUNNING, *, reason="", health="") -> str:
    state = RunState(
        id=run_id, project_dir="project", status=status, phase=phase,
        pause_reason=reason, health_snapshot={"_overall_status": health},
    )
    return f"{daemon}\n{format_run_summary(state)}"


def _complete(run_id: str) -> str:
    return _status(run_id, "completed", "complete")


def _monitor(
    tmp_path: Path, statuses, entries=(), *, additions=None, approval=(0, _APPROVED),
    stuck_timeout=2**31, exit_code=0, restart_state=None, append_after=None, interval=15,
    log_errors=(), component_state=None, resume_errors=(), component_pid=None, resets=(),
) -> tuple[list[str], list[str]]:
    script = tmp_path / "monitor-pact.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / script.name, script)
    project = tmp_path / "project"
    (project / ".pact").mkdir(parents=True, exist_ok=True)
    (tmp_path / "shell").write_text(_SHELL)
    (tmp_path / "pact.py").write_text(_PACT)
    (tmp_path / "poll").write_text("0")

    # Poll zero is the history available even before the first status call.
    responses = [(0, s) if isinstance(s, str) else s for s in statuses]
    details = list(entries)
    logs = []
    for poll in range(len(responses) + 1):
        if poll in resets:
            details.clear()
        details.extend((additions or {}).get(poll, ()))
        logs.append([
            {"timestamp": f"2025-01-01T12:00:{i:02d}", "action": "daemon_dispatch", "detail": text}
            if isinstance(text, str) else text
            for i, text in enumerate(details, 1)
        ])
    (tmp_path / "scenario").write_text(json.dumps([
        responses, logs, approval, restart_state, append_after, log_errors, component_state,
        resume_errors, component_pid,
    ]))

    output = tmp_path / "output"
    with output.open("a") as stream:
        result = subprocess.run(
            ["bash", str(script), str(project), str(interval)],
            cwd=tmp_path, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            env={
                "HOME": str(tmp_path), "PATH": os.defpath, "PYTHON": sys.executable,
                "BASH_ENV": str(tmp_path / "shell"), "ANTHROPIC_API_KEY": "offline",
                "STUCK_TIMEOUT": str(stuck_timeout),
            },
            timeout=30, check=False,
        )
    text = output.read_text()
    unexpected = tmp_path / "unexpected"
    assert not unexpected.exists(), unexpected.read_text()
    assert result.returncode == exit_code, text
    assert "entries total" not in text
    calls = (tmp_path / "calls").read_text().splitlines()
    startup, *polls = text.split("=== poll ===\n")
    assert polls, text
    polls[0] = startup + polls[0]
    return calls, polls


def test_fern_completed_without_daemon_prints_summary_only(tmp_path):
    done = _status("a1", "completed", "complete", _MISSING)
    calls, (report,) = _monitor(tmp_path, [done])
    assert calls == ["status"]
    assert "BUILD COMPLETE" in report
    summary = report.partition("BUILD COMPLETE")[2]
    assert "Sprig view" in summary
    assert "4/4" in summary


def test_certified_header_prints_summary_without_recovery(tmp_path):
    # The monitor accepts this header even though RunState has no certified literal.
    done = f"{_STALE}\n[a1] certified       $0.0000\n  Phase: complete"
    calls, (report,) = _monitor(tmp_path, [done])
    assert calls == ["status"]
    assert "BUILD COMPLETE" in report
    assert "Sprig view" in report.partition("BUILD COMPLETE")[2]


def test_completed_run_ignores_past_interview_and_activity_in_audit(tmp_path):
    entries = ["Resuming from paused: Interview questions pending", "active component"]
    calls, (report,) = _monitor(tmp_path, [_complete("a1")], entries, stuck_timeout=1)
    assert calls == ["status"]
    assert "BUILD COMPLETE" in report


def test_reed_failure_reports_last_twenty_whole_entries_without_restart(tmp_path):
    failed = _status("b2", "failed", "implement", _MISSING)
    entries = [f"e{i:02d}" for i in range(1, 24)]
    entries[3] += "\nblue rim"
    calls, (report,) = _monitor(tmp_path, [failed], entries, exit_code=1)
    assert calls == ["status"]
    assert "BUILD FAILED" in report
    assert not re.search(r"\be0[123]\b", report)
    history = report.partition("BUILD FAILED")[2]
    assert re.findall(r"\be\d\d\b|blue rim", history) == [
        "e04", "blue rim", *entries[4:],
    ]
    assert re.search(r"\be04\b[^\n]*\n[^\n]*blue rim", history)


def test_mint_failed_run_takes_precedence_over_critical_health(tmp_path):
    failed = _status("c3", "failed", "implement", health="critical")
    calls, (report,) = _monitor(tmp_path, [failed], ["cut", "fold"], exit_code=1)
    assert calls == ["status"]
    assert "BUILD FAILED" in report
    history = report.partition("BUILD FAILED")[2]
    assert re.findall(r"\b(?:cut|fold)\b", history) == ["cut", "fold"]


@pytest.mark.parametrize("same_run", [True, False])
def test_failed_log_read_uses_only_history_from_the_failed_run(tmp_path, same_run):
    first = _status("a1", "active", "decompose")
    failed = _status("a1" if same_run else "b2", "failed", "decompose", _MISSING)
    calls, polls = _monitor(
        tmp_path, [first, failed], ["ink\nslate"], log_errors=[2], exit_code=1,
        resets=[] if same_run else [2],
    )
    assert calls == ["status", "status"]
    assert "BUILD FAILED" in polls[1]
    history = polls[1].partition("BUILD FAILED")[2]
    assert re.findall(r"\b(?:ink|slate)\b", history) == (["ink", "slate"] if same_run else [])


@pytest.mark.parametrize("count", [1, 22])
def test_failed_log_read_keeps_new_status_entries_without_repeating_the_cache(tmp_path, count):
    first = _status("a1", "active", "decompose")
    failed = _status("a1", "failed", "decompose", _MISSING)
    entries = [f"t{i:02d}" for i in range(1, count + 1)]
    calls, polls = _monitor(
        tmp_path, [first, failed], entries, additions={2: ["bud\nleaf"]},
        log_errors=[2], exit_code=1,
    )
    assert calls == ["status", "status"]
    history = polls[1].partition("BUILD FAILED")[2]
    assert re.findall(r"\bt\d\d\b|bud|leaf", history) == [*entries[-19:], "bud", "leaf"]


@pytest.mark.parametrize("first_poll", [True, False])
def test_new_run_before_failure_uses_available_status_entries_if_log_fails(tmp_path, first_poll):
    previous = RunState(id="a1", project_dir="project", phase="decompose")
    directory = tmp_path / "project" / ".pact"
    directory.mkdir(parents=True)
    (directory / "state.json").write_text(previous.model_dump_json())
    first = f"{_RUNNING}\n{format_run_summary(previous)}"
    failed = _status("b2", "failed", "implement", _MISSING)
    statuses = [failed] if first_poll else [first, failed]
    change = len(statuses)
    calls, polls = _monitor(
        tmp_path, statuses, ["old ink"], exit_code=1, resets=[change], log_errors=[change],
        additions={change: ["new slate\nblue rim"]},
    )
    assert calls == ["status"] * change
    history = polls[-1].partition("BUILD FAILED")[2]
    assert re.findall(r"old ink|new slate|blue rim", history) == ["new slate", "blue rim"]


def test_new_run_has_its_own_log_cursor_and_hang_baseline(tmp_path):
    first = _status("a1", "active", "decompose")
    second = _status("b2", "active", "decompose")
    calls, polls = _monitor(
        tmp_path, [first, second, _complete("b2")], resets=[2],
        additions={1: ["ink"], 2: ["slate\nstone"]}, stuck_timeout=1,
    )
    assert calls == ["status"] * 3
    assert re.findall(r"\b(?:ink|slate|stone)\b", polls[1]) == ["slate", "stone"]


@pytest.mark.parametrize("detail", ["[worker] stopped", "[a1] active", "Daemon: running (PID 42)"])
def test_failure_reason_continuation_cannot_replace_the_summary(tmp_path, detail):
    failed = _status(
        "b2", "failed", "implement", _MISSING, reason=f"Unexpected error: cut\n{detail}",
    )
    calls, (report,) = _monitor(tmp_path, [failed], ["fold"], exit_code=1)
    assert calls == ["status"]
    assert "BUILD FAILED" in report
    assert "fold" in report.partition("BUILD FAILED")[2]


@pytest.mark.parametrize("daemon", [_STALE, _MISSING])
def test_oak_active_outage_restarts_then_resumes(tmp_path, daemon):
    active = _status("d4", "active", "decompose", daemon)
    calls, polls = _monitor(tmp_path, [active, _complete("d4")])
    assert calls == ["status", "daemon", "resume", "status"]
    assert "BUILD COMPLETE" in polls[1]


@pytest.mark.parametrize("outcome", ["failed", "budget_exceeded", "completed"])
def test_replacement_finishes_during_restart_wait_without_resume(tmp_path, outcome):
    down = _status("d4", "active", "implement", _MISSING)
    phase = "complete" if outcome == "completed" else "implement"
    finished = RunState(id="d4", project_dir="project", status=outcome, phase=phase)
    terminal = f"{_MISSING}\n{format_run_summary(finished)}"
    calls, polls = _monitor(
        tmp_path, [down, terminal], restart_state=finished.model_dump_json(),
        exit_code=0 if outcome == "completed" else 1,
    )
    assert calls == ["status", "daemon", "status"]
    expected = "BUILD COMPLETE" if outcome == "completed" else "BUILD FAILED"
    assert expected in polls[1]


def test_restart_cannot_resume_a_different_run(tmp_path):
    down = _status("d4", "active", "implement", _MISSING)
    replacement = RunState(id="d5", project_dir="project", status="active", phase="interview")
    calls, _ = _monitor(
        tmp_path, [down, _complete("d5")], restart_state=replacement.model_dump_json(),
    )
    assert calls == ["status", "daemon", "status"]


def test_replaced_state_directory_during_restart_cannot_authorize_resume(tmp_path):
    down = _status("d4", "active", "implement", _MISSING)
    failed = RunState(id="d4", project_dir="project", status="failed", phase="implement")
    calls, _ = _monitor(
        tmp_path, [down, f"{_MISSING}\n{format_run_summary(failed)}"], exit_code=1,
        restart_state={"replacement": failed.model_dump_json()},
    )
    assert calls == ["status", "daemon", "status"]


def test_restart_respects_the_plain_status_default_for_a_minimal_run(tmp_path):
    state = RunState(id="d4", project_dir="project")
    down = f"{_MISSING}\n{format_run_summary(state)}"
    calls, _ = _monitor(
        tmp_path, [down, _complete("d4")], restart_state=state.model_dump_json(exclude_defaults=True),
    )
    assert calls == ["status", "daemon", "resume", "status"]


@pytest.mark.parametrize("saved", ['{"id": "d4"}', '{"id": "d4", "project_dir": null}', '{"id":'])
def test_incomplete_saved_run_during_restart_cannot_authorize_resume(tmp_path, saved):
    down = _status("d4", "active", "interview", _MISSING)
    calls, _ = _monitor(tmp_path, [down, _complete("d4")], restart_state=saved)
    assert calls == ["status", "daemon", "status"]


def test_restart_once_per_outage_until_running_again(tmp_path):
    down = _status("d4", "active", "decompose", _MISSING)
    up = _status("d4", "active", "decompose")
    calls, _ = _monitor(tmp_path, [down, down, up, down, _complete("d4")])
    assert calls == [
        "status", "daemon", "resume", "status", "status", "status", "daemon", "resume", "status",
    ]


def test_replacement_times_out_at_interview_between_polls(tmp_path):
    run_id = "a12bc34de567"
    down = _status(run_id, "active", "interview", _MISSING)
    # The replacement waited for answers for the default 600s and exited.
    reason = f"{_PENDING} — waiting for user answers [DAEMON TIMED OUT — manual resume required]"
    paused = _status(run_id, "paused", "interview", _MISSING, reason=reason)
    calls, polls = _monitor(tmp_path, [down, paused, _complete(run_id)], interval=900)
    assert calls == [
        "status", "daemon", "resume", "status", "approve", "daemon", "resume", "status",
    ]
    assert "BUILD COMPLETE" in polls[2]


@pytest.mark.parametrize("continuation", ["", "\n[worker] waiting for input"])
@pytest.mark.parametrize("fresh_timeout", [False, True])
def test_failed_interview_resume_retries_after_a_new_daemon_timeout(
    tmp_path, fresh_timeout, continuation,
):
    reason = f"{_PENDING} — waiting for user answers{continuation}"
    # An unchanged timeout from a previous daemon is still the same outage.
    first = reason if fresh_timeout else reason + _TIMED_OUT
    paused = _status("e5", "paused", "interview", _MISSING, reason=first)
    again = _status("e5", "paused", "interview", _MISSING, reason=reason + _TIMED_OUT)
    already = "Already approved.\nNo daemon running. Start with: pact daemon <project-dir>"
    calls, polls = _monitor(
        tmp_path, [paused, again, _complete("e5")], interval=900, resume_errors=[1],
        approval={1: (0, _APPROVED), 2: (0, already)},
    )
    assert "transient audit-write error" in polls[0]
    assert "Already approved." in polls[1]
    assert calls == [
        "status", "approve", "daemon", "resume", "status", "approve",
        *(["daemon", "resume"] if fresh_timeout else []), "status",
    ]
    assert "BUILD COMPLETE" in polls[2]


def test_each_appended_timeout_needs_a_successful_approval_to_wake(tmp_path):
    reason = f"{_PENDING} — waiting for user answers"
    once = _status("e5", "paused", "interview", _STALE, reason=reason + _TIMED_OUT)
    twice = _status("e5", "paused", "interview", _MISSING, reason=reason + _TIMED_OUT * 2)
    calls, _ = _monitor(
        tmp_path, [once, twice, twice, _complete("e5")], interval=900, resume_errors=[1],
        approval={1: (0, _APPROVED), 2: (0, "No interview found."), 3: (0, _APPROVED)},
    )
    assert calls == [
        "status", "approve", "daemon", "resume", "status", "approve",
        "status", "approve", "daemon", "resume", "status",
    ]


def test_approval_reached_a_replacement_that_died_before_saving_progress(tmp_path):
    paused = _status("e5", "paused", "interview", _MISSING, reason=_PENDING)
    signaled = "Already approved.\nDaemon signaled to continue."
    missing = "Already approved.\nNo daemon running. Start with: pact daemon <project-dir>"
    calls, _ = _monitor(
        tmp_path, [paused] * 3 + [_complete("e5")], resume_errors=[1],
        approval={1: (0, _APPROVED), 2: (0, signaled), 3: (0, missing)},
    )
    assert calls == [
        "status", "approve", "daemon", "resume", "status", "approve",
        "status", "approve", "daemon", "resume", "status",
    ]


def test_long_poll_and_changed_missing_daemon_message_are_still_one_outage(tmp_path):
    run_id = "a12bc34de567"
    down = _status(run_id, "active", "interview", _MISSING)
    stale = _status(run_id, "active", "interview", _STALE)
    calls, _ = _monitor(tmp_path, [down, stale, _complete(run_id)], interval=900)
    assert calls == ["status", "daemon", "resume", "status", "status"]


@pytest.mark.parametrize("phase", ["decompose", "interview"])
def test_replacement_progress_then_another_active_outage(tmp_path, phase):
    down = _status("d4", "active", "interview", _MISSING)
    again = _status("d4", "active", phase, _MISSING)
    # A daemon writes daemon_dispatch before a phase can finish and advance.
    additions = {2: ["Phase: interview"]} if phase == "interview" else {}
    calls, _ = _monitor(tmp_path, [down, again, again, _complete("d4")], additions=additions)
    assert calls == [
        "status", "daemon", "resume", "status", "daemon", "resume", "status", "status",
    ]


def test_audit_detail_and_failed_reads_do_not_confirm_a_new_outage(tmp_path):
    down = _status("d4", "active", "interview", _MISSING)
    note = {
        "timestamp": "2025-01-01T12:00:01", "action": "note", "detail": "daemon_dispatch",
    }
    calls, _ = _monitor(
        tmp_path, [down, down, down, _complete("d4")], ["Phase: interview"],
        additions={3: [note]}, log_errors=[2],
    )
    assert calls == ["status", "daemon", "resume", "status", "status", "status"]


@pytest.mark.parametrize("failed_poll", [1, 2])
def test_dispatch_after_a_log_error_confirms_the_replacement_ran(tmp_path, failed_poll):
    down = _status("d4", "active", "interview", _MISSING)
    calls, _ = _monitor(
        tmp_path, [down, down, down, _complete("d4")], ["Phase: interview"],
        additions={3: ["Phase: interview"]}, log_errors=[failed_poll],
    )
    assert calls == [
        "status", "daemon", "resume", "status", "status", "daemon", "resume", "status",
    ]


@pytest.mark.parametrize("dispatch_poll", [1, 2])
def test_dispatch_on_either_side_of_an_unreadable_restart_log(tmp_path, dispatch_poll):
    down = _status("d4", "active", "interview", _MISSING)
    calls, _ = _monitor(
        tmp_path, [down, down, down, _complete("d4")], ["Phase: interview"],
        additions={dispatch_poll: ["Phase: interview"]}, log_errors=[1],
    )
    assert calls == [
        "status", "daemon", "resume", "status",
        *(["daemon", "resume"] if dispatch_poll == 2 else []), "status", "status",
    ]


def test_audit_heading_inside_an_interview_cannot_prove_another_dispatch(tmp_path):
    down = _status("d4", "active", "interview", _MISSING)
    # cmd_status prints the first 60 characters of each question, including newlines.
    question = '\n\nInterview: 1 questions, 0 answered (1 pending) — not approved\n'
    question += '  [pending]  "Paper?\n\nAudit trail: 1 entries\n  Size?"'
    calls, _ = _monitor(
        tmp_path, [down + question, down, _complete("d4")], ["first", "second"], log_errors=[1],
    )
    assert calls == ["status", "daemon", "resume", "status", "status"]


@pytest.mark.parametrize("pid", ["live", "999999999", "", "invalid", "0", "-1", "9" * 40])
def test_daemon_recovered_during_component_display_is_not_started_twice(tmp_path, pid):
    down = _status("d4", "active", "implement", _MISSING)
    recorded = str(os.getpid()) if pid == "live" else pid
    calls, _ = _monitor(tmp_path, [down, _complete("d4")], component_pid=recorded)
    assert calls == ["status", *([] if pid == "live" else ["daemon", "resume"]), "status"]


@pytest.mark.parametrize("live", [True, False])
def test_linked_run_and_pid_files_follow_plain_status_semantics(tmp_path, live):
    directory = tmp_path / "project" / ".pact"
    directory.mkdir(parents=True)
    (directory / "state.json").symlink_to(tmp_path / "saved")
    (directory / "daemon.pid").symlink_to(tmp_path / "pid")
    # check_daemon_health accepts whitespace, a plus sign and leading zeroes.
    pid = f"  +000{os.getpid()}\n" if live else None
    down = _status("d4", "active", "implement", _STALE)
    calls, _ = _monitor(tmp_path, [down, _complete("d4")], component_pid=pid)
    assert calls == ["status", *([] if live else ["daemon", "resume"]), "status"]


def test_another_monitor_owns_recovery_before_a_pid_is_available(tmp_path):
    down = _status("d4", "active", "implement", _MISSING)
    directory = tmp_path / "project" / ".pact"
    directory.mkdir(parents=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        calls, _ = _monitor(tmp_path, [down, _complete("d4")])
    finally:
        os.close(fd)
    assert calls == ["status", "status"]


def test_replaced_daemon_during_component_display_cannot_be_killed_as_hung(tmp_path):
    active = _status("d4", "active", "implement")
    calls, _ = _monitor(
        tmp_path, [active, _complete("d4")], ["idle"], stuck_timeout=1,
        component_pid=str(os.getpid()),
    )
    assert calls == ["status", "status"]


def test_active_outage_and_critical_health_resume_only_once(tmp_path):
    down = _status("d4", "active", "implement", _MISSING, health="critical")
    calls, _ = _monitor(tmp_path, [down, _complete("d4")])
    assert calls == ["status", "daemon", "resume", "status"]


@pytest.mark.parametrize("daemon", [_STALE, _MISSING])
def test_lark_pending_interview_approved_before_restarting_and_waking_daemon(tmp_path, daemon):
    paused = _status("e5", "paused", "interview", daemon, reason=_PENDING)
    calls, polls = _monitor(tmp_path, [paused, _complete("e5")])
    assert calls == ["status", "approve", "daemon", "resume", "status"]
    assert "BUILD COMPLETE" in polls[1]


def test_running_interview_needs_only_approval(tmp_path):
    paused = _status("e5", "paused", "interview", reason=f"{_PENDING} — waiting for user answers")
    approved = "Interview approved. Answer summary:\nDaemon signaled to continue."
    calls, _ = _monitor(tmp_path, [paused, _complete("e5")], approval=(0, approved))
    assert calls == ["status", "approve", "status"]


@pytest.mark.parametrize("daemon,health", [(_STALE, ""), (_MISSING, ""), (_RUNNING, "critical")])
def test_failed_approval_cannot_be_bypassed_by_recovery(tmp_path, daemon, health):
    paused = _status("e5", "paused", "interview", daemon, reason=_PENDING, health=health)
    conflict = "Interview conflict — the draft changed. Please retry."
    calls, _ = _monitor(tmp_path, [paused, _complete("e5")], approval=(1, conflict))
    assert calls == ["status", "approve", "status"]


def test_missing_interview_refuses_recovery_even_with_zero_exit_code(tmp_path):
    paused = _status("e5", "paused", "interview", _STALE, reason=_PENDING, health="critical")
    calls, _ = _monitor(tmp_path, [paused, _complete("e5")], approval=(0, "No interview found."))
    assert calls == ["status", "approve", "status"]


def test_birch_failed_status_is_retried_without_recovery(tmp_path):
    calls, polls = _monitor(tmp_path, [(2, ""), _complete("f6")])
    assert calls == ["status", "status"]
    assert "BUILD COMPLETE" in polls[1]


def test_nonzero_status_cannot_authorize_recovery_from_partial_output(tmp_path):
    partial = _status("f6", "active", "decompose", _MISSING)
    calls, _ = _monitor(tmp_path, [(1, partial), _complete("f6")])
    assert calls == ["status", "status"]


def test_failed_command_cannot_supply_a_terminal_result(tmp_path):
    partial = _status("f6", "failed", "decompose")
    calls, polls = _monitor(tmp_path, [(1, partial), _complete("f6")])
    assert calls == ["status", "status"]
    assert "BUILD FAILED" not in polls[0]
    assert "BUILD COMPLETE" in polls[1]


def test_missing_run_header_is_retried_without_starting_a_daemon(tmp_path):
    empty = f"{_MISSING}\nNo active run. Use 'pact daemon' to start."
    calls, _ = _monitor(tmp_path, [empty, _complete("f6")])
    assert calls == ["status", "status"]


@pytest.mark.parametrize("detail", ["Daemon: not running", "Previous run:\n[b2] failed"])
def test_audit_detail_cannot_override_daemon_line_or_run_header(tmp_path, detail):
    active = _status("a7", "active", "decompose")
    calls, _ = _monitor(tmp_path, [active, _complete("a7")], [detail])
    assert calls == ["status", "status"]


def test_elm_phase_change_replays_six_whole_entries_and_components(tmp_path):
    entries = [f"m{i:02d}" for i in range(1, 8)]
    entries[4] += "\ngreen edge"
    statuses = [_status("e7", "active", phase) for phase in ("decompose", "implement")]
    calls, polls = _monitor(tmp_path, [*statuses, _complete("e7")], entries)
    assert calls == ["status"] * 3
    assert re.findall(r"\bm\d\d\b|green edge", polls[1]) == [
        "m02", "m03", "m04", "m05", "green edge", "m06", "m07",
    ]
    assert re.search(r"\bm05\b[^\n]*\n[^\n]*green edge", polls[1])
    assert "Sprig view" in polls[1]


def test_ash_fifth_poll_repeats_tail_then_only_new_multiline_entry(tmp_path):
    active = _status("a8", "active", "decompose")
    calls, polls = _monitor(
        tmp_path, [active] * 6 + [_complete("a8")], ["seed"], additions={6: ["bud\nleaf"]},
    )
    assert calls == ["status"] * 7
    assert [re.findall(r"\b(?:seed|bud|leaf)\b", poll) for poll in polls[1:6]] == [
        [], [], [], ["seed"], ["bud", "leaf"],
    ]
    assert re.search(r"\bbud\b[^\n]*\n[^\n]*\bleaf\b", polls[5])


def test_every_fifth_poll_limits_unchanged_tail_to_six_entries(tmp_path):
    active = _status("a8", "active", "decompose")
    entries = [f"s{i:02d}" for i in range(1, 8)]
    entries[1] += "\nfirst petal"
    calls, polls = _monitor(tmp_path, [active] * 10 + [_complete("a8")], entries)
    assert calls == ["status"] * 11
    for number, poll in enumerate(polls[1:10], 2):
        expected = ["s02", "first petal", *entries[2:]] if number in (5, 10) else []
        assert re.findall(r"\bs\d\d\b|first petal", poll) == expected, number


def test_multiple_new_entries_keep_their_details_and_are_not_replayed(tmp_path):
    active = _status("a8", "active", "decompose")
    calls, polls = _monitor(
        tmp_path, [active] * 3 + [_complete("a8")], ["seed"],
        additions={2: ["bud\nleaf\nstem", "bloom\npetal"]},
    )
    assert calls == ["status"] * 4
    words = r"\b(?:seed|bud|leaf|stem|bloom|petal)\b"
    assert re.findall(words, polls[1]) == ["bud", "leaf", "stem", "bloom", "petal"]
    assert not re.search(words, polls[2])


@pytest.mark.parametrize("failed_poll", [0, 1])
def test_failed_log_read_does_not_hide_the_first_new_entry(tmp_path, failed_poll):
    active = _status("a8", "active", "decompose")
    history = ["seed"] if failed_poll else []
    calls, polls = _monitor(
        tmp_path, [active, active, _complete("a8")], history,
        additions={1: ["bud\nleaf"]}, log_errors=[failed_poll],
    )
    assert calls == ["status"] * 3
    expected = [[], [], []]
    expected[failed_poll] = ["bud", "leaf"]
    assert [re.findall(r"\b(?:seed|bud|leaf)\b", poll) for poll in polls] == expected


def test_timestamp_continuation_and_concurrent_append_keep_each_entry_once(tmp_path):
    active = _status("a8", "active", "decompose")
    detail = "2025-01-01T12:00:00  daemon_dispatch       leaf"
    calls, polls = _monitor(
        tmp_path, [active, active, _complete("a8")], ["seed"],
        additions={1: [f"bud\n{detail}"], 2: ["bloom"]}, append_after=1,
    )
    assert calls == ["status"] * 3
    words = r"\b(?:seed|bud|leaf|bloom)\b"
    assert [re.findall(words, poll) for poll in polls] == [["bud", "leaf"], ["bloom"], []]
    assert detail in polls[0]


def test_health_gate_resumes_paused_run(tmp_path):
    paused = _status(
        "b9", "paused", "implement", reason="Health check: dysmemic pressure", health="critical",
    )
    calls, _ = _monitor(tmp_path, [paused, _complete("b9")])
    assert calls == ["status", "resume", "status"]


@pytest.mark.parametrize("outcome,second", [("active", "02"), ("active", "01.5"), ("failed", "02")])
def test_progress_during_component_display_prevents_a_false_hang(tmp_path, outcome, second):
    active = _status("ca", "active", "implement")
    saved = RunState(id="ca", project_dir="project", status=outcome, phase="implement")
    failed = _status("ca", "failed", "implement", _MISSING)
    fresh = {
        "timestamp": f"2025-01-01T12:00:{second}", "action": "implement", "detail": "fresh\nshoot",
    }
    calls, polls = _monitor(
        tmp_path, [active, failed if outcome == "failed" else _complete("ca")], ["idle"],
        additions={2: [fresh]}, component_state=saved.model_dump_json(),
        stuck_timeout=1, exit_code=1 if outcome == "failed" else 0,
    )
    assert calls == ["status", "status"]
    assert "Sprig view" in polls[0]
    if outcome == "failed":
        assert "fresh" in polls[1].partition("BUILD FAILED")[2]
    else:
        assert re.findall(r"\b(?:fresh|shoot)\b", "".join(polls)) == ["fresh", "shoot"]


@pytest.mark.parametrize("daemon", [_RUNNING, _MISSING])
def test_failure_saved_during_component_display_blocks_recovery_without_an_append(tmp_path, daemon):
    active = _status("ca", "active", "integrate", daemon)
    failed = RunState(id="ca", project_dir="project", status="failed", phase="integrate")
    calls, polls = _monitor(
        tmp_path, [active, f"{_MISSING}\n{format_run_summary(failed)}"], ["idle"],
        component_state=failed.model_dump_json(), stuck_timeout=1, exit_code=1,
    )
    assert calls == ["status", "status"]
    assert "restarting" not in polls[0]
    assert "BUILD FAILED" in polls[1]


def test_active_hang_replaces_running_daemon_and_shows_integration_components(tmp_path):
    active = _status("ca", "active", "integrate")
    calls, polls = _monitor(tmp_path, [active, active, _complete("ca")], ["idle"], stuck_timeout=1)
    assert [call for call in calls if call != "status"] == ["kill 42424", "daemon", "resume"]
    assert calls[-1] == "status"
    assert "BUILD COMPLETE" in polls[-1]
    assert "Sprig view" in polls[0]
