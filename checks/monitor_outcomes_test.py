"""Offline outcome, recovery, and log display tests for monitor-pact.sh."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pact.lifecycle import format_run_summary
from pact.schemas import RunState


_MONITOR = Path(__file__).resolve().parents[1] / "monitor-pact.sh"
_ENTRY = re.compile(r"\be\d{2}\b")
_PACT = r"""#!/bin/sh
set -eu
echo "$1" >> "$HOME/calls"
case "$1" in
    status)
        poll=$(grep -c '^status$' "$HOME/calls")
        echo '--- poll ---' >> "$HOME/output"
        exec < "$HOME/status-$poll"
        read -r code
        cat
        exit "$code"
        ;;
    log)
        count=0
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --tail) shift; count=$1 ;;
                --tail=*) count=${1#--tail=} ;;
            esac
            shift
        done
        if [ "$count" -gt 0 ]; then
            tail -n "$count" "$HOME/log"
        else
            cat "$HOME/log"
            printf '\n%d entries total\n' "$(wc -l < "$HOME/log")"
        fi
        ;;
    components)
        echo "leaf  Sample leaf  [+] tested  leaf  2/2"
        ;;
esac
"""


def _status(project, run_id, status, phase, *, daemon="running (PID 12345)", health="healthy"):
    state = RunState(
        id=run_id,
        project_dir=str(project),
        status=status,
        phase=phase,
        health_snapshot={"_overall_status": health},
    )
    return 0, f"Daemon: {daemon}\n{format_run_summary(state)}"


def _monitor(project: Path, *responses: tuple[int, str], entries: int = 2):
    root = project.parent
    project.mkdir()
    script = shutil.copy(_MONITOR, root)
    bin_dir = root / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    for name, contents in [("pact", _PACT), ("sleep", "#!/bin/sh\nexit 0\n")]:
        command = bin_dir / name
        command.write_text(contents)
        command.chmod(0o755)

    for poll, (code, status) in enumerate(responses, 1):
        (root / f"status-{poll}").write_text(f"{code}\n{status}\n")
    log = "".join(
        f"2026-01-01T12:00:{i:02d}  daemon_dispatch       e{i:02d}\n"
        for i in range(1, entries + 1)
    )
    (root / "log").write_text(log)

    # The fake status command appends a marker to the same file before each
    # reply, so even a log printed at startup or completion has a known poll.
    output = root / "output"
    with output.open("a") as stream:
        result = subprocess.run(
            ["bash", script, str(project), "1"],
            cwd=root,
            env={
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "HOME": str(root),
                "ANTHROPIC_API_KEY": "unused",
                "STUCK_TIMEOUT": "9999999999",
            },
            stdout=stream, stderr=subprocess.PIPE, text=True, timeout=15,
        )
    polls = output.read_text().split("--- poll ---\n")[1:]
    assert len(polls) == len(responses), (polls, result.stderr)
    calls = (root / "calls").read_text().splitlines()
    changes = [cmd for cmd in calls if cmd not in {"status", "log", "components"}]
    return result.returncode, polls, changes


def test_completed_run_prints_summary_without_restarting_daemon(tmp_path):
    project = tmp_path / "Fern"
    completed = _status(project, "a1", "completed", "complete", daemon="not running")
    code, polls, changes = _monitor(project, completed)
    assert code == 0
    assert "BUILD COMPLETE" in polls[0]
    assert "Sample leaf" in polls[0]
    assert changes == []


def test_failed_run_does_not_restart_daemon(tmp_path):
    project = tmp_path / "Reed"
    failed = _status(project, "b2", "failed", "implement", daemon="not running")
    code, polls, changes = _monitor(project, failed)
    assert code == 1
    assert "BUILD FAILED" in polls[0]
    assert changes == []


def test_failed_run_does_not_resume_on_critical_health(tmp_path):
    project = tmp_path / "Mint"
    failed = _status(project, "c3", "failed", "implement", health="critical")
    code, polls, changes = _monitor(project, failed)
    assert code == 1
    assert "BUILD FAILED" in polls[0]
    assert changes == []


@pytest.mark.parametrize("outcome,phase,expected", [
    ("completed", "complete", 0),
    ("failed", "implement", 1),
])
def test_terminal_run_does_not_approve_a_past_interview(tmp_path, outcome, phase, expected):
    project = tmp_path / "Pine"
    rc, status = _status(project, "c9", outcome, phase)
    # cmd_resume records the previous pause reason in the audit shown by status.
    status += (
        "\nAudit trail: 1 entries\n"
        "  2026-01-01T12:00:01 daemon_resume — Resuming from paused: Interview questions pending"
    )
    code, _, changes = _monitor(project, (rc, status))
    assert code == expected
    assert changes == []


def test_failure_shows_last_twenty_existing_entries_in_order(tmp_path):
    project = tmp_path / "Cove"
    failed = _status(project, "d4", "failed", "implement")
    code, polls, changes = _monitor(project, failed, entries=23)
    assert code == 1
    assert changes == []
    assert "BUILD FAILED" in polls[0]
    tail = polls[0].split("BUILD FAILED", 1)[1]
    assert _ENTRY.findall(tail) == [f"e{i:02d}" for i in range(4, 24)]


def test_failure_repeats_short_log_after_phase_change(tmp_path):
    project = tmp_path / "Cove"
    decompose = _status(project, "d4", "active", "decompose")
    implement = _status(project, "d4", "active", "implement")
    failed = _status(project, "d4", "failed", "implement")
    code, polls, changes = _monitor(project, decompose, implement, failed)
    assert code == 1
    assert changes == []
    assert _ENTRY.findall(polls[1]) == ["e01", "e02"]
    assert "BUILD FAILED" in polls[2]
    assert _ENTRY.findall(polls[2].split("BUILD FAILED", 1)[1]) == ["e01", "e02"]


@pytest.mark.parametrize("daemon", ["FIFO exists but process not found (stale?)", "not running"])
def test_active_run_restarts_dead_daemon_and_resumes_once(tmp_path, daemon):
    project = tmp_path / "Oak"
    active = _status(project, "e5", "active", "decompose", daemon=daemon)
    completed = _status(project, "e5", "completed", "complete")
    code, polls, changes = _monitor(project, active, completed)
    assert code == 0
    assert "BUILD COMPLETE" in polls[1]
    assert sorted(changes) == ["daemon", "resume"]


@pytest.mark.parametrize("partial", ["", "Daemon: not running"], ids=["empty", "partial"])
def test_failed_status_retries_without_recovery(tmp_path, partial):
    # cmd_status prints daemon health before loading the saved run.
    project = tmp_path / "Birch"
    completed = _status(project, "f6", "completed", "complete")
    code, polls, changes = _monitor(project, (1, partial), completed)
    assert code == 0
    assert "BUILD COMPLETE" in polls[1]
    assert changes == []


def test_phase_change_displays_unchanged_log_tail(tmp_path):
    project = tmp_path / "Elm"
    decompose = _status(project, "a7", "active", "decompose")
    implement = _status(project, "a7", "active", "implement")
    completed = _status(project, "a7", "completed", "complete")
    code, polls, changes = _monitor(project, decompose, implement, completed)
    assert code == 0
    assert changes == []
    assert _ENTRY.findall(polls[1]) == ["e01", "e02"]


@pytest.mark.parametrize("count", [5, 10])
def test_every_fifth_poll_displays_unchanged_log_tail(tmp_path, count):
    project = tmp_path / "Ash"
    active = _status(project, "b8", "active", "decompose")
    completed = _status(project, "b8", "completed", "complete")
    code, polls, changes = _monitor(project, *([active] * count), completed)
    assert code == 0
    assert changes == []
    # The first observation can show an initial phase. Later polls are periodic.
    for number, output in enumerate(polls[1:count], 2):
        expected = ["e01", "e02"] if number in (5, 10) else []
        assert _ENTRY.findall(output) == expected, number
