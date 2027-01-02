"""Exercise the copied daemon monitor against scripted, offline Pact commands."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


RUNNING = "running (PID 4242)"
DOWN = "not running"
STALE = "FIFO exists but process not found (stale?)"
PENDING = "Interview questions pending"
CONFLICT = (1, "Interview conflict — the draft changed. Please retry.")
MISSING = (0, "No interview found.")
APPROVED = "Interview approved. Answer summary:"
NO_DAEMON = "No daemon running. Start with: pact daemon <project-dir>"
CEDAR = "c303c303c303"
REPLACEMENT = "d404d404d404"


# Only the monitor's polling sleep advances the script. Extra status checks
# see the same snapshot unless a command changes the run mid-poll.
_SHELL = r"""
date() {
    if [[ "$1" == "+%s" ]]; then
        # The first audit entry is at 2025-01-01T12:00:00 UTC.
        echo $((1735732800 + (TEST_POLL - 1) * TEST_INTERVAL))
    else
        command date "$@"
    fi
}
sleep() {
    wait  # Let a background fake daemon record its start before resume.
    if [[ "$1" == "$TEST_INTERVAL" ]]; then
        if (( TEST_POLL >= TEST_LIMIT )); then exit 90; fi
        export TEST_POLL=$((TEST_POLL + 1))
        printf '\n--- next poll ---\n'
    fi
}
kill() {
    printf '%s kill %s\n' "$TEST_POLL" "${!#}" >> "$HOME/calls"
}
"""


_PACT = r"""
import json
import os
import sys
from pathlib import Path

home = Path(os.environ["HOME"])
number = os.environ["TEST_POLL"]
poll = json.loads((home / "polls.json").read_text())[int(number) - 1]
command, *args = sys.argv[1:]
as_json = "--json" in args
with (home / "calls").open("a") as calls:
    if str(home / os.environ["TEST_PROJECT"]) not in args or "--force-new" in args:
        print(number, "unexpected arguments", *sys.argv[1:], file=calls)
        sys.exit(2)
    print(number, command + (" --json" if as_json else ""), file=calls)

switched = home / ("switched-" + number)
while switched.exists():
    poll = poll["replacement"]
    switched = switched.with_name(switched.name + "-next")
if command == poll["switch_on"]:
    switched.touch()
    poll = poll["replacement"]
elif poll["switch_on"] == "after_" + command:
    # Return this snapshot, then expose the next state to the following command.
    switched.touch()

if command == "status":
    if as_json:
        print(json.dumps({"schema": "pact-status/1", "run": poll["run"]}, indent=2))
    else:
        print(poll["plain"])
    sys.exit(poll["status_code"])
elif command == "log":
    entries = poll["entries"]
    tail = int(args[args.index("--tail") + 1]) if "--tail" in args else 0
    for arg in args:
        if arg.startswith("--tail="):
            tail = int(arg.split("=")[1])
    entries = entries[-tail:]
    if poll["log_code"]:
        entries = entries[:-1] or entries
    if not entries:
        print("No audit entries.")
    elif as_json:
        print(json.dumps(entries, indent=2))
    else:
        for entry in entries:
            print(f"{entry['timestamp'][:19]}  {entry['action']:<20s}  {entry['detail']}")
        if not tail and not poll["log_code"]:
            print(f"\n{len(entries)} entries total")
    sys.exit(poll["log_code"])
elif command == "components":
    if as_json:
        print(json.dumps([{"id": "petal", "name": "Petal", "type": "leaf", "depth": 0,
                           "status": "tested", "test_results": {"passed": 1, "total": 1},
                           "has_contract": True, "has_tests": True, "test_count": 1, "attempts": 0}]))
    else:
        print("ID                     Name                     Status           Type     Tests")
        print("-" * 82)
        print("petal                  Petal                    [+] tested       leaf     1/1")
elif command == "approve":
    code, message = poll["approval"]
    print(message)
    sys.exit(code)
"""


def _poll(
    status="active", phase="decompose", *, run_id="a101a101a101", daemon=RUNNING,
    reason="", health="", details=(), extra="", plain=None, status_code=0, log_code=0,
    approval=MISSING, switch_on="", replacement=None, entries=None,
):
    """Model format_run_summary and cmd_status, including the last five audit details."""
    if entries is None:
        entries = [
            {"timestamp": f"2025-01-01T12:00:{i:02d}", "action": "analysis", "detail": detail}
            for i, detail in enumerate(details)
        ]
    lines = [
        f"Daemon: {daemon}", f"[{run_id}] {status:15s} $0.0700",
        f"  Phase: {phase}", "  Project: garden",
    ]
    if reason:
        lines.append(f"  Reason: {reason}")
    if health:
        lines.append(f"  Health: {health}")
    if extra:
        lines.append("\n" + extra)
    if entries:
        lines.append(f"\nAudit trail: {len(entries)} entries")
        for entry in entries[-5:]:
            lines.append(f"  {entry['timestamp'][:19]} {entry['action']} — {entry['detail']}")
    return {
        "plain": "\n".join(lines) if plain is None else plain,
        "run": {"id": run_id, "status": status, "phase": phase},
        "entries": entries, "approval": approval, "status_code": status_code,
        "log_code": log_code, "switch_on": switch_on, "replacement": replacement,
    }


def _monitor(tmp_path: Path, name: str, *polls, failed=False, recovery=(), stuck=10**10):
    """Check the terminal result and ordered side effects, then return output by poll."""
    project = tmp_path / name
    project.mkdir()
    monitor = tmp_path / "monitor-pact.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / monitor.name, monitor)
    pact = tmp_path / ".venv/bin/pact"
    pact.parent.mkdir(parents=True)
    pact.write_text(f"#!{sys.executable} -S\n" + _PACT)
    pact.chmod(0o755)
    (tmp_path / "polls.json").write_text(json.dumps(polls))
    shell = tmp_path / "shell.sh"
    shell.write_text(_SHELL)
    interval = "73"
    result = subprocess.run(
        ["bash", str(monitor), str(project), interval],
        cwd=tmp_path, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=30, check=False,
        env={
            "PATH": f"{pact.parent}:{Path(sys.executable).parent}:{os.defpath}",
            "HOME": str(tmp_path), "BASH_ENV": str(shell), "ANTHROPIC_API_KEY": "offline",
            "TEST_INTERVAL": interval, "TEST_LIMIT": str(len(polls)), "TEST_POLL": "1",
            "TEST_PROJECT": name, "TZ": "UTC", "STUCK_TIMEOUT": str(stuck),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
    assert result.returncode == (1 if failed else 0), result.stdout
    output = result.stdout.split("\n--- next poll ---\n")
    assert len(output) == len(polls), result.stdout
    banner = "BUILD FAILED" if failed else "BUILD COMPLETE"
    assert re.findall(r"BUILD (?:COMPLETE|FAILED)", result.stdout) == [banner]
    assert banner in output[-1]
    assert "entries total" not in result.stdout
    calls = (tmp_path / "calls").read_text().splitlines()
    for number in range(1, len(polls) + 1):
        assert f"{number} status" in calls
    changes = tuple(c for c in calls if c.split()[1] not in {"status", "log", "components"})
    assert changes == recovery, result.stdout
    return output


@pytest.mark.parametrize("outcome", ["completed", "certified"])
def test_fern_retries_bad_status_before_reporting_success(tmp_path, outcome):
    output = _monitor(
        tmp_path, "Fern",
        _poll(plain="", status_code=2),
        _poll(plain="Daemon: not running"),
        _poll(outcome, "complete", daemon=DOWN),
    )
    assert "Petal" in output[-1].split("BUILD COMPLETE")[1]


@pytest.mark.parametrize("outcome", ["completed", "certified"])
@pytest.mark.parametrize("after", [
    _poll("completed", "complete", run_id=REPLACEMENT),
    _poll("completed", "complete", run_id=CEDAR, status_code=1),
], ids=["replacement", "status-error"])
def test_completion_omits_unverified_components(tmp_path, outcome, after):
    output = _monitor(
        tmp_path, "Fern",
        _poll(outcome, "complete", run_id=CEDAR, switch_on="components", replacement=after),
    )
    assert (tmp_path / "switched-1").exists()
    assert "Petal" not in output[-1]


@pytest.mark.parametrize("bad", [
    _poll("failed", daemon=DOWN, status_code=1),
    _poll(plain="Daemon: not running"),
    _poll(plain="Daemon: not running\nNo active run. Use 'pact daemon' to start."),
    _poll(plain="[a101a101a101] failed          $0.0700\n  Phase: implement"),
    _poll(plain="Daemon: not running\n[a101a101a101] active          $0.0700"),
], ids=["nonzero-with-summary", "daemon-only", "no-run", "no-daemon-line", "no-phase"])
def test_bad_status_cannot_trigger_recovery_or_termination(tmp_path, bad):
    _monitor(tmp_path, "Fern", bad, _poll("completed", "complete"))


@pytest.mark.parametrize("health", ["CRITICAL", "HEALTHY"])
def test_reed_reports_twenty_whole_existing_entries_after_failure(tmp_path, health):
    details = [f"r{i:02d}" for i in range(1, 24)]
    details[3] += "\nsilver stem"
    output = _monitor(
        tmp_path, "Reed",
        _poll("failed", "implement", run_id="b202b202b202", health=health, details=details),
        failed=True,
    )
    report = output[-1].split("BUILD FAILED")[1]
    assert len(re.findall(r"\banalysis\b", report)) == 20
    assert re.findall(r"\br\d+\b|silver stem", report) == ["r04", "silver stem", *details[4:]]
    assert re.search(r"r04[^\n]*\n[^\n]*silver stem", report)


def test_failure_during_log_read_includes_final_whole_entries(tmp_path):
    labels = [f"r{i:02d}" for i in range(1, 22)]
    details = labels.copy()
    details[1] += "\n2025-01-01T12:00:02  note                  silver stem"
    output = _monitor(
        tmp_path, "Reed",
        _poll(phase="implement", details=details[:-1], switch_on="after_log",
              replacement=_poll("failed", "implement", details=details, daemon=DOWN)),
        failed=True,
    )
    report = output[-1].split("BUILD FAILED")[1]
    assert re.findall(r"\br\d+\b|silver stem", report) == ["r02", "silver stem", *labels[2:]]
    assert "2025-01-01T12:00:02  note                  silver stem" in report


def test_replaced_failure_reread_keeps_the_just_verified_entries(tmp_path):
    failed = _poll("failed", run_id=CEDAR, details=["trim", "prune", "wilt"],
                   switch_on="log", replacement=_poll(run_id=REPLACEMENT, details=["graft"]))
    output = _monitor(
        tmp_path, "Cedar", _poll(run_id=CEDAR, details=["trim"]),
        _poll(run_id=CEDAR, details=["trim", "prune"], switch_on="after_log", replacement=failed),
        failed=True,
    )
    assert (tmp_path / "switched-2-next").exists()
    report = output[-1].split("BUILD FAILED")[1]
    assert re.findall(r"\b(?:trim|prune|wilt|graft)\b", report) == ["trim", "prune"]


@pytest.mark.parametrize("switch_on", ["components", "log"])
def test_cedar_reports_only_verified_history_for_the_failed_run(tmp_path, switch_on):
    replacement = _poll(phase="interview", run_id=REPLACEMENT, details=["Phase: interview"])
    output = _monitor(
        tmp_path, "Cedar",
        _poll(run_id=CEDAR, details=["trim"]),
        _poll("failed", "implement", run_id=CEDAR, daemon=DOWN, details=["trim"],
              switch_on=switch_on, replacement=replacement),
        failed=True,
    )
    report = output[-1].split("BUILD FAILED")[1]
    assert report.count("trim") == 1
    assert "Phase: interview" not in output[-1]


@pytest.mark.parametrize("switch_on", ["components", "log"])
def test_active_phase_tail_belongs_to_the_run_before_component_display(tmp_path, switch_on):
    replacement = _poll(phase="interview", run_id=REPLACEMENT, details=["Phase: interview", "graft"])
    output = _monitor(
        tmp_path, "Cedar", _poll(run_id=CEDAR, details=["trim"]),
        _poll(phase="implement", run_id=CEDAR, details=["trim", "prune"],
              switch_on=switch_on, replacement=replacement),
        replacement, _poll("completed", "complete", run_id=REPLACEMENT),
    )
    assert (tmp_path / "switched-2").exists()
    assert "graft" not in output[1] and "Phase: interview" not in output[1]
    if switch_on == "components":
        assert "Petal" in output[1]
        assert re.findall(r"\b(?:trim|prune)\b", output[1]) == ["trim", "prune"]


def test_failed_run_saves_fresh_history_before_components_can_replace_it(tmp_path):
    output = _monitor(
        tmp_path, "Cedar", _poll(run_id=CEDAR, details=["trim"]),
        _poll("failed", "implement", run_id=CEDAR, details=["trim", "prune"],
              switch_on="components", replacement=_poll(run_id=REPLACEMENT, details=["graft"])),
        failed=True,
    )
    report = output[-1].split("BUILD FAILED")[1]
    assert re.findall(r"\b(?:trim|prune|graft)\b", report) == ["trim", "prune"]


@pytest.mark.parametrize("failure", ["log", "verification"])
def test_failed_read_keeps_last_verified_history_for_the_same_run(tmp_path, failure):
    latest = ["trim", "prune", "graft"]
    if failure == "log":
        final = _poll("failed", details=latest, log_code=1)
    else:
        final = _poll("failed", details=latest, switch_on="log",
                      replacement=_poll("failed", details=latest, status_code=1))
    output = _monitor(tmp_path, "Cedar", _poll(details=["trim"]), final, failed=True)
    report = output[-1].split("BUILD FAILED")[1]
    assert re.findall(r"\b(?:trim|prune|graft)\b", report) == ["trim"]


def test_unverified_first_history_is_unavailable_after_a_run_change(tmp_path):
    output = _monitor(
        tmp_path, "Cedar",
        _poll(run_id=CEDAR, details=["trim"]),
        _poll("failed", run_id=REPLACEMENT, details=["unread"], log_code=1),
        failed=True,
    )
    report = output[-1].split("BUILD FAILED")[1]
    assert "trim" not in report and "unread" not in report
    assert re.search(r"unavailable|not available|no verified|could not|unable to", report, re.I)


def test_oak_restarts_and_resumes_once_per_confirmed_outage(tmp_path):
    _monitor(
        tmp_path, "Oak",
        *(_poll(daemon=d) for d in (STALE, STALE, RUNNING, DOWN, DOWN)),
        _poll("completed", "complete"),
        recovery=("1 daemon", "1 resume", "4 daemon", "4 resume"),
    )


def test_outage_tracking_resets_for_a_different_run(tmp_path):
    _monitor(
        tmp_path, "Oak", _poll(daemon=DOWN), _poll(daemon=DOWN, run_id=REPLACEMENT),
        _poll("completed", "complete", run_id=REPLACEMENT),
        recovery=("1 daemon", "1 resume", "2 daemon", "2 resume"),
    )


def test_a_status_error_does_not_confirm_the_end_of_an_outage(tmp_path):
    _monitor(
        tmp_path, "Oak", _poll(daemon=STALE), _poll(status_code=1), _poll(daemon=DOWN),
        _poll("completed", "complete"), recovery=("1 daemon", "1 resume"),
    )


@pytest.mark.parametrize("daemon", [DOWN, STALE, RUNNING])
def test_retry_only_the_resume_after_unreadable_startup_status(tmp_path, daemon):
    retry = _poll(daemon=daemon)
    _monitor(
        tmp_path, "Oak",
        _poll(daemon=DOWN, switch_on="daemon", replacement=_poll(status_code=2)),
        retry, retry, _poll("completed", "complete"),
        recovery=("1 daemon", "2 resume"),
    )


def test_resume_waits_for_a_complete_status_after_a_hang_restart(tmp_path):
    _monitor(
        tmp_path, "Oak", _poll(details=["waiting"]),
        _poll(details=["waiting"], switch_on="daemon",
              replacement=_poll(plain="Daemon: not running\n[a101a101a101] failed")),
        _poll(daemon=STALE), _poll(daemon="running (PID 4243)"), _poll("completed", "complete"),
        stuck=60, recovery=("2 kill 4242", "2 daemon", "3 resume"),
    )


def test_failure_during_startup_preempts_the_resume(tmp_path):
    output = _monitor(
        tmp_path, "Oak",
        _poll(daemon=DOWN, switch_on="daemon", replacement=_poll("failed", details=["wilt"])),
        failed=True, recovery=("1 daemon",),
    )
    assert output[0].split("BUILD FAILED")[1].count("wilt") == 1


@pytest.mark.parametrize("changed", [
    _poll(run_id=REPLACEMENT),
    _poll("paused", "interview", daemon=DOWN, reason="External dependency unavailable"),
    _poll(phase="implement"),
], ids=["run", "pause", "phase"])
def test_deferred_resume_does_not_follow_a_changed_run_or_pause(tmp_path, changed):
    run_id = changed["run"]["id"]
    _monitor(
        tmp_path, "Oak",
        _poll(daemon=DOWN, switch_on="daemon", replacement=_poll(plain="Daemon: not running")),
        changed, _poll(run_id=run_id), _poll("completed", "complete", run_id=run_id),
        recovery=("1 daemon",),
    )


def test_deferred_resume_still_requires_interview_approval(tmp_path):
    approved = (0, f"Already approved.\n{NO_DAEMON}")
    _monitor(
        tmp_path, "Lark",
        _poll("paused", "interview", reason=PENDING, daemon=STALE, approval=approved,
              switch_on="daemon", replacement=_poll(status_code=2)),
        _poll("paused", "interview", reason=PENDING, daemon=DOWN, approval=MISSING),
        _poll("paused", "interview", reason=PENDING, daemon=DOWN, approval=approved),
        _poll("completed", "complete"),
        recovery=("1 approve", "1 daemon", "2 approve", "3 approve", "3 resume"),
    )


@pytest.mark.parametrize("snapshot", [
    _poll(extra='Interview: 1 questions, 0 answered (1 pending) — not approved\n'
                '  [pending]  "Interview questions pending?"'),
    _poll(extra="Decomposition: 1 components\n  [ ] Health: CRITICAL (gate)"),
    _poll(details=["Previous status:\nDaemon: not running"]),
    _poll(details=["Previous status:\n[d404d404d404] failed          $0.0700"]),
    _poll(details=["Previous status:\n  Phase: implement"]),
], ids=["question", "component", "audit-daemon", "audit-outcome", "audit-phase"])
def test_status_details_do_not_control_the_monitor(tmp_path, snapshot):
    output = _monitor(tmp_path, "Birch", snapshot, _poll("completed", "complete"))
    assert "Petal" not in output[0]


def test_unrelated_interview_pause_is_left_alone_even_when_down(tmp_path):
    _monitor(
        tmp_path, "Birch",
        _poll("paused", "interview", reason="External dependency unavailable", daemon=DOWN,
              details=["Earlier pause:\n  Reason: Interview questions pending"]),
        _poll("completed", "complete"),
    )


def test_health_gate_still_resumes_and_integration_still_shows_components(tmp_path):
    output = _monitor(
        tmp_path, "Birch",
        _poll("paused", reason="Health check: Dysmemic pressure detected.", health="CRITICAL"),
        _poll(phase="integrate"), _poll("completed", "complete"),
        recovery=("1 resume",),
    )
    assert "Petal" in output[1]


def test_silent_active_daemon_is_signaled_then_restarted_and_resumed(tmp_path):
    active = _poll(details=["waiting"])
    _monitor(
        tmp_path, "Birch", active, active, _poll("completed", "complete", details=["waiting"]),
        stuck=60, recovery=("2 kill 4242", "2 daemon", "2 resume"),
    )


@pytest.mark.parametrize("progress", [True, False], ids=["test-run", "silent"])
def test_hang_check_uses_progress_during_components(tmp_path, progress):
    initial = [{"timestamp": "2025-01-01T12:00:00", "action": "implementation",
                "detail": "petal attempt 1: 1 files"}]
    latest = initial.copy()
    if progress:
        latest.append({"timestamp": "2025-01-01T12:01:13", "action": "test_run",
                       "detail": "petal: 1/1 passed"})
    output = _monitor(
        tmp_path, "Birch", _poll(phase="implement", entries=initial),
        _poll(phase="implement", entries=initial, switch_on="components",
              replacement=_poll(phase="implement", entries=latest)),
        _poll("completed", "complete", entries=latest), stuck=60,
        recovery=() if progress else ("2 kill 4242", "2 daemon", "2 resume"),
    )
    assert (tmp_path / "switched-2").exists()
    assert ("SILENT HANG" in output[1]) == (not progress)
    assert "".join(output).count("petal: 1/1 passed") == int(progress)


@pytest.mark.parametrize("reread", [
    _poll(phase="implement", details=["trim"], log_code=1),
    _poll(phase="implement"),
    _poll(phase="implement", details=["trim"], switch_on="after_log",
          replacement=_poll(phase="implement", status_code=2)),
    _poll(phase="implement", details=["trim"], switch_on="after_log",
          replacement=_poll(phase="implement", details=["trim"], daemon="running (PID 4243)")),
    _poll(phase="implement", details=["trim"], switch_on="after_log",
          replacement=_poll("paused", "implement", details=["trim"], reason="Review required")),
    _poll(phase="implement", details=["trim"], switch_on="after_log",
          replacement=_poll(phase="implement", details=["trim"], health="CRITICAL")),
], ids=["log-error", "empty", "status-error", "new-pid", "paused", "health-gate"])
def test_hang_requires_a_verified_unchanged_audit_and_daemon(tmp_path, reread):
    output = _monitor(
        tmp_path, "Birch", _poll(phase="implement", details=["trim"]),
        _poll(phase="implement", details=["trim"], switch_on="components", replacement=reread),
        _poll("completed", "complete"), stuck=60,
    )
    assert "SILENT HANG" not in output[1]


@pytest.mark.parametrize("verified", [True, False])
def test_hang_reread_updates_only_verified_failure_history(tmp_path, verified):
    entry = {"timestamp": "2025-01-01T12:00:00.123456", "action": "analysis", "detail": "trim"}
    after = _poll(phase="integrate", entries=[entry, entry], status_code=0 if verified else 2)
    reread = _poll(phase="integrate", entries=[entry, entry], switch_on="after_log",
                   replacement=after)
    output = _monitor(
        tmp_path, "Cedar", _poll(phase="integrate", entries=[entry]),
        _poll(phase="integrate", entries=[entry], switch_on="components", replacement=reread),
        _poll("failed", "integrate", log_code=1), stuck=60, failed=True,
    )
    assert (tmp_path / "switched-2-next").exists()
    assert output[-1].split("BUILD FAILED")[1].count("trim") == (2 if verified else 1)


@pytest.mark.parametrize("outcome", ["failed", "completed", "certified"])
def test_terminal_hang_recheck_survives_immediate_run_replacement(tmp_path, outcome):
    terminal = _poll(outcome, "implement", details=["trim"], switch_on="after_status",
                     replacement=_poll(run_id=REPLACEMENT, details=["graft"]))
    output = _monitor(
        tmp_path, "Cedar", _poll(phase="implement", details=["trim"]),
        _poll(phase="implement", details=["trim"], switch_on="components", replacement=terminal),
        stuck=60, failed=outcome == "failed",
    )
    assert (tmp_path / "switched-2-next").exists()
    assert "graft" not in output[1]
    if outcome == "failed":
        assert output[1].split("BUILD FAILED")[1].count("trim") == 1
    else:
        assert "Petal" not in output[1].split("BUILD COMPLETE")[1]


def test_failure_seen_before_kill_reads_the_final_audit(tmp_path):
    output = _monitor(
        tmp_path, "Cedar", _poll(phase="implement", details=["trim"]),
        _poll(phase="implement", details=["trim"], switch_on="components",
              replacement=_poll("failed", "implement", details=["trim", "wilt\nbrown leaf"])),
        stuck=60, failed=True,
    )
    report = output[1].split("BUILD FAILED")[1]
    assert re.findall(r"trim|wilt|brown leaf", report) == ["trim", "wilt", "brown leaf"]


@pytest.mark.parametrize("timeout", [
    " 60 ", "\t+0060\t", "\n60\n", "0100", "0x3c", "0X3C", "10#60", "2#111100",
])
def test_integer_timeouts_preserve_hang_recovery(tmp_path, timeout):
    active = _poll(details=["waiting"])
    _monitor(
        tmp_path, "Birch", active, active, _poll("completed", "complete"),
        stuck=timeout, recovery=("2 kill 4242", "2 daemon", "2 resume"),
    )


def test_zero_padded_decimal_timeout_with_non_octal_digits(tmp_path):
    active = _poll(details=["waiting"])
    _monitor(
        tmp_path, "Birch", active, active, _poll("completed", "complete"),
        stuck="00068", recovery=("2 kill 4242", "2 daemon", "2 resume"),
    )


@pytest.mark.parametrize("timeout", ["   ", "-1", "6 0", "60s", "2#2"])
def test_invalid_timeout_warns_without_killing_the_daemon(tmp_path, timeout):
    active = _poll(details=["waiting"])
    output = _monitor(tmp_path, "Birch", active, active, _poll("completed", "complete"), stuck=timeout)
    assert "invalid STUCK_TIMEOUT" in output[0]


@pytest.mark.parametrize("timeout", ["", "18446744073709551616", "16#10000000000000000"])
def test_default_and_large_timeouts_do_not_trigger_an_early_kill(tmp_path, timeout):
    active = _poll(details=["waiting"])
    _monitor(tmp_path, "Birch", active, active, _poll("completed", "complete"), stuck=timeout)


def test_zero_timeout_still_recovers_a_confirmed_hang(tmp_path):
    _monitor(
        tmp_path, "Birch", _poll(details=["waiting"]), _poll("completed", "complete"),
        stuck=0, recovery=("1 kill 4242", "1 daemon", "1 resume"),
    )


@pytest.mark.parametrize("outcome", ["completed", "failed"])
def test_terminal_status_preempts_stale_hang_and_interview_indicators(tmp_path, outcome):
    details = ["Previously active: Interview questions pending"]
    _monitor(
        tmp_path, "Birch", _poll(details=details),
        _poll(outcome, "implement", health="CRITICAL", details=details),
        failed=outcome == "failed", stuck=60,
    )


def test_lark_retries_until_approval_before_recovering_a_missing_daemon(tmp_path):
    answers = "".join(f'  Q: "Shade {i}?" -> [auto, 0.9] "green"\n' for i in range(8))
    approved = (0, f"{APPROVED}\n{answers}{NO_DAEMON}")
    _monitor(
        tmp_path, "Lark",
        *(_poll("paused", "interview", reason=PENDING, daemon=STALE, health="CRITICAL",
                approval=result) for result in (CONFLICT, MISSING, approved)),
        _poll("completed", "complete"),
        recovery=("1 approve", "2 approve", "3 approve", "3 daemon", "3 resume"),
    )


@pytest.mark.parametrize("result", [CONFLICT, MISSING, (1, APPROVED)],
                         ids=["conflict", "no-interview", "nonzero-after-confirmation"])
def test_unsuccessful_approval_blocks_every_other_action_that_poll(tmp_path, result):
    _monitor(
        tmp_path, "Lark",
        _poll("paused", "interview", reason=PENDING, daemon=DOWN, health="CRITICAL",
              approval=result),
        _poll("completed", "complete"),
        recovery=("1 approve",),
    )


def test_willow_retries_a_missed_signal_without_restarting_a_running_daemon(tmp_path):
    pending = PENDING + " — waiting for user answers"
    _monitor(
        tmp_path, "Willow",
        _poll("paused", "interview", reason=pending, details=["Daemon: not running"],
              approval=(0, f"{APPROVED}\n{NO_DAEMON}")),
        _poll("paused", "interview", reason=pending, details=["Daemon: not running"],
              extra="Interview: 1 questions, 1 answered (0 pending) — approved",
              approval=(0, "Already approved.\nDaemon signaled to continue.")),
        _poll("completed", "complete"),
        recovery=("1 approve", "2 approve"),
    )


def test_already_approved_with_missing_daemon_permits_one_restart(tmp_path):
    paused = _poll("paused", "interview", reason=PENDING, daemon=DOWN,
                   approval=(0, f"Already approved.\n{NO_DAEMON}"))
    _monitor(
        tmp_path, "Willow", paused, paused, _poll("completed", "complete"),
        recovery=("1 approve", "1 daemon", "1 resume", "2 approve"),
    )


@pytest.mark.parametrize("status, reason", [
    ("active", ""),
    ("budget_exceeded", "Budget cap reached"),
])
def test_phase_change_shows_six_entries_even_at_the_budget_cap(tmp_path, status, reason):
    details = [f"m{i:02d}" for i in range(1, 8)]
    first = _poll(details=details)
    dispatch = {"timestamp": "2025-01-01T12:00:07", "action": "daemon_dispatch",
                "detail": "Phase: implement"}
    entries = [*first["entries"], dispatch]
    changed = _poll(status, "implement", reason=reason, entries=entries)
    output = _monitor(
        tmp_path, "Elm", first, changed, changed,
        _poll("completed", "complete", entries=entries),
    )
    assert "Petal" in output[1]
    assert re.findall(r"\bm\d+\b|daemon_dispatch", output[1]) == [*details[-5:], "daemon_dispatch"]
    assert re.search(r"daemon_dispatch +Phase: implement", output[1])
    assert "pact log" not in output[0] + output[2]


def test_elm_retries_a_missed_phase_tail_and_displays_both_component_summaries(tmp_path):
    details = [f"m{i:02d}" for i in range(1, 8)]
    details[4] += "\ngreen edge"
    output = _monitor(
        tmp_path, "Elm", _poll(details=details),
        _poll(phase="implement", details=details, log_code=1),
        _poll(phase="implement", details=details),
        _poll("completed", "complete", details=details),
    )
    assert "Petal" in output[1] and "Petal" in output[2]
    assert not re.search(r"\bm\d+\b|green edge", output[0] + output[1])
    assert len(re.findall(r"\banalysis\b", output[2])) == 6
    assert re.findall(r"\bm\d+\b|green edge", output[2]) == [
        "m02", "m03", "m04", "m05", "green edge", "m06", "m07",
    ]
    assert re.search(r"m05[^\n]*\n[^\n]*green edge", output[2])


def test_ash_shows_the_fifth_poll_tail_then_only_new_whole_entries(tmp_path):
    active = _poll(details=["seed"])
    output = _monitor(
        tmp_path, "Ash", active, active, active, active, active,
        _poll(details=["seed", "bud\nleaf"]),
        _poll("completed", "complete", details=["seed", "bud\nleaf"]),
    )
    assert [part.count("seed") for part in output[:6]] == [0, 0, 0, 0, 1, 0]
    assert [len(re.findall(r"\banalysis\b", part)) for part in output[4:6]] == [1, 1]
    assert re.findall(r"\b(?:bud|leaf)\b", output[5]) == ["bud", "leaf"]
    assert re.search(r"bud[^\n]*\n[^\n]*leaf", output[5])


def test_only_valid_polls_count_and_a_missed_fifth_tail_stays_due(tmp_path):
    details = [f"s{i:02d}" for i in range(1, 8)]
    active = _poll(details=details)
    output = _monitor(
        tmp_path, "Ash", active, active, _poll(plain="", status_code=2), active, active,
        _poll(details=details, log_code=1), active, _poll("completed", "complete"),
    )
    assert not re.search(r"\bs\d+\b", "".join(output[:6]))
    assert re.findall(r"\bs\d+\b", output[6]) == details[-6:]


def test_failed_post_log_status_does_not_advance_the_fifth_poll_tail(tmp_path):
    active = _poll(details=["seed"])
    output = _monitor(
        tmp_path, "Ash", active,
        _poll(details=["seed"], switch_on="after_log", replacement=_poll(status_code=2)),
        active, active, active, active, _poll("completed", "complete", details=["seed"]),
    )
    assert [part.count("seed") for part in output] == [0, 0, 0, 0, 0, 1, 0]


def test_a_new_run_starts_its_own_baseline_and_poll_count(tmp_path):
    old = _poll(run_id=CEDAR, details=["trim"])
    new = _poll(run_id=REPLACEMENT, details=["seed", "bud"])
    output = _monitor(
        tmp_path, "Ash", old, old, old, old, new, new, new, new, new,
        _poll("completed", "complete", run_id=REPLACEMENT),
    )
    assert not re.search(r"\b(?:trim|seed|bud)\b", "".join(output[4:8]))
    assert re.findall(r"\b(?:trim|seed|bud)\b", output[8]) == ["seed", "bud"]
