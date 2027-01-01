#!/usr/bin/env bash
# monitor-pact.sh — watch a pact daemon, show new entries and periodic log tails,
#                   auto-handle every pause type (interview, health gate, hang)
#
# Usage:
#   bash monitor-pact.sh <project-dir> [interval-seconds]
#
# Examples:
#   bash monitor-pact.sh .                      # current dir, 30s poll
#   bash monitor-pact.sh ../my-project 15       # 15s poll
#   bash monitor-pact.sh /abs/path/to/project
#
# Env vars:
#   STUCK_TIMEOUT   seconds with no new log entries before restart (default 600)
#
# NOTE: no set -e / set -o pipefail — grep exits 1 on no-match and would
# silently kill the script. All errors are handled explicitly instead.

# ── resolve paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${1:-.}"
PROJECT="$(cd "$PROJECT" && pwd)"
INTERVAL="${2:-30}"
STUCK_TIMEOUT="${STUCK_TIMEOUT:-600}"

# find pact binary: prefer venv next to this script, then PATH
if   [[ -x "$SCRIPT_DIR/.venv/bin/pact" ]]; then PACT="$SCRIPT_DIR/.venv/bin/pact"
elif command -v pact &>/dev/null;            then PACT="$(command -v pact)"
else
    echo "ERROR: pact not found. Run 'make' in the pact repo or activate the venv." >&2
    exit 1
fi

# Use Pact's local Python when available. Only the standard library is needed.
PYTHON_BIN=python3
if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
fi

# ── load API key ──────────────────────────────────────────────────────────────
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    dir="$PROJECT"
    for _ in 1 2 3 4; do
        if [[ -f "$dir/.env" ]]; then
            # shellcheck source=/dev/null
            source "$dir/.env"
            echo "Loaded API key from $dir/.env"
            break
        fi
        dir="$(dirname "$dir")"
    done
    if [[ -z "${ANTHROPIC_API_KEY:-}" && -f "$HOME/.env" ]]; then
        source "$HOME/.env"
    fi
fi
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo "WARNING: ANTHROPIC_API_KEY not set — daemon may fail on API calls" >&2
fi

# ── helpers ───────────────────────────────────────────────────────────────────
ts()  { date '+%H:%M:%S'; }
sep() { printf '%0.s─' {1..64}; echo; }

# Plain status starts with the daemon line and run header. A multiline reason
# or audit detail can contain lines that look exactly like either one.
read_status() {
    local status line daemon summary
    local header='^\[(.*)\][[:space:]]+([^[:space:]]+)([[:space:]]+(\$[^[:space:]]+))?'
    local running='^running( \(PID (-?[0-9]+)\))?$'
    local audit=$'\n\nAudit trail: ([1-9][0-9]*) entries\n'
    status=$("$PACT" status "$PROJECT") || return 1

    {
        IFS= read -r daemon
        IFS= read -r summary
    } <<< "$status"
    [[ "$daemon" == "Daemon: "* && "$summary" =~ $header ]] || return 1
    DAEMON=${daemon#Daemon: }
    RUN_ID=${BASH_REMATCH[1]}
    STATE=${BASH_REMATCH[2]}
    COST=${BASH_REMATCH[4]}
    # Plain status includes the entry count even if the following log call fails.
    STATUS_LOG_COUNT=0 STATUS_TAIL=""
    if [[ "$status" =~ $audit ]]; then
        STATUS_LOG_COUNT=${BASH_REMATCH[1]}
        STATUS_TAIL=${status#*"${BASH_REMATCH[0]}"}
        # A question or detail can contain a second, indistinguishable heading.
        if [[ "$STATUS_TAIL" =~ $audit ]]; then
            STATUS_LOG_COUNT="" STATUS_TAIL=""
        fi
    fi
    PHASE="" DPID="" HEALTH="" REASON=""
    while IFS= read -r line; do
        case "$line" in
            "  Phase: "*|"Phase: "*)   [[ -n "$PHASE" ]] || PHASE=${line#*Phase: } ;;
            "  Reason: "*|"Reason: "*) [[ -n "$REASON" ]] || REASON=${line#*Reason: } ;;
            "  Health: "*|"Health: "*)
                HEALTH=$(printf '%s' "${line#*Health: }" | tr '[:lower:]' '[:upper:]')
                break
                ;;
            "Interview:"*|"Decomposition:"*|"Audit trail:"*) break ;;
            # The daemon appends its timeout to the last line of the reason.
            *) [[ -z "$REASON" || -z "$line" ]] || REASON+=$'\n'"$line" ;;
        esac
    done <<< "$status"

    case "$STATE" in
        active|paused|complete|completed|certified|failed|budget_exceeded) ;;
        *) return 1 ;;
    esac
    case "$DAEMON" in
        "not running"|"stopped"|"FIFO exists but process not found (stale?)")
            DAEMON=stopped
            ;;
        *)
            [[ "$DAEMON" =~ $running ]] || return 1
            DPID=${BASH_REMATCH[2]}
            DAEMON=running
            ;;
    esac
}

print_status() {
    printf '[%s]  daemon=%-8s  state=%-8s  phase=%-12s  cost=%-8s  %s\n' \
        "$(ts)" "$DAEMON" "$STATE" "${PHASE:-?}" "${COST:-\$?.??}" "$HEALTH"
}

# Keep one structured snapshot. Details may contain timestamps or whole log lines.
read_log() {
    local log metadata
    AUDIT_TS="" LAST_DISPATCH=""
    log=$("$PACT" log "$PROJECT" --json) || return 1
    # cmd_log reports an empty audit in plain text even with --json.
    if [[ "$log" == "No audit entries." ]]; then
        LOG_COUNT=0 LAST_DISPATCH=0 LOG="[]"
        return 0
    fi
    metadata=$("$PYTHON_BIN" -BIS -c '
import json
import sys

entries = json.load(sys.stdin)
last_dispatch = next((i for i in range(len(entries), 0, -1)
                      if entries[i - 1].get("action") == "daemon_dispatch"), 0)
print(len(entries), last_dispatch, entries[-1].get("timestamp", "")[:19] if entries else "")
' <<< "$log") || return 1
    read -r LOG_COUNT LAST_DISPATCH AUDIT_TS <<< "$metadata"
    LOG=$log
}

print_log_tail() {
    local limit="$1" label="${2:-(last $1 entries)}" end="${3:-$LOG_COUNT}"
    (( LOG_COUNT > 0 && end > 0 )) || return 0
    echo "  ┌─ pact log $label ─────────────────────────"
    "$PYTHON_BIN" -BIS -c '
import json
import sys

entries = json.load(sys.stdin)
end = min(len(entries), int(sys.argv[2]))
for entry in entries[max(0, end - int(sys.argv[1])):end]:
    ts = entry.get("timestamp", "")[:19]
    action = entry.get("action", "")
    detail = entry.get("detail", "")
    print(f"  │ {ts}  {action:<20s}  {detail}".replace("\n", "\n  │ "))
' "$limit" "$end" <<< "$LOG" || return 1
    echo "  └──────────────────────────────────────────────────────"
}

print_failure_log() {
    if ! read_log; then
        echo "[$(ts)] ⚠  pact log failed — using last available snapshot" >&2
        if [[ -n "$STATUS_TAIL" ]] && (( STATUS_LOG_COUNT > LOG_COUNT )); then
            # cmd_status includes the last five entries. Exclude their positions
            # from the cached history even when their details span several lines.
            print_log_tail 15 "(cached)" "$(( STATUS_LOG_COUNT - 5 ))"
            printf '%s\n' "$STATUS_TAIL" | sed 's/^/  │ /'
            return
        fi
    fi
    print_log_tail 20
}

show_log_updates() {
    local delta noun=entries
    read_log || return 1
    delta=$(( LOG_COUNT - SEEN_LOG_ENTRIES ))
    if (( delta != 0 )); then
        # Multiple entries can have the same second-resolution timestamp.
        LAST_AUDIT_TS=""
    fi
    if [[ "${1:-}" == tail ]]; then
        print_log_tail 6 || return 1
    elif (( delta > 0 )); then
        (( delta == 1 )) && noun=entry
        print_log_tail "$delta" "— $delta new $noun" || return 1
    fi
    SEEN_LOG_ENTRIES=$LOG_COUNT
    LAST_PHASE=${PHASE:-$LAST_PHASE}
}

print_components() {
    local out
    if [[ "${1:-}" != summary && "$PHASE" != implement && "$PHASE" != integrate ]]; then
        return
    fi
    out=$("$PACT" components "$PROJECT" 2>&1) || true
    if [[ -n "$out" ]]; then
        echo "  ┌─ components ────────────────────────────────────────"
        echo "$out" | sed 's/^/  │ /'
        echo "  └────────────────────────────────────────────────────"
    fi
}

iso_to_epoch() {
    date -j -f '%Y-%m-%dT%H:%M:%S' "$1" '+%s' 2>/dev/null \
        || date -d "$1" '+%s' 2>/dev/null
}

# The run may finish while we print components or wait for a replacement.
# In particular, pact resume deliberately reopens failed runs.
run_is_current() {
    if ! "$PYTHON_BIN" -BIS -c '
import fcntl
import json
import os
import stat
import sys

directory, run_id, status, action, observed_pid = sys.argv[1:]

def open_local(name, flags):
    fd = os.open(name, flags | os.O_NONBLOCK, dir_fd=9)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        sys.exit(1)
    return fd

try:
    # The shell keeps this directory descriptor open throughout recovery.
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not os.path.samestat(os.fstat(9), os.stat(directory)):
        sys.exit(1)
    with open("state.json", encoding="utf-8", opener=open_local) as stream:
        state = json.load(stream)
except (OSError, ValueError):
    sys.exit(1)
# RunState requires id and project_dir, and defaults an omitted status to active.
if not isinstance(state, dict) or not isinstance(state.get("project_dir"), str):
    sys.exit(1)
if state.get("id") != run_id or state.get("status", "active") != status:
    sys.exit(1)

# An independent caller may have started a daemon since plain status.
if action:
    try:
        with open("daemon.pid", encoding="utf-8", opener=open_local) as stream:
            pid = int(stream.read().strip())
        if action == "hang" and str(pid) != observed_pid:
            sys.exit(1)
        if action == "start" and 0 < pid <= 2147483647:
            os.kill(pid, 0)
            sys.exit(1)
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        pass
    except OSError:
        sys.exit(1)
' "$PROJECT/.pact" "$RUN_ID" "$STATE" "${1:-}" "$DPID"; then
        echo "[$(ts)] ⚠  run unavailable, changed or already recovering — deferring to next status" >&2
        return 1
    fi
}

resume_run() {
    run_is_current || return
    "$PACT" resume "$PROJECT" || echo "[$(ts)] ⚠  pact resume failed" >&2
}

restart_daemon() {
    run_is_current start || return
    if [[ "$DAEMON" == stopped ]]; then
        echo "[$(ts)] ⚠  daemon dead — restarting..."
    fi
    "$PACT" daemon "$PROJECT" 9<&- &
    sleep 4
    resume_run
    RESTARTED=1
    RESTART_STATE=$STATE RESTART_PHASE=$PHASE RESTART_REASON=$REASON
    RESTART_LOG_COUNT=$LOG_COUNT
    [[ -n "$LAST_DISPATCH" ]] || RESTART_LOG_COUNT=$STATUS_LOG_COUNT
    LAST_AUDIT_TS=""
}

check_hang() {
    local last_epoch now_epoch silent_secs
    if [[ -z "$AUDIT_TS" || "$AUDIT_TS" != "$LAST_AUDIT_TS" ]]; then
        LAST_AUDIT_TS=$AUDIT_TS
        return
    fi
    last_epoch=$(iso_to_epoch "$AUDIT_TS") || return
    now_epoch=$(date '+%s') || return
    silent_secs=$(( now_epoch - last_epoch ))
    if [ "$silent_secs" -ge "$STUCK_TIMEOUT" ]; then
        # Never signal a process group or a PID outside the signed pid_t range.
        if [[ -n "$DPID" ]]; then
            [ "$DPID" -gt 0 ] && [ "$DPID" -le 2147483647 ] || return
        fi
        # Confirm silence after component display without advancing the display cursor.
        read_log || return
        [[ "$LOG_COUNT" == "$SEEN_LOG_ENTRIES" && "$AUDIT_TS" == "$LAST_AUDIT_TS" ]] || return
        run_is_current hang || return
        echo "[$(ts)] ⚠  SILENT HANG — no new entries for ${silent_secs}s — restarting"
        if [[ -n "$DPID" ]]; then
            kill "$DPID" 2>/dev/null || true
            sleep 2
        fi
        restart_daemon
    else
        echo "[$(ts)] ℹ  no new log entries for ${silent_secs}s (restart at ${STUCK_TIMEOUT}s)"
    fi
}

recover_run() {
    local approval
    if [[ "$STATE" == paused && "$REASON" == "Interview questions pending"* ]]; then
        LAST_AUDIT_TS=""
        run_is_current || return
        echo "[$(ts)] → INTERVIEW PAUSE — running: pact approve"
        if ! approval=$("$PACT" approve "$PROJECT") || [[ "$approval" == "No interview found." ]]; then
            echo "[$(ts)] ⚠  pact approve failed — $approval" >&2
            return
        fi
        printf '%s\n' "$approval" | grep -E 'Q:|Daemon|approved|No daemon running' | head -6
        # A successful signal proves a daemon was listening between polls.
        if [[ "${approval##*$'\n'}" == "Daemon signaled to continue." ]]; then
            RESTARTED=0
            return
        fi
    elif [[ "$HEALTH" == CRITICAL || "$HEALTH" == DEGRADED ]]; then
        if [[ "$DAEMON" == running ]]; then
            echo "[$(ts)] → HEALTH GATE — running: pact resume"
            resume_run
        fi
    elif [[ "$STATE" == paused ]]; then
        return
    elif [[ "$STATE" == active && "$DAEMON" == running ]]; then
        check_hang
        return
    fi

    LAST_AUDIT_TS=""
    if [[ "$DAEMON" == stopped && "$RESTARTED" == 0 ]]; then
        restart_daemon
    fi
}

# ── main loop ─────────────────────────────────────────────────────────────────
sep
echo "  pact monitor"
printf "  project:  %s\n" "$PROJECT"
printf "  pact:     %s\n" "$PACT"
printf "  interval: %ss   hang-timeout: %ss   (Ctrl+C to stop)\n" "$INTERVAL" "$STUCK_TIMEOUT"
sep

# Only a successful initial read establishes history we can omit.
LOG_COUNT=0
SEEN_LOG_ENTRIES=0
LAST_AUDIT_TS=""
# A fresh run can replace the startup audit before the first successful poll.
unset LAST_RUN_ID
if [[ -f "$PROJECT/.pact/state.json" ]]; then
    LAST_RUN_ID=$("$PYTHON_BIN" -BIS -c '
import json
import sys

print(json.load(sys.stdin)["id"])
' < "$PROJECT/.pact/state.json" 2>/dev/null) || unset LAST_RUN_ID
fi
if read_log; then
    SEEN_LOG_ENTRIES=$LOG_COUNT
    LAST_AUDIT_TS=$AUDIT_TS
    echo "[$(ts)] starting — $SEEN_LOG_ENTRIES existing log entries"
    sep
fi

POLL=0
LAST_PHASE=""
RESTARTED=0
TIMEOUT_MARKER=" [DAEMON TIMED OUT — manual resume required]"

while true; do
    if ! read_status; then
        echo "[$(ts)] ⚠  could not read pact status — retrying" >&2
        sleep "$INTERVAL"
        continue
    fi
    print_status

    # A new run replaces the audit file. Never reuse another run's fallback,
    # position in the log, or evidence of a hang or previous restart.
    if [[ -n "${LAST_RUN_ID+x}" && "$RUN_ID" != "$LAST_RUN_ID" ]]; then
        LOG_COUNT=0 LOG="[]" SEEN_LOG_ENTRIES=0
        LAST_AUDIT_TS="" LAST_PHASE="" RESTARTED=0
    fi
    LAST_RUN_ID=$RUN_ID

    # ── terminal states take precedence over every recovery action ──
    case "$STATE" in
        complete|completed|certified)
            sep
            echo "[$(ts)] ✅  BUILD COMPLETE"
            sep
            show_log_updates
            print_components summary
            exit 0
            ;;
        failed|budget_exceeded)
            print_components
            sep
            echo "[$(ts)] ❌  BUILD FAILED"
            sep
            print_failure_log
            exit 1
            ;;
    esac

    (( POLL++ ))

    # ── periodic snapshots and incremental audit entries ───────
    if (( POLL % 5 == 0 )) || [[ -n "$PHASE" && -n "$LAST_PHASE" && "$PHASE" != "$LAST_PHASE" ]]; then
        show_log_updates tail
    else
        show_log_updates
    fi

    # A replacement can dispatch work or time out waiting for a signal between
    # polls. A repeated status still carries the old timeout marker.
    if [[ "$RESTARTED" == 1 ]]; then
        # If both sources were ambiguous, establish a baseline on the next good read.
        if [[ -z "$RESTART_LOG_COUNT" && -n "$LAST_DISPATCH" ]]; then
            RESTART_LOG_COUNT=$LOG_COUNT
        fi
        if [[ "$DAEMON" == running || "$STATE" != "$RESTART_STATE" ||
              ( -n "$PHASE" && -n "$RESTART_PHASE" && "$PHASE" != "$RESTART_PHASE" ) ||
              ( "$STATE" == paused && "$REASON" == "$RESTART_REASON"*"$TIMEOUT_MARKER" ) ||
              ( -n "$LAST_DISPATCH" && "$LAST_DISPATCH" -gt "$RESTART_LOG_COUNT" ) ]]; then
            RESTARTED=0
        fi
    fi

    print_components
    recover_run 9<"$PROJECT/.pact"
    sleep "$INTERVAL"
done
