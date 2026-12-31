#!/usr/bin/env bash
# monitor-pact.sh — watch a pact daemon, show progress and periodic log tails,
#                   recover from interview pauses, health gates and hangs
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
# Poll failures are handled explicitly so a transient CLI error is retryable.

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

# Only the leading daemon line and format_run_summary belong to this poll.
# Questions, the tree and audit details below them can contain arbitrary text.
read_status() {
    local out line header running
    out=$("$PACT" status "$PROJECT") || return 1
    running='^Daemon: running \(PID (-?[0-9]+)\)$'
    header='^\[(.+)\][[:space:]]+([a-z_]+)([[:space:]]+(\$[^[:space:]]+))?$'
    {
        read -r line || return 1
        DPID=""
        if [[ "$line" =~ $running ]]; then
            DAEMON=running
            DPID="${BASH_REMATCH[1]}"
        else
            case "$line" in
                "Daemon: running") DAEMON=running ;;
                "Daemon: not running"|"Daemon: stopped") DAEMON=stopped ;;
                "Daemon: FIFO exists but process not found (stale?)") DAEMON=stale ;;
                *) return 1 ;;
            esac
        fi

        read -r line && [[ "$line" =~ $header ]] || return 1
        RUN_ID="${BASH_REMATCH[1]}"
        STATE="${BASH_REMATCH[2]}"
        COST="${BASH_REMATCH[4]}"
        [[ "$RUN_ID" == *[![:space:]]* ]] || return 1
        case "$STATE" in
            active|paused|budget_exceeded|complete|completed|certified|failed) ;;
            *) return 1 ;;
        esac

        read -r line && [[ "$line" == "Phase: "* ]] || return 1
        PHASE="${line#Phase: }"
        [[ "$PHASE" =~ ^[a-z_]+$ ]] || return 1
        REASON=""
        HEALTH=""
        while read -r line; do
            case "$line" in
                Project:*|Components:*) ;;
                "Reason: "*)
                    [[ -z "$REASON" ]] || break
                    REASON="${line#Reason: }" ;;
                "Health: "*)
                    HEALTH="${line#Health: }"
                    if [[ "$HEALTH" == *[[:lower:]]* ]]; then
                        HEALTH=$(printf '%s' "$HEALTH" | tr '[:lower:]' '[:upper:]')
                    fi
                    break ;;
                *) break ;;
            esac
        done
    } <<< "$out"
    # A verification read can also see a recovered daemon or a new phase.
    if [[ "$RUN_ID" == "$TRACKED_RUN" ]]; then
        [[ "$DAEMON" != running ]] || RESTARTED=0
        if [[ "$PHASE" != "$LAST_PHASE" && ( "$STATE" == active || "$STATE" == paused ) ]]; then
            LAST_PHASE="$PHASE"
            TAIL_DUE=1
        fi
    fi
}

verify_run() {
    read_status && [[ "$RUN_ID" == "$TRACKED_RUN" ]]
}

is_terminal() {
    case "$STATE" in
        complete|completed|certified|failed) return 0 ;;
        *) return 1 ;;
    esac
}

print_status() {
    printf '[%s]  daemon=%-8s  state=%-8s  phase=%-12s  cost=%-8s  %s\n' \
        "$(ts)" "$DAEMON" "$STATE" "$PHASE" "${COST:-\$?.??}" "$HEALTH"
}

reset_tracking() {
    TRACKED_RUN="$RUN_ID"
    LAST_PHASE="$PHASE"
    POLLS=0
    TAIL_DUE=0
    SEEN=-1
    HISTORY=""
    LAST_PROGRESS=""
    RESTARTED=0
}

# JSON keeps timestamp-looking continuation lines inside their parent entry.
# The CLI prints "No audit entries." before checking --json on an empty run.
select_entries() {
    python3 -c '
import json
import re
import sys

raw = sys.stdin.read().rstrip("\n")
try:
    rows = [] if raw == "No audit entries." else json.loads(raw)
except ValueError:
    sys.exit(1)
if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
    sys.exit(1)

def timestamp(row):
    return str(row.get("timestamp") or "")[:19]

# Only the failure tail needs to survive this poll.
stamp = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d"
last = timestamp(rows[-1]) if rows else ""
print(len(rows), last if re.fullmatch(stamp, last) else "-", json.dumps(rows[-20:]))
start = int(sys.argv[1])
if start != -1:
    for row in rows[start:]:
        action = str(row.get("action", ""))
        detail = row.get("detail", "")
        entry = f"{timestamp(row)}  {action:<20s}  {detail}"
        print("  │ " + entry.replace("\0", "\\0").replace("\n", "\n  │ "))
' "$1"
}

# The first line is metadata for the monitor. Only commit a complete read.
save_history() {
    local start="$SEEN" selected
    if [[ "$STATE" == failed ]]; then
        start=-20
    elif (( TAIL_DUE )); then
        start=-6
    fi
    selected=$(select_entries "$start" <<< "$1") || return 1
    read -r COUNT AUDIT_TS HISTORY <<< "$selected"
    [[ "$AUDIT_TS" != "-" ]] || AUDIT_TS=""
    LOG_BODY=""
    if [[ "$selected" == *$'\n'* ]]; then
        LOG_BODY="${selected#*$'\n'}"
    fi
}

print_log() {
    [[ -n "$LOG_BODY" ]] || return
    echo "  ┌─ pact log $1 ─────────────────────────"
    printf '%s\n' "$LOG_BODY"
    echo "  └──────────────────────────────────────────────────────"
}

print_components() {
    local out
    out=$("$PACT" components "$PROJECT" 2>&1) || true
    # Keep the terminal outcome even if a restart replaced the component tree.
    if is_terminal && ! (verify_run); then
        echo "  Component summary unavailable for run [$TRACKED_RUN]."
        return
    fi
    if [[ -n "$out" ]]; then
        echo "  ┌─ components ────────────────────────────────────────"
        printf '%s\n' "$out" | sed 's/^/  │ /'
        echo "  └────────────────────────────────────────────────────"
    fi
}

report_failure() {
    sep
    echo "[$(ts)] ❌  BUILD FAILED"
    sep
    if [[ -n "$LOG_BODY" ]]; then
        print_log "(last 20 entries)"
    else
        echo "  Audit history unavailable for run [$TRACKED_RUN]."
    fi
    exit 1
}

approve_interview() {
    local result code
    echo "[$(ts)] → INTERVIEW PAUSE — running: pact approve"
    result=$("$PACT" approve "$PROJECT")
    code=$?
    printf '%s\n' "$result"
    if (( code != 0 )); then
        echo "[$(ts)] pact approve failed (exit $code) — retrying next poll" >&2
        return 1
    fi
    case "${result%%$'\n'*}" in
        "Interview approved."|"Interview approved. Answer summary:"|"Already approved.") return 0 ;;
        *) return 1 ;;
    esac
}

# Approval, component display and daemon startup can all outlive this run
# or pause. Never resume a different pause or a now-failed build.
still_current() {
    local state="$STATE" phase="$PHASE" reason="$REASON"
    verify_run && [[ "$STATE" == "$state" && "$PHASE" == "$phase" && "$REASON" == "$reason" ]]
}

restart_daemon() {
    local pid="$DPID"
    (( RESTARTED )) && return
    still_current || return
    [[ "$DAEMON" != running || ( -n "$pid" && "$DPID" == "$pid" ) ]] || return
    RESTARTED=1
    echo "[$(ts)] ⚠  restarting daemon..."
    "$PACT" daemon "$PROJECT" &
    sleep 4
    still_current || return
    "$PACT" resume "$PROJECT" || return 1
}

check_hang() {
    local last now silent limit pid="$DPID" previous="$LAST_PROGRESS"
    [[ "$DPID" =~ ^[1-9][0-9]{0,9}$ ]] || return
    (( DPID <= 2147483647 )) || return
    LAST_PROGRESS="$DPID:$COUNT:$AUDIT_TS"
    if (( SEEN >= 0 )) && [[ "$LAST_PROGRESS" != "$previous" ]]; then
        return
    fi
    [[ "$STUCK_TIMEOUT" =~ ^[+]?0*([0-9]{1,18})$ ]] || return
    limit=$(( 10#${BASH_REMATCH[1]} ))
    last=$(date -j -f '%Y-%m-%dT%H:%M:%S' "$AUDIT_TS" '+%s' 2>/dev/null \
        || date -d "$AUDIT_TS" '+%s' 2>/dev/null) || return
    now=$(date '+%s') || return
    [[ "$last" =~ ^-?[0-9]+$ && "$now" =~ ^[0-9]+$ ]] || return
    silent=$(( now - last ))
    if (( silent >= limit )); then
        still_current && [[ "$DPID" == "$pid" ]] || return
        echo "[$(ts)] ⚠  SILENT HANG — no new entries for ${silent}s — restarting"
        kill "$DPID" || return
        sleep 2
        restart_daemon
        LAST_PROGRESS=""
    else
        echo "[$(ts)] ℹ  no new log entries for ${silent}s (restart at ${STUCK_TIMEOUT}s)"
    fi
}

recover() {
    if [[ "$STATE" == paused && "$PHASE" == interview &&
          "$REASON" == "Interview questions pending"* ]]; then
        approve_interview || return
        [[ "$DAEMON" != running ]] || return
    elif [[ "$STATE" == paused ]]; then
        case "$REASON" in
            [Hh]ealth\ [Cc]heck:*|[Hh]ealth\ [Gg]ate*|[Dd]ysmemic\ [Pp]ressure*) ;;
            "") [[ "$HEALTH" == CRITICAL || "$HEALTH" == DEGRADED ]] || return ;;
            *) return ;;
        esac
    elif [[ "$STATE" != active ]]; then
        return
    fi

    if [[ "$DAEMON" != running ]]; then
        restart_daemon
    elif [[ "$STATE" == paused || "$HEALTH" == CRITICAL || "$HEALTH" == DEGRADED ]]; then
        still_current || return
        echo "[$(ts)] → HEALTH GATE — running: pact resume"
        "$PACT" resume "$PROJECT"
    elif [[ -n "$AUDIT_TS" ]]; then
        check_hang
    fi
}

poll() {
    local log LOG_BODY="" AUDIT_TS="" COUNT=""
    if ! read_status; then
        echo "[$(ts)] pact status unavailable or incomplete — retrying" >&2
        return
    fi
    [[ "$RUN_ID" == "$TRACKED_RUN" ]] || reset_tracking

    # A forced restart clears the audit. Bracket the read with status calls
    # and never let a replacement run change a reported terminal outcome.
    log=$("$PACT" log "$PROJECT" --json) || log=""
    if is_terminal; then
        (verify_run) || log=""
    elif ! verify_run; then
        echo "[$(ts)] could not verify run — retrying" >&2
        return
    elif [[ "$STATE" == failed ]]; then
        # The verified snapshot may predate the failure. Keep it as a fallback
        # while fetching the final entries under the same run ID.
        [[ -z "$log" ]] || save_history "$log"
        log=$("$PACT" log "$PROJECT" --json --tail 20) || log=""
        (verify_run) || log=""
    fi
    POLLS=$(( POLLS + 1 ))
    (( POLLS % 5 == 0 )) && TAIL_DUE=1
    print_status

    if [[ -z "$log" ]] || ! save_history "$log"; then
        if [[ "$STATE" == failed && -n "$HISTORY" ]]; then
            save_history "$HISTORY"
        fi
    elif [[ "$STATE" != failed ]]; then
        if (( TAIL_DUE )); then
            print_log "(last 6 entries)"
        elif (( SEEN >= 0 && COUNT == SEEN + 1 )); then
            print_log "— 1 new entry"
        elif (( SEEN >= 0 && COUNT > SEEN )); then
            print_log "— $(( COUNT - SEEN )) new entries"
        fi
        TAIL_DUE=0
    fi

    case "$STATE" in
        complete|completed|certified)
            sep
            echo "[$(ts)] ✅  BUILD COMPLETE"
            sep
            print_components
            exit 0 ;;
    esac
    if [[ "$PHASE" == implement || "$PHASE" == integrate ]]; then
        print_components
    fi
    [[ "$STATE" != failed ]] || report_failure

    if [[ "$STATE" != active || "$DAEMON" != running ]]; then
        LAST_PROGRESS=""
    fi
    recover
    [[ -z "$COUNT" ]] || SEEN="$COUNT"
}

# ── main loop ─────────────────────────────────────────────────────────────────
sep
echo "  pact monitor"
printf "  project:  %s\n" "$PROJECT"
printf "  pact:     %s\n" "$PACT"
printf "  interval: %ss   hang-timeout: %ss   (Ctrl+C to stop)\n" "$INTERVAL" "$STUCK_TIMEOUT"
sep

TRACKED_RUN=""
while true; do
    poll
    sleep "$INTERVAL"
done
