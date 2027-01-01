#!/usr/bin/env bash
# monitor-pact.sh — watch a pact daemon, show NEW log entries each poll,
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

# grep for capturing output — never returns non-zero (avoids silent script death on pipefail)
sgrep() { grep "$@" || true; }
# grep for if-condition tests — exit code matters; since there's no set -e, plain grep is safe
cgrep() { grep "$@"; }

# Only the daemon header describes the current process. The audit trail
# below it can mention earlier daemon failures.
daemon_state() {
    local line
    line=$(printf '%s\n' "$1" | sgrep -iE '^(Daemon: |No daemon)' | head -1 | tr '[:upper:]' '[:lower:]')
    case "$line" in
        "daemon: running"|"daemon: running ("*) echo running ;;
        "daemon: stopped"|"daemon: not running"|"no daemon"*) echo stopped ;;
        "daemon: fifo exists but process not found (stale?)") echo stale ;;
    esac
}

print_status() {
    local s="$1" state="$2" phase="$3" daemon="$4"
    local cost health
    cost=$(   echo "$s" | sgrep -oE '\$[0-9]+\.[0-9]+' | head -1)
    health=$( echo "$s" | sgrep -oE 'Health: [A-Z]+'  | head -1 | awk '{print $2}')
    printf '[%s]  daemon=%-8s  state=%-8s  phase=%-12s  cost=%-8s  %s\n' \
        "$(ts)" \
        "${daemon:-?}" "${state:-?}" "${phase:-?}" "${cost:-\$?.??}" "${health:-}"
}

# Use one log snapshot for display and hang detection.
read_log() {
    local out entries count rc=0
    local date_prefix='[0-9]{4}-[0-9]{2}-[0-9]{2}T'
    out=$("$PACT" log "$PROJECT") || rc=$?
    # Exclude the trailing "N entries total" summary.
    entries=$(printf '%s\n' "$out" | sgrep -E "$date_prefix")
    count=$(printf '%s\n' "$entries" | sgrep -c .)
    if (( rc != 0 )); then
        # A partial read can add entries, but can't establish a hang.
        echo "[$(ts)] WARNING: pact log failed" >&2
        CURRENT_AUDIT_TS=""
        if (( count <= LOG_COUNT )); then return; fi
    else
        CURRENT_AUDIT_TS=$(printf '%s\n' "$entries" \
            | sgrep -oE "${date_prefix}[0-9]{2}:[0-9]{2}:[0-9]{2}" | tail -1)
    fi
    LOG_ENTRIES="$entries"
    LOG_COUNT="$count"
}

print_log_tail() {
    local count="$1"
    local label="${2:-last $count entries}"
    [[ -n "$LOG_ENTRIES" ]] || return
    echo "  ┌─ pact log — $label ──────────────────────────"
    printf '%s\n' "$LOG_ENTRIES" | tail -n "$count" | sed 's/^/  │ /'
    echo "  └──────────────────────────────────────────────────────"
}

print_log_update() {
    local context="${1:-0}" delta=$(( LOG_COUNT - SEEN_LOG_LINES ))
    if (( delta > context )); then
        print_log_tail "$delta" "$delta new $([ "$delta" -eq 1 ] && echo entry || echo entries)"
    elif (( context > 0 )); then
        print_log_tail "$context"
    fi
}

print_components() {
    local out
    out=$("$PACT" components "$PROJECT" 2>&1) || true
    if [[ -n "$out" ]]; then
        echo "  ┌─ components ────────────────────────────────────────"
        echo "$out" | sed 's/^/  │ /'
        echo "  └────────────────────────────────────────────────────"
    fi
}

iso_to_epoch() {
    date -j -f '%Y-%m-%dT%H:%M:%S' "$1" '+%s' 2>/dev/null \
        || date -d "$1" '+%s' 2>/dev/null \
        || echo 0
}

# ── main loop ─────────────────────────────────────────────────────────────────
sep
echo "  pact monitor"
printf "  project:  %s\n" "$PROJECT"
printf "  pact:     %s\n" "$PACT"
printf "  interval: %ss   hang-timeout: %ss   (Ctrl+C to stop)\n" "$INTERVAL" "$STUCK_TIMEOUT"
sep

# Seed the incremental display without suppressing later log tails.
LOG_ENTRIES=""
LOG_COUNT=0
read_log
echo "[$(ts)] starting — $LOG_COUNT existing log entries already recorded"
sep

LAST_AUDIT_TS="$CURRENT_AUDIT_TS"
LAST_PHASE=""
POLL_COUNT=0

while true; do
    if ! STATUS=$("$PACT" status "$PROJECT"); then
        echo "[$(ts)] ERROR: pact status failed — retrying" >&2
        STATUS=""
    fi
    STATE=$(printf '%s\n' "$STATUS" | awk '/^\[.*\] / { sub(/^\[.*\] /, ""); print $1; exit }')
    PHASE=$(printf '%s\n' "$STATUS" | awk '$1 == "Phase:" { print $2; exit }')
    DAEMON=$(daemon_state "$STATUS")

    print_status "$STATUS" "$STATE" "$PHASE" "$DAEMON"
    SEEN_LOG_LINES="$LOG_COUNT"
    read_log

    # A terminal run takes precedence over every pause or recovery signal.
    if [[ "$STATE" == "complete" || "$STATE" == "completed" || "$STATE" == "certified" ]]; then
        sep
        echo "[$(ts)] ✅  BUILD COMPLETE"
        sep
        print_log_update
        print_components
        exit 0
    fi

    # Show the component tree even when a build phase fails.
    if [[ "$PHASE" == "implement" || "$PHASE" == "integrate" ]]; then
        print_components
    fi

    if [[ "$STATE" == "failed" ]]; then
        sep
        echo "[$(ts)] ❌  BUILD FAILED"
        sep
        print_log_tail 20
        exit 1
    fi

    # Show context periodically, without repeating or dropping new entries.
    POLL_COUNT=$(( POLL_COUNT + 1 ))
    if (( POLL_COUNT % 5 == 0 )) || \
        [[ -n "$LAST_PHASE" && -n "$PHASE" && "$PHASE" != "$LAST_PHASE" ]]; then
        print_log_update 6
    else
        print_log_update
    fi
    LAST_PHASE="${PHASE:-$LAST_PHASE}"

    # Missing or unrecognized run summaries don't authorize recovery.
    if [[ "$STATE" != "active" && "$STATE" != "paused" ]]; then
        sleep "$INTERVAL"
        continue
    fi

    # ── auto-handle pauses ────────────────────────────────────
    if echo "$STATUS" | cgrep -q "Interview questions pending"; then
        echo "[$(ts)] → INTERVIEW PAUSE — running: pact approve"
        "$PACT" approve "$PROJECT" 2>&1 | sgrep -E 'Q:|Daemon|approved' | head -6 || true
        LAST_AUDIT_TS=""
    fi

    # ── restart daemon if dead ────────────────────────────────
    if [[ "$STATE" == "active" && ( "$DAEMON" == "stopped" || "$DAEMON" == "stale" ) ]]; then
        echo "[$(ts)] ⚠  daemon dead — restarting..."
        "$PACT" daemon "$PROJECT" &
        sleep 4
        "$PACT" resume "$PROJECT" 2>/dev/null || true
        echo "[$(ts)] daemon restarted"
        LAST_AUDIT_TS=""
    elif echo "$STATUS" | cgrep -qiE 'Health: (CRITICAL|DEGRADED)'; then
        echo "[$(ts)] → HEALTH GATE — running: pact resume"
        "$PACT" resume "$PROJECT" 2>&1 || true
        LAST_AUDIT_TS=""
    fi

    # ── silent-hang detection ─────────────────────────────────
    if [[ "$STATE" == "active" && "$DAEMON" == "running" ]]; then
        if [[ -n "$CURRENT_AUDIT_TS" && -n "$LAST_AUDIT_TS" ]]; then
            if [[ "$CURRENT_AUDIT_TS" == "$LAST_AUDIT_TS" ]]; then
                LAST_EPOCH=$(iso_to_epoch "$LAST_AUDIT_TS")
                NOW_EPOCH=$(date '+%s')
                SILENT_SECS=$(( NOW_EPOCH - LAST_EPOCH ))
                if (( SILENT_SECS >= STUCK_TIMEOUT )); then
                    echo "[$(ts)] ⚠  SILENT HANG — no new entries for ${SILENT_SECS}s — restarting"
                    # Only signal a positive PID from the running daemon header.
                    DPID=$(printf '%s\n' "$STATUS" \
                        | sed -nE 's/^Daemon: running \(PID ([1-9][0-9]*)\)$/\1/p' | head -1)
                    if [[ -n "$DPID" ]]; then
                        kill "$DPID" 2>/dev/null || true
                        sleep 2
                    fi
                    "$PACT" daemon "$PROJECT" &
                    sleep 4
                    "$PACT" resume "$PROJECT" 2>/dev/null || true
                    echo "[$(ts)] daemon restarted after hang"
                    LAST_AUDIT_TS=""
                else
                    echo "[$(ts)] ℹ  no new log entries for ${SILENT_SECS}s (restart at ${STUCK_TIMEOUT}s)"
                fi
            else
                LAST_AUDIT_TS="$CURRENT_AUDIT_TS"
            fi
        elif [[ -n "$CURRENT_AUDIT_TS" ]]; then
            LAST_AUDIT_TS="$CURRENT_AUDIT_TS"
        fi
    fi

    sleep "$INTERVAL"
done
