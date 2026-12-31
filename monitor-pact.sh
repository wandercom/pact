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

# Only the run summary describes the current state. Interview answers, component
# names and audit details further down can contain the same words.
read_status() {
    local status line
    local header='^\[(.*)\][[:space:]]+([^[:space:]]+)([[:space:]]+(\$[^[:space:]]+))?'
    local running='^running( \(PID (-?[0-9]+)\))?$'
    status=$("$PACT" status "$PROJECT") || return 1

    RUN_ID="" STATE="" PHASE="" COST="" DAEMON="" DPID="" HEALTH="" REASON=""
    while IFS= read -r line; do
        case "$line" in
            "Daemon: "*)
                [[ -z "$DAEMON" ]] || return 1
                DAEMON=${line#Daemon: }
                ;;
            "["*)
                [[ -z "$STATE" && "$line" =~ $header ]] || return 1
                RUN_ID=${BASH_REMATCH[1]}
                STATE=${BASH_REMATCH[2]}
                COST=${BASH_REMATCH[4]}
                ;;
            "  Phase: "*|"Phase: "*)   PHASE=${line#*Phase: } ;;
            "  Reason: "*|"Reason: "*) REASON=${line#*Reason: } ;;
            "  Health: "*|"Health: "*)
                HEALTH=$(printf '%s' "${line#*Health: }" | tr '[:lower:]' '[:upper:]')
                ;;
            "Interview:"*|"Decomposition:"*|"Audit trail:"*) break ;;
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

# Index one snapshot so an append between counting and printing can't move the tail.
read_log() {
    local log line stamp footer latest
    local timestamp='^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}'
    AUDIT_TS=""
    log=$("$PACT" log "$PROJECT") || return 1
    LOG=$log
    ENTRY_LINES=()
    while IFS=: read -r line stamp; do
        ENTRY_LINES+=("$line")
        AUDIT_TS=$stamp
    done < <(printf '%s\n' "$LOG" | grep -noE "$timestamp")

    LOG_COUNT=${#ENTRY_LINES[@]}
    footer=${LOG##*$'\n'}
    if [[ "$footer" =~ ^([0-9]+)\ entries\ total$ ]]; then
        LOG_COUNT=${BASH_REMATCH[1]}
        LOG=${LOG%$'\n'*}
        LOG=${LOG%$'\n'}
        # A timestamp in a continuation can look just like an entry header.
        if (( LOG_COUNT != ${#ENTRY_LINES[@]} )); then
            AUDIT_TS=""
            if latest=$("$PACT" log "$PROJECT" --tail 1) && [[ "$latest" =~ $timestamp ]]; then
                AUDIT_TS=${BASH_REMATCH[0]}
            fi
        fi
    fi
}

print_log_tail() {
    local limit="$1" label="${2:-(last $1 entries)}" out="$LOG" first=1
    (( LOG_COUNT > 0 )) || return 0
    if (( LOG_COUNT > limit && LOG_COUNT == ${#ENTRY_LINES[@]} )); then
        first=${ENTRY_LINES[LOG_COUNT - limit]}
    elif (( LOG_COUNT > limit )); then
        # Only Pact can select whole entries when the rendered boundaries are ambiguous.
        out=$("$PACT" log "$PROJECT" --tail "$limit") || return 1
    fi
    echo "  ┌─ pact log $label ─────────────────────────"
    printf '%s\n' "$out" | sed -n "$first,\$s/^/  │ /p"
    echo "  └──────────────────────────────────────────────────────"
}

show_log_updates() {
    local delta=0 noun=entries
    read_log || return 1
    if [[ -n "$SEEN_LOG_ENTRIES" ]]; then
        delta=$(( LOG_COUNT - SEEN_LOG_ENTRIES ))
    fi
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

restart_daemon() {
    "$PACT" daemon "$PROJECT" &
    sleep 4
    "$PACT" resume "$PROJECT" || echo "[$(ts)] ⚠  pact resume failed" >&2
    RESTARTED=1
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
        echo "[$(ts)] → INTERVIEW PAUSE — running: pact approve"
        if ! approval=$("$PACT" approve "$PROJECT") || [[ "$approval" == "No interview found." ]]; then
            echo "[$(ts)] ⚠  pact approve failed — $approval" >&2
            return
        fi
        printf '%s\n' "$approval" | grep -E 'Q:|Daemon|approved|No daemon running' | head -6
        # Another caller may have started a daemon since the status poll.
        [[ "${approval##*$'\n'}" == "Daemon signaled to continue." ]] && return
    elif [[ "$HEALTH" == CRITICAL || "$HEALTH" == DEGRADED ]]; then
        if [[ "$DAEMON" == running ]]; then
            echo "[$(ts)] → HEALTH GATE — running: pact resume"
            "$PACT" resume "$PROJECT" 2>&1 || true
        fi
    elif [[ "$STATE" == paused ]]; then
        return
    elif [[ "$STATE" == active && "$DAEMON" == running ]]; then
        check_hang
        return
    fi

    LAST_AUDIT_TS=""
    if [[ "$DAEMON" == stopped && "$RESTARTED" == 0 ]]; then
        echo "[$(ts)] ⚠  daemon dead — restarting..."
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

# Establish the starting point without hiding history in periodic or failure reports.
LOG_COUNT=0
SEEN_LOG_ENTRIES=""
LAST_AUDIT_TS=""
if read_log; then
    SEEN_LOG_ENTRIES=$LOG_COUNT
    LAST_AUDIT_TS=$AUDIT_TS
    echo "[$(ts)] starting — $SEEN_LOG_ENTRIES existing log entries"
    sep
fi

POLL=0
LAST_PHASE=""
LAST_RUN_ID=""
RESTARTED=0

while true; do
    if ! read_status; then
        echo "[$(ts)] ⚠  could not read pact status — retrying" >&2
        sleep "$INTERVAL"
        continue
    fi
    print_status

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
            read_log || echo "[$(ts)] ⚠  pact log failed — using last available snapshot" >&2
            print_log_tail 20
            exit 1
            ;;
    esac

    (( POLL++ ))
    # A repeated missing-daemon message is the same outage until we see recovery or a new run.
    if [[ "$DAEMON" == running || "$RUN_ID" != "$LAST_RUN_ID" ]]; then
        RESTARTED=0
    fi
    LAST_RUN_ID=$RUN_ID

    # ── periodic snapshots and incremental audit entries ───────
    if (( POLL % 5 == 0 )) || [[ -n "$PHASE" && -n "$LAST_PHASE" && "$PHASE" != "$LAST_PHASE" ]]; then
        show_log_updates tail
    else
        show_log_updates
    fi

    print_components
    recover_run
    sleep "$INTERVAL"
done
