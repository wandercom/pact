"""Run state machine + JSONL audit log.

State transitions:
  active → paused          (human needed, budget warning)
  active → failed          (unrecoverable error)
  active → completed       (all components pass)
  active → budget_exceeded (dollar cap hit)
  paused → active          (resume)

Phase transitions:
  interview → shape → decompose → contract → preflight → implement → integrate → polish → retrospective → complete
  Any phase can transition to → diagnose → (back to prior phase)
  shape phase is skipped when shaping is disabled (default)
  preflight phase is skipped when backend is not claude_code
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import get_args
from uuid import uuid4

from pact.project import ProjectManager
from pact.schemas import ComponentTask, DecompositionTree, RunState, TestResults

logger = logging.getLogger(__name__)

INITIAL_PHASES = {"interview", "shape", "decompose"}


def create_run(project_dir: str) -> RunState:
    """Create a new RunState."""
    return RunState(
        id=uuid4().hex[:12],
        project_dir=project_dir,
        status="active",
        phase="interview",
        created_at=datetime.now().isoformat(),
    )


def advance_phase(state: RunState, skip_phases: set[str] | None = None) -> str:
    """Advance to the next phase. Returns the new phase name.

    Args:
        state: Current run state.
        skip_phases: Optional set of phase names to skip over.
            If the next phase is in this set, keep advancing.
    """
    phase_order = [
        "interview", "shape", "decompose", "contract",
        "preflight", "implement", "integrate", "arbiter",
        "polish", "retrospective", "complete",
    ]
    try:
        idx = phase_order.index(state.phase)
    except ValueError:
        # In diagnose or unknown phase, return to implement
        state.phase = "implement"
        return state.phase

    if idx < len(phase_order) - 1:
        idx += 1
        # Skip over phases in the skip set
        while skip_phases and idx < len(phase_order) - 1 and phase_order[idx] in skip_phases:
            idx += 1
        state.phase = phase_order[idx]
    return state.phase


def skip_to_phase(state: RunState, target: str) -> str:
    """Jump directly to a target phase, skipping intermediates."""
    state.phase = target
    return state.phase


def format_run_summary(state: RunState) -> str:
    """Format a run state as a human-readable summary."""
    lines = [
        f"[{state.id}] {state.status:15s} ${state.total_cost_usd:.4f}",
        f"  Phase: {state.phase}",
        f"  Project: {state.project_dir}",
    ]
    if state.component_tasks:
        completed = sum(1 for t in state.component_tasks if t.status == "completed")
        failed = sum(1 for t in state.component_tasks if t.status == "failed")
        total = len(state.component_tasks)
        lines.append(f"  Components: {completed}/{total} done, {failed} failed")
    if state.pause_reason:
        lines.append(f"  Reason: {state.pause_reason}")

    # Show health status from snapshot if available.
    # Read pre-computed status to avoid calling check_health()
    # (which has logging side effects inappropriate for a format function).
    if state.health_snapshot:
        try:
            status = state.health_snapshot.get("_overall_status", "")
            if status:
                lines.append(f"  Health: {status.upper()}")
                for msg in state.health_snapshot.get("_critical_findings", [])[:2]:
                    lines.append(f"    {msg}")
        except Exception:
            pass

    return "\n".join(lines)


class RunNotResumable(ValueError):
    """The run is already active or has finished."""


class RunAlreadyActive(RunNotResumable):
    """A plain CLI retry can safely acknowledge this state."""


@dataclass
class ResumeStrategy:
    """Computed strategy for resuming a failed/paused run."""
    last_checkpoint: str  # Component ID of last successful checkpoint
    completed_components: list[str] = field(default_factory=list)  # Components with passing tests on disk
    resume_phase: str = ""  # Phase to resume from
    cleared_fields: list[str] = field(default_factory=list)  # State fields that will be reset
    original_reason: str = ""
    repaired_tree: DecompositionTree | None = None
    daemon_signaled: bool = False


def compute_resume_strategy(
    state: RunState, project_dir: str | Path | ProjectManager = "",
    *, from_phase: str | None = None,
) -> ResumeStrategy:
    """Plan a resume. Only a project-backed strategy can authorize activation."""
    phases = get_args(RunState.model_fields["phase"].annotation)
    if from_phase not in (None, "") and from_phase not in phases:
        raise ValueError(f"Unknown resume phase: {from_phase!r}")
    if state.status == "active":
        raise RunAlreadyActive("Run is already active")
    if state.status == "completed":
        raise RunNotResumable("Run already completed")

    phase = from_phase or ("implement" if state.phase == "diagnose" else state.phase)
    repaired = None
    verified = []
    # A fresh run keeps the previous decomposition as planning input. Its
    # tested nodes do not describe this interview, even after --force-new.
    fresh = not state.component_tasks and state.phase in INITIAL_PHASES and phase in INITIAL_PHASES
    if project_dir and not fresh:
        project = (
            project_dir if isinstance(project_dir, ProjectManager)
            else ProjectManager(project_dir).with_audit_config()
        )
        tree = project.checkpoint_tree(state)
        verified, changed = project.reconcile_progress(tree, state.component_tasks)
        if changed:
            repaired = tree

    completed = dict.fromkeys(
        task.component_id for task in state.component_tasks if task.status == "completed"
    )
    completed.update(dict.fromkeys(verified))

    return ResumeStrategy(
        last_checkpoint=next(reversed(completed), ""),
        completed_components=list(completed),
        resume_phase=phase,
        cleared_fields=["pause_reason"],
        original_reason=state.pause_reason,
        repaired_tree=repaired,
    )


def execute_resume(state: RunState, strategy: ResumeStrategy) -> RunState:
    """Apply a validated strategy, retaining attempts and other task history."""
    completed = set(strategy.completed_components)
    known = set()
    for task in state.component_tasks:
        known.add(task.component_id)
        if task.component_id in completed:
            task.status = "completed"
    for cid in strategy.completed_components:
        if cid not in known:
            state.component_tasks.append(ComponentTask(component_id=cid, status="completed"))
    state.status = "active"
    state.pause_reason = ""
    state.phase = strategy.resume_phase
    return state


def resume_run(
    project: ProjectManager, from_phase: str | None = None, *, notify: bool = True,
) -> ResumeStrategy:
    """Validate and commit exactly one activation from the latest checkpoint."""
    project = project.with_audit_config()
    with project.locked_state() as state:
        strategy = compute_resume_strategy(state, project, from_phase=from_phase)
        detail = f"Resuming from {state.status}: {state.pause_reason}"
        execute_resume(state, strategy)
        project.commit_resume(state, detail, strategy.repaired_tree)

    if notify:
        from pact.daemon import send_signal
        try:
            strategy.daemon_signaled = send_signal(project.project_dir, "resumed")
        except OSError as exc:
            logger.warning("Run resumed, could not signal daemon: %s", exc)
    return strategy


async def run_component_group(
    component_ids: list[str],
    run: Callable[[str], Awaitable[tuple[str, TestResults] | None]],
    parallel: bool, max_concurrent: int,
) -> dict[str, TestResults]:
    """Finish checkpointing all running siblings before reporting a batch error."""
    if not parallel or len(component_ids) < 2:
        results = [await run(cid) for cid in component_ids]
        return dict(result for result in results if result is not None)

    if max_concurrent < 1:
        raise ValueError("max_concurrent must be positive")
    sem = asyncio.Semaphore(max_concurrent)
    stopped = False

    async def limited(cid: str) -> tuple[str, TestResults] | None:
        nonlocal stopped
        async with sem:
            if stopped:
                return None
            try:
                return await run(cid)
            except BaseException:
                # Drain work already running, but don't start queued agents
                # after an error (in particular, after budget exhaustion).
                stopped = True
                raise

    outcomes = await asyncio.gather(
        *(limited(cid) for cid in component_ids), return_exceptions=True,
    )
    completed = {}
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            completed[outcome[0]] = outcome[1]
    return completed


class ErrorClassification(StrEnum):
    TRANSIENT = "transient"   # API timeout, rate limit, network -> retry
    PERMANENT = "permanent"   # Budget exceeded, invalid config -> stop
    SYSTEMIC = "systemic"     # Same error across components -> escalate


def classify_error(error: Exception, context: dict | None = None) -> ErrorClassification:
    """Classify an error for retry/stop/escalate decision.

    Args:
        error: The exception to classify
        context: Optional dict with keys like "component_errors" (dict of component_id -> error type counts)

    Rules:
        - asyncio.TimeoutError, ConnectionError, OSError (network) -> TRANSIENT
        - BudgetExceeded, ValueError, FileNotFoundError, PermissionError -> PERMANENT
        - If context["component_errors"] shows 3+ components with same error type -> SYSTEMIC
        - Unknown errors default to PERMANENT (fail safe)
    """
    # Check systemic first (needs context)
    if context and "component_errors" in context:
        comp_errors = context["component_errors"]
        if len(comp_errors) >= 3:
            # Check if all have the same error type
            error_types = [type(e).__name__ for e in comp_errors.values()] if isinstance(list(comp_errors.values())[0], Exception) else list(comp_errors.values())
            from collections import Counter
            counts = Counter(error_types)
            most_common_type, most_common_count = counts.most_common(1)[0]
            if most_common_count >= 3:
                return ErrorClassification.SYSTEMIC

    # Transient errors (retriable)
    transient_types = (
        asyncio.TimeoutError,
        ConnectionError,
        ConnectionResetError,
        ConnectionRefusedError,
        ConnectionAbortedError,
    )
    if isinstance(error, transient_types):
        return ErrorClassification.TRANSIENT

    # Check for OSError with network-related errno
    if isinstance(error, OSError) and not isinstance(error, (FileNotFoundError, PermissionError)):
        return ErrorClassification.TRANSIENT

    # Check for httpx errors by class name (avoid hard import dependency)
    error_class_name = type(error).__name__
    if error_class_name in ("ConnectError", "ReadTimeout", "WriteTimeout", "PoolTimeout", "ConnectTimeout"):
        return ErrorClassification.TRANSIENT

    # Permanent errors (non-retriable)
    # BudgetExceeded, ValueError, FileNotFoundError, PermissionError, etc.
    return ErrorClassification.PERMANENT


# ── Event Sourcing ───────────────────────────────────────────────────


def rebuild_state_from_audit(audit_entries: list[dict], project_dir: str) -> RunState:
    """Rebuild RunState by replaying audit entries.

    Each audit entry has: timestamp, action, detail, and optional fields.

    Action types that affect state:
      - "interview" -> phase transitions to shape/decompose
      - "shape" or "shape_error" -> phase transitions to decompose
      - "decompose" -> creates component_tasks
      - "build" -> updates component status based on test results
      - "systemic_failure" -> sets status to paused
      - "archive" -> informational only
      - "phase_start" -> informational only

    Returns a best-effort reconstructed RunState. If no entries, returns a fresh state.
    """
    state = create_run(project_dir)

    for entry in audit_entries:
        action = entry.get("action", "")
        detail = entry.get("detail", "")

        if action == "interview":
            # Interview completed — advance past interview.
            # If detail mentions questions remaining we still advance;
            # the presence of the audit entry means the phase executed.
            state.phase = "shape"

        elif action in ("shape", "shape_error"):
            # Shape completed (or errored) — advance to decompose.
            state.phase = "decompose"

        elif action == "decompose":
            # Decomposition produced component tasks.
            # Detail may list component IDs; we don't parse them here
            # because the build entries will create tasks as needed.
            state.phase = "contract"

        elif action == "build":
            # Detail format: "comp_id: N/M passed"
            comp_id, _, result_part = detail.partition(":")
            comp_id = comp_id.strip()
            result_part = result_part.strip()

            # Parse pass/total from "N/M passed"
            all_passed = False
            if "passed" in result_part:
                fraction = result_part.split("passed")[0].strip()
                if "/" in fraction:
                    passed_str, total_str = fraction.split("/", 1)
                    try:
                        passed_count = int(passed_str.strip())
                        total_count = int(total_str.strip())
                        all_passed = (passed_count == total_count and total_count > 0)
                    except ValueError:
                        pass

            # Find or create the component task
            existing = [t for t in state.component_tasks if t.component_id == comp_id]
            if existing:
                task = existing[0]
            else:
                task = ComponentTask(component_id=comp_id)
                state.component_tasks.append(task)

            task.attempts += 1
            if all_passed:
                task.status = "completed"
            else:
                task.status = "failed"
                task.last_error = detail

            # Move phase to at least implement
            if state.phase in ("interview", "shape", "decompose", "contract"):
                state.phase = "implement"

        elif action == "systemic_failure":
            state.status = "paused"
            state.pause_reason = detail

        # "archive" and "phase_start" are informational — no state change.

    return state


def compute_audit_delta(current_state: RunState, audit_entries: list[dict]) -> list[str]:
    """Compare current persisted state against audit-reconstructed state.

    Returns list of discrepancy descriptions, empty if consistent.
    Used by ``pact doctor`` to detect state corruption.
    """
    reconstructed = rebuild_state_from_audit(audit_entries, current_state.project_dir)
    discrepancies: list[str] = []

    if current_state.phase != reconstructed.phase:
        discrepancies.append(
            f"Phase mismatch: persisted={current_state.phase}, "
            f"audit-reconstructed={reconstructed.phase}"
        )

    if current_state.status != reconstructed.status:
        discrepancies.append(
            f"Status mismatch: persisted={current_state.status}, "
            f"audit-reconstructed={reconstructed.status}"
        )

    # Compare component task counts
    persisted_completed = sum(
        1 for t in current_state.component_tasks if t.status == "completed"
    )
    reconstructed_completed = sum(
        1 for t in reconstructed.component_tasks if t.status == "completed"
    )
    if persisted_completed != reconstructed_completed:
        discrepancies.append(
            f"Completed component count mismatch: persisted={persisted_completed}, "
            f"audit-reconstructed={reconstructed_completed}"
        )

    persisted_failed = sum(
        1 for t in current_state.component_tasks if t.status == "failed"
    )
    reconstructed_failed = sum(
        1 for t in reconstructed.component_tasks if t.status == "failed"
    )
    if persisted_failed != reconstructed_failed:
        discrepancies.append(
            f"Failed component count mismatch: persisted={persisted_failed}, "
            f"audit-reconstructed={reconstructed_failed}"
        )

    return discrepancies
