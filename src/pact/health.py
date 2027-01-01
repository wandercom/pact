"""Dysmemic pressure detection — self-monitoring for agentic pipelines.

Implements the five conditions from "Your Agentic AI Is Recreating the
Meetings It Was Supposed to Replace" as runtime checks. Prevents pact
from becoming the pipeline that spent $50 on planning and shipped nothing.

Key metrics:
- Output-to-planning ratio: are we generating or just coordinating?
- Rejection rate: are agents optimizing for each other's approval?
- Budget velocity: useful output per dollar spent
- Phase balance: is any phase consuming disproportionate budget?
- Graceful degradation: do component failures cascade or contain?
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

logger = logging.getLogger(__name__)


# ── Health Status ──────────────────────────────────────────────────


class HealthStatus(StrEnum):
    """Overall health assessment."""
    healthy = "healthy"
    warning = "warning"
    critical = "critical"


class HealthCondition(StrEnum):
    """The five conditions from the article, plus operational checks."""
    # Article's five conditions
    room_to_improve = "room_to_improve"
    nonlinear_integration = "nonlinear_integration"
    variance_reaches_target = "variance_reaches_target"
    gain_outweighs_cost = "gain_outweighs_cost"
    graceful_degradation = "graceful_degradation"
    # Operational checks
    output_planning_ratio = "output_planning_ratio"
    rejection_rate = "rejection_rate"
    budget_velocity = "budget_velocity"
    phase_balance = "phase_balance"
    # Register consistency (Papers 35-39)
    register_drift = "register_drift"


# ── Metrics Tracking ───────────────────────────────────────────────


@dataclass
class PhaseTokens:
    """Token usage for a single phase."""
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class HealthMetrics:
    """Running metrics for dysmemic pressure detection.

    Tracks token spend by category (planning vs generation),
    rejection/revision counts, and per-phase budget allocation.
    """

    # Token spend by category
    planning_tokens: int = 0     # Research, planning, evaluation
    generation_tokens: int = 0   # Contract authoring, test authoring, code authoring

    # Call counts by category
    planning_calls: int = 0
    generation_calls: int = 0

    # Rejection/revision tracking
    plan_revisions: int = 0
    implementation_attempts: int = 0
    implementation_failures: int = 0
    test_failures: int = 0
    test_passes: int = 0

    # Artifact counts
    contracts_produced: int = 0
    tests_produced: int = 0
    implementations_produced: int = 0

    # Component-level failure tracking
    component_failures: dict[str, int] = field(default_factory=dict)
    cascade_events: int = 0  # Times one failure triggered another

    # Register drift tracking (Papers 35-39)
    register_drift_events: int = 0  # Times register inconsistency detected
    register_checks: int = 0        # Total register consistency checks

    # Per-phase token tracking
    phase_tokens: dict[str, PhaseTokens] = field(default_factory=dict)

    # Dollar spend
    total_spend: float = 0.0
    budget_cap: float = 10.0

    def record_planning(self, input_tokens: int, output_tokens: int) -> None:
        """Record tokens spent on planning/research/evaluation."""
        self.planning_tokens += input_tokens + output_tokens
        self.planning_calls += 1

    def record_generation(self, input_tokens: int, output_tokens: int) -> None:
        """Record tokens spent on actual artifact generation."""
        self.generation_tokens += input_tokens + output_tokens
        self.generation_calls += 1

    def record_phase_tokens(
        self, phase: str, input_tokens: int, output_tokens: int,
    ) -> None:
        """Record tokens for a specific phase."""
        if phase not in self.phase_tokens:
            self.phase_tokens[phase] = PhaseTokens()
        pt = self.phase_tokens[phase]
        pt.input_tokens += input_tokens
        pt.output_tokens += output_tokens
        pt.calls += 1

    def record_revision(self) -> None:
        self.plan_revisions += 1

    def record_attempt(self, success: bool) -> None:
        self.implementation_attempts += 1
        if not success:
            self.implementation_failures += 1

    def record_test_run(self, passed: int, failed: int) -> None:
        self.test_passes += passed
        self.test_failures += failed

    def record_component_failure(self, component_id: str) -> None:
        self.component_failures[component_id] = (
            self.component_failures.get(component_id, 0) + 1
        )

    def record_cascade(self) -> None:
        self.cascade_events += 1

    def record_register_check(self, drifted: bool) -> None:
        """Record a register consistency check result."""
        self.register_checks += 1
        if drifted:
            self.register_drift_events += 1

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe dict for persistence in RunState."""
        return {
            "planning_tokens": self.planning_tokens,
            "generation_tokens": self.generation_tokens,
            "planning_calls": self.planning_calls,
            "generation_calls": self.generation_calls,
            "plan_revisions": self.plan_revisions,
            "implementation_attempts": self.implementation_attempts,
            "implementation_failures": self.implementation_failures,
            "test_failures": self.test_failures,
            "test_passes": self.test_passes,
            "contracts_produced": self.contracts_produced,
            "tests_produced": self.tests_produced,
            "implementations_produced": self.implementations_produced,
            "component_failures": dict(self.component_failures),
            "cascade_events": self.cascade_events,
            "register_drift_events": self.register_drift_events,
            "register_checks": self.register_checks,
            "phase_tokens": {
                phase: {
                    "input_tokens": pt.input_tokens,
                    "output_tokens": pt.output_tokens,
                    "calls": pt.calls,
                }
                for phase, pt in self.phase_tokens.items()
            },
            "total_spend": self.total_spend,
            "budget_cap": self.budget_cap,
        }

    @classmethod
    def from_dict(cls, data: dict) -> HealthMetrics:
        """Deserialize from a dict. Tolerant of missing keys."""
        if not data:
            return cls()
        phase_tokens = {}
        for phase, pt_data in data.get("phase_tokens", {}).items():
            phase_tokens[phase] = PhaseTokens(
                input_tokens=pt_data.get("input_tokens", 0),
                output_tokens=pt_data.get("output_tokens", 0),
                calls=pt_data.get("calls", 0),
            )
        return cls(
            planning_tokens=data.get("planning_tokens", 0),
            generation_tokens=data.get("generation_tokens", 0),
            planning_calls=data.get("planning_calls", 0),
            generation_calls=data.get("generation_calls", 0),
            plan_revisions=data.get("plan_revisions", 0),
            implementation_attempts=data.get("implementation_attempts", 0),
            implementation_failures=data.get("implementation_failures", 0),
            test_failures=data.get("test_failures", 0),
            test_passes=data.get("test_passes", 0),
            contracts_produced=data.get("contracts_produced", 0),
            tests_produced=data.get("tests_produced", 0),
            implementations_produced=data.get("implementations_produced", 0),
            component_failures=data.get("component_failures", {}),
            cascade_events=data.get("cascade_events", 0),
            register_drift_events=data.get("register_drift_events", 0),
            register_checks=data.get("register_checks", 0),
            phase_tokens=phase_tokens,
            total_spend=data.get("total_spend", 0.0),
            budget_cap=data.get("budget_cap", 10.0),
        )

    @property
    def output_planning_ratio(self) -> float:
        """Ratio of generation tokens to planning tokens.

        > 1.0 means more generation than planning (healthy).
        < 1.0 means more planning than generation (warning).
        Infinite if no planning (healthy edge case).
        """
        if self.planning_tokens == 0:
            return float("inf") if self.generation_tokens > 0 else 0.0
        return self.generation_tokens / self.planning_tokens

    @property
    def rejection_rate(self) -> float:
        """Fraction of attempts that failed (0.0 - 1.0)."""
        total = self.implementation_attempts
        if total == 0:
            return 0.0
        return self.implementation_failures / total

    @property
    def test_pass_rate(self) -> float:
        """Fraction of tests that passed (0.0 - 1.0)."""
        total = self.test_passes + self.test_failures
        if total == 0:
            return 0.0
        return self.test_passes / total

    @property
    def budget_velocity(self) -> float:
        """Useful artifacts per dollar spent."""
        if self.total_spend <= 0:
            return 0.0
        useful = self.contracts_produced + self.tests_produced + self.implementations_produced
        return useful / self.total_spend

    @property
    def register_drift_rate(self) -> float:
        """Fraction of register checks that detected drift (0.0 - 1.0)."""
        if self.register_checks == 0:
            return 0.0
        return self.register_drift_events / self.register_checks

    @property
    def artifacts_produced(self) -> int:
        return self.contracts_produced + self.tests_produced + self.implementations_produced

    @property
    def total_tokens(self) -> int:
        return self.planning_tokens + self.generation_tokens


# ── Health Findings ────────────────────────────────────────────────


@dataclass
class HealthFinding:
    """A single health check result."""
    condition: HealthCondition
    status: HealthStatus
    message: str
    metric_value: float = 0.0
    threshold: float = 0.0


@dataclass
class HealthReport:
    """Complete health assessment."""
    findings: list[HealthFinding] = field(default_factory=list)
    phase: str = ""

    @property
    def overall_status(self) -> HealthStatus:
        if any(f.status == HealthStatus.critical for f in self.findings):
            return HealthStatus.critical
        if any(f.status == HealthStatus.warning for f in self.findings):
            return HealthStatus.warning
        return HealthStatus.healthy

    @property
    def critical_findings(self) -> list[HealthFinding]:
        return [f for f in self.findings if f.status == HealthStatus.critical]

    @property
    def warning_findings(self) -> list[HealthFinding]:
        return [f for f in self.findings if f.status == HealthStatus.warning]


# ── Health Checks ──────────────────────────────────────────────────

# Thresholds — configurable, sane defaults
OUTPUT_PLANNING_RATIO_WARNING = 0.5    # Below this = more planning than generation
OUTPUT_PLANNING_RATIO_CRITICAL = 0.25  # Below this = 4x more planning than generation
REJECTION_RATE_WARNING = 0.5           # 50%+ rejection rate
REJECTION_RATE_CRITICAL = 0.8          # 80%+ rejection rate
BUDGET_VELOCITY_WARNING = 1.0          # Less than 1 artifact per dollar
BUDGET_VELOCITY_CRITICAL = 0.25        # Less than 0.25 artifacts per dollar
PHASE_BALANCE_WARNING = 0.4            # Single phase consuming 40%+ of tokens
PHASE_BALANCE_CRITICAL = 0.6           # Single phase consuming 60%+ of tokens
CASCADE_WARNING = 2                    # 2+ cascade events
CASCADE_CRITICAL = 5                   # 5+ cascade events
COMPONENT_FAILURE_THRESHOLD = 3        # Same component failing 3+ times
REGISTER_DRIFT_WARNING = 0.2           # 20%+ of checks show drift
REGISTER_DRIFT_CRITICAL = 0.5          # 50%+ of checks show drift


_PRE_ARTIFACT_PHASES = {"interview", "shape"}
_PRE_IMPLEMENTATION_PHASES = _PRE_ARTIFACT_PHASES | {
    "decompose", "contract", "test", "validate", "preflight",
}

# The variance and cost safeguards can pause a run even before generation
# starts. Keep their existing exemptions separate from metric reporting.
_VARIANCE_AND_COST_EXEMPT_PHASES = {
    "interview", "shape", "decompose", "contract", "preflight",
    "integrate", "arbiter", "polish", "retrospective", "complete",
}


def _ratio_can_pause(phase: str) -> bool:
    # Health runs after phase gates. A cumulative ratio from earlier attempts
    # must not block a decomposition retry or replace a gate's decision.
    return not phase or phase in {"implement", "diagnose"}


def check_health(
    metrics: HealthMetrics,
    thresholds: dict[str, float] | None = None,
    phase: str = "",
) -> HealthReport:
    """Run all health checks against current metrics.

    Args:
        metrics: Current health metrics.
        thresholds: Optional per-project threshold overrides. Keys match
            the module-level constant names (lowercase), e.g.:
            {"output_planning_ratio_warning": 0.3, "rejection_rate_critical": 0.9}
        phase: Output ratio and budget velocity start at decompose.
            Register drift starts at implement. Omit the phase to run
            all checks.

    Returns a HealthReport with findings for each condition.
    This is pact's immune system — it detects the organizational
    dysfunction patterns the article describes and flags them before
    they consume the budget.
    """
    t = thresholds or {}
    findings = [
        _check_rejection_rate(metrics, t),
        _check_phase_balance(metrics, t),
        _check_graceful_degradation(metrics, t),
    ]
    if phase not in _PRE_IMPLEMENTATION_PHASES:
        findings.append(_check_register_drift(metrics, t))

    if phase not in _PRE_ARTIFACT_PHASES:
        artifact_findings = [
            _check_output_planning_ratio(metrics, t, phase),
            _check_budget_velocity(metrics, t, phase),
        ]
        # The scheduler saves only the first three critical findings. Keep
        # advisory artifact checks from displacing existing alerts.
        if _ratio_can_pause(phase):
            findings = artifact_findings + findings
        else:
            findings.extend(artifact_findings)

    findings.extend(_check_five_conditions(
        metrics, skip_variance_and_cost=phase in _VARIANCE_AND_COST_EXEMPT_PHASES,
    ))

    report = HealthReport(findings=findings, phase=phase)

    # Log warnings
    for f in report.critical_findings:
        logger.warning("HEALTH CRITICAL: [%s] %s", f.condition, f.message)
    for f in report.warning_findings:
        logger.info("HEALTH WARNING: [%s] %s", f.condition, f.message)

    return report


def _nonfinite(value: object) -> bool:
    """Avoid converting arbitrarily large integer counts or thresholds to float."""
    return isinstance(value, float) and not math.isfinite(value)


def _artifact_threshold(value: object, default: float, phase: str = "") -> float:
    """Project config forwards raw YAML values, including quoted numbers."""
    if phase and _nonfinite(value):
        return default
    if not isinstance(value, str):
        return value if isinstance(value, (int, float)) else default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def _unavailable_metric(condition: HealthCondition) -> HealthFinding:
    """An untyped snapshot can contain nulls or counts outside float range."""
    return HealthFinding(
        condition=condition,
        status=HealthStatus.healthy,
        message="Insufficient data to calculate this metric",
    )


def _format_token_count(count: int, spec: str = "") -> str:
    """An accumulated counter can cross Python's integer display limit."""
    try:
        return format(count, spec)
    except ValueError:
        return format(Decimal(count), spec)


def _check_output_planning_ratio(
    metrics: HealthMetrics, t: dict[str, float] | None = None, phase: str = "",
) -> HealthFinding:
    """Check if we're generating more than we're planning.

    The article's pipeline spent $50 on planning and produced nothing.
    This catches that pattern early.
    """
    t = t or {}
    try:
        ratio = metrics.output_planning_ratio
    except OverflowError:
        return _unavailable_metric(HealthCondition.output_planning_ratio)

    # Zero planning with positive generation intentionally yields infinity.
    if phase and (
        _nonfinite(metrics.planning_tokens)
        or _nonfinite(metrics.generation_tokens)
        or (metrics.planning_tokens != 0 and _nonfinite(ratio))
    ):
        return _unavailable_metric(HealthCondition.output_planning_ratio)

    # Not enough data yet — no generation has started, or insufficient total tokens
    if metrics.total_tokens < 1000 or metrics.generation_tokens == 0:
        return HealthFinding(
            condition=HealthCondition.output_planning_ratio,
            status=HealthStatus.healthy,
            message="Insufficient data for output/planning ratio",
            metric_value=ratio,
        )

    crit = _artifact_threshold(
        t.get("output_planning_ratio_critical"), OUTPUT_PLANNING_RATIO_CRITICAL, phase,
    )
    if ratio < crit:
        planning = _format_token_count(metrics.planning_tokens)
        generation = _format_token_count(metrics.generation_tokens)
        return HealthFinding(
            condition=HealthCondition.output_planning_ratio,
            status=HealthStatus.critical,
            message=f"Planning dominates generation {ratio:.2f}x — "
                    f"spending {planning} tokens planning vs {generation} generating. "
                    f"This is the $50-planning-zero-output pattern.",
            metric_value=ratio,
            threshold=crit,
        )

    warn = _artifact_threshold(
        t.get("output_planning_ratio_warning"), OUTPUT_PLANNING_RATIO_WARNING, phase,
    )
    if ratio < warn:
        return HealthFinding(
            condition=HealthCondition.output_planning_ratio,
            status=HealthStatus.warning,
            message=f"Planning heavy: {ratio:.2f}x generation/planning ratio. "
                    f"Consider reducing plan revisions.",
            metric_value=ratio,
            threshold=warn,
        )

    return HealthFinding(
        condition=HealthCondition.output_planning_ratio,
        status=HealthStatus.healthy,
        message=f"Output/planning ratio: {ratio:.2f}x",
        metric_value=ratio,
    )


def _check_rejection_rate(metrics: HealthMetrics, t: dict[str, float] | None = None) -> HealthFinding:
    """Check if agents are rejecting too much of each other's work.

    The article's pipeline rejected 87% of submissions. Selection pressure
    was optimizing for inter-agent approval, not outcomes.
    """
    t = t or {}
    rate = metrics.rejection_rate
    warn = t.get("rejection_rate_warning", REJECTION_RATE_WARNING)
    crit = t.get("rejection_rate_critical", REJECTION_RATE_CRITICAL)

    if metrics.implementation_attempts < 2:
        return HealthFinding(
            condition=HealthCondition.rejection_rate,
            status=HealthStatus.healthy,
            message="Insufficient attempts for rejection rate",
            metric_value=rate,
        )

    if rate >= crit:
        return HealthFinding(
            condition=HealthCondition.rejection_rate,
            status=HealthStatus.critical,
            message=f"Rejection rate {rate:.0%} — agents rejecting {metrics.implementation_failures}/"
                    f"{metrics.implementation_attempts} attempts. "
                    f"Selection pressure is on process compliance, not outcomes.",
            metric_value=rate,
            threshold=crit,
        )

    if rate >= warn:
        return HealthFinding(
            condition=HealthCondition.rejection_rate,
            status=HealthStatus.warning,
            message=f"Rejection rate {rate:.0%} — review if contracts are overly strict.",
            metric_value=rate,
            threshold=warn,
        )

    return HealthFinding(
        condition=HealthCondition.rejection_rate,
        status=HealthStatus.healthy,
        message=f"Rejection rate: {rate:.0%}",
        metric_value=rate,
    )


def _check_budget_velocity(
    metrics: HealthMetrics, t: dict[str, float] | None = None, phase: str = "",
) -> HealthFinding:
    """Check useful output per dollar.

    If velocity drops below threshold, the system is churning without
    producing value — coordination cost exceeds execution value.
    """
    t = t or {}
    try:
        if phase and (
            _nonfinite(metrics.total_spend) or _nonfinite(metrics.artifacts_produced)
        ):
            return _unavailable_metric(HealthCondition.budget_velocity)
        velocity = metrics.budget_velocity
    except (TypeError, OverflowError):
        return _unavailable_metric(HealthCondition.budget_velocity)

    # Even a finite spend below the minimum can overflow the quotient.
    if metrics.total_spend < 0.10:
        return HealthFinding(
            condition=HealthCondition.budget_velocity,
            status=HealthStatus.healthy,
            message="Insufficient spend for velocity check",
            metric_value=velocity,
        )

    if phase and _nonfinite(velocity):
        return _unavailable_metric(HealthCondition.budget_velocity)

    crit = _artifact_threshold(
        t.get("budget_velocity_critical"), BUDGET_VELOCITY_CRITICAL, phase,
    )
    if velocity < crit:
        # Integer division can succeed even when dollar formatting overflows.
        try:
            spend = f"{metrics.total_spend:.2f}"
        except OverflowError:
            return _unavailable_metric(HealthCondition.budget_velocity)
        return HealthFinding(
            condition=HealthCondition.budget_velocity,
            status=HealthStatus.critical,
            message=f"Budget velocity {velocity:.2f} artifacts/$ — "
                    f"spent ${spend} for {metrics.artifacts_produced} artifacts. "
                    f"Coordination complexity exceeds execution value.",
            metric_value=velocity,
            threshold=crit,
        )

    warn = _artifact_threshold(
        t.get("budget_velocity_warning"), BUDGET_VELOCITY_WARNING, phase,
    )
    if velocity < warn:
        return HealthFinding(
            condition=HealthCondition.budget_velocity,
            status=HealthStatus.warning,
            message=f"Budget velocity {velocity:.2f} artifacts/$ — below target.",
            metric_value=velocity,
            threshold=warn,
        )

    return HealthFinding(
        condition=HealthCondition.budget_velocity,
        status=HealthStatus.healthy,
        message=f"Budget velocity: {velocity:.2f} artifacts/$",
        metric_value=velocity,
    )


def _check_phase_balance(metrics: HealthMetrics, t: dict[str, float] | None = None) -> HealthFinding:
    """Check if any single phase dominates token consumption.

    If interview/decompose phases consume 60%+ of tokens, the architecture
    is inverted — coordination layer is heavier than execution layer.
    """
    t = t or {}
    if not metrics.phase_tokens:
        return HealthFinding(
            condition=HealthCondition.phase_balance,
            status=HealthStatus.healthy,
            message="Insufficient data for phase balance check",
        )

    # Use phase-level token totals (these may differ from planning/generation tokens)
    total = sum(pt.total_tokens for pt in metrics.phase_tokens.values())
    if total < 1000:
        return HealthFinding(
            condition=HealthCondition.phase_balance,
            status=HealthStatus.healthy,
            message="Insufficient data for phase balance check",
        )
    worst_phase = ""
    worst_ratio = 0.0

    num_phases = len(metrics.phase_tokens)
    # Fair share: with N phases, each should get ~1/N of tokens.
    # Only flag when a phase significantly exceeds its fair share.
    fair_share = 1.0 / num_phases if num_phases > 1 else 1.0

    for phase, pt in metrics.phase_tokens.items():
        ratio = pt.total_tokens / total if total > 0 else 0
        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_phase = phase

    # Excess over fair share matters more than raw ratio
    excess = worst_ratio - fair_share if num_phases > 1 else 0.0

    pb_crit = t.get("phase_balance_critical", PHASE_BALANCE_CRITICAL)
    pb_warn = t.get("phase_balance_warning", PHASE_BALANCE_WARNING)

    # Only flag planning/coordination phases — implement/integrate/polish dominating is expected.
    # decompose also does contract+test authoring so it legitimately consumes many tokens.
    _EXECUTION_PHASES = {"decompose", "implement", "integrate", "polish", "retrospective", "complete"}
    if worst_phase in _EXECUTION_PHASES:
        return HealthFinding(
            condition=HealthCondition.phase_balance,
            status=HealthStatus.healthy,
            message=f"Phase balance OK — execution phase '{worst_phase}' dominates at {worst_ratio:.0%} (expected).",
            metric_value=worst_ratio,
        )

    if worst_ratio >= pb_crit and excess > 0.1:
        return HealthFinding(
            condition=HealthCondition.phase_balance,
            status=HealthStatus.critical,
            message=f"Phase '{worst_phase}' consuming {worst_ratio:.0%} of all tokens. "
                    f"Architecture is inverted — simplify coordination.",
            metric_value=worst_ratio,
            threshold=pb_crit,
        )

    if worst_ratio >= pb_warn and excess > 0.1:
        return HealthFinding(
            condition=HealthCondition.phase_balance,
            status=HealthStatus.warning,
            message=f"Phase '{worst_phase}' consuming {worst_ratio:.0%} of tokens.",
            metric_value=worst_ratio,
            threshold=pb_warn,
        )

    return HealthFinding(
        condition=HealthCondition.phase_balance,
        status=HealthStatus.healthy,
        message=f"Phase balance OK (max: {worst_phase} at {worst_ratio:.0%})",
        metric_value=worst_ratio,
    )


def _check_graceful_degradation(metrics: HealthMetrics, t: dict[str, float] | None = None) -> HealthFinding:
    """Check condition 5: failures must not cascade.

    If one component's failure triggers failures in others, the system
    has brittle handoffs — the fifth condition is violated.
    """
    t = t or {}
    casc_crit = int(t.get("cascade_critical", CASCADE_CRITICAL))
    casc_warn = int(t.get("cascade_warning", CASCADE_WARNING))
    comp_fail_thresh = int(t.get("component_failure_threshold", COMPONENT_FAILURE_THRESHOLD))

    if metrics.cascade_events >= casc_crit:
        return HealthFinding(
            condition=HealthCondition.graceful_degradation,
            status=HealthStatus.critical,
            message=f"{metrics.cascade_events} cascade events — failures are propagating. "
                    f"Add isolation between components.",
            metric_value=float(metrics.cascade_events),
            threshold=float(casc_crit),
        )

    if metrics.cascade_events >= casc_warn:
        return HealthFinding(
            condition=HealthCondition.graceful_degradation,
            status=HealthStatus.warning,
            message=f"{metrics.cascade_events} cascade events detected.",
            metric_value=float(metrics.cascade_events),
            threshold=float(casc_warn),
        )

    # Check for repeated single-component failures
    repeat_failures = {
        cid: count for cid, count in metrics.component_failures.items()
        if count >= comp_fail_thresh
    }
    if repeat_failures:
        return HealthFinding(
            condition=HealthCondition.graceful_degradation,
            status=HealthStatus.warning,
            message=f"Repeated failures: {repeat_failures}. "
                    f"Consider simplifying or skipping these components.",
            metric_value=float(max(repeat_failures.values())),
        )

    return HealthFinding(
        condition=HealthCondition.graceful_degradation,
        status=HealthStatus.healthy,
        message="No cascade events or repeated failures",
    )


def _check_register_drift(metrics: HealthMetrics, t: dict[str, float] | None = None) -> HealthFinding:
    """Check if agents are drifting from their established processing register.

    Papers 35-39 established that register (processing mode) is the
    representational hub that domain anchors to. When an agent drifts
    from rigorous-analytical into exploratory-generative mid-task,
    coordination failure follows — but register drift is detectable
    before it surfaces as wrong output.
    """
    t = t or {}
    rate = metrics.register_drift_rate
    warn = t.get("register_drift_warning", REGISTER_DRIFT_WARNING)
    crit = t.get("register_drift_critical", REGISTER_DRIFT_CRITICAL)

    if metrics.register_checks < 2:
        return HealthFinding(
            condition=HealthCondition.register_drift,
            status=HealthStatus.healthy,
            message="Insufficient data for register drift check",
            metric_value=rate,
        )

    if rate >= crit:
        return HealthFinding(
            condition=HealthCondition.register_drift,
            status=HealthStatus.critical,
            message=f"Register drift rate {rate:.0%} — "
                    f"{metrics.register_drift_events}/{metrics.register_checks} checks "
                    f"show agents departing from established processing mode. "
                    f"Coordination failure is upstream of output failure.",
            metric_value=rate,
            threshold=crit,
        )

    if rate >= warn:
        return HealthFinding(
            condition=HealthCondition.register_drift,
            status=HealthStatus.warning,
            message=f"Register drift rate {rate:.0%} — "
                    f"agents may be departing from established processing mode.",
            metric_value=rate,
            threshold=warn,
        )

    return HealthFinding(
        condition=HealthCondition.register_drift,
        status=HealthStatus.healthy,
        message=f"Register consistency: {1.0 - rate:.0%} stable",
        metric_value=rate,
    )


def _check_five_conditions(
    metrics: HealthMetrics,
    skip_variance_and_cost: bool = False,
) -> list[HealthFinding]:
    """Check the article's five formal conditions for calibrated variance.

    1. Room to improve — are there uncovered functions or failing tests?
    2. Nonlinear integration — is the integration function using contracts, not pass-through?
    3. Variance reaches target — is budget reaching the right phases?
    4. Gain outweighs cost — are we producing more value than we're consuming?
    5. Graceful degradation — already checked above, included for completeness.

    Conditions 3 and 4 have separate pause safeguards because the scheduler
    can count all tokens as planning even when decompose produces artifacts.
    """
    findings = []

    # Condition 1: Room to improve
    # If everything is passing and covered, no benefit to variance
    if metrics.artifacts_produced > 0 and metrics.test_pass_rate == 1.0 and metrics.rejection_rate == 0.0:
        findings.append(HealthFinding(
            condition=HealthCondition.room_to_improve,
            status=HealthStatus.healthy,
            message="All tests passing, no rejections — system is stable. "
                    "Variance benefits diminish in stable systems.",
            metric_value=1.0,
        ))
    else:
        findings.append(HealthFinding(
            condition=HealthCondition.room_to_improve,
            status=HealthStatus.healthy,
            message=f"Room to improve: {metrics.test_failures} test failures, "
                    f"{metrics.implementation_failures} impl failures — variance can help.",
            metric_value=0.0,
        ))

    # Condition 3: Variance reaches target
    # If all budget is going to planning, variance never touches the actual code.
    generation_pct = (
        metrics.generation_tokens / metrics.total_tokens
        if metrics.total_tokens > 0 else 0.5
    )
    if skip_variance_and_cost:
        findings.append(HealthFinding(
            condition=HealthCondition.variance_reaches_target,
            status=HealthStatus.healthy,
            message="Generation share check does not apply in this phase.",
            metric_value=generation_pct,
        ))
    elif generation_pct < 0.2 and metrics.total_tokens > 5000:
        findings.append(HealthFinding(
            condition=HealthCondition.variance_reaches_target,
            status=HealthStatus.critical,
            message=f"Only {generation_pct:.0%} of tokens reach generation. "
                    f"Variance is trapped in the planning layer.",
            metric_value=generation_pct,
            threshold=0.2,
        ))
    else:
        findings.append(HealthFinding(
            condition=HealthCondition.variance_reaches_target,
            status=HealthStatus.healthy,
            message=f"Generation receives {generation_pct:.0%} of tokens.",
            metric_value=generation_pct,
        ))

    # Condition 4: Gain outweighs cost
    if skip_variance_and_cost:
        findings.append(HealthFinding(
            condition=HealthCondition.gain_outweighs_cost,
            status=HealthStatus.healthy,
            message="Gain vs. cost check does not apply in this phase.",
            metric_value=0.0,
        ))
    elif metrics.total_spend > 1.0 and metrics.artifacts_produced == 0:
        findings.append(HealthFinding(
            condition=HealthCondition.gain_outweighs_cost,
            status=HealthStatus.critical,
            message=f"Spent ${metrics.total_spend:.2f} with zero artifacts produced. "
                    f"This is the meeting-that-replaces-work pattern.",
            metric_value=0.0,
            threshold=1.0,
        ))
    elif metrics.total_spend > 0 and metrics.budget_velocity < 0.5:
        findings.append(HealthFinding(
            condition=HealthCondition.gain_outweighs_cost,
            status=HealthStatus.warning,
            message=f"Cost/benefit ratio marginal: {metrics.budget_velocity:.2f} artifacts/$.",
            metric_value=metrics.budget_velocity,
            threshold=0.5,
        ))
    else:
        findings.append(HealthFinding(
            condition=HealthCondition.gain_outweighs_cost,
            status=HealthStatus.healthy,
            message="Gain outweighs cost" + (
                f": {metrics.budget_velocity:.1f} artifacts/$"
                if metrics.total_spend > 0 else ""
            ),
        ))

    return findings


# ── Render ─────────────────────────────────────────────────────────


def render_health_report(report: HealthReport) -> str:
    """Render health report as human-readable text."""
    lines = []
    status = report.overall_status
    lines.append(f"Health: {status.value.upper()}")
    lines.append("")

    if report.critical_findings:
        lines.append("CRITICAL:")
        for f in report.critical_findings:
            lines.append(f"  [{f.condition}] {f.message}")
        lines.append("")

    if report.warning_findings:
        lines.append("WARNING:")
        for f in report.warning_findings:
            lines.append(f"  [{f.condition}] {f.message}")
        lines.append("")

    healthy = [f for f in report.findings if f.status == HealthStatus.healthy]
    if healthy and not report.critical_findings and not report.warning_findings:
        lines.append("All checks passed.")

    return "\n".join(lines)


@dataclass
class Remedy:
    """A corrective action suggested by health analysis.

    auto=True means safe to apply without user confirmation
    (e.g. skip_cascaded protects the pipeline, informational is read-only).

    auto=False means the remedy changes user-configured behavior and
    should be proposed, not applied. The user accepts via FIFO directive:
      pact signal <project> --directive '{"type":"apply_remedy","remedy":"<kind>"}'
    """
    kind: str           # "max_plan_revisions", "shaping", "skip_cascaded", "informational"
    description: str
    auto: bool = True   # Safe to auto-apply?
    fifo_hint: str = "" # Example FIFO command for user (empty if auto)
    component_ids: list[str] = field(default_factory=list)


def suggest_remedies(report: HealthReport, metrics: HealthMetrics | None = None) -> list[Remedy]:
    """Map health findings to corrective actions.

    Returns a list of Remedy objects. Remedies with auto=True are applied
    immediately by the scheduler. Remedies with auto=False are surfaced
    as proposals in the pause message for user acceptance via FIFO.
    """
    remedies: list[Remedy] = []

    for f in report.findings:
        if f.condition == HealthCondition.rejection_rate and f.status == HealthStatus.critical:
            remedies.append(Remedy(
                kind="max_plan_revisions",
                description=f"High rejection rate ({f.metric_value:.0%}) — reduce max_plan_revisions to 1",
                auto=False,
                fifo_hint='{"type":"apply_remedy","remedy":"max_plan_revisions","value":1}',
            ))

        if f.condition == HealthCondition.output_planning_ratio and f.status == HealthStatus.critical:
            plan_tok = metrics.planning_tokens if metrics else 0
            gen_tok = metrics.generation_tokens if metrics else 0
            remedies.append(Remedy(
                kind="shaping",
                description=(
                    f"Planning-heavy ratio ({f.metric_value:.2f}x) — "
                    f"{_format_token_count(plan_tok, ',')} planning vs "
                    f"{_format_token_count(gen_tok, ',')} generation tokens. "
                    f"Disable shaping to redirect budget toward generation."
                ),
                auto=False,
                fifo_hint='{"type":"apply_remedy","remedy":"shaping"}',
            ))

        if f.condition == HealthCondition.graceful_degradation and f.status == HealthStatus.critical:
            remedies.append(Remedy(
                kind="skip_cascaded",
                description="Cascade failures detected — skip pending downstream components",
                auto=False,
                fifo_hint='{"type":"apply_remedy","remedy":"skip_cascaded"}',
            ))

        if f.condition == HealthCondition.budget_velocity and f.status == HealthStatus.critical:
            spend = metrics.total_spend if metrics else 0
            artifacts = metrics.artifacts_produced if metrics else 0
            remedies.append(Remedy(
                kind="informational",
                description=(
                    f"Spent ${spend:.2f} for {artifacts} artifacts "
                    f"({f.metric_value:.2f}/$ velocity). Consider reducing scope."
                ),
                auto=True,
            ))

    return remedies


def should_abort(report: HealthReport) -> bool:
    """Check if the health report indicates the run should abort.

    Returns True if there are critical findings that indicate
    the system is in the $50-planning-zero-output failure mode.
    """
    # Post-run reports can surface critical findings without reopening the run.
    if report.phase in {"retrospective", "complete"}:
        return False

    for f in report.critical_findings:
        if f.condition == HealthCondition.gain_outweighs_cost:
            return True
        if (
            f.condition == HealthCondition.output_planning_ratio
            and _ratio_can_pause(report.phase)
        ):
            return True
        if f.condition == HealthCondition.variance_reaches_target:
            return True
    return False


# ── Health Policy (consolidated decision interface) ────────────────


@dataclass
class HealthPolicyDecision:
    """Single decision object returned by health_policy().

    Consolidates: health check, remedy suggestion, and abort decision.
    The scheduler acts on the action without knowing policy details.
    """
    action: str  # "continue" or "pause"
    report: HealthReport
    auto_remedies: list[Remedy] = field(default_factory=list)
    proposed_remedies: list[Remedy] = field(default_factory=list)
    message: str = ""


def health_policy(
    state_snapshot: dict,
    phase: str,
    thresholds: dict[str, float] | None = None,
) -> HealthPolicyDecision:
    """Single entry point for health decision-making.

    Consolidates: metrics hydration, check_health, suggest_remedies,
    should_abort. The scheduler calls this once and acts on the result.

    Args:
        state_snapshot: The state.health_snapshot dict.
        phase: Current pipeline phase (for phase-aware checks).
        thresholds: Optional override thresholds from project config.

    Returns:
        HealthPolicyDecision with action + remedies + report.
    """
    metrics = HealthMetrics.from_dict(state_snapshot)
    report = check_health(metrics, thresholds=thresholds, phase=phase)

    if report.overall_status == HealthStatus.healthy:
        return HealthPolicyDecision(
            action="continue",
            report=report,
            message="All health checks passed.",
        )

    # Unhealthy: compute remedies and decide action
    all_remedies = suggest_remedies(report, metrics)
    auto = [r for r in all_remedies if r.auto]
    proposed = [r for r in all_remedies if not r.auto]

    # The scheduler intercepts numeric zero before calling the policy. Honor
    # its opt-out for quoted zeros without changing direct numeric overrides.
    limit = (thresholds or {}).get("output_planning_ratio_critical")
    quoted_zero = (
        isinstance(limit, str)
        and _artifact_threshold(limit, OUTPUT_PLANNING_RATIO_CRITICAL, phase) == 0.0
    )
    if should_abort(report) and not (phase and quoted_zero):
        parts = []
        if auto:
            parts.append("Applied: " + "; ".join(r.description for r in auto))
        if proposed:
            parts.append("Proposed: " + "; ".join(r.description for r in proposed))
        message = ". ".join(parts) if parts else "Critical health findings, no remedies available."
        return HealthPolicyDecision(
            action="pause",
            report=report,
            auto_remedies=auto,
            proposed_remedies=proposed,
            message=f"Dysmemic pressure detected. {message}",
        )

    # Warning-level: continue but surface remedies
    return HealthPolicyDecision(
        action="continue",
        report=report,
        auto_remedies=auto,
        proposed_remedies=proposed,
        message="Health warnings detected.",
    )
