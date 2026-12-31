"""Phase rules for health findings, remedies, and pauses."""

from __future__ import annotations

import asyncio
import math
from unittest.mock import AsyncMock, patch

import pytest

from pact.budget import BudgetTracker, load_pricing_file
from pact.config import load_project_config
from pact.health import (
    HealthCondition,
    HealthMetrics,
    HealthStatus,
    check_health,
    health_policy,
)
from pact.schemas import GateResult
from tests.test_approval_user_model import _scheduler
from tests.test_arbiter_human_gate import _arbiter_scheduler, _response
from tests.test_project import tmp_project as tmp_project


@pytest.fixture
def saved_metrics() -> HealthMetrics:
    """A snapshot that would trigger all three phase-dependent checks."""
    return HealthMetrics(
        planning_tokens=2000,
        generation_tokens=200,
        contracts_produced=1,
        total_spend=5.0,
        register_checks=4,
        register_drift_events=3,
    )


class TestHealthPhaseRules:
    def test_decompose_counts_artifacts_without_pausing_on_planning_tokens(self):
        decision = health_policy(
            {
                "planning_tokens": 8000,
                "generation_tokens": 0,
                "contracts_produced": 2,
                "tests_produced": 2,
                "total_spend": 2.0,
            },
            phase="decompose",
        )
        findings = {f.condition: f for f in decision.report.findings}
        assert HealthCondition.output_planning_ratio in findings
        ratio = findings[HealthCondition.output_planning_ratio]
        assert ratio.status == HealthStatus.healthy
        assert "Insufficient data" in ratio.message
        assert ratio.metric_value == 0.0
        assert HealthCondition.budget_velocity in findings
        velocity = findings[HealthCondition.budget_velocity]
        assert velocity.status == HealthStatus.healthy
        assert velocity.metric_value == 2.0
        assert decision.action == "continue"

    @pytest.mark.parametrize(
        "pricing, expected",
        [
            ('{"demo":["NaN",1.0]}', None),
            ('{"demo":[1e999,1.0]}', None),
            ('{"demo":["-Infinity",1.0]}', None),
            ('{"demo":[1000,1.0]}', 2 / 1.1),
        ],
        ids=["nan", "overflow", "negative-infinity", "finite"],
    )
    def test_decompose_velocity_from_pricing_file(self, tmp_path, pricing, expected):
        path = tmp_path / "model_pricing.json"
        path.write_text(pricing)
        input_rate, output_rate = load_pricing_file(path)["demo"]
        budget = BudgetTracker(
            input_cost_per_million=input_rate, output_cost_per_million=output_rate,
        )
        budget.record_tokens(1100, 0)
        decision = health_policy(
            {
                "planning_tokens": 1100,
                "generation_tokens": 0,
                "contracts_produced": 1,
                "tests_produced": 1,
                "total_spend": budget.project_spend,
            },
            phase="decompose",
        )
        findings = {f.condition: f for f in decision.report.findings}
        velocity = findings[HealthCondition.budget_velocity]
        ratio = findings[HealthCondition.output_planning_ratio]
        assert decision.action == "continue"
        assert not decision.auto_remedies
        assert "Insufficient data" in ratio.message
        assert velocity.status == HealthStatus.healthy
        if expected is None:
            assert not math.isfinite(budget.project_spend)
            assert "Insufficient data" in velocity.message
            assert velocity.metric_value == 0.0
        else:
            assert velocity.metric_value == pytest.approx(expected)
            assert velocity.message.startswith("Budget velocity: 1.82")

    def test_contract_reports_critical_budget_velocity(self):
        metrics = HealthMetrics(contracts_produced=1, total_spend=5.0)
        report = check_health(metrics, phase="contract")
        critical = report.critical_findings
        assert len(critical) == 1
        assert critical[0].condition == HealthCondition.budget_velocity
        assert critical[0].metric_value == 0.2

    def test_integrate_proposes_shaping_for_critical_output_ratio(self):
        decision = health_policy(
            {"planning_tokens": 2000, "generation_tokens": 200}, phase="integrate"
        )
        critical = decision.report.critical_findings
        assert len(critical) == 1
        assert critical[0].condition == HealthCondition.output_planning_ratio
        assert critical[0].metric_value == 0.1
        assert len(decision.proposed_remedies) == 1
        proposal = decision.proposed_remedies[0]
        assert proposal.kind == "shaping"
        assert not proposal.auto
        assert all(r.kind != "shaping" for r in decision.auto_remedies)

    def test_polish_warns_about_low_output_ratio(self):
        metrics = HealthMetrics(planning_tokens=3000, generation_tokens=1000)
        report = check_health(metrics, phase="polish")
        warnings = report.warning_findings
        assert len(warnings) == 1
        assert warnings[0].condition == HealthCondition.output_planning_ratio
        assert warnings[0].metric_value == pytest.approx(1 / 3)

    @pytest.mark.parametrize("value", [".nan", ".Inf", "-.INF"])
    def test_polish_uses_defaults_for_nonfinite_yaml_thresholds(self, tmp_path, value):
        (tmp_path / "pact.yaml").write_text(
            "health_thresholds:\n"
            f"  output_planning_ratio_warning: {value}\n"
            f"  output_planning_ratio_critical: {value}\n"
            f"  budget_velocity_critical: {value}\n"
        )
        config = load_project_config(tmp_path)
        metrics = HealthMetrics(
            planning_tokens=3000, generation_tokens=1000,
            contracts_produced=1, total_spend=5.0,
        )
        report = check_health(
            metrics, thresholds=config.health_thresholds, phase="polish"
        )
        warning, = report.warning_findings
        assert warning.condition == HealthCondition.output_planning_ratio
        assert warning.threshold == 0.5
        critical, = report.critical_findings
        assert critical.condition == HealthCondition.budget_velocity
        assert critical.threshold == 0.25

    def test_interview_ignores_saved_register_drift(self):
        decision = health_policy(
            {"register_checks": 4, "register_drift_events": 3}, phase="interview"
        )
        conditions = {f.condition for f in decision.report.findings}
        assert HealthCondition.register_drift not in conditions
        assert HealthCondition.output_planning_ratio not in conditions
        assert HealthCondition.budget_velocity not in conditions

    def test_shape_warns_about_cascades_without_reporting_register_drift(self):
        decision = health_policy(
            {"register_checks": 4, "register_drift_events": 4, "cascade_events": 2},
            phase="shape",
        )
        findings = {f.condition: f for f in decision.report.findings}
        assert HealthCondition.graceful_degradation in findings
        cascade = findings[HealthCondition.graceful_degradation]
        assert cascade.status == HealthStatus.warning
        assert cascade.metric_value == 2.0
        assert HealthCondition.register_drift not in findings
        assert HealthCondition.output_planning_ratio not in findings
        assert HealthCondition.budget_velocity not in findings

    @pytest.mark.parametrize("critical", [0.0, "0.0"])
    def test_shape_keeps_cascade_proposal_with_unused_ratio_limit(self, critical):
        decision = health_policy(
            {"cascade_events": 5}, phase="shape",
            thresholds={"output_planning_ratio_critical": critical},
        )
        proposal, = decision.proposed_remedies
        assert proposal.kind == "skip_cascaded"
        assert decision.action == "continue"

    def test_complete_reports_critical_output_ratio_without_pausing(self):
        decision = health_policy(
            {"planning_tokens": 2000, "generation_tokens": 200}, phase="complete"
        )
        critical = decision.report.critical_findings
        assert len(critical) == 1
        assert critical[0].condition == HealthCondition.output_planning_ratio
        assert critical[0].metric_value == 0.1
        assert decision.action == "continue"

    def test_quoted_thresholds_use_strict_boundaries(self, saved_metrics):
        thresholds = {
            "output_planning_ratio_critical": " 1E-1 ",
            "output_planning_ratio_warning": ".15",
            "budget_velocity_critical": "0.2",
            "budget_velocity_warning": "3e-1",
        }
        decision = health_policy(
            saved_metrics.to_dict(), phase="integrate", thresholds=thresholds
        )
        assert {f.condition: f.threshold for f in decision.report.warning_findings} == {
            HealthCondition.output_planning_ratio: 0.15,
            HealthCondition.budget_velocity: 0.3,
        }
        drift, = decision.report.critical_findings
        assert drift.condition == HealthCondition.register_drift
        assert drift.metric_value == 0.75
        assert decision.action == "continue"

    @pytest.mark.parametrize(
        "invalid",
        [None, "", "invalid", "NaN", "1e999", [], {}, math.nan, math.inf, -math.inf],
    )
    def test_bad_override_uses_its_own_default(self, saved_metrics, invalid):
        decision = health_policy(
            saved_metrics.to_dict(),
            phase="complete",
            thresholds={
                "output_planning_ratio_critical": invalid,
                "budget_velocity_critical": 0,
                "budget_velocity_warning": invalid,
            },
        )
        assert {f.condition: f.threshold for f in decision.report.critical_findings} == {
            HealthCondition.output_planning_ratio: 0.25,
            HealthCondition.register_drift: 0.5,
        }
        warning, = decision.report.warning_findings
        assert warning.condition == HealthCondition.budget_velocity
        assert warning.threshold == 1.0
        assert decision.action == "continue"

    @pytest.mark.parametrize(
        "snapshot, unavailable",
        [
            ({"total_spend": None}, HealthCondition.budget_velocity),
            ({"total_spend": "unknown"}, HealthCondition.budget_velocity),
            ({"total_spend": 10**400}, HealthCondition.budget_velocity),
            ({"tests_produced": 10**400}, HealthCondition.budget_velocity),
            ({"tests_produced": math.nan}, HealthCondition.budget_velocity),
            ({"contracts_produced": math.inf}, HealthCondition.budget_velocity),
            (
                {"contracts_produced": 10**308, "total_spend": 0.10},
                HealthCondition.budget_velocity,
            ),
            ({"generation_tokens": 10**400}, HealthCondition.output_planning_ratio),
            ({"planning_tokens": math.nan}, HealthCondition.output_planning_ratio),
            ({"generation_tokens": math.nan}, HealthCondition.output_planning_ratio),
            ({"generation_tokens": math.inf}, HealthCondition.output_planning_ratio),
            ({"planning_tokens": math.inf}, HealthCondition.output_planning_ratio),
            (
                {"planning_tokens": 5e-324, "generation_tokens": 1100},
                HealthCondition.output_planning_ratio,
            ),
        ],
    )
    def test_unusable_snapshot_value_preserves_other_findings(
        self, saved_metrics, snapshot, unavailable,
    ):
        decision = health_policy(
            {**saved_metrics.to_dict(), **snapshot}, phase="complete"
        )
        findings = {f.condition: f for f in decision.report.findings}
        assert "Insufficient" in findings[unavailable].message
        assert findings[unavailable].metric_value == 0.0
        assert {f.condition for f in decision.report.critical_findings} == {
            HealthCondition.output_planning_ratio,
            HealthCondition.budget_velocity,
            HealthCondition.register_drift,
        } - {unavailable}
        assert decision.action == "continue"

    @pytest.mark.parametrize("phase", ["interview", "shape"])
    def test_planning_phases_ignore_saved_output_and_drift(self, phase, saved_metrics):
        report = check_health(saved_metrics, phase=phase)
        conditions = {f.condition for f in report.findings}
        assert HealthCondition.output_planning_ratio not in conditions
        assert HealthCondition.budget_velocity not in conditions
        assert HealthCondition.register_drift not in conditions

    @pytest.mark.parametrize("phase", ["decompose", "contract", "preflight"])
    def test_artifact_checks_start_before_register_drift(self, phase, saved_metrics):
        report = check_health(saved_metrics, phase=phase)
        assert {f.condition for f in report.critical_findings} == {
            HealthCondition.output_planning_ratio,
            HealthCondition.budget_velocity,
        }
        conditions = {f.condition for f in report.findings}
        assert HealthCondition.register_drift not in conditions

    @pytest.mark.parametrize(
        "phase",
        ["implement", "integrate", "arbiter", "polish", "retrospective", "complete"],
    )
    def test_all_three_checks_run_from_implementation(self, phase, saved_metrics):
        report = check_health(saved_metrics, phase=phase)
        assert {f.condition for f in report.critical_findings} == {
            HealthCondition.output_planning_ratio,
            HealthCondition.budget_velocity,
            HealthCondition.register_drift,
        }

    def test_omitting_phase_preserves_all_three_checks(self, saved_metrics):
        report = check_health(saved_metrics)
        assert {f.condition for f in report.critical_findings} == {
            HealthCondition.output_planning_ratio,
            HealthCondition.budget_velocity,
            HealthCondition.register_drift,
        }

    @pytest.mark.parametrize("phase", ["", "implement", "diagnose"])
    def test_insufficient_spend_when_velocity_overflows(self, phase):
        metrics = HealthMetrics(contracts_produced=1, total_spend=5e-324)
        report = check_health(metrics, phase=phase)
        findings = {f.condition: f for f in report.findings}
        velocity = findings[HealthCondition.budget_velocity]
        assert velocity.message == "Insufficient spend for velocity check"
        assert velocity.metric_value == math.inf

    @pytest.mark.parametrize("phase", ["", "implement", "diagnose"])
    def test_direct_numeric_ratio_limit_keeps_cost_safeguard(self, phase):
        # Direct policy callers can use a numeric limit independently of the scheduler.
        decision = health_policy(
            {"total_spend": 1.01}, phase=phase,
            thresholds={"output_planning_ratio_critical": 0.0},
        )
        assert decision.action == "pause"
        assert HealthCondition.gain_outweighs_cost in {
            f.condition for f in decision.report.critical_findings
        }
        remedy, = decision.auto_remedies
        assert remedy.kind == "informational"

    def test_generation_without_planning_keeps_infinite_ratio(self):
        report = check_health(HealthMetrics(generation_tokens=1100), phase="integrate")
        findings = {f.condition: f for f in report.findings}
        ratio = findings[HealthCondition.output_planning_ratio]
        assert ratio.status == HealthStatus.healthy
        assert ratio.metric_value == math.inf

    @pytest.mark.parametrize("extra", [0, 1])
    def test_decompose_can_report_accumulated_planning_count(self, extra):
        metrics = HealthMetrics(planning_tokens=10**4300 - 1, generation_tokens=1)
        metrics.record_planning(extra, 0)
        decision = health_policy(metrics.to_dict(), phase="decompose")
        assert decision.action == "continue"
        ratio, = decision.report.critical_findings
        assert ratio.condition == HealthCondition.output_planning_ratio
        count = "1" + "0" * 4300 if extra else "9" * 4300
        assert f"{count} tokens planning vs 1 generating" in ratio.message
        proposal, = decision.proposed_remedies
        assert proposal.kind == "shaping"
        description = proposal.description.replace(",", "")
        assert f"{count} planning vs 1 generation" in description

    @pytest.mark.parametrize(
        "spend, count, status, value, message",
        [
            (-10**400, 1, HealthStatus.healthy, 0.0, "Insufficient spend"),
            (10**400, 1, HealthStatus.warning, 0.0, "Budget velocity 0.00"),
            (10**400, 10**400, HealthStatus.healthy, 1.0, "Budget velocity: 1.00"),
        ],
        ids=["negative", "below-target", "balanced"],
    )
    def test_no_phase_keeps_large_integer_velocity(
        self, spend, count, status, value, message,
    ):
        metrics = HealthMetrics(total_spend=spend, contracts_produced=count)
        report = check_health(metrics, thresholds={"budget_velocity_critical": 0})
        findings = {f.condition: f for f in report.findings}
        velocity = findings[HealthCondition.budget_velocity]
        assert velocity.status == status
        assert velocity.metric_value == value
        assert velocity.message.startswith(message)


def _assert_critical_ratio(snapshot):
    assert snapshot["_overall_status"] == "critical"
    assert any(
        finding.startswith("[output_planning_ratio]")
        for finding in snapshot["_critical_findings"]
    )


class TestSchedulerHealthPauses:
    @pytest.mark.parametrize(
        "critical, status",
        [
            ("0.0", "active"),
            ('"0.0"', "active"),
            ('" -0e2 "', "active"),
            ('"0.01"', "paused"),
        ],
    )
    def test_zero_threshold_keeps_health_pauses_disabled(
        self, tmp_project, critical, status,
    ):
        tmp_project.config_path.write_text(
            f"health_thresholds: {{output_planning_ratio_critical: {critical}}}\n"
        )
        scheduler = _scheduler(tmp_project)
        scheduler.project_config = load_project_config(tmp_project.project_dir)
        state = tmp_project.create_run()
        state.phase = "implement"
        # The ratio is above 0.01, but generation starvation alone can pause the run.
        state.health_snapshot = {"planning_tokens": 5000, "generation_tokens": 100}
        tmp_project.save_state(state)

        with patch.object(scheduler, "_phase_implement", return_value=state):
            asyncio.run(scheduler.run_once())

        saved = tmp_project.load_state()
        assert saved.status == status
        if status == "paused":
            assert saved.pause_reason.startswith("Health check:")
        else:
            assert not saved.pause_reason

    @pytest.mark.parametrize("critical", ["0.25", '"0.25"'], ids=["numeric", "quoted"])
    def test_complete_saves_ratio_and_drift_with_configured_threshold(
        self, tmp_project, critical,
    ):
        (tmp_project.project_dir / "pact.yaml").write_text(
            f"health_thresholds: {{output_planning_ratio_critical: {critical}}}\n"
        )
        scheduler = _scheduler(tmp_project)
        scheduler.project_config = load_project_config(tmp_project.project_dir)
        state = tmp_project.create_run()
        state.phase = "complete"
        state.health_snapshot = {
            "planning_tokens": 2000,
            "generation_tokens": 200,
            "register_checks": 4,
            "register_drift_events": 3,
        }
        tmp_project.save_state(state)

        asyncio.run(scheduler.run_once())

        saved = tmp_project.load_state()
        assert saved.status == "completed"
        assert not saved.pause_reason
        _assert_critical_ratio(saved.health_snapshot)
        assert any(
            finding.startswith("[register_drift] Register drift rate 75%")
            for finding in saved.health_snapshot["_critical_findings"]
        )

    def test_complete_summary_keeps_cascade_and_drift(self, tmp_project, saved_metrics):
        scheduler = _scheduler(tmp_project)
        scheduler.budget.input_cost_per_million = 5.0
        scheduler.budget.record_tokens(1_000_000, 0)
        state = tmp_project.create_run()
        state.phase = "complete"
        saved_metrics.cascade_events = 5
        state.health_snapshot = saved_metrics.to_dict()
        tmp_project.save_state(state)

        asyncio.run(scheduler.run_once())

        saved = tmp_project.load_state()
        assert saved.status == "completed"
        assert saved.health_snapshot["total_spend"] == 5.0
        _assert_critical_ratio(saved.health_snapshot)
        critical = saved.health_snapshot["_critical_findings"]
        assert any(f.startswith("[graceful_degradation]") for f in critical)
        assert any(f.startswith("[register_drift]") for f in critical)

    @pytest.mark.parametrize("passed", [True, False], ids=["retry", "failure"])
    def test_decompose_retry_keeps_gate_outcome(self, tmp_project, passed):
        scheduler = _scheduler(tmp_project)
        scheduler.project_config.plan_only = False
        state = tmp_project.create_run()
        state.phase = "decompose"
        state.phase_cycles = 1
        # Diagnosis returned to decomposition with generation from the first attempt.
        state.health_snapshot = HealthMetrics(
            planning_tokens=1000,
            generation_tokens=500,
            contracts_produced=1,
            tests_produced=1,
        ).to_dict()
        tmp_project.save_state(state)

        async def decompose(*args, **kwargs):
            scheduler.budget.record_tokens(3000, 1000)
            reason = "ok" if passed else "missing contract"
            return GateResult(passed=passed, reason=reason)

        with (
            patch.object(scheduler, "_make_agent", return_value=AsyncMock()),
            patch("pact.scheduler.decompose_and_contract", decompose),
        ):
            asyncio.run(scheduler.run_once())

        saved = tmp_project.load_state()
        snapshot = saved.health_snapshot
        assert snapshot["planning_tokens"] == 5000
        assert snapshot["generation_tokens"] == 500
        _assert_critical_ratio(snapshot)
        if passed:
            assert saved.status == "active"
            assert saved.phase == "preflight"
        else:
            assert saved.status == "failed"
            assert saved.pause_reason == "Contract validation failed: missing contract"

    @pytest.mark.parametrize("phase", ["contract", "preflight"])
    def test_saved_ratio_does_not_block_retry(self, phase, saved_metrics):
        decision = health_policy(saved_metrics.to_dict(), phase=phase)
        assert decision.action == "continue"
        assert HealthCondition.output_planning_ratio in {
            f.condition for f in decision.report.critical_findings
        }

    def test_arbiter_keeps_human_review_reason(self, tmp_project, saved_metrics):
        scheduler = _arbiter_scheduler(tmp_project)
        state = tmp_project.load_state()
        state.health_snapshot = saved_metrics.to_dict()
        tmp_project.save_state(state)

        with _response({"HUMAN_GATE": "required"}, 200):
            asyncio.run(scheduler.run_once())

        saved = tmp_project.load_state()
        assert saved.status == "paused"
        assert saved.pause_reason == (
            "Arbiter requires human review — see arbiter_gate.json"
        )
        _assert_critical_ratio(saved.health_snapshot)

    @pytest.mark.parametrize("phase", ["", "implement", "diagnose"])
    def test_existing_ratio_pauses_still_apply(self, phase):
        decision = health_policy(
            {"planning_tokens": 2000, "generation_tokens": 200}, phase=phase
        )
        assert decision.action == "pause"
