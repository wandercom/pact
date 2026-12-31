"""Phase rules for health findings, remedies, and pauses."""

from __future__ import annotations

import pytest

from pact.health import (
    HealthCondition,
    HealthMetrics,
    HealthStatus,
    check_health,
    health_policy,
)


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

    def test_complete_reports_critical_output_ratio_without_pausing(self):
        decision = health_policy(
            {"planning_tokens": 2000, "generation_tokens": 200}, phase="complete"
        )
        critical = decision.report.critical_findings
        assert len(critical) == 1
        assert critical[0].condition == HealthCondition.output_planning_ratio
        assert critical[0].metric_value == 0.1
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
