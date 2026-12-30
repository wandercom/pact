"""Guard pause boundaries so planning work and proposed remedies stay safe."""

from unittest import TestCase

from pact.health import HealthCondition, HealthStatus, health_policy, render_health_report


class TestHealthPolicyEdges(TestCase):
    def test_generation_starvation_alone_pauses_only_above_5000_tokens(self):
        at_limit = health_policy({"planning_tokens": 5000}, phase="implement")
        assert at_limit.action == "continue"
        assert at_limit.report.overall_status == HealthStatus.healthy
        assert "All checks passed." in render_health_report(at_limit.report)

        above = health_policy({"planning_tokens": 5001}, phase="implement")
        assert above.action == "pause"
        critical, = above.report.critical_findings
        assert critical.condition == HealthCondition.variance_reaches_target
        assert critical.metric_value == 0

    def test_interview_exempts_planning_and_spending_without_artifacts(self):
        decision = health_policy(
            {"planning_tokens": 5001, "total_spend": 1.01}, phase="interview"
        )
        assert decision.action == "continue"
        statuses = {f.condition: f.status for f in decision.report.findings}
        assert HealthCondition.output_planning_ratio not in statuses
        assert HealthCondition.budget_velocity not in statuses
        assert statuses[HealthCondition.variance_reaches_target] == HealthStatus.healthy
        assert statuses[HealthCondition.gain_outweighs_cost] == HealthStatus.healthy

    def test_zero_artifacts_pause_only_above_one_dollar(self):
        for spend, severity, action in [
            (1.00, HealthStatus.warning, "continue"),
            (1.01, HealthStatus.critical, "pause"),
        ]:
            with self.subTest(spend=spend):
                decision = health_policy({"total_spend": spend}, phase="implement")
                statuses = {f.condition: f.status for f in decision.report.findings}
                assert statuses[HealthCondition.gain_outweighs_cost] == severity
                assert decision.action == action

    def test_custom_planning_threshold_turns_warning_into_pause(self):
        snapshot = {"planning_tokens": 1000, "generation_tokens": 300}
        default = health_policy(snapshot, phase="implement")
        assert default.action == "continue"
        warning, = default.report.warning_findings
        assert warning.condition == HealthCondition.output_planning_ratio
        rendered = render_health_report(default.report)
        assert "Health: WARNING" in rendered
        assert "WARNING:" in rendered
        assert "[output_planning_ratio] Planning heavy: 0.30x" in rendered
        assert "Consider reducing plan revisions." in rendered
        assert "All checks passed." not in rendered

        configured = health_policy(
            snapshot, phase="implement", thresholds={"output_planning_ratio_critical": 0.4}
        )
        assert configured.action == "pause"
        critical, = configured.report.critical_findings
        assert critical.condition == HealthCondition.output_planning_ratio
        assert critical.threshold == 0.4

    def test_pause_proposes_shaping_and_applies_only_information(self):
        decision = health_policy(
            {
                "planning_tokens": 2000,
                "generation_tokens": 200,
                "total_spend": 5.0,
                "contracts_produced": 1,
            },
            phase="implement",
        )
        assert decision.action == "pause"
        assert {f.condition for f in decision.report.critical_findings} == {
            HealthCondition.output_planning_ratio,
            HealthCondition.budget_velocity,
        }
        auto, = decision.auto_remedies
        proposal, = decision.proposed_remedies
        assert auto.kind == "informational" and auto.auto
        assert proposal.kind == "shaping" and not proposal.auto
        assert f"Applied: {auto.description}" in decision.message
        assert f"Proposed: {proposal.description}" in decision.message

    def test_critical_rejection_alone_keeps_revision_limit_as_proposal(self):
        decision = health_policy(
            {"implementation_attempts": 5, "implementation_failures": 4},
            phase="implement",
        )
        assert decision.action == "continue"
        critical, = decision.report.critical_findings
        assert critical.condition == HealthCondition.rejection_rate
        assert decision.auto_remedies == []
        proposal, = decision.proposed_remedies
        assert proposal.kind == "max_plan_revisions"
        assert not proposal.auto
