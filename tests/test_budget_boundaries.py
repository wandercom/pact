"""Tests for exact project, daily, and phase budget limits."""

from __future__ import annotations

from unittest.mock import patch

from pact.budget import BudgetTracker, PhaseBudget, load_pricing_file


class TestBudgetBoundaries:
    def test_output_charge_at_cap_from_pricing_file(self, tmp_path):
        path = tmp_path / "pricing.json"
        path.write_text('{"reed": [1, 2.20], "mist": [1, 2, 3]}')
        pricing = load_pricing_file(path)
        assert pricing == {"reed": (1.00, 2.20)}

        inp, out = pricing["reed"]
        bt = BudgetTracker(
            per_project_cap=0.22,
            daily_cap=9.00,
            input_cost_per_million=inp,
            output_cost_per_million=out,
        )
        assert bt.tokens_to_dollars(0, 1) == 0.0000022
        assert bt.tokens_to_dollars(0, 100_000) == 0.22
        assert bt.record_tokens(0, 100_000) is True
        assert bt.project_spend == 0.22
        assert bt.daily_spend == 0.22

    def test_project_cap_accepts_exact_charge_and_records_excess(self):
        bt = BudgetTracker(
            per_project_cap=0.30,
            daily_cap=9.00,
            input_cost_per_million=1.00,
            output_cost_per_million=2.00,
        )
        assert bt.record_tokens(100_000, 100_000) is True
        assert bt.tokens_to_dollars(100_000, 100_000) == 0.30
        assert bt.project_spend == 0.30
        assert bt.daily_spend == 0.30
        assert bt.is_exceeded() is False

        assert bt.record_tokens(1, 0) is False
        assert bt.is_exceeded() is True
        assert bt.project_spend == 0.300001
        assert bt.daily_spend == 0.300001

    def test_project_cap_across_separate_charges(self):
        bt = BudgetTracker(
            per_project_cap=0.30,
            daily_cap=9.00,
            input_cost_per_million=1.00,
            output_cost_per_million=2.00,
        )
        assert bt.record_tokens(100_000, 0) is True
        assert bt.record_tokens(0, 100_000) is True
        assert bt.is_exceeded() is False
        summary = bt.summary()
        assert summary["project_spend"] == 0.30
        assert summary["daily_spend"] == 0.30
        assert summary["budget_remaining"] == 0.0
        assert summary["spend_percentage"] == 100.0

    def test_daily_cap_across_projects_records_excess(self):
        bt = BudgetTracker(
            per_project_cap=9.00,
            daily_cap=0.30,
            input_cost_per_million=1.00,
            output_cost_per_million=2.00,
        )
        assert bt.record_tokens(50_000, 25_000) is True
        assert bt.project_spend == 0.10
        assert bt.project_tokens == (50_000, 25_000)
        assert bt.daily_spend == 0.10

        bt.start_project()
        assert bt.project_spend == 0.0
        assert bt.project_tokens == (0, 0)
        assert bt.daily_spend == 0.10

        assert bt.record_tokens(0, 100_000) is True
        assert bt.project_spend == 0.20
        assert bt.daily_spend == 0.30
        assert bt.record_tokens(0, 1) is False
        assert bt.project_spend == 0.200002
        assert bt.daily_spend == 0.300002

    @patch("pact.budget.time")
    def test_daily_cap_resets_at_each_day_boundary(self, clock):
        clock.monotonic.return_value = 0.0
        # The dataclass captured the original monotonic function at import time.
        bt = BudgetTracker(
            per_project_cap=9.00,
            daily_cap=0.15,
            input_cost_per_million=1.00,
            _day_start=clock.monotonic(),
        )
        assert bt.record_tokens(50_000, 0) is True
        clock.monotonic.return_value = 86_399
        assert bt.daily_spend == 0.05
        clock.monotonic.return_value = 86_400
        assert bt.daily_spend == 0.0

        for _ in range(3):
            assert bt.record_tokens(50_000, 0) is True
        clock.monotonic.return_value = 172_799
        assert bt.daily_spend == 0.15
        clock.monotonic.return_value = 172_800
        assert bt.daily_spend == 0.0


class TestPhaseBudgetBoundaries:
    def test_fractional_allowance_exhausted_at_equality(self):
        pb = PhaseBudget(phase_caps={"amber": 0.10})
        pb.record_spend("amber", 0.30)
        assert pb.check_phase_budget("amber", 3.00) is False
        assert pb.phase_summary()["amber"]["spent"] == 0.30

    def test_tenth_charge_exhausts_phase_budget(self):
        pb = PhaseBudget(phase_caps={"coral": 0.25})
        for _ in range(9):
            pb.record_spend("coral", 0.10)
            assert pb.check_phase_budget("coral", 4.00) is True

        pb.record_spend("coral", 0.10)
        assert pb.check_phase_budget("coral", 4.00) is False
        assert pb.phase_summary()["coral"]["spent"] == 1.00
