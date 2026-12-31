"""Tests for exact project, daily, and phase budget limits."""

from __future__ import annotations

import asyncio
import json
import pickle
from dataclasses import asdict
from decimal import Decimal
from enum import Enum
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from pydantic import Field

from pact.agents.shaper import Shaper
from pact.budget import BudgetTracker, PhaseBudget, load_pricing_file, save_pricing_file
from pact.config import GlobalConfig
from pact.project import ProjectManager
from pact.scheduler import Scheduler
from pact.schemas import InterviewResult
from pact.schemas_shaping import Appetite, ShapingPitch


class TestBudgetBoundaries:
    @pytest.mark.parametrize("input_tokens, expected_calls, final_spend", [
        (39_999, 1, 0.329995),
        (40_000, 0, 0.30),
        (40_001, 0, 0.300005),
    ])
    def test_shaping_after_interview_approval(
        self, tmp_path, input_tokens, expected_calls, final_spend,
    ):
        project = ProjectManager(tmp_path)
        project.init()
        project.config_path.write_text(
            "budget: 3.00\nshaping: true\nshaping_budget_pct: 0.10\n"
        )
        config = project.load_config()
        path = tmp_path / "pricing.json"
        path.write_text('{"reed":[5,25]}')
        inp, out = load_pricing_file(path)["reed"]
        bt = BudgetTracker(
            per_project_cap=config.budget,
            input_cost_per_million=inp,
            output_cost_per_million=out,
        )
        scheduler = Scheduler(project, GlobalConfig(), config, bt, event_bus=AsyncMock())
        project.save_state(project.create_run())

        async def interview(*args, **kwargs):
            bt.record_tokens(input_tokens, 4_000)
            return InterviewResult(questions=["Sort by length?"])

        async def shape(*args, **kwargs):
            bt.record_tokens(1_000, 1_000)
            return ShapingPitch(problem="Sort reeds", appetite=Appetite.small), 1_000, 1_000

        agent = AsyncMock()
        agent.assess.side_effect = shape
        with patch.object(scheduler, "_make_agent", return_value=agent), patch(
            "pact.scheduler.run_interview", side_effect=interview,
        ):
            assert asyncio.run(scheduler.run_once()).status == "paused"
            assert bt.project_tokens == (input_tokens, 4_000)
            draft = project.load_interview()
            assert draft is not None
            draft.approved = True
            project.save_interview(draft)
            assert asyncio.run(scheduler.run_once()).phase == "shape"
            assert asyncio.run(scheduler.run_once()).phase == "decompose"

        assert agent.assess.await_count == expected_calls
        assert (project.load_pitch() is not None) == bool(expected_calls)
        assert bt.project_spend == bt.daily_spend == final_spend
        assert project.load_state().total_cost_usd == final_spend
        if not expected_calls:
            assert "Shaping budget exceeded" in project.load_audit()[-1]["detail"]

    @pytest.mark.parametrize("rate, allowed", [
        ("2.99999999999999999", True),
        ("3", False),
        ("3.00000000000000001", False),
    ])
    def test_shaping_distinguishes_charges_with_the_same_float(self, tmp_path, rate, allowed):
        path = tmp_path / "pricing.json"
        path.write_text(f'{{"reed": [{rate}, 0]}}')
        inp, _ = load_pricing_file(path)["reed"]
        bt = BudgetTracker(per_project_cap=3, input_cost_per_million=inp)
        assert bt.record_tokens(100_000, 0) is True
        assert bt.project_spend == 0.30
        shaper = Shaper(agent=AsyncMock(), shaping_budget_pct=0.10)
        assert shaper._budget_ok(bt.project_spend, bt.per_project_cap) is allowed

    def test_project_spend_remains_a_yaml_number(self):
        bt = BudgetTracker(input_cost_per_million=1.00)
        assert bt.record_tokens(100_000, 0) is True
        assert isinstance(bt.project_spend, float)
        assert yaml.safe_load(yaml.safe_dump(bt.project_spend)) == 0.10
        assert yaml.safe_load(yaml.dump(bt.summary()))["project_spend"] == 0.10

    def test_tracker_dataclass_remains_json_serializable(self):
        bt = BudgetTracker(input_cost_per_million=1.00)
        assert bt.record_tokens(100_000, 0) is True
        saved = json.loads(json.dumps(asdict(bt)))
        assert saved["_project_spend"] == 0.10
        assert saved["_daily_spend"] == 0.10

    def test_large_integer_ratio_compares_and_hashes_consistently(self):
        rate = 10**23 + 1
        bt = BudgetTracker(
            input_cost_per_million=rate,
            per_project_cap=rate,
            daily_cap=rate,
        )
        assert bt.record_tokens(1_000_000, 0) is True
        ratio = bt.project_spend / 1
        assert ratio == rate
        assert hash(ratio) == hash(rate)

    def test_float_rate_uses_its_number_even_with_an_enum_label(self):
        class Rate(float, Enum):
            REED = 0.30

        bt = BudgetTracker(input_cost_per_million=Rate.REED)
        assert bt.record_tokens(1_000_000, 0) is True
        assert bt.project_spend == 0.30

    def test_pricing_file_accepts_exponents_outside_decimal_range(self, tmp_path):
        path = tmp_path / "pricing.json"
        path.write_text('{"reed": [0e+999999999999999999999, "1e-999999999999999999999"]}')
        assert load_pricing_file(path)["reed"] == (0.0, 0.0)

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

    def test_pricing_file_preserves_excess_beyond_float_precision(self, tmp_path):
        path = tmp_path / "pricing.json"
        path.write_text('{"reed": [1, 2.20000000000000001]}')
        inp, out = load_pricing_file(path)["reed"]
        bt = BudgetTracker(
            per_project_cap=0.22,
            daily_cap=9.00,
            input_cost_per_million=inp,
            output_cost_per_million=out,
        )
        assert bt.record_tokens(0, 100_000) is False
        assert bt.is_exceeded() is True
        assert bt.project_spend == 0.22
        assert bt.daily_spend == 0.22

    def test_pricing_export_keeps_exact_rates_as_numbers(self, tmp_path):
        path = tmp_path / "pricing.json"
        path.write_text('{"reed": [1, 2.20000000000000001]}')
        pricing = load_pricing_file(path)
        assert isinstance(pricing["reed"][1], float)
        save_pricing_file(path, pricing)
        assert json.loads(path.read_text(), parse_float=Decimal) == {
            "reed": [1, Decimal("2.20000000000000001")],
        }

    def test_record_tokens_uses_overridden_quote(self):
        class FlatRateTracker(BudgetTracker):
            def tokens_to_dollars(self, input_tokens: int, output_tokens: int) -> float:
                return 0.31

        bt = FlatRateTracker(per_project_cap=0.30)
        assert bt.record_tokens(1, 1) is False
        assert bt.is_exceeded() is True
        assert bt.project_spend == 0.31
        assert bt.daily_spend == 0.31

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
        bt = BudgetTracker(
            per_project_cap=9.00,
            daily_cap=0.15,
            input_cost_per_million=1.00,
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


def _nearly_exhausted_phase() -> PhaseBudget:
    # The decimal sum is just below $1, but its float representation is $1.
    pb = PhaseBudget(phase_caps={"coral": 0.25})
    pb.record_spend("coral", 0.90)
    pb.record_spend("coral", 0.09999999999999999)
    return pb


class TestPhaseBudgetBoundaries:
    @pytest.mark.parametrize("cap, spent, allowed", [
        ("0.10000000000000001", "0.30", True),
        ("0.10", "2.9999999999999999e-1", True),
        ("0.10", "0.30", False),
        ("0.10", "0.30000000000000001", False),
    ])
    def test_phase_json_uses_original_number_literals(self, cap, spent, allowed):
        raw = f'{{"phase_caps": {{"amber": {cap}}}, "phase_spend": {{"amber": {spent}}}}}'
        pb = PhaseBudget.model_validate_json(raw, strict=True)
        assert pb.check_phase_budget("amber", 3.00) is allowed

    @pytest.mark.parametrize("cap, spent", [
        ("0.10000000000000001", 0.30),
        (Decimal("0.10000000000000001"), 0.30),
        (0.10, "0.29999999999999999"),
        (0.10, b"0.29999999999999999"),
        (0.10, Decimal("0.29999999999999999")),
    ])
    def test_phase_validation_keeps_digits_below_the_limit(self, cap, spent):
        pb = PhaseBudget(phase_caps={"amber": cap}, phase_spend={"amber": spent})
        assert pb.check_phase_budget("amber", 3.00) is True
        restored = PhaseBudget.model_validate_json(pb.model_dump_json())
        assert restored.check_phase_budget("amber", 3.00) is True
        restored.record_spend("amber", 3e-17)
        assert restored.check_phase_budget("amber", 3.00) is False

    def test_json_does_not_reopen_exhausted_phase(self):
        pb = PhaseBudget(phase_caps={"amber": 1 / 6})
        pb.record_spend("amber", 1 / 6)
        assert PhaseBudget.model_validate_json(pb.model_dump_json()).check_phase_budget("amber", 2)
        pb.record_spend("amber", 1 / 6)
        assert pb.check_phase_budget("amber", 2) is False
        saved = pb.model_dump_json()
        assert json.loads(saved)["phase_spend"]["amber"] == 1 / 3
        assert PhaseBudget.model_validate_json(saved).check_phase_budget("amber", 2) is False
        exported = json.dumps(pb.model_dump())
        assert PhaseBudget.model_validate_json(exported).check_phase_budget("amber", 2) is False

    def test_json_preserves_remaining_fraction_of_phase(self):
        pb = _nearly_exhausted_phase()
        restored = PhaseBudget.model_validate_json(pb.model_dump_json())
        assert restored.check_phase_budget("coral", 4.00) is True
        restored.record_spend("coral", 1e-17)
        assert restored.check_phase_budget("coral", 4.00) is False

    def test_phase_export_handles_small_exponents_and_yaml(self):
        pb = PhaseBudget(phase_spend={"amber": "-1e-5000"}, phase_caps={"amber": 0.25})
        pb.record_spend("amber", 1.00)
        assert pb.check_phase_budget("amber", 4.00) is True
        restored = PhaseBudget.model_validate_json(pb.model_dump_json())
        assert restored.check_phase_budget("amber", 4.00) is True
        exported = yaml.safe_load(yaml.dump(pb.model_dump()))
        assert PhaseBudget.model_validate(exported).check_phase_budget("amber", 4.00) is True

    def test_edited_phase_values_take_precedence_on_reload(self):
        pb = _nearly_exhausted_phase()
        saved = json.loads(pb.model_dump_json())
        saved["phase_spend"]["coral"] = 1.5
        restored = PhaseBudget.model_validate(saved)
        assert restored.phase_spend["coral"] == 1.5
        assert restored.check_phase_budget("coral", 4.00) is False
        del saved["phase_spend"]["coral"]
        assert PhaseBudget.model_validate(saved).phase_spend == {}

    def test_partial_phase_exports_respect_field_selection(self):
        pb = _nearly_exhausted_phase()
        exported = pb.model_dump_json(include={"phase_spend"})
        assert json.loads(exported) == {"phase_spend": {"coral": 1.0}}
        del pb.phase_caps
        assert json.loads(pb.model_dump_json())["phase_spend"] == {"coral": 1.0}

    def test_phase_json_respects_subclass_field_alias(self):
        class ImportedPhase(PhaseBudget):
            phase_spend: dict[str, float] = Field(alias="charges")

        pb = ImportedPhase.model_validate_json('{"charges":{"amber":0.30},"phase_spend":null}')
        assert pb.phase_spend == {"amber": 0.30}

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

    def test_charging_original_preserves_copied_phase_balance(self):
        pb = _nearly_exhausted_phase()
        copied = pb.model_copy(update={"phase_spend": pb.phase_spend.copy()})
        rebuilt = PhaseBudget(phase_spend=pb.phase_spend.copy(), phase_caps=pb.phase_caps)
        pb.record_spend("coral", 0.01)
        assert pb.check_phase_budget("coral", 4.00) is False
        assert copied.check_phase_budget("coral", 4.00) is True
        assert rebuilt.check_phase_budget("coral", 4.00) is True

    def test_pickle_preserves_phase_balance(self):
        pb = _nearly_exhausted_phase()
        assert pb.check_phase_budget("coral", 4.00) is True
        restored = pickle.loads(pickle.dumps(pb))
        assert restored.check_phase_budget("coral", 4.00) is True
        restored.record_spend("coral", 1e-17)
        assert restored.check_phase_budget("coral", 4.00) is False

    def test_phase_with_custom_post_init(self):
        class CappedPhase(PhaseBudget):
            def model_post_init(self, context: object) -> None:
                self.phase_caps["amber"] = 0.10

        pb = CappedPhase()
        pb.record_spend("amber", 0.30)
        assert pb.check_phase_budget("amber", 3.00) is False
