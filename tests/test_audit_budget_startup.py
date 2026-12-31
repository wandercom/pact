"""Offline budget checks for the spec-compliance audit command."""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pact import cli
from pact.auditor import AUDIT_SYSTEM
from pact.backends import create_backend
from pact.backends.anthropic import AnthropicBackend
from pact.backends.codex_code import CodexCodeBackend
from pact.budget import (
    DEFAULT_MODEL_PRICING,
    BudgetExceeded,
    BudgetTracker,
    get_model_pricing_table,
    save_pricing_file,
    set_model_pricing_table,
)
from pact.project import ProjectManager
from pact.schemas import (
    DecompositionNode,
    DecompositionTree,
    RequirementCoverage,
    SpecAuditResult,
)


@pytest.fixture
def provider_calls(monkeypatch, tmp_path):
    """Keep the real backend's token accounting and replace only the client and stream."""
    calls = []
    monkeypatch.setattr("pact.budget.DEFAULT_PRICING_PATH", tmp_path / "model_pricing.json")
    monkeypatch.setattr("pact.config.__file__", str(tmp_path / "src" / "pact" / "config.py"))

    def init(self, budget, model):
        self._budget = budget
        self._model = model
        self._client = AsyncMock()

    async def stream(self, tool_name, tool_schema, tool_description, prompt, *args):
        calls.append(SimpleNamespace(
            budget=self._budget, per_project_cap=self._budget.per_project_cap, prompt=prompt,
        ))
        await asyncio.sleep(0)  # Let concurrent requests start before accounting for this one.
        reply = SpecAuditResult(
            requirements=[
                RequirementCoverage(requirement="Sort leaves", status="covered"),
                RequirementCoverage(requirement="Group leaves", status="gap"),
            ],
        )
        return SimpleNamespace(
            content=[SimpleNamespace(
                type="tool_use", name=SpecAuditResult.__name__, input=reply.model_dump(),
            )],
            stop_reason="tool_use",
            usage=SimpleNamespace(input_tokens=1_000, output_tokens=500),
        )

    monkeypatch.setattr(AnthropicBackend, "__init__", init)
    monkeypatch.setattr(AnthropicBackend, "_stream_with_stall_detection", stream)
    monkeypatch.setattr(AnthropicBackend, "_stream_tool_call", stream)
    original = get_model_pricing_table()
    set_model_pricing_table({
        "claude-opus-4-6": (2.00, 6.00),
        "claude-sonnet-4-6": (4.00, 9.00),
    })
    try:
        yield calls
    finally:
        set_model_pricing_table(original)


def _audit(tmp_path: Path, budget: float, *options: str, implemented: bool = True) -> None:
    project = ProjectManager(tmp_path)
    project.init(budget=budget)
    project.task_path.write_text("# Task\n- Sort leaves\n- Group leaves\n")
    component_id = "fern" if implemented else "reed"
    node = DecompositionNode(
        component_id=component_id, name=component_id.title(), description="Process leaves",
    )
    project.save_tree(DecompositionTree(root_id=component_id, nodes={component_id: node}))
    if implemented:
        (project.impl_src_dir("fern") / "fern.py").write_text(
            "def sort_leaves(leaves):\n    return sorted(leaves)\n"
        )

    with patch.object(sys, "argv", ["pact", "audit", str(project.project_dir), *options]):
        cli.main()


class TestAuditBudget:
    def test_provider_receives_project_cap_and_source(self, tmp_path, provider_calls):
        _audit(tmp_path, 3.00)

        assert len(provider_calls) == 1
        call = provider_calls[0]
        assert call.per_project_cap == 3.00
        assert "Sort leaves" in call.prompt
        assert "Group leaves" in call.prompt
        assert "fern/fern.py" in call.prompt
        assert "return sorted(leaves)" in call.prompt

    def test_json_reports_coverage_and_gap(self, tmp_path, provider_calls, capsys):
        _audit(tmp_path, 2.00, "--json")

        assert len(provider_calls) == 1
        assert provider_calls[0].per_project_cap == 2.00
        data = json.loads(capsys.readouterr().out)
        assert data["total_count"] == 2
        assert data["covered_count"] == 1
        assert data["partial_count"] == 0
        assert data["gap_count"] == 1
        assert {r["requirement"]: r["status"] for r in data["requirements"]} == {
            "Sort leaves": "covered",
            "Group leaves": "gap",
        }

    def test_records_usage_at_active_rates(self, tmp_path, provider_calls):
        _audit(tmp_path, 2.00)

        assert len(provider_calls) == 1
        budget = provider_calls[0].budget
        assert budget.input_cost_per_million == 2.00
        assert budget.output_cost_per_million == 6.00
        assert budget.project_tokens == (1_000, 500)
        assert budget.project_spend == 0.005

    def test_over_budget_raises_without_report(self, tmp_path, provider_calls, capsys):
        with pytest.raises(BudgetExceeded):
            _audit(tmp_path, 0.004, "--json")

        assert len(provider_calls) == 1
        budget = provider_calls[0].budget
        assert budget.per_project_cap == 0.004
        assert budget.project_spend == 0.005
        assert budget.is_exceeded()
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("global_config, expected_rates", [
        (None, (10, 40)),
        ("{}", (10, 40)),
        ("model_pricing:\n  claude-opus-4-6: [20, 20]", (20, 20)),
    ])
    def test_fresh_audit_loads_saved_rates(
        self, tmp_path, provider_calls, capsys, global_config, expected_rates,
    ):
        set_model_pricing_table(DEFAULT_MODEL_PRICING)
        save_pricing_file(tmp_path / "model_pricing.json", {"claude-opus-4-6": (10, 40)})
        if global_config is not None:
            (tmp_path / "config.yaml").write_text(global_config)

        with pytest.raises(BudgetExceeded):
            _audit(tmp_path, 0.02, "--json")

        assert len(provider_calls) == 1
        budget = provider_calls[0].budget
        assert budget.per_project_cap == 0.02
        assert budget.project_spend == 0.03
        assert (budget.input_cost_per_million, budget.output_cost_per_million) == expected_rates
        assert capsys.readouterr().out == ""

    def test_no_implementations_does_not_call_provider(self, tmp_path, provider_calls, capsys):
        _audit(tmp_path, 3.00, implemented=False)

        out = capsys.readouterr().out
        assert "No implementations found — nothing to audit against." in out
        assert provider_calls == []


async def _assess(budget: BudgetTracker, model: str) -> None:
    backend = create_backend("anthropic", budget, model)
    try:
        await backend.assess(SpecAuditResult, "Sort leaves and group leaves", AUDIT_SYSTEM)
    finally:
        await backend.close()


class TestBackendPricing:
    def test_unpriced_tracker_uses_selected_model(self, provider_calls):
        budget = BudgetTracker(per_project_cap=1.25)
        asyncio.run(_assess(budget, "claude-sonnet-4-6"))

        assert len(provider_calls) == 1
        assert provider_calls[0].per_project_cap == 1.25
        assert budget.per_project_cap == 1.25
        assert budget.input_cost_per_million == 4.00
        assert budget.output_cost_per_million == 9.00
        assert budget.project_spend == 0.0085

    def test_concurrent_backends_charge_their_own_rates(self, provider_calls):
        budget = BudgetTracker(per_project_cap=0.013)

        async def run():
            return await asyncio.gather(
                _assess(budget, "claude-opus-4-6"),
                _assess(budget, "claude-sonnet-4-6"),
                return_exceptions=True,
            )

        results = asyncio.run(run())
        assert len(provider_calls) == 2
        assert results.count(None) == 1
        assert sum(isinstance(result, BudgetExceeded) for result in results) == 1
        assert budget.project_tokens == (2_000, 1_000)
        assert budget.project_spend == budget.daily_spend == 0.0135

    @pytest.mark.parametrize("method", ["assess", "assess_with_cache"])
    def test_model_switch_changes_automatic_rates(self, provider_calls, method):
        budget = BudgetTracker()
        backend = create_backend("anthropic", budget, "claude-opus-4-6")
        backend.set_model("claude-sonnet-4-6")
        try:
            assess = getattr(backend, method)
            asyncio.run(assess(SpecAuditResult, "Sort leaves", AUDIT_SYSTEM))
        finally:
            asyncio.run(backend.close())

        assert len(provider_calls) == 1
        assert budget.project_spend == 0.0085

    def test_explicit_pricing_supersedes_automatic_rates(self, provider_calls):
        budget = BudgetTracker(per_project_cap=0.013, max_usd=3.00)
        asyncio.run(_assess(budget, "claude-opus-4-6"))
        budget.set_model_pricing("claude-sonnet-4-6")
        with pytest.raises(BudgetExceeded):
            asyncio.run(_assess(budget, "claude-opus-4-6"))

        assert len(provider_calls) == 2
        assert budget.per_project_cap == 0.013
        assert budget.project_spend == 0.0135

    def test_restored_tracker_keeps_automatic_pricing(self, provider_calls):
        budget = BudgetTracker()
        asyncio.run(_assess(budget, "claude-opus-4-6"))
        restored = pickle.loads(pickle.dumps(budget))
        asyncio.run(_assess(restored, "claude-sonnet-4-6"))

        assert len(provider_calls) == 2
        assert restored.project_spend == 0.0135

    def test_direct_zero_prices_override_an_existing_backend(self, provider_calls):
        budget = BudgetTracker()
        backend = create_backend("anthropic", budget, "claude-opus-4-6")
        budget.input_cost_per_million = 0.00
        budget.output_cost_per_million = 0.00
        try:
            asyncio.run(backend.assess(SpecAuditResult, "Sort leaves", AUDIT_SYSTEM))
        finally:
            asyncio.run(backend.close())

        assert len(provider_calls) == 1
        assert budget.project_tokens == (1_000, 500)
        assert budget.project_spend == 0.00

    @pytest.mark.parametrize("name", ["codex_code", "codex_code_team"])
    def test_inherited_cli_model_requires_prices_before_use(self, name, provider_calls):
        budget = BudgetTracker()
        backend = create_backend(name, budget, "claude-opus-4-6")
        assert isinstance(backend, CodexCodeBackend)
        with patch(
            "pact.backends.codex_code.require_agent_cli", side_effect=AssertionError,
        ) as check:
            with pytest.raises(ValueError, match="explicit"):
                asyncio.run(backend.assess(SpecAuditResult, "Sort leaves", AUDIT_SYSTEM))
            with pytest.raises(ValueError, match="explicit"):
                asyncio.run(backend.implement("Sort leaves"))
        check.assert_not_called()
        assert budget.input_cost_per_million == 0.00
        assert budget.output_cost_per_million == 0.00
        assert budget.project_tokens == (0, 0)

    def test_inherited_cli_model_accepts_explicit_rates(self):
        budget = BudgetTracker(input_cost_per_million=7.00, output_cost_per_million=11.00)
        backend = create_backend("codex_code", budget, "claude-opus-4-6")
        assert isinstance(backend, CodexCodeBackend)
        process = SimpleNamespace(
            returncode=0, communicate=AsyncMock(return_value=(b"Sorted leaves", b"")),
        )
        with (
            patch("pact.backends.codex_code.require_agent_cli"),
            patch("pact.backends.codex_code.AgentRuntimeSpec.env", return_value={}),
            patch("asyncio.create_subprocess_exec", return_value=process) as execute,
        ):
            asyncio.run(backend.implement("Sort leaves"))

        execute.assert_awaited_once()
        assert "--model" not in execute.await_args.args
        inp, out = budget.project_tokens
        assert inp > 0 and out > 0
        assert budget.project_spend == (7 * inp + 11 * out) / 1_000_000

    @pytest.mark.parametrize("inp, out", [
        (7.00, 11.00), (7.00, 0.00), (0.00, 11.00), (0.00, 0.00),
    ])
    def test_preserves_explicit_prices_and_cap(self, provider_calls, inp, out):
        budget = BudgetTracker(
            per_project_cap=1.25,
            input_cost_per_million=inp,
            output_cost_per_million=out,
        )
        asyncio.run(_assess(budget, "claude-opus-4-6"))

        assert len(provider_calls) == 1
        assert provider_calls[0].per_project_cap == 1.25
        assert budget.per_project_cap == 1.25
        assert budget.input_cost_per_million == inp
        assert budget.output_cost_per_million == out
        assert budget.project_spend == (1_000 * inp + 500 * out) / 1_000_000
