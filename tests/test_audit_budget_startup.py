"""Offline budget checks for the spec-compliance audit command."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pact import cli
from pact.auditor import AUDIT_SYSTEM
from pact.backends import create_backend
from pact.backends.anthropic import AnthropicBackend
from pact.budget import (
    BudgetExceeded,
    BudgetTracker,
    get_model_pricing_table,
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
def provider_calls(monkeypatch):
    """Keep the real backend's token accounting and replace only the client and stream."""
    calls = []

    def init(self, budget, model):
        self._budget = budget
        self._model = model
        self._client = AsyncMock()

    async def stream(self, tool_name, tool_schema, tool_description, prompt, *args):
        calls.append(SimpleNamespace(
            budget=self._budget, per_project_cap=self._budget.per_project_cap, prompt=prompt,
        ))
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

    @pytest.mark.parametrize("inp, out", [(7.00, 11.00), (7.00, 0.00), (0.00, 11.00)])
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
