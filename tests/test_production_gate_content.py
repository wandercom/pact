"""Production gates and preflight rules must contain real checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.test_production import _write_yaml
from tests.test_production_recheck import _validate, ready as ready
from tests.test_project import tmp_project as tmp_project


@pytest.fixture
def sample_gate() -> dict:
    return {
        "version": "1",
        "items": [
            {
                "id": "sample",
                "category": "testing",
                "description": "Sample output contains no TODO markers.",
                "evidence_kind": "external",
                "status": "satisfied",
                "evidence": ["sample.log"],
            }
        ],
    }


@pytest.fixture
def preflight(ready: Path) -> dict:
    rules = yaml.safe_load((ready / "production" / "preflight.yaml").read_text())
    rules["red_lines"].append({"id": "seal", "rule": "Reject unsealed samples."})
    rules["contingencies"].append({"id": "retry", "rule": "Retry a failed sample once."})
    return rules


def _assert_invalid(root: Path, capsys, artifact_id: str) -> None:
    report = _validate(root, capsys, False)
    assert any(
        finding["severity"] == "error"
        and finding["artifact_id"] == artifact_id
        and finding["message"].startswith(f"Invalid {artifact_id}:")
        for finding in report["findings"]
    ), report["findings"]


def test_custom_gate_accepts_rules_without_trigger_or_action(ready, capsys, sample_gate, preflight):
    _write_yaml(ready / "production" / "done_gate.yaml", sample_gate)
    _write_yaml(ready / "production" / "preflight.yaml", preflight)

    _validate(ready, capsys, True)


@pytest.mark.parametrize("gate", [
    pytest.param({"version": "1"}, id="missing-items"),
    pytest.param({"version": "1", "items": []}, id="empty-items"),
])
def test_production_validate_rejects_gate_without_items(ready, capsys, gate):
    _write_yaml(ready / "production" / "done_gate.yaml", gate)

    _assert_invalid(ready, capsys, "done_gate")


@pytest.mark.parametrize(("field", "value"), [
    pytest.param("id", "   ", id="blank-id"),
    pytest.param("id", "  tOdO  ", id="padded-todo-id"),
    pytest.param("category", "   ", id="blank-category"),
    pytest.param("category", "N/A", id="placeholder-category"),
    pytest.param("description", "", id="empty-description"),
    pytest.param("description", "   ", id="blank-description"),
    pytest.param("description", "TBD", id="tbd-description"),
    pytest.param("description", "Check <sample> output.", id="embedded-placeholder"),
])
def test_satisfied_external_item_requires_real_text(ready, capsys, sample_gate, field, value):
    sample_gate["items"][0][field] = value
    _write_yaml(ready / "production" / "done_gate.yaml", sample_gate)

    _assert_invalid(ready, capsys, "done_gate")


def test_derived_item_rejects_blank_id_with_project_config(ready, capsys, sample_gate):
    assert (ready / "pact.yaml").is_file()
    sample_gate["items"].append({
        "id": "   ",
        "category": "planning",
        "description": "Project config exists.",
        "evidence_kind": "derived",
        "evidence_source": "project_config",
    })
    _write_yaml(ready / "production" / "done_gate.yaml", sample_gate)

    _assert_invalid(ready, capsys, "done_gate")


@pytest.mark.parametrize(("section", "field", "value"), [
    pytest.param("red_lines", "id", "   ", id="blank-red-line-id"),
    pytest.param("red_lines", "id", "NA", id="placeholder-red-line-id"),
    pytest.param("red_lines", "rule", "   ", id="blank-red-line-rule"),
    pytest.param("red_lines", "rule", "FIXME", id="placeholder-red-line-rule"),
    pytest.param("contingencies", "id", "   ", id="blank-contingency-id"),
    pytest.param("contingencies", "id", "placeholder", id="placeholder-contingency-id"),
    pytest.param("contingencies", "rule", "   ", id="blank-contingency-rule"),
    pytest.param("contingencies", "rule", "<fill-rule>", id="placeholder-contingency-rule"),
])
def test_preflight_requires_real_text(ready, capsys, preflight, section, field, value):
    preflight[section][-1][field] = value
    _write_yaml(ready / "production" / "preflight.yaml", preflight)

    _assert_invalid(ready, capsys, "preflight")


@pytest.mark.parametrize("thresholds", [
    "latency < 200 ms and success > 99%",
    "latency < target and success > baseline",
])
def test_gate_and_preflight_accept_comparisons(ready, capsys, sample_gate, preflight, thresholds):
    sample_gate["items"][0]["description"] = thresholds
    preflight["red_lines"][-1]["rule"] = f"Require {thresholds}."
    preflight["contingencies"][-1]["rule"] = "Retry if attempts<3, delay<=5 and failures>=1."
    _write_yaml(ready / "production" / "done_gate.yaml", sample_gate)
    _write_yaml(ready / "production" / "preflight.yaml", preflight)

    _validate(ready, capsys, True)


def test_threshold_comparisons_do_not_hide_a_placeholder(ready, capsys, preflight):
    preflight["red_lines"][-1]["rule"] = "latency < 200 ms and success > 99% for <sample group>"
    _write_yaml(ready / "production" / "preflight.yaml", preflight)

    _assert_invalid(ready, capsys, "preflight")
