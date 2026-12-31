"""Content checks for production done gates and preflight rules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pact.schemas_production import ProductionGate, ProductionPreflight
from tests.test_production import _write_yaml
from tests.test_production_recheck import _pack, _validate, ready as ready
from tests.test_project import tmp_project as tmp_project


@pytest.fixture
def external_item() -> dict:
    return {
        "id": "sample",
        "category": "testing",
        "description": "Smoke check passed.",
        "evidence_kind": "external",
        "status": "satisfied",
        "evidence": ["sample.log"],
    }


@pytest.fixture
def preflight() -> dict:
    return {
        "red_lines": [{"id": "seal", "rule": "Keep the backup."}],
        "contingencies": [{"id": "retry", "rule": "Retry once."}],
    }


def _assert_field_error(report: dict, artifact_id: str, field: str) -> None:
    errors = [finding for finding in report["findings"] if finding["severity"] == "error"]
    assert len(errors) == 1, errors
    assert errors[0]["artifact_id"] == artifact_id
    assert field in errors[0]["message"].splitlines()


@pytest.mark.parametrize("gate", [
    pytest.param({"version": "1"}, id="missing"),
    pytest.param({"version": "1", "items": []}, id="empty"),
])
def test_production_validate_requires_gate_items(ready, capsys, gate):
    _write_yaml(_pack(ready) / "done_gate.yaml", gate)

    report = _validate(ready, capsys, False)

    _assert_field_error(report, "done_gate", "items")


def test_derived_gate_item_requires_id_even_with_project_config(ready, capsys):
    item = {
        "id": "   ",
        "category": "planning",
        "description": "Project config exists.",
        "evidence_kind": "derived",
        "evidence_source": "project_config",
    }
    _write_yaml(_pack(ready) / "done_gate.yaml", {"version": "1", "items": [item]})

    report = _validate(ready, capsys, False)

    assert report["derived_evidence"]["project_config"]
    _assert_field_error(report, "done_gate", "items.0.id")


@pytest.mark.parametrize("field, value", [
    ("description", "  tBd  "),
    ("category", " n/A "),
    ("id", " ToDo "),
    ("category", ""),
    ("description", "   "),
    ("category", "smoke-<region>"),
    ("description", "Confirm <owner or team> before release."),
    (
        "description",
        "Keep latency < 200 ms when CPU (%) > 80. Notify contacts[\" < owner's name > \"].",
    ),
])
def test_external_gate_item_rejects_unfinished_text(ready, capsys, external_item, field, value):
    external_item[field] = value
    _write_yaml(_pack(ready) / "done_gate.yaml", {"version": "1", "items": [external_item]})

    report = _validate(ready, capsys, False)

    _assert_field_error(report, "done_gate", f"items.0.{field}")


def test_only_gate_id_prompt_blocks_valid_comparisons(ready, capsys, external_item):
    path = _pack(ready) / "done_gate.yaml"
    external_item["id"] = "smoke-<region|zone>-check"
    external_item["description"] = "p95 latency < 200 ms whenever throughput > baseline"
    gate = {"version": "1", "items": [external_item]}
    _write_yaml(path, gate)

    report = _validate(ready, capsys, False)
    _assert_field_error(report, "done_gate", "items.0.id")
    with pytest.raises(ValidationError) as exc:
        ProductionGate.model_validate(gate)
    assert [error["loc"] for error in exc.value.errors()] == [("items", 0, "id")]

    external_item["id"] = "smoke-east-check"
    _write_yaml(path, gate)
    _validate(ready, capsys, True)


def test_later_gate_item_checks_for_prompts_after_comparisons(external_item):
    second = dict(
        external_item,
        id="capacity",
        description="If load < limit while depth > baseline, notify <owner>.",
    )

    with pytest.raises(ValidationError) as exc:
        ProductionGate.model_validate({"items": [external_item, second]})

    assert [error["loc"] for error in exc.value.errors()] == [("items", 1, "description")]


@pytest.mark.parametrize("evidence, message", [
    ([], "External evidence is required."),
    (["<sample-log>"], "External evidence contains a placeholder."),
])
def test_satisfied_item_needs_evidence(ready, capsys, external_item, evidence, message):
    external_item["evidence"] = evidence
    _write_yaml(_pack(ready) / "done_gate.yaml", {"version": "1", "items": [external_item]})

    report = _validate(ready, capsys, False)

    assert any(
        finding["severity"] == "error" and finding["artifact_id"] == "done_gate"
        and finding["item_id"] == "sample" and message in finding["message"]
        for finding in report["findings"]
    ), report["findings"]


@pytest.mark.parametrize("section, field, value", [
    ("red_lines", "rule", "   "),
    ("red_lines", "id", " FiXmE "),
    ("contingencies", "id", "   "),
    ("contingencies", "rule", "<fill-rule>"),
    ("contingencies", "rule", "Notify <owner or team> on failure."),
    ("contingencies", "rule", "If depth < 5 whenever demand > 8, notify <owner>."),
    ("red_lines", "rule", " nA "),
    ("contingencies", "rule", " PlaceHolder "),
    ("red_lines", "id", "seal-<asset>"),
    ("red_lines", "rule", "Keep <backup name>."),
    ("contingencies", "id", "retry-<step>"),
])
def test_preflight_rejects_unfinished_text(ready, capsys, preflight, section, field, value):
    preflight[section][0][field] = value
    _write_yaml(_pack(ready) / "preflight.yaml", preflight)

    report = _validate(ready, capsys, False)

    _assert_field_error(report, "preflight", f"{section}.0.{field}")


@pytest.mark.parametrize("section", ["red_lines", "contingencies"])
def test_later_preflight_rule_requires_text(preflight, section):
    preflight[section].append({"id": "restore", "rule": ""})

    with pytest.raises(ValidationError) as exc:
        ProductionPreflight.model_validate(preflight)

    assert [error["loc"] for error in exc.value.errors()] == [(section, 1, "rule")]


def test_valid_gate_text_is_preserved(external_item):
    external_item.update(
        id="  smoke-east-check  ",
        category="  testing  ",
        description="  Check TODO count < limit while throughput > baseline.  ",
    )
    gate = ProductionGate.model_validate({"items": [external_item.copy()]})

    assert gate.items[0].model_dump(include=set(external_item)) == external_item


def test_preflight_preserves_comparisons_without_trigger_or_action(preflight):
    preflight["contingencies"] = [{
        "id": "  retry  ",
        "rule": "  If depth < 5 whenever demand > 8, retry once.  ",
    }]
    plan = ProductionPreflight.model_validate(preflight)

    assert plan.contingencies[0].id == "  retry  "
    assert plan.contingencies[0].rule == "  If depth < 5 whenever demand > 8, retry once.  "


@pytest.mark.parametrize("description", [
    "Keep latency < 200 ms; verify queued -> ready.",
    "Keep latency < 200 ms whenever throughput > baseline; record retries>0.",
    "Keep (latency) < limits[0] while rates[1] > (baseline + 1).",
    "Keep (latency) < limits[0] while rates[1] > (baseline + 1 ).",
    "Keep (latency) < limits[0] while rates[1] > ( baseline + 1).",
    "Keep (latency ) < limits[0] while rates[1] > (baseline + 1).",
    "Keep error rate [%] < 5 whenever CPU usage ( ‰ ) > 80.",
])
def test_gate_comparisons_do_not_create_prompts(ready, capsys, external_item, description):
    external_item["description"] = description
    _write_yaml(_pack(ready) / "done_gate.yaml", {"version": "1", "items": [external_item]})

    _validate(ready, capsys, True)


@pytest.mark.parametrize("rule", [
    "  Keep ( depth ) <= { limit } whenever rates[ 1 ] >= ( -1 ).  ",
    "Keep floor < (\t[ value ]\n) > [ 0 ].",
    "Keep latency < - 2 whenever growth > + 1.",
    "Keep cost < $ 5 whenever yield % > 1.",
    "Keep cost < € 20 if margin > £ 1.",
    "Keep 50 ¢ < fee while 100 € > total.",
    "Keep T+ < 50 while T- > 5.",
    "Keep cost$ < budget while memory > %capacity.",
    "Keep cost$ <= budget while memory >= %capacity.",
    "Keep duration < ∞ whenever growth > 0.",
    "Keep 16 ° < angle while 30 ° > angle.",
    "Keep ✗ < 1 when ✓ > 0.",
    "Keep cost ($) < 10 when profit ( € ) > 0.",
    "Check units (#) < 100 when visits (#) > 1.",
    "Keep error rate (‱) < 5 when utilization (％) > 80.",
    "Keep ∆ < tolerance whenever growth > -∞.",
    "Check status < ' done ' while order > ' ready '.",
    "Check status < \" owner's name \" while order > \" ready \".",
    "Check ' owner's name ' < top while value > ' next '.",
    "Check status < ' operator's name ' whenever rate > -50.",
    "Check status < \" say \\\"yes\\\" \" while order > \" ready \".",
    "Check ' operator \"level\" ' < bottom while level > ' ready '.",
    "Keep status < \"\" while word > \"!\".",
    "Keep status < \"low < medium\" when level > \"0\".",
    "Keep quoted < 'alpha < beta' whenever response > 'done'.",
    "Keep priority < \"warnings > 0\" whenever cost > 1.",
    "Compare status < \"\" if code > (\"\").",
    "Keep “” < \"z\" while status > \"b\".",
    "Check status < “ ! ” while order > “ ? ”.",
    "Check status < « ! » while order > « ? ».",
    "Check status < 「 ! 」 while order > 「 ? 」.",
    "Check status < ” pending ” while order > ” ready ”.",
    "Keep r\" beta \" < current when next > r\" ready \".",
    "Keep r' beta ' < current and current > r' alpha '.",
    "Keep x' < 0 when y' > ' ready '.",
    "Keep 6\" < length while height > 10\".",
    "Keep x'' < 50 when y'' > 0.",
    "Keep f(x)' < 0 if f(y)' > 1.",
    "Keep A[0]' < 0 if y' > 1.",
    "Keep \" floor \" < current while count > \" threshold \".",
    "Keep clients' latency < 5 if rate > '0'.",
    "Keep x' < 0 when y' > 1.",
    "Keep （ latency ） < （ 10 ） while rates[ 1 ] > （ baseline ）.",
    "Check status < “ done ” while order > “ ready ”.",
])
def test_preflight_preserves_spaced_operands(preflight, rule):
    preflight["red_lines"][0]["rule"] = rule

    plan = ProductionPreflight.model_validate(preflight)

    assert plan.red_lines[0].rule == rule


@pytest.mark.parametrize("rule", [
    "Keep latency < 200 ms whenever CPU usage (%) > 80.",
    "Keep latency < 200 ms whenever CPU usage > 80.",
    "Call contacts[\" primary \"].notify() on failure.",
])
def test_contingency_preserves_valid_rule(ready, capsys, preflight, rule):
    preflight["contingencies"][0]["rule"] = rule
    _write_yaml(_pack(ready) / "preflight.yaml", preflight)

    _validate(ready, capsys, True)
    assert ProductionPreflight.model_validate(preflight).contingencies[0].rule == rule


@pytest.mark.parametrize("rule", [
    "Notify [ < owner | team > ] on failure.",
    "Call contacts[ < owner | team > ].notify() on failure.",
    "Call contacts[\" < owner's name > \"].notify() on failure.",
    "Call contacts[' < \"owner\" or team > '].notify() on failure.",
    "Check path builds/` < team's region > `/logs.",
    "Check path builds/``` < owner > ```/logs.",
    "Check path builds/\"\" < owner > \"\"/logs.",
    "Check path builds/\" < age > 18 > \"/logs.",
    "Check path builds/\" < owner > \"/logs then record \"result\".",
    "Set label=\" < x > 2 > \" on failure.",
    "Call contacts[\" < owner or \"team\" > \"].notify() on failure.",
    "Verify <latency < limit > before release.",
    "If depth < 5, verify queued -> ready and notify <owner>.",
    "Keep (latency) < limits[0] while rates[1] > ( baseline + 1). Notify <owner>.",
    "Notify ( < owner | team > ) on failure.",
    "Notify < ( ) > on failure.",
    "Notify ' < owner | team > ' on failure.",
    "Check path builds/\" < region | zone > \"/logs.",
    "Check path builds/` < ( region ) > `/logs.",
    "Notify clients < owner - > on failure.",
    "Notify clients < owner ± > on failure.",
])
def test_preflight_rejects_prompts_that_resemble_comparisons(ready, capsys, preflight, rule):
    preflight["contingencies"][0]["rule"] = rule
    _write_yaml(_pack(ready) / "preflight.yaml", preflight)

    report = _validate(ready, capsys, False)

    _assert_field_error(report, "preflight", "contingencies.0.rule")
