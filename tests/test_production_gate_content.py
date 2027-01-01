"""Production gates and preflight rules must contain finished text."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pact.production import validate_production_pack
from pact.project import ProjectManager
from pact.schemas_production import ProductionGate, ProductionPreflight
from tests.test_production import _write_yaml
from tests.test_production_recheck import _ready, _validate
from tests.test_project import tmp_project as tmp_project


@pytest.fixture
def pack(tmp_project: ProjectManager) -> Path:
    root = _ready(tmp_project)
    _write_yaml(
        root / "preflight.yaml",
        {
            "red_lines": [{"id": "seal", "rule": "Keep the backup."}],
            "contingencies": [{"id": "retry", "rule": "Retry once."}],
        },
    )
    report = validate_production_pack(tmp_project.project_dir)
    assert report.passed is True, report.findings
    return root


@pytest.fixture
def sample() -> dict:
    return {
        "id": "sample",
        "category": "testing",
        "description": "Smoke passed.",
        "evidence_kind": "external",
        "status": "satisfied",
        "evidence": ["sample.log"],
    }


def _assert_schema_error(pack: Path, capsys, artifact_id: str, field: str) -> None:
    report = _validate(pack.parent, capsys, False)
    errors = [finding for finding in report["findings"] if finding["severity"] == "error"]
    assert [error["artifact_id"] for error in errors] == [artifact_id], errors
    # One artifact finding can contain several Pydantic field errors.
    locations = [
        line for line in errors[0]["message"].splitlines()
        if line == "items" or line.startswith(("items.", "red_lines.", "contingencies."))
    ]
    assert locations == [field], errors


def test_missing_gate_items(pack: Path, capsys) -> None:
    _write_yaml(pack / "done_gate.yaml", {"version": "1"})

    _assert_schema_error(pack, capsys, "done_gate", "items")


def test_empty_gate_items_block_cli_validation(pack: Path, capsys) -> None:
    _write_yaml(pack / "done_gate.yaml", {"version": "1", "items": []})

    _assert_schema_error(pack, capsys, "done_gate", "items")


def test_blank_derived_gate_id_with_project_config(pack: Path, capsys) -> None:
    assert (pack.parent / "pact.yaml").is_file()
    path = pack / "done_gate.yaml"
    item = yaml.safe_load(path.read_text())["items"][0]
    assert item["evidence_source"] == "project_config"
    item["id"] = "   "
    _write_yaml(path, {"version": "1", "items": [item]})

    _assert_schema_error(pack, capsys, "done_gate", "items.0.id")


@pytest.mark.parametrize("field, value", [
    ("description", "  tBd  "),
    ("description", "Check <service name>."),
    ("description", "Check latency < 200 for <service name> when demand > 8."),
    ("description", ""),
    ("description", "   "),
    ("category", " n/A "),
    ("category", " NA "),
    ("category", "   "),
    ("category", "test-<suite>"),
    ("id", " ToDo "),
    ("id", " PLACEHOLDER "),
    ("id", "   "),
])
def test_unfinished_second_gate_item(pack: Path, sample, capsys, field, value) -> None:
    path = pack / "done_gate.yaml"
    first = yaml.safe_load(path.read_text())["items"][0]
    sample[field] = value
    _write_yaml(path, {"version": "1", "items": [first, sample]})

    _assert_schema_error(pack, capsys, "done_gate", f"items.1.{field}")


def test_gate_id_prompt_with_valid_comparisons(pack: Path, sample, capsys) -> None:
    path = pack / "done_gate.yaml"
    sample["id"] = "smoke-<region|zone>-check"
    sample["description"] = "p95 latency < 200 ms whenever throughput > baseline"
    gate = {"version": "1", "items": [sample]}
    _write_yaml(path, gate)

    _assert_schema_error(pack, capsys, "done_gate", "items.0.id")

    sample["id"] = "smoke-east-check"
    _write_yaml(path, gate)
    _validate(pack.parent, capsys, True)


@pytest.mark.parametrize("section, field, value", [
    ("red_lines", "rule", ""),
    ("red_lines", "rule", "   "),
    ("red_lines", "rule", " PLACEHOLDER "),
    ("red_lines", "id", " FiXmE "),
    ("red_lines", "id", "   "),
    ("contingencies", "id", "   "),
    ("contingencies", "id", " ToDo "),
    ("contingencies", "rule", "   "),
    ("contingencies", "rule", " TBD "),
    ("contingencies", "rule", "<fill-rule>"),
    ("contingencies", "rule", "Notify <owner or team> on failure."),
])
def test_unfinished_preflight_field(pack: Path, capsys, section, field, value) -> None:
    path = pack / "preflight.yaml"
    preflight = yaml.safe_load(path.read_text())
    preflight[section][0][field] = value
    _write_yaml(path, preflight)

    _assert_schema_error(pack, capsys, "preflight", f"{section}.0.{field}")


@pytest.mark.parametrize("section, field", [
    ("red_lines", "id"),
    ("red_lines", "rule"),
    ("contingencies", "id"),
    ("contingencies", "rule"),
])
def test_prompt_in_later_preflight_entry(pack: Path, capsys, section, field) -> None:
    path = pack / "preflight.yaml"
    preflight = yaml.safe_load(path.read_text())
    entry = {"id": "archive", "rule": "Save the log."}
    entry[field] = "archive-<target>"
    preflight[section].append(entry)
    _write_yaml(path, preflight)

    _assert_schema_error(pack, capsys, "preflight", f"{section}.1.{field}")


def test_comparisons_do_not_hide_a_contingency_prompt(pack: Path, capsys) -> None:
    path = pack / "preflight.yaml"
    preflight = yaml.safe_load(path.read_text())
    retry = preflight["contingencies"][0]
    retry["rule"] = "If depth < 5 whenever demand > 8, notify <owner>."
    _write_yaml(path, preflight)

    _assert_schema_error(pack, capsys, "preflight", "contingencies.0.rule")

    retry["rule"] = retry["rule"].replace("<owner>", "Mira")
    _write_yaml(path, preflight)
    _validate(pack.parent, capsys, True)


def test_prompt_cannot_borrow_operands_from_other_lines(pack: Path, sample, capsys) -> None:
    sample["description"] = 'Check (latency < 200) and (name > "").'
    _write_yaml(pack / "done_gate.yaml", {"version": "1", "items": [sample]})
    path = pack / "preflight.yaml"
    text = """\
red_lines:
  - id: seal
    rule: Keep the backup.
contingencies:
  - id: retry
    rule: |-
      Notify:

      < owner or team >

      Then retry once.
"""
    path.write_text(text)

    _assert_schema_error(pack, capsys, "preflight", "contingencies.0.rule")

    path.write_text(text.replace("< owner or team >", "Mira"))
    _validate(pack.parent, capsys, True)


def test_valid_gate_and_preflight_text_is_preserved(tmp_project: ProjectManager, sample) -> None:
    pack = _ready(tmp_project)
    sample.update(id="  Smoke  ", category="  Testing  ", description="  No TODO markers remain.  ")
    gate = {"version": "1", "items": [sample]}
    preflight = {
        "red_lines": [{"id": "  Seal  ", "rule": "  Keep the backup.  "}],
        "contingencies": [{"id": "  Retry  ", "rule": '  Retry if "a" < name while size > 8.  '}],
    }
    gate_path = pack / "done_gate.yaml"
    preflight_path = pack / "preflight.yaml"
    _write_yaml(gate_path, gate)
    _write_yaml(preflight_path, preflight)

    report = validate_production_pack(tmp_project.project_dir)
    assert report.passed is True, report.findings
    parsed_gate = ProductionGate.model_validate(yaml.safe_load(gate_path.read_text()))
    parsed_preflight = ProductionPreflight.model_validate(yaml.safe_load(preflight_path.read_text()))
    assert parsed_gate.model_dump(exclude_unset=True) == gate
    assert parsed_preflight.model_dump(exclude_unset=True) == preflight


@pytest.mark.parametrize("rule", [
    "Notify [ < owner or team > ] on failure",
    'If label < "a>", notify <owner>.',
    'Check label < "<owner>".',
    "Check (latency < 200) and (COUNT(<column>) > 0).",
    """'Check (latency < 200) and (name > "<owner>").'""",
    "Check (latency < 200) and (COUNT(*) > 0), then notify '<'name'>'.",
    "Notify '<'owner or team'>' on failure.",
    "Notify '<'owner|team'>' on failure.",
    "Notify '<owner's email>' on failure.",
    "Notify '<owners' emails>' on failure.",
    "Notify ‘<owner’s email>’ on failure.",
    "Notify 'Use <owners' emails> on failure.'",
    "Notify <owner's email> or contact 'Mira'.",
    "Notify <owners' emails> and 'Mira'.",
    "Check label < E'a b>' then notify '<owner's email>'.",
    "Check latency < 5 and change > -(max(0, <lag>)).",
    "Notify '<owner's manager's email>' on failure.",
    "Notify '<owners' managers' emails>' on failure.",
    "Notify '<owner's email>' and Mira's team.",
    "Notify '< owner's email >' on failure.",
    "Notify '<'owner's email'>' on failure.",
    "Notify '<'...'>' on failure.",
    "Notify <owner's email> or the owners' team.",
    "Notify:\n'<owner's email>'\nThen retry.",
    "If depth < 5 -> notify <owner>.",
    "Notify '<owner's key=>' on failure.",
    "If depth < 5, notify <!-- owner -->.",
    "Check queue.size() > 0, then notify “<owner>”.",
    "Check queue.size() > 0, then notify r'<owner>'.",
    "Check queue.size() > 0, then notify ( < owner or team > ).",
    "Check count(*)\n< owner or team >\nqueue.size()",
])
def test_inline_contingency_prompt(pack: Path, capsys, rule) -> None:
    path = pack / "preflight.yaml"
    preflight = yaml.safe_load(path.read_text())
    preflight["contingencies"][0]["rule"] = rule
    _write_yaml(path, preflight)

    _assert_schema_error(pack, capsys, "preflight", "contingencies.0.rule")


@pytest.mark.parametrize("description", [
    'Check label < "a>"',
    "Check 'a<' > label",
    r'Check label < "a\">".',
    "p95 < 200 and 1. > error_rate",
    "Check price < $200 whenever count > 3.",
    "Check .5 < (limit) > 0.",
])
def test_gate_comparison_operands(pack: Path, sample, capsys, description) -> None:
    sample["description"] = description
    _write_yaml(pack / "done_gate.yaml", {"version": "1", "items": [sample]})

    _validate(pack.parent, capsys, True)


@pytest.mark.parametrize("description", [
    "Check (latency < 200) and (COUNT(id) > 0).",
    "Check (latency < 200) and (COUNT(*) > 0).",
    "Check (latency < 200) and (queue.size() > 0).",
    """'Check (latency < 200) and (name > "").'""",
    """Check '(latency < 200) and (name > "")'.""",
    '''Check "(latency < 200) and (name > "")".''',
    """Check '(latency < 200) and (name > '')'.""",
    'Check label < "a>"s.',
    "Check 'a<'s > label.",
    'Check raw < b"x>" whenever r"x<" > label.',
    "Check label < E'a>' whenever count(*) > 0.",
    "Check label < E'a b>' whenever count(*) > 0.",
    "Check label < E'a b' whenever count(*) > 0.",
    "Check title < E'<user' and E'team>' > floor.",
    "Check left < '<', '>' > right.",
    "Check N'a b<' > label.",
    "Check it's ready if label < E'O''Brien >' whenever count(*) > 0.",
    "Check it's ready if label < E'a b>' whenever count(*) > 0.",
    "Check the owners' label < E'a b>' if it's ready.",
    "Check label < E'a b>' and name > 'x'.",
    "Check N'a b<' > label and title < E'c d>'.",
    "Check label < E'a b>'\nand count(*) > 0.",
    "Check N'Hello, world.' < label and count(*) > 0.",
    "Check latency < 200 and change > -(max(0, lag)).",
    "Check latency < 200 and change > -(lag).",
    "Check latency < 200 and (max(0, lag))% > 0.",
    "Check latency < 200 and change > ( -(max(0, lag)) ).",
    "Check latency < 200 and -(max(0, lag)) > floor.",
    "Escape '<', '>' and '&' in output.",
    'Escape "<", ">" and "&" in output.',
    "Escape '<'. Escape '>'.",
    "If depth < 5 -> retry, else if demand > 8 => scale.",
    "Escape '<b' -> '&lt;b' when it's ready.",
    "Bucket '< 1 min' separately; alert on >5 failures.",
    "Check tag '<b' is escaped and a>b.",
    "Check it's true that 'a<' > label.",
    "Check it's '<' or '>' that is present.",
    "Check 5' < width and height > 6'.",
    "Check it's ready if latency < 5 and name > 'a>'.",
    "Check '<' and '>' are both present.",
    "Check (latency < 200) and (name > “”).",
    "Check (latency < 200) and (name > ‘’).",
    "Check (latency < 200) and (name > ``).",
    "Check (latency < 200) and (name > «»).",
    "Check label < “x>” whenever name > `a<`.",
    "Check value < $.limits[*] when queue.size() > 0.",
    "Check cost < ∞ and score > -∞.",
])
def test_custom_gate_comparisons(pack: Path, sample, capsys, description) -> None:
    sample["description"] = description
    _write_yaml(pack / "done_gate.yaml", {"items": [sample]})

    assert _validate(pack.parent, capsys, True)["findings"] == []


@pytest.mark.parametrize("rule", [
    "Retry if -1 < (count ( * )) > 0.",
    "Retry if depth <= 5 whenever max(0, queue.size()) >= 1.",
    "Retry if depth < 5 and rows[*] > 0.",
    "Retry if depth < 5 and len([]) > 0.",
    "Retry if depth < 5 and change > -(.5).",
    "Retry if depth < 5 and change > +((max(0, lag))).",
    "Retry if label < E'a b>' whenever count(*) > 0.",
    "Retry if depth < 5 -> notify 'Mira's team'.",
    "Notify 'Mira's team' on failure.",
    """Retry if "(latency < 200) and (name > '')".""",
    r'Retry if "(latency < 200) and (name > \"\")".',
])
def test_preflight_comparison_operands(pack: Path, capsys, rule) -> None:
    path = pack / "preflight.yaml"
    preflight = yaml.safe_load(path.read_text())
    preflight["red_lines"][0]["rule"] = rule
    _write_yaml(path, preflight)

    _validate(pack.parent, capsys, True)
    parsed = ProductionPreflight.model_validate(yaml.safe_load(path.read_text()))
    assert parsed.red_lines[0].rule == rule
