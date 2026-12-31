"""Production gates require evidence for the whole saved plan and a verified pass."""

from __future__ import annotations

import argparse
import io
import json
import re
from contextlib import redirect_stdout
from typing import Literal

import pytest
import yaml

from pact.certification import compute_self_hash, verify_certification
from pact.cli import cmd_production
from pact.contracts import validate_all_contracts, validate_test_suite
from pact.production import (
    initialize_production_pack,
    save_production_report,
    validate_production_pack,
)
from pact.project import ProjectManager
from pact.schemas import (
    CertificationArtifact,
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
)
from pact.schemas_production import ProductionValidationReport
from tests.test_contracts import _make_contract, _make_test_suite
from tests.test_production import _make_ready_pack, _write_yaml
from tests.test_project import tmp_project as tmp_project


PLAN_SOURCES = ("contracts", "contract_tests", "goodhart_tests")
VITEST_SUM = (
    "import { test, expect } from 'vitest'\n"
    "test('sum', () => expect(1 + 1).toBe(2))"
)


@pytest.fixture
def plan(tmp_project: ProjectManager) -> ProjectManager:
    tree = DecompositionTree(
        root_id="board",
        nodes={
            "board": DecompositionNode(
                component_id="board", name="Board", description="Drawing board",
                children=["ink", "paper"],
            ),
            "ink": DecompositionNode(
                component_id="ink", name="Ink", description="Drawing ink",
                parent_id="board", depth=1,
            ),
            "paper": DecompositionNode(
                component_id="paper", name="Paper", description="Drawing paper",
                parent_id="board", depth=1,
            ),
        },
    )
    for cid, node in tree.nodes.items():
        node.contract = ComponentContract(
            component_id=cid, name=node.name, description=node.description,
        )
        node.implementation_status = "contracted"
        tmp_project.save_contract(node.contract)
        tmp_project.save_test_suite(ContractTestSuite(
            component_id=cid, contract_version=node.contract.version,
            generated_code="def test_contract():\n    assert 2 + 2 == 4\n",
        ))
        tmp_project.save_goodhart_suite(ContractTestSuite(
            component_id=cid, contract_version=node.contract.version,
            generated_code="def test_goodhart():\n    assert 2 + 0 == 2\n",
        ))
    tmp_project.save_tree(tree)
    return tmp_project


def _validate(project: ProjectManager, *sources: str) -> ProductionValidationReport:
    root = project.project_dir
    path = initialize_production_pack(root, overwrite=True) / "done_gate.yaml"
    items = {
        item["evidence_source"]: item
        for item in yaml.safe_load(path.read_text())["items"]
        if item["evidence_kind"] == "derived"
    }
    # Stamp the pack after the test has changed the on-disk evidence.
    _make_ready_pack(root)
    gate = yaml.safe_load(path.read_text())
    gate["items"].extend(items[source] for source in sources)
    _write_yaml(path, gate)

    report = validate_production_pack(root)
    assert report.current_source_fingerprint
    assert report.declared_source_fingerprint == report.current_source_fingerprint
    return report


def _assert_blocked(
    report: ProductionValidationReport, item_id: str, component_id: str = "",
) -> None:
    assert report.passed is False
    errors = [finding for finding in report.findings if finding.severity == "error"]
    assert {finding.item_id for finding in errors} == {item_id}, errors
    if component_id:
        assert any(re.search(rf"\b{component_id}\b", finding.message) for finding in errors), errors


def _certificate(
    project: ProjectManager, verdict: Literal["pass", "partial", "fail"],
) -> CertificationArtifact:
    cert = CertificationArtifact(
        project_id=project.project_dir.name, components=["board", "ink", "paper"],
        verdict=verdict, summary="Drawing tests completed.",
    )
    cert.self_hash = compute_self_hash(cert)
    assert verify_certification(cert) == (True, [])
    return cert


def test_complete_plan_and_verified_certificate_pass(plan: ProjectManager) -> None:
    plan.save_certification(_certificate(plan, "pass"))

    report = _validate(plan, *PLAN_SOURCES, "certification")

    assert report.passed is True, report.findings


def test_missing_ink_contract_blocks_planned_components(plan: ProjectManager) -> None:
    (plan.contract_dir("ink") / "interface.json").unlink()

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "planned_components", "ink")


def test_paper_contract_identifying_ink_blocks_planned_components(plan: ProjectManager) -> None:
    ink = plan.contract_dir("ink") / "interface.json"
    (plan.contract_dir("paper") / "interface.json").write_bytes(ink.read_bytes())

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "planned_components", "paper")


@pytest.mark.parametrize(("source", "item_id"), [
    ("contracts", "planned_components"),
    ("contract_tests", "contract_tests"),
    ("goodhart_tests", "goodhart_tests"),
])
def test_sheet_evidence_does_not_cover_paper_indexed_as_sheet(
    tmp_project: ProjectManager, source: str, item_id: str,
) -> None:
    node = DecompositionNode(component_id="paper", name="Paper", description="Drawing paper")
    tree = DecompositionTree(root_id="sheet", nodes={"sheet": node})
    tmp_project.save_tree(tree)
    tmp_project.save_contract(_make_contract("sheet"))
    tmp_project.save_test_suite(_make_test_suite("sheet"))
    tmp_project.save_goodhart_suite(_make_test_suite("sheet"))
    assert validate_all_contracts(
        tree, tmp_project.load_all_contracts(), tmp_project.load_all_test_suites(),
    ).passed

    _assert_blocked(_validate(tmp_project, source), item_id, "paper")

    tmp_project.save_contract(_make_contract("paper"))
    tmp_project.save_test_suite(_make_test_suite("paper"))
    tmp_project.save_goodhart_suite(_make_test_suite("paper"))
    report = _validate(tmp_project, source)
    assert report.passed is True, report.findings
    assert len(report.derived_evidence[source]) == 2


def test_unreadable_contract_blocks_planned_components(plan: ProjectManager) -> None:
    (plan.contract_dir("board") / "interface.json").write_text("{")

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "planned_components", "board")


def test_matching_id_alone_is_not_a_contract(plan: ProjectManager) -> None:
    (plan.contract_dir("ink") / "interface.json").write_text('{"component_id": "ink"}')

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "planned_components", "ink")


def test_visible_tests_for_leaves_do_not_cover_board(plan: ProjectManager) -> None:
    plan.test_code_path("board").unlink()

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "contract_tests", "board")


def test_blank_visible_test_blocks_contract_tests(plan: ProjectManager) -> None:
    plan.test_code_path("paper").write_text(" \t\n")

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "contract_tests", "paper")


@pytest.mark.parametrize("component_id", ["paper", "board"])
def test_saved_goodhart_suite_without_test_code_blocks_gate(
    plan: ProjectManager, component_id: str,
) -> None:
    plan.goodhart_test_code_path(component_id).unlink()
    assert plan.load_goodhart_suite(component_id) is not None

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "goodhart_tests", component_id)


def test_blank_goodhart_test_for_ink_blocks_gate(plan: ProjectManager) -> None:
    plan.goodhart_test_code_path("ink").write_text(" \t\n")

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "goodhart_tests", "ink")


def _save_typescript_tests(plan: ProjectManager, source: str, ink_code: str) -> None:
    config = yaml.safe_load(plan.config_path.read_text())
    config["language"] = "typescript"
    _write_yaml(plan.config_path, config)
    default_code = "test('sum', () => expect(1 + 1).toBe(2))"
    for cid in ("board", "ink", "paper"):
        for name, save in (
            ("contract_tests", plan.save_test_suite),
            ("goodhart_tests", plan.save_goodhart_suite),
        ):
            code = ink_code if cid == "ink" and name == source else default_code
            suite = _make_test_suite(cid, code)
            suite.test_language = "typescript"
            assert validate_test_suite(suite) == []
            save(suite)


@pytest.mark.parametrize("source", ["goodhart_tests", "contract_tests"])
@pytest.mark.parametrize("code", ["\n\ufeff", "\ufeff", "\ufeff \t\ufeff\u2028\ufeff\n"])
def test_typescript_whitespace_blocks_gate(plan: ProjectManager, source: str, code: str) -> None:
    _save_typescript_tests(plan, source, code)

    _assert_blocked(_validate(plan, *PLAN_SOURCES), source, "ink")


@pytest.mark.parametrize("source", ["goodhart_tests", "contract_tests"])
def test_nonblank_typescript_with_bom_passes(plan: ProjectManager, source: str) -> None:
    _save_typescript_tests(plan, source, "\n\ufefftest('sum', () => expect(1 + 1).toBe(2))\ufeff")

    report = _validate(plan, *PLAN_SOURCES)
    assert report.passed is True, report.findings


@pytest.mark.parametrize("header", [
    b"# coding: latin-1\n",
    b"# coding: latin-1  # caf\xe9\n",
    b"# caf\xe9\n# coding=Latin-1\n",
    b"# caf\xe9\r# coding: ISO-8859-1\r",
])
def test_latin1_python_test_passes(plan: ProjectManager, header: bytes) -> None:
    path = plan.test_code_path("ink")
    code = header + b"def test_word():\n    assert len('caf\xe9') == 4\n"
    compile(code, str(path), "exec")
    path.write_bytes(code)

    report = _validate(plan, *PLAN_SOURCES)
    assert report.passed is True, report.findings


@pytest.mark.parametrize("language", ["Python", "", None, "py", "custom"])
def test_python_fallback_honors_encoding_declarations(
    plan: ProjectManager, language: str | None,
) -> None:
    config = yaml.safe_load(plan.config_path.read_text())
    config["language"] = language
    _write_yaml(plan.config_path, config)
    path = plan.goodhart_test_code_path("ink")
    code = b"# coding: latin-1\ndef test_word():\n    assert len('caf\xe9') == 4\n"
    compile(code, str(path), "exec")
    path.write_bytes(code)

    report = _validate(plan, *PLAN_SOURCES)
    assert report.passed is True, report.findings

    path.write_bytes(b"# coding: unknown\n")
    _assert_blocked(_validate(plan, *PLAN_SOURCES), "goodhart_tests", "ink")


@pytest.mark.parametrize("code", [
    b"\xef\xbb\xbf \n",
    b"\xef\xbb\xbf# coding: latin-1\n",
    b"# coding: unknown\n",
    b"\xff\n",
])
def test_blank_or_unreadable_python_test_blocks_gate(plan: ProjectManager, code: bytes) -> None:
    plan.goodhart_test_code_path("ink").write_bytes(code)

    _assert_blocked(_validate(plan, *PLAN_SOURCES), "goodhart_tests", "ink")


@pytest.fixture
def latin1_plan(plan: ProjectManager, monkeypatch: pytest.MonkeyPatch) -> ProjectManager:
    # Simulate a Latin-1 default for pathlib without changing the process locale.
    monkeypatch.setattr(io, "text_encoding", lambda encoding, stacklevel=2: encoding or "latin-1")
    return plan


@pytest.mark.parametrize("configure_language", [True, False])
@pytest.mark.parametrize(("language", "code"), [
    ("javascript", VITEST_SUM + " // cafe\n"),
    ("javascript", VITEST_SUM + " // café\n"),
    ("javascript", VITEST_SUM + " // café\r\n"),
    ("javascript", "#!/usr/bin/node # coding: unknown\n" + VITEST_SUM + "\n"),
    ("JavaScript", VITEST_SUM + " // café\n"),
    ("js", VITEST_SUM + " // café\n"),
    ("typescript", VITEST_SUM + " // café\n"),
    ("TypeScript", VITEST_SUM + " // café\n"),
    ("rust", "#[test]\nfn sum() { assert_eq!(1 + 1, 2); } // café\n"),
])
def test_non_python_suites_saved_under_latin1_pass(
    latin1_plan: ProjectManager, language: str, code: str, configure_language: bool,
) -> None:
    if configure_language:
        config = yaml.safe_load(latin1_plan.config_path.read_text())
        config["language"] = language
        _write_yaml(latin1_plan.config_path, config)
    else:
        # Adoption can set the suite language while leaving pact.yaml at its default.
        assert latin1_plan.language == "python"
    ink = DecompositionNode(component_id="ink", name="Ink", description="Drawing ink")
    latin1_plan.save_tree(DecompositionTree(root_id="ink", nodes={"ink": ink}))
    suite = _make_test_suite("ink", code)
    suite.test_language = language
    assert validate_test_suite(suite) == []
    visible_metadata = latin1_plan.save_test_suite(suite)
    hidden_metadata = latin1_plan.save_goodhart_suite(suite)
    assert latin1_plan.load_test_suite("ink") == suite
    assert latin1_plan.load_goodhart_suite("ink") == suite
    assert latin1_plan.test_code_path("ink").read_bytes() == code.encode("latin-1")
    assert latin1_plan.goodhart_test_code_path("ink").read_bytes() == code.encode("latin-1")

    report = _validate(latin1_plan, *PLAN_SOURCES)
    assert report.passed is True, report.findings

    if configure_language:
        # The visible file remains sufficient without suite metadata.
        visible_metadata.unlink()
        hidden_metadata.unlink()
    latin1_plan.goodhart_test_code_path("ink").write_text(" \xa0\n")
    _assert_blocked(_validate(latin1_plan, *PLAN_SOURCES), "goodhart_tests", "ink")


def test_latin1_locale_does_not_override_python_encoding(latin1_plan: ProjectManager) -> None:
    path = latin1_plan.test_code_path("ink")
    path.write_bytes(b"# coding: utf-8\ndef test_word():\n    assert len('caf\xe9') == 4\n")

    _assert_blocked(_validate(latin1_plan, *PLAN_SOURCES), "contract_tests", "ink")


def test_stale_suite_cannot_override_python_encoding(latin1_plan: ProjectManager) -> None:
    suite = _make_test_suite("ink", VITEST_SUM + " // café\n")
    suite.test_language = "javascript"
    latin1_plan.save_goodhart_suite(suite)
    latin1_plan.goodhart_test_code_path("ink").write_bytes(b"# coding: unknown\n")

    _assert_blocked(_validate(latin1_plan, *PLAN_SOURCES), "goodhart_tests", "ink")


@pytest.mark.parametrize("source", ["goodhart_tests", "contract_tests"])
def test_typescript_saved_under_latin1_requires_nonblank_code(
    latin1_plan: ProjectManager, source: str,
) -> None:
    code = "test('sum', () => expect(1 + 1).toBe(2)) // café\n"
    _save_typescript_tests(latin1_plan, source, code)
    report = _validate(latin1_plan, *PLAN_SOURCES)
    assert report.passed is True, report.findings

    _save_typescript_tests(latin1_plan, source, " \xa0\n")
    _assert_blocked(_validate(latin1_plan, *PLAN_SOURCES), source, "ink")


def test_verified_latin1_certificate_passes(latin1_plan: ProjectManager) -> None:
    cert = _certificate(latin1_plan, "pass")
    cert.summary = "Tests terminés."
    cert.self_hash = compute_self_hash(cert)
    path = latin1_plan.save_certification(cert)
    assert b"termin\xe9s" in path.read_bytes()
    loaded = latin1_plan.load_certification()
    assert loaded is not None
    assert loaded == cert
    assert verify_certification(loaded) == (True, [])

    report = _validate(latin1_plan, "certification")
    assert report.passed is True, report.findings


def test_latin1_project_path_round_trips_in_saved_report(latin1_plan: ProjectManager) -> None:
    root = latin1_plan.project_dir
    project = ProjectManager(root.rename(root.with_name("café")))
    report = _validate(project, *PLAN_SOURCES)
    assert report.passed is True, report.findings

    saved = save_production_report(report, project.project_dir)
    assert ProductionValidationReport.model_validate_json(saved.read_text()) == report
    assert ProductionValidationReport.model_validate_json(saved.read_bytes()) == report


def test_missing_hash_saves_failed_report_under_latin1(latin1_plan: ProjectManager) -> None:
    cert = _certificate(latin1_plan, "pass")
    cert.self_hash = ""
    latin1_plan.save_certification(cert)

    report = _validate(latin1_plan, "certification")
    _assert_blocked(report, "certification")
    saved = save_production_report(report, latin1_plan.project_dir)
    assert ProductionValidationReport.model_validate_json(saved.read_bytes()) == report
    assert ProductionValidationReport.model_validate_json(saved.read_text()) == report


@pytest.mark.parametrize("bad_hash", ["", "\u2603"])
@pytest.mark.parametrize("json_output", [False, True])
def test_bad_hash_reports_failure_to_latin1_cli(
    latin1_plan: ProjectManager, capsys: pytest.CaptureFixture[str],
    bad_hash: str, json_output: bool,
) -> None:
    cert = _certificate(latin1_plan, "pass")
    cert.self_hash = bad_hash
    path = latin1_plan.certification_dir / "certification.json"
    path.write_text(json.dumps(cert.model_dump()))
    _assert_blocked(_validate(latin1_plan, "certification"), "certification")

    with pytest.raises(SystemExit) as exc:
        cmd_production(argparse.Namespace(
            production_command="validate", project_dir=str(latin1_plan.project_dir),
            json_output=json_output,
        ))
    assert exc.value.code == 1
    assert b"certification" in capsys.readouterr().out.encode("latin-1")


@pytest.mark.parametrize("json_output", [False, True])
def test_missing_component_is_identifiable_on_latin1_console(
    plan: ProjectManager, json_output: bool,
) -> None:
    cid = "ink-\u2603"
    node = DecompositionNode(component_id=cid, name="Ink", description="Drawing ink")
    plan.save_tree(DecompositionTree(root_id=cid, nodes={cid: node}))
    report = _validate(plan, "contract_tests")
    _assert_blocked(report, "contract_tests")
    assert cid in report.findings[0].message

    output = io.BytesIO()
    with io.TextIOWrapper(output, encoding="latin-1", write_through=True) as console:
        with redirect_stdout(console), pytest.raises(SystemExit) as exc:
            cmd_production(argparse.Namespace(
                production_command="validate", project_dir=str(plan.project_dir),
                json_output=json_output,
            ))
        assert exc.value.code == 1
        text = output.getvalue().decode("latin-1")
    if json_output:
        text = json.loads(text)["findings"][0]["message"]
    assert ascii(cid) in text


@pytest.mark.parametrize("verdict", ["partial", "fail"])
def test_correctly_hashed_nonpassing_certificate_blocks_gate(
    plan: ProjectManager, verdict: Literal["partial", "fail"],
) -> None:
    plan.save_certification(_certificate(plan, verdict))

    _assert_blocked(_validate(plan, "certification"), "certification")


def test_passing_certificate_without_self_hash_blocks_gate(plan: ProjectManager) -> None:
    cert = _certificate(plan, "pass")
    cert.self_hash = ""
    plan.save_certification(cert)

    _assert_blocked(_validate(plan, "certification"), "certification")


def test_changed_summary_blocks_certification_until_restored(plan: ProjectManager) -> None:
    cert = _certificate(plan, "pass")
    path = plan.save_certification(cert)
    original = path.read_bytes()
    changed = cert.model_copy(update={"summary": "Changed after hashing."})
    assert verify_certification(changed)[0] is False
    plan.save_certification(changed)

    _assert_blocked(_validate(plan, "certification"), "certification")

    path.write_bytes(original)
    report = _validate(plan, "certification")
    assert report.passed is True, report.findings
    assert all(finding.item_id != "certification" for finding in report.findings)


def test_malformed_certificate_blocks_certification(plan: ProjectManager) -> None:
    (plan.certification_dir / "certification.json").write_text("{")

    _assert_blocked(_validate(plan, "certification"), "certification")


def test_unrequested_evidence_does_not_block_visible_tests(plan: ProjectManager) -> None:
    (plan.contract_dir("ink") / "interface.json").write_text("{")
    plan.goodhart_test_code_path("paper").unlink()
    (plan.certification_dir / "certification.json").write_text("{")

    report = _validate(plan, "contract_tests")

    assert report.passed is True, report.findings


def test_missing_visible_test_does_not_block_contracts_only(plan: ProjectManager) -> None:
    plan.test_code_path("board").unlink()

    report = _validate(plan, "contracts")

    assert report.passed is True, report.findings
