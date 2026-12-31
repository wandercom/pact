"""Production gates require evidence for the whole saved plan and a verified pass."""

from __future__ import annotations

import re
from typing import Literal

import pytest
import yaml

from pact.certification import compute_self_hash, verify_certification
from pact.production import initialize_production_pack, validate_production_pack
from pact.project import ProjectManager
from pact.schemas import (
    CertificationArtifact,
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
)
from pact.schemas_production import ProductionValidationReport
from tests.test_production import _make_ready_pack, _write_yaml
from tests.test_project import tmp_project as tmp_project


PLAN_SOURCES = ("contracts", "contract_tests", "goodhart_tests")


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
