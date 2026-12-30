"""Empty component runs must remain distinguishable from passing runs."""

import asyncio
from argparse import Namespace
from unittest.mock import AsyncMock

import pytest

from pact import cli
from pact.config import GlobalConfig
from pact.design_doc import render_design_doc
from pact.lifecycle import rebuild_state_from_audit
from pact.project import ProjectManager
from pact.schemas import (
    CertificationArtifact,
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    DesignDocument,
    TestResults,
)


@pytest.mark.parametrize("errors", [0, 1])
def test_empty_run_output_and_audit(tmp_path, monkeypatch, capsys, errors):
    project = ProjectManager(tmp_path)
    project.init()
    project.save_state(project.create_run())
    node = DecompositionNode(component_id="part", name="Part", description="Example")
    project.save_tree(DecompositionTree(root_id="part", nodes={"part": node}))
    project.save_contract(ComponentContract(component_id="part", name="Part", description="Example"))
    project.save_test_suite(ContractTestSuite(component_id="part", contract_version=1))

    result = TestResults(total=0, passed=0, failed=0, errors=errors)
    monkeypatch.setattr(cli, "load_global_config", GlobalConfig)
    monkeypatch.setattr("pact.test_harness.run_contract_tests", AsyncMock(return_value=result))
    monkeypatch.setattr("pact.scheduler.is_iterative_backend", lambda backend: True)
    monkeypatch.setattr("pact.scheduler.implement_component_iterative", AsyncMock(return_value=result))
    args = Namespace(project_dir=tmp_path, component_id="part", competitive=False, agents=1)

    def check_output():
        output = capsys.readouterr().out
        assert "not tested" in output
        assert "passed" not in output.lower()

    with pytest.raises(SystemExit) as exc:
        asyncio.run(cli.cmd_test(args))
    assert exc.value.code == 1
    check_output()
    assert asyncio.run(cli.cmd_build(args)) == 1
    check_output()
    cli._show_component_detail(project, "part")
    check_output()
    cli.cmd_tree(args)
    check_output()
    cli.cmd_components(args)
    check_output()

    audit = project.load_audit()
    assert [e["detail"] for e in audit if e["action"] == "build"] == ["part: not tested"]
    replay = rebuild_state_from_audit(audit, str(tmp_path))
    assert replay.component_tasks[0].status == "failed"
    tree = project.load_tree()
    assert tree.nodes["part"].test_results == result
    doc = DesignDocument(project_id="example", title="Example", decomposition_tree=tree)
    assert "Test result: not tested" in render_design_doc(doc)


def test_certification_reports_empty_suites(tmp_path, monkeypatch, capsys):
    project = ProjectManager(tmp_path)
    project.init()
    empty = {"part": {"total": 0, "passed": 0, "failed": 0}}
    cert = CertificationArtifact(
        verdict="fail", visible_results=empty, goodhart_results=empty, emission_results=empty,
    )
    monkeypatch.setattr("pact.certification.certify", AsyncMock(return_value=cert))
    with pytest.raises(SystemExit) as exc:
        asyncio.run(cli.cmd_certify(Namespace(project_dir=tmp_path)))
    assert exc.value.code == 1
    output = capsys.readouterr().out
    assert output.count("tests: not tested") == 3
    assert "passed" not in output.lower()
