"""Component names at project, capture, and dependency boundaries."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from pact.constrain import get_seeded_component_names, load_constrain_artifacts
from pact.deploy import generate_baton_yaml
from pact.drift import (
    ArtifactBaseline,
    build_dependency_graph_from_contracts,
    capture_baseline,
    detect_changed_components,
    load_baseline,
    select_affected_tests,
)
from pact.ledger import load_all_ledger_assertions
from pact.mcp_server import _create_mcp_app
from pact.project import ProjectManager
from pact.schemas import ComponentContract, ContractTestSuite
from tests.test_mcp_server import _add_contract, _setup_project


def test_absolute_path_outside_project(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    with pytest.raises(ValueError, match="(?i)outside|escape|within|under|relative"):
        capture_baseline(str(outside), root)


def test_empty_name(tmp_path):
    with pytest.raises(ValueError, match="(?i)empty|blank|required|component|name"):
        capture_baseline("", tmp_path)


def test_parent_escape(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    with pytest.raises(ValueError, match=r"(?i)outside|escape|within|under|relative|travers|\.\."):
        capture_baseline("../meter", root)


@pytest.fixture(params=["meter", "./meter", ".//meter", "meter/", "absolute", "Meter"])
def name(request, tmp_path):
    _setup_project(tmp_path)
    _add_contract(tmp_path, "meter")
    src = tmp_path / "src" / "meter"
    src.mkdir(parents=True)
    (src / "reading.py").write_text("reading = 0\n")
    if request.param == "absolute":
        return str(tmp_path / "meter")
    if request.param == "Meter" and not (src.parent / "Meter").exists():
        # On a case-sensitive volume this is a distinct component.
        _add_contract(tmp_path, "Meter")
        (src.parent / "Meter").mkdir()
        (src.parent / "Meter" / "reading.py").write_text("reading = 2\n")
        capture_baseline("Meter", tmp_path)
        capture_baseline("meter", tmp_path)
    return request.param


def _expected(root: Path, name: str) -> str:
    if name == "Meter" and not (root / "src" / "meter").samefile(root / "src" / name):
        return "Meter"
    return "meter"


def _display(root: Path, dependency: str):
    _add_contract(root, "display")
    path = root / "contracts" / "display" / "interface.json"
    data = json.loads(path.read_text())
    data["dependencies"] = [dependency]
    path.write_text(json.dumps(data))


def _assert_reruns(root: Path, component_id: str, value: int = 1):
    reading = root / "src" / component_id / "reading.py"
    reading.write_text(f"reading = {value}\n")
    for _ in range(2):
        graph = build_dependency_graph_from_contracts(root / "contracts")
        changed = detect_changed_components(root)
        assert changed == [component_id]
        assert select_affected_tests(changed, graph) == sorted([component_id, "display"])


@pytest.mark.parametrize("passed", [True, False])
def test_capture_and_recapture(tmp_path, name, passed):
    cid = _expected(tmp_path, name)
    _display(tmp_path, name)
    if not passed:
        capture_baseline(cid, tmp_path)
        capture_baseline("display", tmp_path)
    baseline = capture_baseline(name, tmp_path, test_passed=passed)
    assert baseline.component_id == cid
    assert baseline.test_passed is passed
    assert load_baseline(cid, tmp_path) == baseline
    if passed:
        capture_baseline("display", tmp_path)
    assert detect_changed_components(tmp_path) == []
    _assert_reruns(tmp_path, cid)
    capture_baseline(name, tmp_path)
    assert detect_changed_components(tmp_path) == []
    _assert_reruns(tmp_path, cid, value=3)


def test_root_link_outside_project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "meter").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        capture_baseline("meter", root)


@pytest.mark.parametrize("linked", [False, True])
def test_root_link_preserves_implementation_hash_and_reruns(tmp_path, linked):
    src = tmp_path / "src" / "meter"
    src.mkdir(parents=True)
    (src / "reading.py").write_text("reading = 0\n")
    for cid, data in (("meter", {}), ("display", {"dependencies": ["meter"]})):
        directory = tmp_path / "contracts" / cid
        directory.mkdir(parents=True)
        (directory / "interface.json").write_text(json.dumps(data))
    if linked:
        (tmp_path / "meter").symlink_to("src/meter", target_is_directory=True)

    baseline = capture_baseline("meter", tmp_path)
    capture_baseline("display", tmp_path)
    assert baseline.component_id == "meter"
    assert baseline.impl_hash
    assert detect_changed_components(tmp_path) == []
    _assert_reruns(tmp_path, "meter")


def test_snapshot_name(tmp_path, name):
    assert ArtifactBaseline.from_component(name, tmp_path).component_id == _expected(tmp_path, name)


def test_load_by_alias(tmp_path, name):
    baseline = capture_baseline(_expected(tmp_path, name), tmp_path)
    assert load_baseline(name, tmp_path) == baseline


def test_failed_capture_with_relative_dependency(tmp_path):
    _add_contract(tmp_path, "meter")
    src = tmp_path / "src" / "meter"
    src.mkdir(parents=True)
    (src / "reading.py").write_text("reading = 0\n")
    capture_baseline("meter", tmp_path)
    _display(tmp_path, "./meter")
    capture_baseline("display", tmp_path)
    capture_baseline("./meter", tmp_path, test_passed=False)
    assert detect_changed_components(tmp_path) == []
    _assert_reruns(tmp_path, "meter")


@pytest.mark.parametrize("reader", ["load", "scan"])
def test_old_capture(tmp_path, name, reader):
    cid = _expected(tmp_path, name)
    baseline = capture_baseline(cid, tmp_path)
    path = tmp_path / ".pact" / "baselines" / f"{cid}.json"
    data = json.loads(path.read_text())
    data["component_id"] = name
    path.write_text(json.dumps(data))
    if reader == "load":
        assert load_baseline(cid, tmp_path) == baseline
    else:
        _display(tmp_path, cid)
        capture_baseline("display", tmp_path)
        assert detect_changed_components(tmp_path) == []
        _assert_reruns(tmp_path, cid)


@pytest.mark.parametrize("passed", [True, False])
def test_case_rename(tmp_path, passed):
    _add_contract(tmp_path, "Meter")
    src = tmp_path / "src" / "Meter"
    src.mkdir(parents=True)
    (src / "reading.py").write_text("reading = 0\n")
    capture_baseline("Meter", tmp_path)
    ignores_case = (src.parent / "meter").exists()
    for directory in (src, tmp_path / "contracts" / "Meter"):
        directory.rename(directory.with_name("meter"))
    _display(tmp_path, "meter")
    if passed:
        capture_baseline("meter", tmp_path)
    capture_baseline("display", tmp_path)
    if not passed:
        capture_baseline("meter", tmp_path, test_passed=False)
    assert detect_changed_components(tmp_path) == []
    if ignores_case:
        assert load_baseline("Meter", tmp_path).component_id == "meter"
    _assert_reruns(tmp_path, "meter")


def test_read_before_recapture_after_case_rename(tmp_path):
    _add_contract(tmp_path, "Meter")
    capture_baseline("Meter", tmp_path)
    directory = tmp_path / "contracts" / "Meter"
    ignores_case = directory.with_name("meter").exists()
    directory.rename(directory.with_name("meter"))
    if ignores_case:
        assert load_baseline("meter", tmp_path).component_id == "meter"
    else:
        assert load_baseline("meter", tmp_path) is None


def test_dependency_graph(tmp_path, name):
    _display(tmp_path, name)
    graph = build_dependency_graph_from_contracts(tmp_path / "contracts")
    assert graph["display"] == [_expected(tmp_path, name)]


def test_project_contract(tmp_path, name):
    cid = _expected(tmp_path, name)
    path = tmp_path / "contracts" / cid / "interface.json"
    data = json.loads(path.read_text())
    data["component_id"] = name
    path.write_text(json.dumps(data))
    contract = ProjectManager(tmp_path).load_contract(name)
    assert contract is not None
    assert contract.component_id == cid


def test_project_dependencies(tmp_path, name):
    _display(tmp_path, name)
    contracts = ProjectManager(tmp_path).load_all_contracts()
    assert contracts["display"].dependencies == [_expected(tmp_path, name)]


def test_component_settings(tmp_path, name):
    settings = {"components": [{"id": name}]}
    (tmp_path / "component_map.yaml").write_text(yaml.safe_dump(settings))
    ctx = load_constrain_artifacts(tmp_path)
    assert get_seeded_component_names(ctx) == [_expected(tmp_path, name)]


def _tree(root: Path, *ids: str):
    nodes = {
        cid: {"component_id": cid, "name": cid, "description": cid}
        for cid in ids
    }
    directory = root / "decomposition"
    directory.mkdir()
    (directory / "tree.json").write_text(json.dumps({"root_id": ids[0], "nodes": nodes}))


def test_project_tree(tmp_path, name):
    _tree(tmp_path, name)
    tree = ProjectManager(tmp_path).load_tree()
    cid = _expected(tmp_path, name)
    assert tree.root_id == cid
    assert tree.nodes[cid].component_id == cid


@pytest.mark.parametrize("embedded", [False, True])
def test_deploy_dependency(tmp_path, name, embedded):
    cid = _expected(tmp_path, name)
    _tree(tmp_path, cid, "display")
    if embedded:
        path = tmp_path / "decomposition" / "tree.json"
        tree = json.loads(path.read_text())
        tree["nodes"]["display"]["contract"] = {"dependencies": [name]}
        path.write_text(json.dumps(tree))
    else:
        _display(tmp_path, name)
    generate_baton_yaml(tmp_path)
    config = yaml.safe_load((tmp_path / "baton.yaml").read_text())
    assert config["edges"] == [{"source": "display", "target": "meter"}]


@pytest.mark.parametrize("handler", ["pact_contract", "resource_contract"])
def test_mcp_contract_lookup(tmp_path, name, handler, monkeypatch):
    # Collect both registered handlers without starting a transport.
    handlers = {}

    def register(func):
        handlers[func.__name__] = func
        return func

    app = Mock()
    app.tool.return_value = register
    app.resource.return_value = register

    class FakeMCP:
        def __init__(self, *args, **kwargs):
            self.tool = app.tool
            self.resource = app.resource

    module = SimpleNamespace(FastMCP=FakeMCP)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", module)
    monkeypatch.setenv("PACT_PROJECT_DIR", str(tmp_path))
    _create_mcp_app()
    lookup = Mock(return_value=ProjectManager(tmp_path).load_contract(_expected(tmp_path, name)))
    monkeypatch.setattr(ProjectManager, "load_contract", lookup)
    result = json.loads(handlers[handler](name))
    lookup.assert_called_once_with(_expected(tmp_path, name))
    assert result["component_id"] == _expected(tmp_path, name)


@pytest.mark.parametrize("command", ["status", "build", "diff", "tasks", "handoff", "sentinel"])
def test_cli(tmp_path, name, command, monkeypatch, capsys):
    from pact import cli

    cid = _expected(tmp_path, name)
    _tree(tmp_path, cid)
    monkeypatch.setattr(cli, "load_global_config", Mock())
    args = ["pact", command, str(tmp_path), name]
    if command == "tasks":
        args = ["pact", "tasks", str(tmp_path), "--component", name, "--json"]
    elif command == "build":
        args.append("--plan-only")
    elif command == "sentinel":
        args.insert(2, "push-contract")
        args.append(str(tmp_path / "contracts" / cid / "interface.json"))
    elif command == "diff":
        attempts = Mock(return_value=[])
        monkeypatch.setattr(ProjectManager, "list_attempts", attempts)
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    output = capsys.readouterr().out
    if command == "tasks":
        assert {task["component_id"] for task in json.loads(output)} == {cid}
    elif command == "build":
        assert f"Component: {cid} ({cid})" in output
    elif command == "status":
        assert f"ID: {cid}" in output
    elif command == "sentinel":
        assert f"Contract updated for {cid}\n" in output
    elif command == "diff":
        attempts.assert_called_once_with(cid)
    else:
        assert "starting fresh" in output


@pytest.mark.parametrize("name", ["meter", "Meter"])
def test_separate_audit_contract(tmp_path, name):
    code = tmp_path / "code"
    code.mkdir()
    audit = tmp_path / "audit"
    project = ProjectManager(code, audit_dir=audit)
    meter = ComponentContract(component_id="meter", name="Meter", description="Read")
    path = project.save_contract(meter)
    expected = {"meter": meter}
    if not (audit / "contracts" / name).exists():
        assert project.load_contract(name) is None
        other = ComponentContract(component_id=name, name="Other", description="Read")
        project.save_contract(other)
        expected[name] = other
    else:
        assert path.parent.samefile(audit / "contracts" / name)
        assert project.load_contract(name) == meter
        data = json.loads(path.read_text())
        data["component_id"] = name
        path.write_text(json.dumps(data))
    assert project.load_contract(name) == expected.get(name, meter)
    assert project.load_all_contracts() == expected


def test_misplaced_contract(tmp_path):
    _add_contract(tmp_path, "meter")
    path = tmp_path / "contracts/meter/interface.json"
    data = json.loads(path.read_text())
    data["component_id"] = "display"
    path.write_text(json.dumps(data))
    project = ProjectManager(tmp_path)
    with pytest.raises(ValueError, match="display"):
        project.load_contract("meter")
    with pytest.raises(ValueError, match="display"):
        project.load_all_contracts()


def test_legacy_baseline_and_recapture(tmp_path):
    _add_contract(tmp_path, "meter")
    src = tmp_path / "src/meter"
    src.mkdir(parents=True)
    reading = src / "reading.py"
    reading.write_text("reading = 0\n")
    original = capture_baseline("meter", tmp_path)
    directory = tmp_path / ".pact/baselines"
    (directory / "meter").mkdir()
    (directory / "meter.json").rename(directory / "meter/.json")
    assert load_baseline("meter", tmp_path) == original
    assert detect_changed_components(tmp_path) == []
    reading.write_text("reading = 1\n")
    assert detect_changed_components(tmp_path) == ["meter"]
    current = capture_baseline("meter/", tmp_path)
    assert load_baseline("meter", tmp_path) == current
    assert detect_changed_components(tmp_path) == []


@pytest.mark.parametrize("alias", ["meter/", ".//meter", ".%2Fmeter", "group//meter", "group%2Fmeter"])
def test_resource_routing(tmp_path, monkeypatch, alias):
    _setup_project(tmp_path)
    cid = "group/meter" if alias.startswith("group") else "meter"
    _add_contract(tmp_path, cid)
    monkeypatch.setenv("PACT_PROJECT_DIR", str(tmp_path))
    app = _create_mcp_app()
    result, = asyncio.run(app.read_resource(f"pact://contract/{alias}"))
    assert json.loads(result.content)["component_id"] == cid


def test_repository_case(tmp_path):
    root = tmp_path / "Project"
    root.mkdir()
    alias = tmp_path / "project"
    if alias.exists():
        assert capture_baseline(str(alias / "meter"), root).component_id == "meter"
    else:
        alias.mkdir()
        with pytest.raises(ValueError, match="outside"):
            capture_baseline(str(alias / "meter"), root)


@pytest.mark.parametrize("kind", ["test", "goodhart"])
def test_nested_suite_save_and_index(tmp_path, kind):
    project = ProjectManager(tmp_path)
    suite = ContractTestSuite(component_id="./group//meter/", contract_version=1)
    path = getattr(project, f"save_{kind}_suite")(suite)
    assert json.loads(path.read_text())["component_id"] == "group/meter"
    assert getattr(project, f"load_all_{kind}_suites")() == {"group/meter": suite}


def test_production_map(tmp_path):
    directory = tmp_path / "production"
    directory.mkdir()
    settings = {
        "components": [{"id": str(tmp_path / "meter")}],
        "edges": [{"from": "./display", "to": "meter/"}],
    }
    (directory / "component_map.yaml").write_text(yaml.safe_dump(settings))
    ctx = load_constrain_artifacts(directory)
    assert get_seeded_component_names(ctx) == ["meter"]
    assert ctx.component_map["edges"] == [{"from": "display", "to": "meter"}]


def test_ledger_project_spelling(tmp_path, monkeypatch):
    exports = tmp_path / "exports"
    exports.mkdir()
    (exports / "ledger_assertions_Meter.yaml").write_text("assertions: [{method: read}]")
    (tmp_path / "src/meter").mkdir(parents=True)
    expected = "meter" if (tmp_path / "src/Meter").exists() else "Meter"
    from pact import ledger

    normalize = Mock(wraps=ledger.canonical_component_name)
    monkeypatch.setattr(ledger, "canonical_component_name", normalize)
    assert load_all_ledger_assertions(exports, tmp_path) == {expected: [{"method": "read"}]}
    normalize.assert_called_once_with("Meter", tmp_path)


def test_conflicting_tree_keys(tmp_path):
    _tree(tmp_path, "meter", "./meter")
    with pytest.raises(ValueError, match="Conflicting"):
        ProjectManager(tmp_path).load_tree()


def test_dependency_methods(tmp_path):
    _add_contract(tmp_path, "display")
    path = tmp_path / "contracts/display/interface.json"
    data = json.loads(path.read_text())
    data["dependency_contracts"] = {"meter": ["read"], "./meter": ["reset"]}
    path.write_text(json.dumps(data))
    contract = ProjectManager(tmp_path).load_contract("display")
    assert contract.dependency_contracts == {"meter": ["read", "reset"]}


def test_persisted_tasks(tmp_path):
    _setup_project(tmp_path)
    project = ProjectManager(tmp_path)
    state = json.loads(project.state_path.read_text())
    state["component_tasks"][0]["component_id"] = "./meter/"
    project.state_path.write_text(json.dumps(state))
    assert project.load_state().component_tasks[0].component_id == "meter"
    task = {"id": "T1", "component_id": ".//meter", "phase": "component", "description": "Read"}
    project.tasks_json_path.write_text(json.dumps({"project_id": "demo", "tasks": [task]}))
    assert project.load_task_list().tasks[0].component_id == "meter"


def test_topology_root(tmp_path):
    _tree(tmp_path, "./meter/")
    generate_baton_yaml(tmp_path)
    assert yaml.safe_load((tmp_path / "baton.yaml").read_text())["name"] == "meter"


def test_bulk_directory_scan(tmp_path, monkeypatch):
    for cid in ("meter", "display", "reader"):
        _add_contract(tmp_path, cid)
    original = Path.iterdir
    scans = []

    def track(path):
        if path == tmp_path / "contracts":
            scans.append(path)
        return original(path)

    monkeypatch.setattr(Path, "iterdir", track)
    assert len(ProjectManager(tmp_path).load_all_contracts()) == 3
    assert len(scans) <= 1
