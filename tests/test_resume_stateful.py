"""Resume checkpoints across worker failures, rebuilds and daemon wake-ups."""

from __future__ import annotations

import asyncio
import builtins
import fcntl
import io
import json
import os
import random
import re
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

import pytest

from pact import cli, implementer, integrator
from pact import project as project_module
from pact.agents.code_author import ImplementationResult
from pact.backends.claude_code import ClaudeCodeBackend
from pact.budget import BudgetExceeded, BudgetTracker
from pact.config import GlobalConfig
from pact.daemon import Daemon
from pact.mcp_server import PactMCPServer
from pact.project import ProjectManager
from pact.scheduler import Scheduler
from pact.schemas import (
    ComponentContract,
    ComponentTask,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    FunctionContract,
    PlanEvaluation,
    ResearchReport,
    TestCase,
    TestResults,
)
from pact.sync import sync_visible_tests


REASON = "Waiting for review"
ENTRIES = ("cli", "override", "mcp", "signal")
BACKENDS = ("anthropic", "claude_code")
VALUES = {"a": 13, "b": 29, "mid": 42, "root": 42}


def _contract(cid, function="value", version=1):
    return ComponentContract(
        component_id=cid, name=cid, description=f"Read {cid}", version=version,
        functions=[FunctionContract(
            name=function, description=f"Return {VALUES[cid]}", inputs=[], output_type="int",
        )],
    )


def _module(cid):
    return "part" if cid in ("a", "b") else "glue"


def _suite(cid, function="value", version=1):
    return ContractTestSuite(
        component_id=cid, contract_version=version,
        test_cases=[TestCase(
            id=f"test_{function}", description="Read the value", function=function,
            category="happy_path",
        )],
        generated_code=(
            f"from {cid}.{_module(cid)} import {function}\n\n"
            f"def test_{function}():\n    assert {function}() == {VALUES[cid]}\n"
        ),
    )


def _source(pm, cid):
    return pm.project_dir / "src" / cid / f"{_module(cid)}.py"


def _results(pm, cid):
    directory = pm.impl_dir(cid) if cid in ("a", "b") else pm._internal_composition_dir(cid)
    return directory / "test_results.json"


def _code(pm, cid, revision, failed=False):
    code = f"# {cid}, revision {revision}\n"
    if cid in ("a", "b"):
        code += f"def value():\n    return {-1 if failed else VALUES[cid]}\n"
    elif cid == "root" and "mid" in pm.load_tree().nodes:
        code += "from mid.glue import value\n"
    else:
        code += (
            "from a.part import value as left\nfrom b.part import value as right\n\n"
            "def value():\n    return left() + right()\n"
        )
    return code


def _result(revision, failed=False):
    return TestResults(
        total=1, passed=int(not failed), failed=int(failed), errors=0,
        timestamp=f"2025-01-02T03:04:{revision:02d}",
    )


def _save_work(pm, cid, revision=0, *, failed=False):
    """Write the same visible source and individual artifacts as the workers."""
    source = _source(pm, cid)
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(_code(pm, cid, revision, failed))
    result = _result(revision, failed)
    if cid in ("a", "b"):
        pm.save_impl_metadata(cid, {
            "attempt": 1, "timestamp": result.timestamp, "files": [source.name],
        })
        pm.save_test_results(cid, result)
    else:
        _results(pm, cid).write_text(result.model_dump_json(indent=2))
    return result


def _project(tmp_path: Path, *, layout="mixed", separate=False, backend="anthropic"):
    pm = ProjectManager(tmp_path / "code", audit_dir=tmp_path / "audit" if separate else None)
    pm.init()
    pm.config_path.write_text(
        f"plan_only: false\nrole_backends:\n  code_author: {backend}\n"
        + (f"audit_dir: {pm.audit_root}\n" if separate else "")
    )
    state = pm.create_run()
    state.created_at = "2025-01-02T03:00:00"
    state.phase = "diagnose"
    state.pause(REASON)
    if layout == "fresh":
        state.phase = "implement"
        state.status = "active"
        state.pause_reason = ""
    elif layout in ("nested", "integrating"):
        state.phase = "integrate"

    parent = "mid" if layout in ("nested", "integrating") else "root"
    children = {parent: ["a", "b"]}
    if parent == "mid":
        children["root"] = ["mid"]
    tree = DecompositionTree(root_id="root")
    for cid in ("a", "b", *children):
        owner = parent if cid in ("a", "b") else ("root" if cid == "mid" else "")
        contract = _contract(cid)
        pm.save_contract(contract)
        pm.save_test_suite(_suite(cid))
        node = DecompositionNode(
            component_id=cid, name=cid, description=contract.description, contract=contract,
            children=children.get(cid, []), parent_id=owner,
            depth=2 if owner == "mid" else int(bool(owner)), implementation_status="contracted",
        )
        task = ComponentTask(component_id=cid, status="contracting")
        built = cid in ("a", "b") or (cid == "mid" and layout == "nested")
        if layout != "fresh" and built:
            failed = layout == "mixed" and cid == "b"
            node.test_results = _save_work(pm, cid, failed=failed)
            node.implementation_status = "failed" if failed else "tested"
            task.status = "failed" if failed else "completed"
            task.attempts = 1
        tree.nodes[cid] = node
        state.component_tasks.append(task)
    if separate:
        sync_visible_tests(pm)
    pm.save_tree(tree)
    pm.save_state(state)
    pm.append_audit("decompose", "Created component tree")
    return pm


@pytest.fixture
def project(tmp_path):
    return _project(tmp_path)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject_outbound(*args, **kwargs):
        pytest.fail("Resume tests must stay offline")

    monkeypatch.setattr(socket.socket, "connect", reject_outbound)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_outbound)
    monkeypatch.setattr(cli, "load_global_config", GlobalConfig)
    monkeypatch.setattr(project_module, "load_global_config", GlobalConfig)
    monkeypatch.setattr(cli, "_kindex_publish_project", lambda project_dir: None)
    monkeypatch.setattr("pact.scheduler.EventBus", lambda *args: SimpleNamespace(emit=AsyncMock()))
    monkeypatch.setattr(
        Scheduler, "_make_agent", lambda self, role: SimpleNamespace(close=AsyncMock()),
    )


@pytest.fixture
def work(monkeypatch):
    """Leave selection, batching, persistence and phase transitions to Pact."""
    selected = Mock(artifacts={})

    def build(pm, cid, backend):
        selected(backend, cid)
        result = _save_work(pm, cid, selected.call_count)
        selected.artifacts[cid] = _snapshot(pm, cid)
        return result

    async def direct(agent, project, component_id, contract, test_suite, **kwargs):
        return build(project, component_id, "anthropic")

    async def iterative(project, component_id, contract, test_suite, **kwargs):
        return build(project, component_id, "claude_code")

    async def integrate(agent, project, parent_id, *args, **kwargs):
        return build(project, parent_id, "anthropic")

    async def integrate_iterative(project, parent_id, *args, **kwargs):
        return build(project, parent_id, "claude_code")

    monkeypatch.setattr(implementer, "implement_component", direct)
    monkeypatch.setattr(implementer, "implement_component_iterative", iterative)
    monkeypatch.setattr("pact.scheduler.implement_component_iterative", iterative)
    monkeypatch.setattr(integrator, "integrate_component", integrate)
    monkeypatch.setattr(integrator, "integrate_component_iterative", integrate_iterative)
    return selected


def _cli(*args):
    with patch.object(sys, "argv", ["pact", *map(str, args)]):
        try:
            return cli.main() or 0
        except SystemExit as exc:
            return exc.code or 0


def _resume(pm, entry):
    if entry == "mcp":
        return PactMCPServer(pm.project_dir).tool_resume()
    if entry == "signal":
        return _cli("signal", pm.project_dir)
    options = ("--from-phase", "implement") if entry == "override" else ()
    return _cli("resume", pm.project_dir, *options)


def _scheduler(pm, workers=1):
    return Scheduler(
        pm, GlobalConfig(), pm.load_config(), BudgetTracker(), workers_override=workers,
    )


def _burst(pm, *, workers=1):
    return asyncio.run(_scheduler(pm, workers).run_once())


def _locks_free(pm):
    for name in ("state", "audit"):
        with pm._lock_file(name).open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)


def _active(pm, phase):
    state = pm.load_state()
    assert (state.status, state.phase, state.pause_reason) == ("active", phase, "")


def _completed(pm, cid):
    node = pm.load_tree().nodes[cid]
    assert node.implementation_status == "tested"
    assert node.test_results == TestResults.model_validate_json(_results(pm, cid).read_bytes())
    assert node.test_results.all_passed and node.test_results.passed == 1
    tasks = [task.status for task in pm.load_state().component_tasks if task.component_id == cid]
    assert tasks == ["completed"]
    assert _source(pm, cid).is_file()


def _artifacts(pm, cid="a"):
    paths = {
        "source": _source(pm, cid),
        "results": _results(pm, cid),
        "contract": pm.contract_dir(cid) / "interface.json",
        "suite": pm.test_code_path(cid).with_name("contract_test_suite.json"),
        "tests": pm.test_code_path(cid),
    }
    if cid in ("a", "b"):
        paths["metadata"] = pm.impl_dir(cid) / "metadata.json"
    return paths


def _snapshot(pm, cid="a"):
    return {
        name: path.read_bytes() if path.exists() else None
        for name, path in _artifacts(pm, cid).items()
    }


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_resume_builds_only_failed_leaf(tmp_path, work, backend):
    pm = _project(tmp_path, backend=backend)
    before = _snapshot(pm)
    assert _cli("resume", pm.project_dir) == 0
    _active(pm, "implement")
    _burst(pm)
    assert work.call_args_list == [call(backend, "b")]
    assert _snapshot(pm) == before
    _completed(pm, "a")
    _completed(pm, "b")
    _active(pm, "integrate")


@pytest.mark.parametrize("backend", BACKENDS)
def test_integration_preserves_tested_parent(tmp_path, work, backend):
    pm = _project(tmp_path, layout="nested", backend=backend)
    before = _snapshot(pm, "mid")
    assert _cli("resume", pm.project_dir) == 0
    _active(pm, "integrate")
    _burst(pm)
    assert work.call_args_list == [call(backend, "root")]
    assert _snapshot(pm, "mid") == before
    _completed(pm, "mid")
    _completed(pm, "root")


@pytest.mark.parametrize("backend", BACKENDS)
def test_parent_progress_survives_later_integration_error(tmp_path, work, backend):
    pm = _project(tmp_path, layout="integrating", backend=backend)
    assert _cli("resume", pm.project_dir) == 0
    observed = []

    def interrupt(route, cid):
        if cid == "root":
            observed.append(pm.load_tree().nodes["mid"].implementation_status)
            raise RuntimeError("root stopped")

    work.side_effect = interrupt
    assert _burst(pm).status == "failed"
    assert observed == ["tested"]
    assert work.call_args_list == [call(backend, "mid"), call(backend, "root")]
    before = work.artifacts["mid"]
    pm = ProjectManager(pm.project_dir)
    _completed(pm, "mid")
    work.side_effect = None
    assert _cli("resume", pm.project_dir) == 0
    _active(pm, "integrate")
    _burst(pm)
    assert work.call_args_list == [
        call(backend, "mid"), call(backend, "root"), call(backend, "root"),
    ]
    assert _snapshot(pm, "mid") == before
    _completed(pm, "root")


@pytest.mark.parametrize("saved,override,expected,separate", [
    ("diagnose", None, "implement", False),
    ("diagnose", "", "implement", False),
    ("integrate", None, "integrate", False),
    ("diagnose", "decompose", "decompose", False),
    ("diagnose", None, "implement", True),
])
def test_programmatic_resume(tmp_path, saved, override, expected, separate):
    pm = _project(tmp_path, separate=separate)
    state = pm.load_state()
    state.phase = saved
    state.fail("Diagnosis interrupted")
    pm.save_state(state)
    server = PactMCPServer(pm.project_dir)
    reply = server.tool_resume() if override is None else server.tool_resume(from_phase=override)
    assert reply.get("resumed") is True, reply
    assert (reply["status"], reply["phase"]) == ("active", expected)
    assert reply["completed_components"] == ["a"]
    _active(pm, expected)
    _completed(pm, "a")


@pytest.mark.parametrize("entry", ["cli", "mcp"])
def test_early_resume_without_decomposition(tmp_path, entry):
    pm = ProjectManager(tmp_path / "early")
    pm.init()
    state = pm.create_run()
    state.pause(REASON)
    pm.save_state(state)
    reply = _resume(pm, entry)
    if entry == "mcp":
        assert reply.get("resumed") is True, reply
        assert reply["completed_components"] == []
    else:
        assert reply == 0
    _active(pm, "interview")


@pytest.mark.parametrize("entry", ["cli", "mcp"])
def test_unknown_phase_is_rejected(project, capsys, entry):
    pm = project
    before = pm.state_path.read_bytes(), pm.audit_path.read_bytes()
    if entry == "cli":
        _cli("resume", pm.project_dir, "--from-phase", "sideways")
        captured = capsys.readouterr()
        message = captured.out + captured.err
    else:
        reply = PactMCPServer(pm.project_dir).tool_resume(from_phase="sideways")
        assert not reply.get("resumed")
        message = reply["error"]
    assert (pm.state_path.read_bytes(), pm.audit_path.read_bytes()) == before
    assert "unexpected keyword" not in message, message
    assert re.search(r"\b(?:from_)?phase\b", message, re.I) and "sideways" in message, message
    _locks_free(pm)


class _EndTurn(BaseException):
    """Stop before doing real work or waiting for a second signal."""


class _Interrupted(OSError):
    """One injected filesystem interruption."""


class _WaitingDaemon:
    """Run a request while the real dispatch loop holds its paused snapshot."""

    def __init__(self, pm):
        self.pm = pm
        self.messages = []
        self.at_send = []
        self.dispatched = []
        self.reply = None
        self.daemon = Daemon(pm, _scheduler(pm))

    async def dispatch(self):
        self.dispatched.append(self.pm.load_state().phase)
        raise _EndTurn

    def run(self, request, *, timeout=False):
        waited = False

        async def wait():
            nonlocal waited
            if waited:
                raise _EndTurn
            waited = True
            # Open the actual FIFO before the synchronous caller sends. No
            # polling, sleeping or scheduling race between reader and writer.
            fd = os.open(self.daemon.fifo_path, os.O_RDONLY | os.O_NONBLOCK)
            write = os.write

            def observe(sender, data):
                if os.path.sameopenfile(fd, sender):
                    self.at_send.append((
                        self.pm.state_path.read_bytes(), self.pm.audit_path.read_bytes(),
                    ))
                return write(sender, data)

            try:
                with patch.object(os, "write", observe):
                    self.reply = request()
            finally:
                try:
                    self.messages = os.read(fd, 4096).decode().splitlines()
                except BlockingIOError:
                    self.messages = []
                finally:
                    os.close(fd)
            if timeout:
                return None
            if not self.messages:
                raise _EndTurn
            return self.messages[0]

        with (
            patch.object(self.daemon, "_wait_for_signal", wait),
            patch.object(self.daemon.scheduler, "run_once", self.dispatch),
        ):
            try:
                asyncio.run(self.daemon.run())
            except _EndTurn:
                pass
        assert waited


def _resumes(pm):
    return [e for e in pm.load_audit() if e["action"] == "daemon_resume"]


def _notified(waiting, phase):
    assert len(waiting.messages) == 1
    (state, audit), = waiting.at_send
    saved = json.loads(state)
    assert (saved["status"], saved["phase"], saved["pause_reason"]) == ("active", phase, "")
    assert [json.loads(line) for line in audit.splitlines() if line][-1] == _resumes(waiting.pm)[-1]


def _assert_retry(pm, entry):
    waiting = _WaitingDaemon(pm)
    waiting.run(lambda: _resume(pm, entry))
    if entry == "mcp":
        assert waiting.reply.get("resumed") is True, waiting.reply
        assert waiting.reply["completed_components"] == ["a"]
    else:
        assert waiting.reply == 0
    assert len(waiting.messages) == 1
    if entry == "signal":
        assert waiting.messages == ["resume"]
    else:
        _notified(waiting, "implement")
    assert waiting.dispatched == ["implement"]
    _active(pm, "implement")
    _completed(pm, "a")
    recorded, = _resumes(pm)
    assert json.dumps(recorded).count(REASON) == 1
    _locks_free(pm)


def _assert_refused(pm, entry, capsys, caplog, *, stale=False):
    state = pm.state_path.read_bytes()
    tree = pm.tree_path.read_bytes()
    artifacts = _snapshot(pm)
    audit = pm.audit_path.read_bytes()
    prior_resumes = _resumes(pm)
    capsys.readouterr()
    caplog.clear()
    waiting = _WaitingDaemon(pm)
    with caplog.at_level("INFO"):
        waiting.run(lambda: _resume(pm, entry))
    assert waiting.dispatched == []
    assert waiting.messages == (["resume"] if entry == "signal" else [])
    assert pm.state_path.read_bytes() == state
    assert pm.tree_path.read_bytes() == tree
    assert _snapshot(pm) == artifacts
    assert pm.audit_path.read_bytes().startswith(audit)
    assert _resumes(pm) == prior_resumes
    _locks_free(pm)
    captured = capsys.readouterr()
    message = captured.out + captured.err
    if entry == "mcp":
        assert not waiting.reply.get("resumed")
        message = waiting.reply["error"]
        assert "unexpected keyword" not in message, message
    elif entry == "signal":
        message += "\n".join(caplog.messages)
    else:
        assert "Resumed from" not in message
    if stale:
        assert re.search(r"\ba\b", message), message
        assert re.search(r"stale|version|contract|suite|mismatch", message, re.I), message


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("artifact", ["contract", "tests"])
@pytest.mark.parametrize("task_status", ["completed", "implementing"])
def test_missing_artifact_blocks_resume_and_can_be_restored(
    project, capsys, caplog, entry, artifact, task_status,
):
    state = project.load_state()
    state.component_tasks[0].status = task_status
    project.save_state(state)
    assert project.load_tree().nodes["a"].implementation_status == "tested"
    path = _artifacts(project)[artifact]
    original = path.read_bytes()
    path.unlink()
    _assert_refused(project, entry, capsys, caplog)
    path.write_bytes(original)
    _assert_retry(project, entry)


@pytest.mark.parametrize("entry", ENTRIES)
def test_replaced_contract_cannot_reuse_version_one_suite(project, capsys, caplog, entry):
    pm = project
    original = _snapshot(pm)
    replacement = pm.project_dir / "replacement.json"
    replacement.write_text(_contract("a", "amount", 2).model_dump_json())
    assert _cli("sentinel", "push-contract", pm.project_dir, "a", replacement) == 0
    assert pm.load_contract("a") == _contract("a", "amount", 2)
    assert pm.load_test_suite("a").contract_version == 1
    assert _snapshot(pm) == {**original, "contract": _artifacts(pm)["contract"].read_bytes()}
    _assert_refused(pm, entry, capsys, caplog, stale=True)
    replacement.write_bytes(original["contract"])
    assert _cli("sentinel", "push-contract", pm.project_dir, "a", replacement) == 0
    assert _snapshot(pm) == original
    _assert_retry(pm, entry)


def test_new_contract_and_suite_cannot_certify_an_old_implementation(project, capsys, caplog):
    pm = project
    pm.save_contract(_contract("a", "amount", 2))
    pm.save_test_suite(_suite("a", "amount", 2))
    assert pm.load_tree().nodes["a"].contract.version == 1
    _assert_refused(pm, "cli", capsys, caplog, stale=True)
    pm.save_contract(_contract("a"))
    pm.save_test_suite(_suite("a"))
    _assert_retry(pm, "cli")


@pytest.mark.parametrize("artifact", ["source", "tests", "contract", "suite"])
def test_missing_parent_evidence_prevents_integration(tmp_path, capsys, caplog, artifact):
    pm = _project(tmp_path, layout="nested")
    path = _artifacts(pm, "mid")[artifact]
    before = _snapshot(pm, "mid")
    path.unlink()
    _assert_refused(pm, "cli", capsys, caplog)
    assert _snapshot(pm, "mid") == {**before, artifact: None}
    path.write_bytes(before[artifact])
    assert _cli("resume", pm.project_dir) == 0
    _active(pm, "integrate")
    _completed(pm, "mid")


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("artifact", ["contract", "tests", "suite", "source"])
def test_separate_audit_uses_canonical_files(tmp_path, capsys, caplog, artifact, entry):
    pm = _project(tmp_path, separate=True)
    path = _artifacts(pm)[artifact]
    original = path.read_bytes()
    path.unlink()
    # The synchronized code-side copy cannot vouch for the missing audit file.
    assert pm.dev_test_code_path("a").exists()
    _assert_refused(pm, entry, capsys, caplog)
    path.write_bytes(original)
    _assert_retry(pm, entry)


@pytest.mark.parametrize("artifact", ["contract", "suite", "tree"])
def test_wrong_component_identity(project, capsys, caplog, artifact):
    pm = project
    path = pm.tree_path if artifact == "tree" else _artifacts(pm)[artifact]
    original = path.read_bytes()
    document = json.loads(original)
    record = document["nodes"]["a"] if artifact == "tree" else document
    record["component_id"] = "b"
    path.write_text(json.dumps(document))
    _assert_refused(pm, "cli", capsys, caplog)
    path.write_bytes(original)
    _assert_retry(pm, "cli")


@pytest.mark.parametrize("artifact", ["source", "tests", "results", "suite"])
def test_tested_label_cannot_replace_passing_evidence(project, capsys, caplog, artifact):
    path = _artifacts(project)[artifact]
    original = path.read_bytes()
    if artifact == "results":
        project.save_test_results("a", TestResults(total=1, passed=0, failed=1, errors=0))
    elif artifact == "suite":
        suite = project.load_test_suite("a")
        suite.contract_version = 2
        project.save_test_suite(suite)
    else:
        path.write_bytes(b"")
    _assert_refused(project, "cli", capsys, caplog)
    path.write_bytes(original)
    _assert_retry(project, "cli")


def test_completed_labels_without_any_results(project, capsys, caplog):
    tree = project.load_tree()
    original = tree.nodes["a"].test_results
    tree.nodes["a"].test_results = None
    project.save_tree(tree)
    _results(project, "a").unlink()
    _assert_refused(project, "cli", capsys, caplog)
    tree.nodes["a"].test_results = original
    project.save_tree(tree)
    project.save_test_results("a", original)
    _assert_retry(project, "cli")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("workers", [1, 2])
def test_sibling_exception_keeps_individual_success(tmp_path, monkeypatch, backend, workers):
    pm = _project(tmp_path, layout="fresh", backend=backend)
    observed = []
    work = Mock()

    # Keep both individual workers real here, including their metadata and
    # test result writes. Only the authors and contract test runner are local.
    async def author(agent, contract, test_suite, **kwargs):
        cid = contract.component_id
        work("anthropic", cid)
        return ImplementationResult(
            files={"part.py": _code(pm, cid, work.call_count)},
            research=ResearchReport(task_summary=cid), plan=PlanEvaluation(plan_summary=cid),
        )

    async def shell(self, prompt, **kwargs):
        cid, = [c for c in ("a", "b") if str(pm.dev_test_code_path(c)) in prompt]
        work("claude_code", cid)
        _source(pm, cid).write_text(_code(pm, cid, work.call_count))
        return "done", 0, 0

    async def run_tests(test_file, impl_dir, **kwargs):
        cid = impl_dir.name
        assert test_file == pm.dev_test_code_path(cid)
        assert _source(pm, cid).read_text() == _code(pm, cid, work.call_count)
        if cid == "b" and not observed:
            # Observe the durable checkpoint *before* unwinding the batch.
            other = ProjectManager(pm.project_dir)
            observed.append((other.load_tree().nodes["a"], _snapshot(other)))
            raise RuntimeError("b stopped mid-batch")
        return _result(work.call_count)

    monkeypatch.setattr(implementer, "author_code", author)
    monkeypatch.setattr(implementer, "session_id_for_project", lambda project: "offline")
    monkeypatch.setattr(ClaudeCodeBackend, "implement", shell)
    monkeypatch.setattr(implementer, "run_contract_tests", run_tests)
    failed = _burst(pm, workers=workers)
    assert failed.status == "failed" and "b stopped mid-batch" in failed.pause_reason
    assert work.call_args_list == [call(backend, "a"), call(backend, "b")]
    (node, before), = observed
    assert node.implementation_status == "tested"
    assert node.test_results == TestResults.model_validate_json(before["results"])
    pm = ProjectManager(pm.project_dir)
    assert pm.load_state().status == "failed"
    _completed(pm, "a")

    assert _cli("resume", pm.project_dir) == 0
    _active(pm, "implement")
    _burst(pm, workers=workers)
    assert work.call_args_list == [call(backend, "a"), call(backend, "b"), call(backend, "b")]
    assert _snapshot(pm) == before
    _completed(pm, "a")
    _completed(pm, "b")
    _active(pm, "integrate")


@pytest.mark.parametrize("stage", ["retire", "agent"])
def test_interrupted_explicit_rebuild_recovers_before_selection(project, work, stage):
    pm = project
    before = _snapshot(pm)
    source = _source(pm, "a")
    retire = project_module._clear_archived_files
    interrupted = []

    def stop():
        interrupted.append(stage)
        raise _Interrupted(stage)

    def after_removal(root, archived, files, directories):
        retire(root, archived, files, directories)
        assert not source.exists()
        assert (archived / source.name).read_bytes() == before["source"]
        if stage == "retire":
            # archive_current_impl has not returned its identifier yet.
            stop()

    def create_agent(self, role):
        assert stage == "agent"
        assert role == "code_author"
        assert self.project.list_attempts("a")
        stop()

    with (
        patch.object(project_module, "_clear_archived_files", after_removal),
        patch.object(Scheduler, "_make_agent", create_agent),
    ):
        try:
            _cli("build", pm.project_dir, "a")
        except _Interrupted:
            pass
    assert interrupted == [stage]
    work.assert_not_called()

    reopened = ProjectManager(pm.project_dir)
    assert _cli("resume", reopened.project_dir) == 0
    _active(reopened, "implement")
    assert _snapshot(reopened) == before
    _burst(reopened)
    assert work.call_args_list == [call("anthropic", "b")]
    assert _snapshot(reopened) == before
    _completed(reopened, "a")
    _active(reopened, "integrate")


@pytest.mark.parametrize("backend", BACKENDS)
def test_rebuild_interruption_after_overwriting_live_files(tmp_path, work, backend):
    pm = _project(tmp_path, backend=backend)
    before = _snapshot(pm)

    def interrupted_worker(route, cid):
        _save_work(pm, cid, revision=2, failed=True)
        raise _Interrupted("worker")

    work.side_effect = interrupted_worker
    try:
        _cli("build", pm.project_dir, "a")
    except _Interrupted:
        pass
    assert work.call_args_list == [call(backend, "a")]
    work.side_effect = None
    pm = ProjectManager(pm.project_dir)
    assert _cli("resume", pm.project_dir) == 0
    _active(pm, "implement")
    assert _snapshot(pm) == before
    _burst(pm)
    assert work.call_args_list == [call(backend, "a"), call(backend, "b")]
    assert _snapshot(pm) == before
    _completed(pm, "a")
    _active(pm, "integrate")


@pytest.mark.parametrize("backend", BACKENDS)
def test_deliberate_rebuild_replaces_the_protected_revision(tmp_path, work, backend):
    pm = _project(tmp_path, backend=backend)
    before = _snapshot(pm)
    assert _cli("build", pm.project_dir, "a") == 0
    assert work.call_args_list == [call(backend, "a")]
    rebuilt = _snapshot(pm)
    assert rebuilt["source"] != before["source"]
    assert rebuilt["results"] != before["results"]
    assert _cli("resume", pm.project_dir) == 0
    _burst(pm)
    assert work.call_args_list == [call(backend, "a"), call(backend, "b")]
    assert _snapshot(pm) == rebuilt
    _completed(pm, "a")
    _active(pm, "integrate")


@contextmanager
def _interrupt_write(pm, target):
    """Fail one publication, allowing subsequent rollback I/O to proceed."""
    path = pm.state_path if target == "state" else pm.audit_path
    fired = []

    def stop():
        fired.append(path)
        raise _Interrupted(f"Interrupted {path.name}")

    def replace_with_fault(replace):
        def publish(src, dst, *args, **kwargs):
            if not fired and Path(dst) == path:
                stop()
            return replace(src, dst, *args, **kwargs)
        return publish

    def open_with_fault(original):
        def open_file(file, mode="r", *args, **kwargs):
            stream = original(file, mode, *args, **kwargs)
            if (
                not fired and target == "audit" and not isinstance(file, int)
                and Path(file) == path and stream.writable()
            ):
                # An append can leave a prefix even if write() raises.
                write = stream.write

                def interrupt(data):
                    if fired:
                        return write(data)
                    write(data[:len(data) // 2])
                    stream.flush()
                    stop()

                stream.write = interrupt
            return stream
        return open_file

    write = os.write

    def write_with_fault(fd, data):
        if (
            not fired and target == "audit" and path.exists()
            and os.path.samestat(os.fstat(fd), path.stat())
        ):
            write(fd, data[:len(data) // 2])
            stop()
        return write(fd, data)

    with (
        patch.object(os, "replace", replace_with_fault(os.replace)),
        patch.object(os, "rename", replace_with_fault(os.rename)),
        patch.object(os, "write", write_with_fault),
        patch.object(builtins, "open", open_with_fault(builtins.open)),
        patch.object(io, "open", open_with_fault(io.open)),
    ):
        try:
            yield
        except _Interrupted:
            pass
    assert fired == [path], f"Did not interrupt the {target} write"


@pytest.mark.parametrize("entry", ["cli", "mcp", "signal"])
@pytest.mark.parametrize("target", ["audit", "state"])
def test_interrupted_activation_rolls_back_and_retry_wakes_once(project, capsys, entry, target):
    pm = project
    state = pm.state_path.read_bytes()
    history = pm.audit_path.read_bytes()
    waiting = _WaitingDaemon(pm)
    with _interrupt_write(pm, target):
        waiting.run(lambda: _resume(pm, entry))
    _locks_free(pm)
    assert pm.state_path.read_bytes() == state
    assert pm.audit_path.read_bytes() == history
    assert waiting.dispatched == []
    assert waiting.messages == (["resume"] if entry == "signal" else [])
    assert "Resumed from" not in capsys.readouterr().out
    if entry == "mcp":
        assert waiting.reply.get("error") and not waiting.reply.get("resumed")

    reopened = ProjectManager(pm.project_dir)
    _assert_retry(reopened, entry)
    assert reopened.audit_path.read_bytes().startswith(history)


def _race(pm, winner, capsys):
    """Hold the winner's actual state lock until the competing public call arrives."""
    capsys.readouterr()
    target = pm._lock_file("state").stat()
    locked = threading.Event()
    release = threading.Event()
    contended = threading.Event()
    caller = threading.local()
    flock = fcntl.flock

    def observe(fd, operation):
        if (
            operation & fcntl.LOCK_EX and caller.phase == winner
            and not locked.is_set() and os.path.samestat(target, os.fstat(fd))
        ):
            flock(fd, operation)
            locked.set()
            release.wait()
            return
        # The contender may need the audit lock before the state lock.
        if operation & (fcntl.LOCK_EX | fcntl.LOCK_SH) and caller.phase != winner:
            try:
                return flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                contended.set()
                release.set()
                if operation & fcntl.LOCK_NB:
                    raise
        return flock(fd, operation)

    def request(phase):
        caller.phase = phase
        if phase != winner:
            locked.wait()
        try:
            if phase == "implement":
                return _cli("resume", pm.project_dir, "--from-phase", phase)
            return PactMCPServer(pm.project_dir).tool_resume(from_phase=phase)
        finally:
            # A caller failing before it locks must not strand its peer.
            if phase == winner:
                locked.set()
            else:
                release.set()

    with patch.object(fcntl, "flock", observe), ThreadPoolExecutor(max_workers=2) as pool:
        cli_request = pool.submit(request, "implement")
        mcp_request = pool.submit(request, "integrate")
        code, reply = cli_request.result(), mcp_request.result()
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert contended.is_set(), (output, reply)
    if winner == "implement":
        assert code == 0 and "Resumed from implement" in output
        assert reply.get("error") and not reply.get("resumed"), reply
    else:
        assert reply.get("resumed") is True and reply["phase"] == winner, reply
        assert "Resumed from" not in output
        assert code != 0 or "active" in output.lower(), output
    _locks_free(pm)
    _active(pm, winner)


@pytest.mark.parametrize("timeout", [False, True], ids=["wake", "idle"])
def test_daemon_reloads_external_cli_commit(tmp_path, timeout):
    pm = _project(tmp_path, layout="ready")
    waiting = _WaitingDaemon(pm)
    waiting.run(
        lambda: _cli("resume", pm.project_dir, "--from-phase", "integrate"),
        timeout=timeout,
    )
    assert waiting.reply == 0
    _active(pm, "integrate")
    assert len(_resumes(pm)) == 1
    _notified(waiting, "integrate")
    if timeout:
        assert waiting.dispatched in ([], ["integrate"])
    else:
        assert waiting.dispatched == ["integrate"]
    _locks_free(pm)


@pytest.mark.parametrize("winner", ["implement", "integrate"])
@pytest.mark.parametrize("timeout", [False, True], ids=["wake", "idle"])
def test_concurrent_phase_overrides_survive_daemon(tmp_path, capsys, winner, timeout):
    pm = _project(tmp_path, layout="ready")
    waiting = _WaitingDaemon(pm)
    waiting.run(lambda: _race(pm, winner, capsys), timeout=timeout)
    _notified(waiting, winner)
    if timeout:
        assert waiting.dispatched in ([], [winner])
    else:
        assert waiting.dispatched == [winner]
    _active(pm, winner)
    recorded, = _resumes(pm)
    assert json.dumps(recorded).count(REASON) == 1
    _locks_free(pm)

    before = pm.state_path.read_bytes(), pm.audit_path.read_bytes()
    assert _cli("resume", pm.project_dir) == 0
    assert (pm.state_path.read_bytes(), pm.audit_path.read_bytes()) == before
    _locks_free(pm)


def _actions(seed):
    rng = random.Random(seed)
    # Each shuffled group starts and ends ready to integrate. This guarantees
    # real attempts at every transition instead of mostly active-run no-ops.
    groups = [
        ["failure", "reopen", "interrupt audit", "override", "burst", "cli"],
        ["budget", "interrupt state", "reopen", "override", "burst", "cli"],
        ["pause", "race implement", "cli", "reopen", "burst", "cli"],
        ["pause", "race integrate", "cli", "reopen", "pause", "signal"],
    ]
    for artifact in ("contract", "tests", rng.choice(["source", "suite"])):
        groups.append([
            "pause", f"remove {artifact}", rng.choice(ENTRIES), "reopen", "restore",
            rng.choice(["cli", "mcp", "signal"]),
        ])
    rng.shuffle(groups)
    return [
        "mcp", "burst", *(action for group in groups for action in group),
        "burst", "pause", "override", "burst", "reopen", "burst",
    ]


@pytest.mark.parametrize("seed", range(10))
def test_resume_sequence(tmp_path, work, capsys, caplog, seed):
    backend = BACKENDS[seed % 2]
    pm = _project(tmp_path, backend=backend)
    run_id = pm.load_state().id
    status, phase, reason = "paused", "diagnose", REASON
    tasks = {"a": "completed", "b": "failed", "root": "contracting"}
    nodes = {"a": "tested", "b": "failed", "root": "contracted"}
    expected_work = []
    history = [("decompose", "Created component tree")]
    audit = pm.audit_path.read_bytes()
    protected = {"a": _snapshot(pm)}
    missing = ""
    actions = _actions(seed)
    assert len(actions) == 50

    for step, action in enumerate(actions, 1):
        verb, _, arg = action.partition(" ")
        try:
            if verb == "pause":
                reason = f"Review {seed} at step {step}"
                pm.update_state(lambda state: state.pause(reason))
                status = "paused"
            elif verb == "reopen":
                pm = ProjectManager(pm.project_dir)
            elif verb == "remove":
                missing = arg
                _artifacts(pm)[missing].unlink()
            elif verb == "restore":
                _artifacts(pm)[missing].write_bytes(protected["a"][missing])
                missing = ""
            elif verb == "interrupt":
                state_bytes = pm.state_path.read_bytes()
                with _interrupt_write(pm, arg):
                    _resume(pm, "mcp" if arg == "audit" else "cli")
                assert pm.state_path.read_bytes() == state_bytes
                assert pm.audit_path.read_bytes() == audit
            elif verb in ("failure", "budget"):
                assert phase == "integrate" and nodes["root"] == "contracted"
                expected_work.append(call(backend, "root"))
                if verb == "budget":
                    work.side_effect = BudgetExceeded("offline limit")
                    status, reason = "budget_exceeded", "Budget cap reached"
                else:
                    work.side_effect = RuntimeError("offline failure")
                    status, reason = "failed", "Unexpected error: offline failure"
                _burst(pm)
                work.side_effect = None
            elif verb == "burst":
                assert status == "active" and phase in ("implement", "integrate")
                cid = "b" if phase == "implement" else "root"
                _burst(pm)
                if tasks[cid] != "completed":
                    expected_work.append(call(backend, cid))
                    tasks[cid], nodes[cid] = "completed", "tested"
                    _completed(pm, cid)
                    protected[cid] = work.artifacts[cid]
                phase = "integrate" if phase == "implement" else "arbiter"
            elif missing:
                _assert_refused(pm, verb, capsys, caplog)
            elif status == "active":
                assert verb == "cli"
                assert _resume(pm, verb) == 0
            else:
                if verb == "race":
                    _race(pm, arg, capsys)
                    phase = arg
                else:
                    if verb == "override" or phase == "diagnose":
                        phase = "implement"
                    if verb == "signal":
                        waiting = _WaitingDaemon(pm)
                        waiting.run(lambda: _resume(pm, verb))
                        assert waiting.messages == ["resume"]
                        assert waiting.dispatched == [phase]
                    elif verb == "mcp":
                        reply = _resume(pm, verb)
                        assert reply.get("resumed") is True, reply
                        assert (reply["status"], reply["phase"]) == ("active", phase)
                        done = [cid for cid, task in tasks.items() if task == "completed"]
                        assert sorted(reply["completed_components"]) == sorted(done)
                    else:
                        assert _resume(pm, verb) == 0
                history.append(("daemon_resume", reason))
                if verb == "signal":
                    history.append(("daemon_dispatch", phase))
                status, reason = "active", ""

            _locks_free(pm)
            state = pm.load_state()
            assert state.id == run_id
            assert (state.status, state.phase, state.pause_reason) == (status, phase, reason)
            assert {t.component_id: t.status for t in state.component_tasks} == tasks
            tree = pm.load_tree()
            assert {cid: n.implementation_status for cid, n in tree.nodes.items()} == nodes
            assert work.call_args_list == expected_work
            for cid, expected in protected.items():
                removed = {missing: None} if missing and cid == "a" else {}
                assert _snapshot(pm, cid) == {**expected, **removed}
                result = TestResults.model_validate_json(expected["results"])
                assert tree.nodes[cid].test_results == result

            # Preserve every previously written byte. Compare the meaning of
            # new records independently of timestamps and diagnostic wording.
            current = pm.audit_path.read_bytes()
            assert current.startswith(audit)
            audit = current
            entries = [
                e for e in pm.load_audit()
                if e["action"] in ("decompose", "daemon_resume", "daemon_dispatch")
            ]
            assert [e["action"] for e in entries] == [kind for kind, _ in history]
            for entry, (_, detail) in zip(entries, history, strict=True):
                assert entry["timestamp"] and json.dumps(entry).count(detail) == 1
        except Exception as exc:
            raise AssertionError(f"seed {seed}, action {step} ({action}): {exc}") from exc
