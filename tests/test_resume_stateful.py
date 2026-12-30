"""Seeded, offline exercise of resume and the next implementation burst."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pact.agents.code_author import ImplementationResult
from pact.budget import BudgetTracker
from pact.cli import cmd_resume
from pact.config import EnvironmentSpec, GlobalConfig, ProjectConfig
from pact.lifecycle import compute_resume_strategy, execute_resume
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
    RunState,
    TestCase as Case,
    TestResults as Results,
)


ODDS = {
    "resume": 17, "override": 5, "program": 10, "burst": 15,
    "pause": 8, "fail": 6, "budget": 6, "interrupt": 7,
    "race": 6, "move": 7, "inspect": 7, "plan": 6,
}
SOURCE = "def value():\n    return 1\n"
ORIGINAL = "# Keep this value stable across builds.\n" + SOURCE
TEST = "from part import value\n\ndef test_value():\n    assert value() == 1\n"


def checkpoint(pm: ProjectManager) -> dict[Path, bytes]:
    """Shutdown between a mixed implementation result and diagnosis."""
    pm.init()
    tree = DecompositionTree(root_id="root")
    protected = []
    for cid in ("a", "b", "root"):
        contract = ComponentContract(
            component_id=cid, name=cid, description="Return one",
            functions=[FunctionContract(
                name="value", description="Return one", inputs=[], output_type="int",
            )],
        )
        suite = ContractTestSuite(
            component_id=cid, contract_version=1, generated_code=TEST,
            test_cases=[Case(
                id="test_value", description="Returns one", function="value",
                category="happy_path", assertions=["value() == 1"],
            )],
        )
        protected.extend([pm.save_contract(contract), pm.save_test_suite(suite),
                          pm.test_code_path(cid)])
        parent = cid == "root"
        node = DecompositionNode(
            component_id=cid, name=cid, description="Return one", contract=contract,
            children=["a", "b"] if parent else [], parent_id="" if parent else "root",
            depth=0 if parent else 1, implementation_status="contracted",
        )
        tree.nodes[cid] = node
        if not parent:
            ok = cid == "a"
            node.implementation_status = "tested" if ok else "failed"
            node.test_results = Results(total=1, passed=int(ok), failed=int(not ok), errors=0)
            pm.save_test_results(cid, node.test_results)
            path = pm.impl_src_dir(cid) / "part.py"
            path.write_text(ORIGINAL if ok else SOURCE.replace("1", "0"))
            if ok:
                protected.extend([path, pm.impl_dir(cid) / "test_results.json"])
    pm.save_tree(tree)
    state = RunState(
        id="run", project_dir=str(pm.project_dir), phase="diagnose",
        component_tasks=[
            ComponentTask(component_id="a", status="completed"),
            ComponentTask(component_id="b", status="failed"),
            ComponentTask(component_id="root", status="contracting"),
        ],
    )
    state.pause("Shutdown requested")
    pm.save_state(state)
    return {path: path.read_bytes() for path in protected}


def transaction(pm, interrupt=False):
    def apply(state):
        execute_resume(state, compute_resume_strategy(state))
        if interrupt:
            raise InterruptedError

    return pm.update_state(apply)


def burst(pm):
    """Leave scheduling, leaf selection, file writes and result persistence real."""
    calls = []

    async def author(agent, contract, test_suite, **kwargs):
        calls.append(contract.component_id)
        return ImplementationResult(
            {"part.py": "# regenerated\n" + SOURCE},
            ResearchReport(task_summary="Return one"),
            PlanEvaluation(plan_summary="Return one"),
        )

    async def check(test_file, impl_dir, **kwargs):
        assert test_file.read_text() == TEST
        assert (impl_dir / "part.py").read_text().endswith(SOURCE)
        return Results(total=1, passed=1, failed=0, errors=0)

    scheduler = Scheduler(
        pm, GlobalConfig(role_backends={}), ProjectConfig(plan_only=False),
        BudgetTracker(), event_bus=SimpleNamespace(emit=AsyncMock()),
    )
    with (
        patch.object(scheduler, "_make_agent", return_value=SimpleNamespace(close=AsyncMock())),
        patch.object(pm, "test_environment", return_value=EnvironmentSpec()),
        patch("pact.implementer.author_code", author),
        patch("pact.implementer.run_contract_tests", check),
    ):
        result = asyncio.run(scheduler.run_once())
        assert result.status == "active", result.pause_reason
    return calls


class ResumeModel:
    def __init__(self, folder: Path):
        self.pm = ProjectManager(folder)
        self.files = checkpoint(self.pm)
        self.contract = self.pm.contract_dir("a") / "interface.json"
        self.away = self.contract.with_suffix(".away")
        self.moved = False
        self.server = PactMCPServer(folder)
        self.status, self.phase, self.reason = "paused", "diagnose", "Shutdown requested"
        self.tasks = self.pm.load_state().component_tasks

    def step(self, action: str) -> None:
        pm = self.pm
        before = pm.load_state()
        audit = pm.load_audit()
        ready = self.status in ("paused", "failed", "budget_exceeded")
        phase = "implement" if self.phase == "diagnose" else self.phase
        completed = [t.component_id for t in self.tasks if t.status == "completed"]
        activated = False
        if action in ("resume", "override"):
            output = io.StringIO()
            override = "implement" if action == "override" else None
            with redirect_stdout(output):
                cmd_resume(argparse.Namespace(project_dir=str(pm.project_dir), from_phase=override))
            activated = ready and not self.moved
            if activated:
                phase = override or phase
                added = pm.load_audit()[len(audit):]
                assert len(added) == 1 and added[0]["action"] == "daemon_resume"
                assert added[0]["timestamp"] and self.reason in added[0]["detail"]
                assert f"Completed components: {len(completed)}" in output.getvalue()
            elif ready:
                assert pm.load_state() == before
            else:
                assert pm.load_audit() == audit
        elif action == "program":
            reply = self.server.tool_resume()
            if ready and not self.moved:
                assert reply.get("resumed") is True, reply
                assert reply["completed_components"] == completed
                assert reply["phase"] == phase
                activated = True
            else:
                assert "error" in reply
                assert pm.load_state() == before
        elif action == "burst" and self.status == "active" and self.phase == "implement":
            calls = burst(pm)
            assert calls == ([] if "b" in completed else ["b"])
            assert pm.load_tree().nodes["b"].test_results.all_passed
            assert (pm.impl_src_dir("b") / "part.py").read_text().endswith(SOURCE)
            if "b" not in completed:
                path = pm.impl_src_dir("b") / "part.py"
                self.files[path] = path.read_bytes()
            self.tasks[1].status = "completed"
            self.phase = "integrate"
        elif action in ("pause", "fail", "budget") and self.status == "active":
            self.status, self.reason = {
                "pause": ("paused", "Shutdown requested"),
                "fail": ("failed", "Work interrupted"),
                "budget": ("budget_exceeded", "Budget cap reached"),
            }[action]
            if action == "pause":
                before.pause(self.reason)
            elif action == "fail":
                before.fail(self.reason)
            else:
                before.status, before.pause_reason = self.status, self.reason
            pm.save_state(before)
        elif action == "interrupt":
            with pytest.raises(InterruptedError if ready else ValueError):
                transaction(pm, interrupt=True)
            assert pm.load_state() == before
        elif action == "race" and not self.moved:
            gate = Barrier(2)

            def attempt():
                gate.wait(timeout=5)
                try:
                    return transaction(ProjectManager(pm.project_dir))
                except ValueError:
                    return None

            with ThreadPoolExecutor(max_workers=2) as pool:
                attempts = [pool.submit(attempt) for _ in range(2)]
                winners = [state for f in attempts if (state := f.result()) is not None]
            assert len(winners) == int(ready)
            expected = before.model_copy(deep=True)
            if ready:
                expected.status, expected.phase, expected.pause_reason = "active", phase, ""
                assert winners[0] == expected
            assert pm.load_state() == expected
            activated = ready
        elif action == "move" and ready:
            if self.moved:
                self.away.rename(self.contract)
            else:
                self.contract.rename(self.away)
            self.moved = not self.moved
        elif action == "plan" and not self.moved:
            try:
                plan = compute_resume_strategy(before)
            except ValueError:
                assert not ready
            else:
                assert ready and plan.resume_phase == phase
                assert plan.completed_components == completed
                assert plan.last_checkpoint == completed[-1]
                assert "pause_reason" in plan.cleared_fields
            assert before == pm.load_state()
        else:
            # An inapplicable draw still reopens and verifies the checkpoint.
            self.pm = ProjectManager(pm.project_dir)
            self.server = PactMCPServer(pm.project_dir)

        if activated:
            self.status, self.phase, self.reason = "active", phase, ""
        self.check(audit)

    def check(self, audit):
        pm = self.pm
        state = pm.load_state()
        assert (state.status, state.phase, state.pause_reason) == (
            self.status, self.phase, self.reason,
        )
        assert state.id == "run" and state.component_tasks == self.tasks
        assert pm.load_audit()[:len(audit)] == audit
        counts = self.server.resource_status()
        assert counts["status"] == state.status and counts["phase"] == state.phase
        assert counts["components"] == {
            "total": 3, "completed": 1 + int(self.tasks[1].status == "completed"),
            "failed": int(self.tasks[1].status == "failed"),
        }
        tree = pm.load_tree()
        assert tree.nodes["a"].implementation_status == "tested"
        assert tree.nodes["a"].test_results.all_passed
        for path, data in self.files.items():
            if path == self.contract and self.moved:
                assert not path.exists()
                path = self.away
            assert path.read_bytes() == data, path
        for name in ("state", "audit"):
            with pm._lock_file(name).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr("pact.daemon.send_signal", lambda *args: False)


@pytest.fixture
def model(tmp_path):
    return ResumeModel(tmp_path)


def test_mixed_resume_retries_only_failed_leaf(model):
    model.step("resume")
    model.step("burst")


@pytest.mark.parametrize("action", ["resume", "override", "program"])
def test_missing_completed_contract_blocks_activation(model, action):
    model.step("move")
    model.step(action)
    model.step("move")
    model.step(action)


def test_programmatic_resume_defaults_to_implementation_after_diagnosis(model):
    model.step("program")


def test_interrupted_resume_rolls_back_and_unlocks(model):
    model.step("interrupt")
    model.step("resume")


def test_concurrent_resumes_commit_once_and_unlock(model):
    model.step("race")
    model.step("race")


def test_resume_sequences(tmp_path):
    start = time.monotonic()
    for seed in range(10):
        model = ResumeModel(tmp_path / str(seed))
        actions = random.Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
        for index, action in enumerate(actions, 1):
            try:
                model.step(action)
            except Exception as exc:
                exc.add_note(f"seed={seed}, step={index}, action={action}")
                raise
    assert time.monotonic() - start < 30
