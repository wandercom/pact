"""Saved shaping details in fresh decompositions and Claude Code assessments."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from pact.agents.base import AgentBase
from pact.backends.claude_code import ClaudeCodeBackend
from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens
from pact.config import GlobalConfig
from pact.daemon import Daemon
from pact.decomposer import DECOMPOSE_SYSTEM, decompose_and_contract
from pact.pitch_utils import build_pitch_context_for_handoff
from pact.project import ProjectManager
from pact.scheduler import Scheduler
from pact.schemas import TypeRegistry
from pact.schemas_shaping import (
    Affordance,
    Appetite,
    Breadboard,
    Connection,
    FitCheck,
    Place,
    RabbitHole,
    RabbitHoleStatus,
    RegionMap,
    ShapingPitch,
    ShapingStatus,
)
from tests.test_agent_fence_order import recording_agent as recording_agent
from tests.test_codex_reply_usage import budget as budget
from tests.test_contracts import _make_contract, _make_test_suite
from tests.test_project import tmp_project as tmp_project


DECOMPOSITION = {
    "components": [{"id": "leaves", "name": "Leaves", "description": "Index imported leaves"}],
    "is_trivial": True,
}


def _decompose(project, agent, task, pitch):
    project.task_path.write_text(task)
    project.save_pitch(pitch)
    # Leave the tree absent, but seed the later stages so only decomposition calls the agent.
    project.save_type_registry(TypeRegistry())
    project.save_contract(_make_contract("leaves", "Leaves"))
    project.save_test_suite(_make_test_suite("leaves"))

    gate = asyncio.run(decompose_and_contract(agent, project))

    assert gate.passed, gate.details
    tree = project.load_tree()
    assert tree is not None
    assert tree.root_id == "leaves"
    assert tree.nodes["leaves"].description == "Index imported leaves"


def _shaping_section(prompt):
    _, heading, rest = prompt.partition("## SHAPING CONTEXT\n")
    assert heading
    section, end, _ = rest.partition("\nFor each component provide:")
    assert end
    return section


def test_light_pitch_in_fresh_decomposition(tmp_project, recording_agent):
    agent, assess = recording_agent
    assess.side_effect = lambda schema, *args: (schema(**DECOMPOSITION), 100, 20)
    pitch = ShapingPitch(
        problem="Duplicate leaf labels", appetite=Appetite.small,
        no_gos=["No bulk renaming"], status=ShapingStatus.shaped,
    )
    _decompose(tmp_project, agent, "Index leaves", pitch)

    assess.assert_awaited_once()
    prompt = assess.await_args.args[1]
    assert "Task:\nIndex leaves" in prompt
    section = _shaping_section(prompt)
    assert "Duplicate leaf labels" in section
    assert "Appetite: small" in section
    assert "No bulk renaming" in section
    for absent in (
        "breadboard", "place", "affordance", "action", "flow", "connection",
        "rabbit hole", "risk", "mitigation", "region", "annotation", "fit", "notes",
        "none", "null",
    ):
        assert absent not in section.lower()


def _context(appetite=Appetite.small, **details):
    return build_pitch_context_for_handoff(ShapingPitch(
        problem="Duplicate leaf labels", appetite=appetite, status=ShapingStatus.shaped,
        **details,
    ))


def test_problem_keeps_text_beyond_the_raw_fallback_length():
    problem = "First label\n" + "leaf " * 100 + "Last label"
    pitch = ShapingPitch(problem=problem, appetite=Appetite.big, status=ShapingStatus.shaped)
    assert problem in build_pitch_context_for_handoff(pitch)


def test_affordances_without_places():
    board = Breadboard(affordances=[
        Affordance(name="Pin", description="Keep this row visible"),
        Affordance(name="Release"),
        Affordance(name="Hide", description="Collapse this row"),
    ])
    context = _context(solution_breadboard=board)
    assert "Pin" in context
    assert "Keep this row visible" in context
    assert "Release" in context
    assert "Pin — Keep this row visible" in context
    assert "Hide — Collapse this row" in context
    assert "None" not in context


@pytest.mark.parametrize("with_places", [False, True])
def test_connection_keeps_flow_and_description(with_places):
    places = [
        Place(name="Tray", description="Pending leaves"),
        Place(name="Shelf", description="Stored leaves"),
        Place(name="Desk", description="Reviewed leaves"),
        Place(name="Box", description="Archived leaves"),
    ] if with_places else []
    board = Breadboard(
        places=places,
        connections=[
            Connection(
                from_place="Tray", to_place="Shelf", affordance="Move",
                description="Move selected leaves",
            ),
            Connection(
                from_place="Desk", to_place="Box", affordance="File",
                description="Archive reviewed leaves",
            ),
        ],
    )
    context = _context(solution_breadboard=board)
    assert "Tray -> Shelf (Move)" in context
    assert "Move selected leaves" in context
    assert "Tray -> Shelf (Move) — Move selected leaves" in context
    assert "Desk -> Box (File) — Archive reviewed leaves" in context
    for place in places:
        assert context.count(place.name) == 2
        assert place.description is not None
        assert place.description in context


def test_patched_risk_keeps_its_mitigation():
    context = _context(rabbit_holes=[
        RabbitHole(
            description="Lost edits", status=RabbitHoleStatus.patched,
            mitigation="Keep a draft copy",
        ),
        RabbitHole(description="Stale counts"),
    ])
    assert "Lost edits [patched]" in context
    assert "Stale counts [needs_review]" in context
    risk = context.split("Lost edits", 1)[1].split("Stale counts", 1)[0]
    assert "Keep a draft copy" in risk
    assert "None" not in context


def test_region_keeps_responsibilities_and_map_annotation():
    context = _context(solution_region_map=RegionMap(
        regions={"Sorting": ["Compare leaves", "Break ties"], "Preview": ["Show labels"]},
        annotations="Stable order",
    ))
    assert "Sorting" in context
    assert "Preview" in context
    sorting = context.split("Sorting", 1)[1].split("Preview", 1)[0]
    assert "Compare leaves" in sorting
    assert "Break ties" in sorting
    assert "Show labels" in context
    assert "Stable order" in context


def test_optional_details_are_omitted_in_populated_sections():
    context = _context(
        solution_breadboard=Breadboard(
            places=[Place(name="Tray")],
            connections=[Connection(from_place="Tray", to_place="Shelf", affordance="Move")],
        ),
        solution_region_map=RegionMap(regions={"Sorting": ["Compare leaves"]}),
        fit_check=FitCheck(appetite=Appetite.small, fits=True),
    )
    assert "Tray -> Shelf (Move)" in context
    assert "Compare leaves" in context
    assert "fit" in context.lower()
    for absent in ("none", "null", "annotation", "notes"):
        assert absent not in context.lower()


@pytest.mark.parametrize("appetite, fits, notes", [
    (Appetite.small, False, "Remove bulk editing"),
    (Appetite.big, True, "Keep both views"),
])
def test_fit_check_has_explicit_verdict_and_own_appetite(appetite, fits, notes):
    # The shaper takes the pitch appetite from the budget and the check from enrichment.
    pitch_appetite = Appetite.big if appetite == Appetite.small else Appetite.small
    context = _context(
        appetite=pitch_appetite, fit_check=FitCheck(appetite=appetite, fits=fits, notes=notes),
    )
    assert f"Appetite: {pitch_appetite}" in context
    assert appetite.value in context.lower()
    assert notes in context
    assert re.search(r"\bfits?\b", context, re.I)
    negative = re.search(r"\b(?:not|no|false|doesn['’]t)\b", context, re.I)
    if fits:
        assert not negative
        assert re.search(r"\b(?:fits|yes|true)\b", context, re.I)
    else:
        assert negative


@pytest.fixture
def claude_exec():
    with (
        patch("pact.backends.claude_code.AgentRuntimeSpec.env", return_value={}),
        patch("asyncio.create_subprocess_exec") as execute,
    ):
        yield execute


def _process(stdout=b"", stderr=b"", returncode=0):
    proc = MagicMock(spec=asyncio.subprocess.Process, pid=1234, returncode=returncode)
    proc.stdin = MagicMock(spec=asyncio.StreamWriter)
    proc.stdin.transport.get_write_buffer_size.return_value = 0
    proc.communicate.return_value = (stdout, stderr)
    return proc


def _stdin(call, proc, repo_path=None):
    assert call.kwargs.get("stdin") == asyncio.subprocess.PIPE
    assert call.kwargs.get("stdout") == asyncio.subprocess.PIPE
    assert call.kwargs.get("stderr") == asyncio.subprocess.PIPE
    assert call.kwargs.get("cwd") == (str(repo_path) if repo_path else None)
    options = {"--output-format": "json", "--model": "test-model"}
    if repo_path:
        options["--allowedTools"] = "Read,Glob,Grep,Bash"
    # Every argument must be accounted for, even when the prompt is short.
    assert call.args[:2] == ("claude", "-p")
    assert len(call.args) == 2 + 2 * len(options)
    for flag, value in options.items():
        assert call.args[call.args.index(flag) + 1] == value

    proc.communicate.assert_awaited_once()
    args, kwargs = proc.communicate.await_args
    data = args[0] if args else kwargs.get("input")
    assert isinstance(data, bytes)
    return data


def test_long_task_and_saved_raw_problem_reach_claude_stdin(tmp_project, budget, claude_exec):
    task = "Import rows\n" + "A" * 1_046_240
    pitch = ShapingPitch(problem=task[:500], appetite=Appetite.big, status=ShapingStatus.raw)
    agent = AgentBase(budget, model="test-model", backend="claude_code")
    reply = json.dumps({"result": DECOMPOSITION})
    proc = _process(reply.encode())
    claude_exec.return_value = proc

    _decompose(tmp_project, agent, task, pitch)

    claude_exec.assert_awaited_once()
    prompt = _stdin(claude_exec.await_args, proc).decode("utf-8")
    assert prompt.startswith(DECOMPOSE_SYSTEM)
    assert f"Task:\n{task}\n\nSOPs:" in prompt
    assert prompt.endswith("Respond ONLY with the JSON object matching the schema above.")
    # The same prefix already occurs in the task, outside the shaping section.
    section = _shaping_section(prompt)
    assert pitch.problem in section
    assert task[:501] not in section
    assert budget.project_tokens == (estimate_tokens(prompt), estimate_tokens(reply))


@pytest.mark.parametrize(
    "filename", [b"caf\xe9.py", b"caf\xc3\xa9.py"], ids=["escaped", "utf8"],
)
def test_assessment_preserves_filename_bytes(budget, claude_exec, filename):
    backend = ClaudeCodeBackend(budget, model="test-model")
    proc = _process(b'{"result":{"name":"Index"},"input_tokens":120,"output_tokens":25}')
    claude_exec.return_value = proc

    result, in_tok, out_tok = asyncio.run(backend.assess(
        Affordance, os.fsdecode(filename), "Index this file.",
    ))

    claude_exec.assert_awaited_once()
    assert b"Task:\n" + filename + b"\n\n" in _stdin(claude_exec.await_args, proc)
    assert result == Affordance(name="Index")
    assert (in_tok, out_tok) == budget.project_tokens == (120, 25)


def test_timeout_retries_complete_utf8_assessment_and_charges_once(
    tmp_path, budget, claude_exec,
):
    backend = ClaudeCodeBackend(budget, model="test-model", repo_path=tmp_path)
    first = _process()
    first.communicate.side_effect = asyncio.TimeoutError()
    second = _process(json.dumps({
        "result": '{"name":"Sort"}', "input_tokens": 120, "output_tokens": 25,
    }).encode())
    claude_exec.side_effect = [first, second]

    with patch.object(
        budget, "record_tokens_validated", wraps=budget.record_tokens_validated,
    ) as charge:
        result, in_tok, out_tok = asyncio.run(backend.assess(
            Affordance, "Sort café labels", "Organize the labels.",
        ))

    first.kill.assert_called_once()
    first.wait.assert_awaited_once()
    assert claude_exec.await_count == 2
    schema = json.dumps(Affordance.model_json_schema(), indent=2)
    expected = (
        "Organize the labels.\n\n"
        "You MUST respond with a JSON object matching this schema:\n"
        f"```json\n{schema}\n```\n\n"
        f"You have access to the codebase at: {tmp_path}\n"
        "Use your tools to explore before responding.\n\n"
        "Task:\nSort café labels\n\n"
        "Respond ONLY with the JSON object matching the schema above."
    ).encode("utf-8")
    for call, proc in zip(claude_exec.await_args_list, (first, second)):
        assert _stdin(call, proc, tmp_path) == expected
    assert result == Affordance(name="Sort")
    charge.assert_called_once()
    assert (in_tok, out_tok) == budget.project_tokens == (120, 25)
    assert budget.project_spend == budget.tokens_to_dollars(120, 25)


def test_final_timeout_stops_without_charging(budget, claude_exec):
    backend = ClaudeCodeBackend(budget, max_retries=1)
    proc = _process()
    proc.communicate.side_effect = asyncio.TimeoutError()
    claude_exec.return_value = proc
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(backend.assess(Affordance, "Sort café labels", "Organize the labels."))
    claude_exec.assert_awaited_once()
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()
    assert budget.project_tokens == (0, 0)


@pytest.mark.parametrize("size", [10, 1_046_240], ids=["drained", "buffered"])
def test_timeout_when_helper_inherits_stdin(budget, claude_exec, size):
    # Hold only stdin open in the helper until the test closes a separate pipe.
    script = """
import os
import sys

if os.fork() == 0:
    os.close(2)
    os.write(1, b"ready\\n")
    os.close(1)
    os.read(int(sys.argv[1]), 1)
    os._exit(0)
os.wait()
"""
    backend = ClaudeCodeBackend(budget, timeout=1, max_retries=1)

    async def exercise():
        read_fd, release_fd = os.pipe()
        proc = None
        try:
            proc = await asyncio.subprocess.create_subprocess_exec(
                sys.executable, "-B", "-c", script, str(read_fd),
                pass_fds=(read_fd,), env={},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            claude_exec.return_value = proc
            async with asyncio.timeout(10):
                assert await proc.stdout.readline() == b"ready\n"
                with pytest.raises(RuntimeError, match="claude CLI timed out"):
                    await backend.assess(Affordance, "A" * size, "Organize the labels.")
                assert proc.returncode is not None
                assert proc.stdin.is_closing()
                assert proc.stdin.transport.get_write_buffer_size() == 0
        finally:
            os.close(release_fd)
            os.close(read_fd)
            if proc is not None and proc.returncode is None:
                await proc.wait()

    asyncio.run(exercise())
    assert budget.project_tokens == (0, 0)


def _decomposition_daemon(tmp_project, budget):
    state = tmp_project.create_run()
    state.phase = "decompose"
    tmp_project.save_state(state)
    config = GlobalConfig(autonomous_timeout=1, role_backends={"decomposer": "claude_code"})
    scheduler = Scheduler(
        tmp_project, config, tmp_project.load_config(), budget, event_bus=AsyncMock(),
    )
    return Daemon(tmp_project, scheduler, phase_timeout=config.autonomous_timeout)


@pytest.mark.parametrize("size", [10, 400_000], ids=["drained", "buffered"])
def test_phase_timeout_delivers_eof_after_complete_prompt(
    tmp_project, budget, claude_exec, size,
):
    task = "Import rows\n" + "A" * size
    pitch = ShapingPitch(problem=task[:500], appetite=Appetite.big, status=ShapingStatus.raw)
    tmp_project.task_path.write_text(task)
    tmp_project.save_pitch(pitch)
    daemon = _decomposition_daemon(tmp_project, budget)

    # Pause after 256 bytes until the daemon cancels the phase, then echo through EOF.
    script = """
import os
import sys

prefix = os.read(0, 256)
os.read(int(sys.argv[1]), 1)
sys.stdout.buffer.write(prefix + sys.stdin.buffer.read())
"""

    async def exercise():
        read_fd, release_fd = os.pipe()
        proc = None
        try:
            proc = await asyncio.subprocess.create_subprocess_exec(
                sys.executable, "-B", "-c", script, str(read_fd),
                pass_fds=(read_fd,), env={},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            claude_exec.return_value = proc
            async with asyncio.timeout(10):
                failed = await daemon.run()
                assert failed.status == "failed"
                assert "Phase decompose timed out" in failed.pause_reason
                assert proc.stdin.is_closing()
                os.write(release_fd, b"1")
                prompt = (await proc.stdout.read()).decode()
                assert await proc.wait() == 0
                assert prompt.startswith(DECOMPOSE_SYSTEM)
                assert f"Task:\n{task}\n\nSOPs:" in prompt
                assert pitch.problem in _shaping_section(prompt)
                assert prompt.endswith(
                    "Respond ONLY with the JSON object matching the schema above."
                )
        finally:
            os.close(release_fd)
            os.close(read_fd)
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()

    asyncio.run(exercise())
    claude_exec.assert_awaited_once()
    assert budget.project_tokens == (0, 0)


def _run_daemon_with_slow_reader(project_dir, reader_kind):
    budget = BudgetTracker(input_cost_per_million=1.0, output_cost_per_million=2.0)
    daemon = _decomposition_daemon(ProjectManager(project_dir), budget)
    script = """
import os
import sys
import time

prefix = b""
if sys.argv[2] == "helper":
    if os.fork():
        os._exit(0)
    prefix = os.read(0, 256)
time.sleep(1.5)
os.close(1)
os.close(2)
with os.fdopen(int(sys.argv[1]), "wb") as report:
    report.write(prefix + sys.stdin.buffer.read())
"""

    async def reader(*cmd, **kwargs):
        # Report directly to pytest, keeping the backend's three pipes intact.
        fd = os.dup(sys.stdout.fileno())
        try:
            return await asyncio.subprocess.create_subprocess_exec(
                sys.executable, "-B", "-c", script, str(fd), reader_kind,
                pass_fds=(fd,), **kwargs,
            )
        finally:
            os.close(fd)

    async def fail_peer():
        await asyncio.sleep(1)
        raise RuntimeError("peer failed")

    async def run_parallel():
        # A failed gather leaves its other requests to be cancelled by asyncio.run.
        with pytest.raises(RuntimeError, match="peer failed"):
            await asyncio.gather(daemon.scheduler.run_once(), fail_peer())

    with (
        patch("pact.backends.claude_code.AgentRuntimeSpec.env", return_value={}),
        patch("asyncio.create_subprocess_exec", side_effect=reader) as execute,
    ):
        if reader_kind == "parallel":
            asyncio.run(run_parallel())
        else:
            failed = asyncio.run(daemon.run())
            assert failed.status == "failed"
            assert "Phase decompose timed out" in failed.pause_reason
    execute.assert_awaited_once()
    assert budget.project_tokens == (0, 0)


@pytest.mark.parametrize("size, reader_kind", [
    (10, "direct"), (100_000, "direct"), (100_000, "helper"), (100_000, "parallel"),
], ids=["drained", "buffered", "inherited", "parallel"])
def test_cancellation_delivers_complete_prompt_after_cli_exit(tmp_project, size, reader_kind):
    task = "Import rows\n" + "A" * size
    pitch = ShapingPitch(problem=task[:500], appetite=Appetite.big, status=ShapingStatus.raw)
    tmp_project.task_path.write_text(task)
    tmp_project.save_pitch(pitch)

    # Give the daemon its own process so nothing keeps its event loop or pipes alive.
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
from tests.test_pitch_decomposition_context import _run_daemon_with_slow_reader

_run_daemon_with_slow_reader(sys.argv[1], sys.argv[2])
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_project.project_dir), reader_kind],
        cwd=root, env={"PYTHONPATH": str(root / "src")}, capture_output=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr.decode()
    prompt = result.stdout.decode()
    assert prompt.startswith(DECOMPOSE_SYSTEM)
    assert f"Task:\n{task}\n\nSOPs:" in prompt
    assert pitch.problem in _shaping_section(prompt)
    assert prompt.endswith("Respond ONLY with the JSON object matching the schema above.")


@pytest.mark.parametrize("prompt, delay, repeat", [
    ("Sort café labels", 0, False),
    ("Sort café labels" * 10_000, 0, False),
    ("Sort café labels" * 10_000, 1.5, False),
    ("Import rows\n" + "A" * 100_000, 0, False),
    ("Import rows\n" + "A" * 100_000, 0, True),
], ids=["short", "buffered", "late", "single", "repeated"])
def test_cancellation_at_launch_delivers_prompt_once(
    budget, claude_exec, prompt, delay, repeat,
):
    backend = ClaudeCodeBackend(budget, model="test-model", timeout=1)
    script = """
import sys
import time

time.sleep(float(sys.argv[1]))
sys.stdout.buffer.write(sys.stdin.buffer.read())
"""

    async def exercise():
        proc = await asyncio.subprocess.create_subprocess_exec(
            sys.executable, "-B", "-c", script, str(delay), env={},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def launch(*cmd, **kwargs):
            # Cancel at the first opportunity after spawn, before the stdin feeder runs.
            loop = asyncio.get_running_loop()
            cancel = asyncio.current_task().cancel
            loop.call_soon(cancel)
            if repeat:
                loop.call_soon(loop.call_soon, cancel)
            return proc

        claude_exec.side_effect = launch
        try:
            with patch.object(proc, "communicate", wraps=proc.communicate):
                async with asyncio.timeout(10):
                    request = asyncio.create_task(backend.assess(
                        Affordance, prompt, "Organize the labels.",
                    ))
                    with pytest.raises(asyncio.CancelledError):
                        await request
                    assert proc.stdin.is_closing()
                    received = await proc.stdout.read()
                    assert await proc.wait() == 0
                    assert received == _stdin(claude_exec.await_args, proc)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    asyncio.run(exercise())
    claude_exec.assert_awaited_once()
    assert budget.project_tokens == (0, 0)


@pytest.mark.parametrize("stdout, stderr, returncode, error, message", [
    (b"", b"unavailable", 1, RuntimeError, "unavailable"),
    (b"{", b"", 0, RuntimeError, "Failed to parse"),
    (b'{"result":"unfinished"}', b"", 0, RuntimeError, "No valid JSON"),
    (b'{"result":[]}', b"", 0, RuntimeError, "Unexpected result type"),
    (b'{"result":{"name":""}}', b"", 0, ValidationError, "name"),
], ids=["cli-failure", "invalid-envelope", "invalid-json", "wrong-type", "invalid-schema"])
def test_invalid_assessment_is_not_retried(
    budget, claude_exec, stdout, stderr, returncode, error, message,
):
    claude_exec.return_value = _process(stdout, stderr, returncode)
    backend = ClaudeCodeBackend(budget)
    with pytest.raises(error, match=message):
        asyncio.run(backend.assess(Affordance, "Sort café labels", "Organize the labels."))
    claude_exec.assert_awaited_once()


def test_over_budget_assessment_is_charged_once_without_retry(budget, claude_exec):
    budget.per_project_cap = 0.0
    claude_exec.return_value = _process(
        b'{"result":{"name":"Sort"},"input_tokens":120,"output_tokens":25}',
    )
    backend = ClaudeCodeBackend(budget)
    with pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(Affordance, "Sort café labels", "Organize the labels."))
    claude_exec.assert_awaited_once()
    assert budget.project_tokens == (120, 25)
