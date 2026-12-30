"""Exit codes for runs that resume or revisit saved checkpoints."""

from __future__ import annotations

import random
import socket
import sys
from pathlib import Path

import pytest

from pact import cli
from pact.config import GlobalConfig
from pact.lifecycle import format_run_summary
from pact.project import ProjectManager
from pact.scheduler import Scheduler


_ORIGINAL = "audit_mode: code\n"
_REPLACEMENT = "budget: 3\nplan_only: true\n"


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> ProjectManager:
    def reject_outbound(*args, **kwargs):
        pytest.fail("Resume tests must stay offline")

    # 0xff is valid in some locale encodings. Keep the real file read and
    # let the scheduler handle the resulting UnicodeDecodeError.
    def load_sops(self: ProjectManager) -> str:
        return self.sops_path.read_text(encoding="utf-8")

    monkeypatch.setattr(ProjectManager, "load_sops", load_sops)
    monkeypatch.setattr(Scheduler, "_make_agent", reject_outbound)
    monkeypatch.setattr(socket.socket, "connect", reject_outbound)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_outbound)
    monkeypatch.setattr(cli, "load_global_config", GlobalConfig)
    monkeypatch.setattr(cli, "_kindex_publish_project", lambda project_dir: None)
    monkeypatch.setattr("pact.daemon.send_signal", lambda *args: False)

    pm = ProjectManager(tmp_path / "test-project")
    pm.init()
    pm.config_path.write_text(_ORIGINAL)
    pm.sops_path.write_bytes(b"\xff")
    state = pm.create_run()
    state.pause("Phase 'interview' is owned by the audit agent")
    pm.save_state(state)
    return pm


def _invoke(project, monkeypatch, command, *options):
    argv = ["pact", command, str(project.project_dir), *options]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        return cli.main() or 0
    except SystemExit as exc:
        return exc.code or 0


def _check_run(project, monkeypatch, capsys, expected, *options):
    capsys.readouterr()
    code = _invoke(project, monkeypatch, "run", *options)
    state = project.load_state()
    assert state.status == expected
    output = capsys.readouterr().out
    assert format_run_summary(state) in output
    assert f"[{state.id}] {expected} " in output
    if state.status == "failed":
        assert code != 0, (options, state.pause_reason)
    else:
        assert code == 0


def test_remove_config_then_run(project, monkeypatch, capsys):
    project.config_path.unlink()
    _check_run(project, monkeypatch, capsys, "failed")
    assert "0xff" in project.load_state().pause_reason


def test_failed_checkpoint_then_run_once(project, monkeypatch, capsys):
    state = project.load_state()
    state.fail("Previous interview failed")
    project.save_state(state)
    _check_run(project, monkeypatch, capsys, "failed", "--once")


def test_replace_config_then_resume_and_run_once(project, monkeypatch, capsys):
    project.config_path.write_text(_REPLACEMENT)
    assert _invoke(project, monkeypatch, "resume") == 0
    assert project.load_state().status == "active"
    _check_run(project, monkeypatch, capsys, "failed", "--once")


def test_interrupted_config_write_then_run(project, monkeypatch, capsys):
    project.config_path.write_text("")
    _check_run(project, monkeypatch, capsys, "failed")


@pytest.mark.parametrize("options", [(), ("--once",)])
def test_completed_checkpoint_exits_zero(project, monkeypatch, capsys, options):
    state = project.load_state()
    state.complete()
    project.save_state(state)
    _check_run(project, monkeypatch, capsys, "completed", *options)


@pytest.mark.parametrize("seed", range(10))
def test_resume_exit_sequence(project, monkeypatch, capsys, seed):
    rng = random.Random(seed)
    actions = rng.choices(
        ["replace", "remove", "interrupt", "restore", "resume", "run", "once"],
        weights=[2, 2, 2, 3, 4, 5, 5],
        k=50,
    )
    audit_enabled = True
    expected = "paused"
    for action in actions:
        if action == "replace":
            project.config_path.write_text(_REPLACEMENT)
            audit_enabled = False
        elif action == "remove":
            project.config_path.unlink(missing_ok=True)
            audit_enabled = False
        elif action == "interrupt":
            # Truncation before the first write leaves an empty YAML document.
            project.config_path.write_text("")
            audit_enabled = False
        elif action == "restore":
            project.config_path.write_text(_ORIGINAL)
            audit_enabled = True
        elif action == "resume":
            assert _invoke(project, monkeypatch, "resume") == 0
            expected = "active"
            assert project.load_state().status == expected
        else:
            # A failed checkpoint remains terminal until explicitly resumed.
            if expected != "failed":
                expected = "paused" if audit_enabled else "failed"
            options = ("--once",) if action == "once" else ()
            _check_run(project, monkeypatch, capsys, expected, *options)
