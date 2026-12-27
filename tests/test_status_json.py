"""Offline status CLI behavior against synthetic persisted project artifacts."""

import json
import subprocess
import sys
from pathlib import Path


def status(project: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pact.cli", "status", str(project), *args, "--json"],
        capture_output=True, text=True, check=False,
    )


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def snapshot(project: Path) -> dict[str, bytes]:
    return {str(path.relative_to(project)): path.read_bytes() for path in project.rglob("*") if path.is_file()}


def test_absent_artifacts_are_null_and_project_is_unchanged(tmp_path):
    result = status(tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "schema": "pact-status/1",
        "basis": "local-recorded-state",
        "daemon": {"recorded_pid_alive": False, "recorded_pid_valid": None,
                   "fifo_exists": False, "worker_identity_verified": False},
        "run": None, "interview": None, "decomposition": None,
    }
    assert list(tmp_path.iterdir()) == []


def test_completed_and_paused_state_use_recorded_status_and_separate_missing_results(tmp_path):
    write_json(tmp_path / ".pact/state.json", {
        "id": "fixture-run", "project_dir": str(tmp_path), "status": "paused", "phase": "implement",
        "created_at": "2026-12-26T12:00:00Z", "last_check_in": "2026-12-26T12:03:00Z",
        "pause_reason": "fixture-pause-detail", "component_tasks": [
            {"component_id": "one", "status": "completed", "attempts": 1},
            {"component_id": "two", "status": "failed", "attempts": 2, "last_error": "fixture-error-detail"},
        ],
    })
    write_json(tmp_path / "decomposition/interview.json", {
        "questions": ["fixture-question"], "user_answers": {"fixture-question": "fixture-answer"},
        "approved": True,
    })
    write_json(tmp_path / "decomposition/tree.json", {"root_id": "one", "nodes": {
        "one": {"component_id": "one", "name": "One", "description": "synthetic", "implementation_status": "tested",
                "test_results": {"total": 0, "passed": 0, "timestamp": "2026-12-26T12:02:00Z"}},
        "two": {"component_id": "two", "name": "Two", "description": "synthetic", "implementation_status": "failed"},
    }})
    before = snapshot(tmp_path)
    result = status(tmp_path)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["run"]["status"] == "paused"
    assert data["run"]["phase"] == "implement"
    assert data["run"]["last_check_in"] == "2026-12-26T12:03:00Z"
    assert data["run"]["completed_at"] is None
    assert data["run"]["pause_reason_recorded"] is True
    assert data["run"]["component_tasks"] == [
        {"id": "one", "status": "completed", "attempts": 1, "last_error_recorded": False},
        {"id": "two", "status": "failed", "attempts": 2, "last_error_recorded": True},
    ]
    assert data["interview"] == {"questions": 1, "answered": 1, "approved": True}
    components = data["decomposition"]["components"]
    assert components[0]["test_results"]["total"] == 0
    assert components[1]["test_results"] is None
    assert data["daemon"]["worker_identity_verified"] is False
    for private_text in ("fixture-pause-detail", "fixture-error-detail", "fixture-question", "fixture-answer"):
        assert private_text not in result.stdout
    assert snapshot(tmp_path) == before


def test_json_component_detail_is_explicitly_unsupported(tmp_path):
    result = status(tmp_path, "one")
    assert result.returncode != 0
    assert not result.stdout
    assert "pact components --json" in result.stderr


def test_unrecorded_counters_do_not_become_measured_zero(tmp_path):
    results = [None, {}, {"passed": 0}, {"total": 0, "failed": 0}, {"timestamp": "fixture-time"},
               {"total": 0, "passed": 0, "failed": 0, "errors": 0}]
    nodes = {}
    for index, recorded in enumerate(results):
        component_id = f"component-{index}"
        nodes[component_id] = {
            "component_id": component_id, "name": component_id, "description": "synthetic",
            "test_results": recorded,
        }
    write_json(tmp_path / "decomposition/tree.json", {"root_id": "component-0", "nodes": nodes})
    before = snapshot(tmp_path)
    result = status(tmp_path)
    assert result.returncode == 0, result.stderr
    observed = [node["test_results"] for node in json.loads(result.stdout)["decomposition"]["components"]]
    assert observed == [
        None,
        None,
        {"total": None, "passed": 0, "failed": None, "errors": None, "timestamp": None},
        {"total": 0, "passed": None, "failed": 0, "errors": None, "timestamp": None},
        {"total": None, "passed": None, "failed": None, "errors": None, "timestamp": "fixture-time"},
        {"total": 0, "passed": 0, "failed": 0, "errors": 0, "timestamp": None},
    ]
    assert snapshot(tmp_path) == before


def test_real_tree_save_round_trip_distinguishes_legacy_default_from_observation(tmp_path):
    from pact.project import ProjectManager
    from pact.schemas import DecompositionNode, DecompositionTree, TestResults

    results = {
        "placeholder": TestResults(),
        "timestamp-only": TestResults(timestamp="2026-12-26T12:04:00Z"),
        "observed-zero": TestResults(total=0, passed=0, failed=0, errors=0, failure_details=[], timestamp="2026-12-26T12:04:00Z"),
        "observed-error": TestResults(total=0, passed=0, failed=0, errors=1),
        "partial": TestResults(passed=2),
    }
    tree = DecompositionTree(root_id="placeholder", nodes={
        key: DecompositionNode(component_id=key, name=key, description="synthetic", test_results=value)
        for key, value in results.items()
    })
    ProjectManager(tmp_path).save_tree(tree)
    before = snapshot(tmp_path)
    result = status(tmp_path)
    assert result.returncode == 0, result.stderr
    components = {row["id"]: row["test_results"] for row in json.loads(result.stdout)["decomposition"]["components"]}
    assert components["placeholder"] is None
    assert components["timestamp-only"] == {"total": None, "passed": None, "failed": None, "errors": None, "timestamp": "2026-12-26T12:04:00Z"}
    assert components["observed-zero"] == {
        "total": 0, "passed": 0, "failed": 0, "errors": 0, "timestamp": "2026-12-26T12:04:00Z",
    }
    assert components["observed-error"] == {"total": 0, "passed": 0, "failed": 0, "errors": 1, "timestamp": None}
    assert components["partial"] == {"total": None, "passed": 2, "failed": None, "errors": None, "timestamp": None}
    assert snapshot(tmp_path) == before
    saved = json.loads((tmp_path / "decomposition/tree.json").read_text())["nodes"]
    assert saved["timestamp-only"]["test_results"] == {
        "timestamp": "2026-12-26T12:04:00Z", "failure_details": [],
        "_pact_observation_fields_preserved": True,
    }
    assert saved["observed-zero"]["test_results"]["total"] == 0
    project = ProjectManager(tmp_path)
    project.save_tree(project.load_tree())
    after = status(tmp_path)
    assert after.returncode == 0, after.stderr
    assert json.loads(after.stdout) == json.loads(result.stdout)


def test_legacy_expanded_timestamped_zeros_remain_unknown_after_resave(tmp_path):
    from pact.project import ProjectManager

    write_json(tmp_path / "decomposition/tree.json", {"root_id": "legacy", "nodes": {
        "legacy": {
            "component_id": "legacy", "name": "legacy", "description": "synthetic",
            "test_results": {"total": 0, "passed": 0, "failed": 0, "errors": 0,
                             "failure_details": [], "timestamp": "2026-12-26T12:04:00Z"},
        },
    }})
    def reported():
        result = status(tmp_path)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)["decomposition"]["components"][0]["test_results"]
    expected = {"total": None, "passed": None, "failed": None, "errors": None, "timestamp": "2026-12-26T12:04:00Z"}
    assert reported() == expected
    project = ProjectManager(tmp_path)
    loaded = project.load_tree()
    assert loaded.nodes["legacy"].test_results.total == 0  # runtime values unchanged
    project.save_tree(loaded)
    assert reported() == expected


def test_appended_default_failure_details_survive_save_reload(tmp_path):
    from pact.project import ProjectManager
    from pact.schemas import DecompositionNode, DecompositionTree, TestFailure, TestResults

    results = TestResults()
    results.failure_details.append(TestFailure(test_id="synthetic-case", error_message="synthetic-detail"))
    project = ProjectManager(tmp_path)
    project.save_tree(DecompositionTree(root_id="one", nodes={
        "one": DecompositionNode(component_id="one", name="One", description="synthetic",
                                 test_results=results),
    }))
    loaded = project.load_tree().nodes["one"].test_results
    assert len(loaded.failure_details) == 1
    assert loaded.failure_details[0].test_id == "synthetic-case"
    response = status(tmp_path)
    assert response.returncode == 0
    assert "synthetic-detail" not in response.stdout + response.stderr
    assert json.loads(response.stdout)["decomposition"]["components"][0]["test_results"] is None


def test_malformed_artifacts_have_fixed_diagnostics(tmp_path):
    cases = {
        "run state": (".pact/state.json", {"id": "synthetic", "project_dir": "fixture",
                                         "status": "synthetic-private-marker"}),
        "interview": ("decomposition/interview.json", {"questions": "synthetic-private-marker"}),
        "decomposition": ("decomposition/tree.json", {"root_id": "one", "nodes": {
            "one": {"component_id": "one", "name": "One", "description": "synthetic",
                    "test_results": {"failed": "synthetic-private-marker"}},
        }}),
    }
    for name, (filename, raw) in cases.items():
        artifact = tmp_path / filename
        write_json(artifact, raw)
        before = snapshot(tmp_path)
        response = status(tmp_path)
        assert response.returncode != 0
        assert not response.stdout
        assert response.stderr == f"pact status: {name} artifact unavailable\n"
        assert snapshot(tmp_path) == before
        artifact.unlink()


def test_recorded_pid_metadata_is_validated_without_probe(tmp_path, monkeypatch, capsys):
    import argparse
    import os
    from pact.cli import cmd_status

    def forbidden(*args):
        raise AssertionError("no process probe in recorded status")

    monkeypatch.setattr(os, "kill", forbidden)
    pid_file = tmp_path / ".pact/daemon.pid"
    pid_file.parent.mkdir()
    for raw, expected in [("0", False), ("-1", False), ("2147483648", False),
                          ("synthetic-invalid", False), ("123", True)]:
        pid_file.write_text(raw)
        before = snapshot(tmp_path)
        cmd_status(argparse.Namespace(project_dir=str(tmp_path), json_output=True, component_id=None))
        data = json.loads(capsys.readouterr().out)["daemon"]
        assert data["recorded_pid_valid"] is expected
        assert data["recorded_pid_alive"] is None
        assert data["worker_identity_verified"] is False
        assert snapshot(tmp_path) == before


def test_sparse_run_status_and_attempts_remain_unknown(tmp_path):
    write_json(tmp_path / ".pact/state.json", {
        "id": "fixture-run", "project_dir": str(tmp_path), "component_tasks": [
            {"component_id": "one"},
            {"component_id": "two", "status": "pending", "attempts": 0},
        ],
    })
    write_json(tmp_path / "decomposition/interview.json", {"questions": []})
    write_json(tmp_path / "decomposition/tree.json", {"root_id": "one", "nodes": {
        "one": {"component_id": "one", "name": "One", "description": "synthetic"},
    }})
    response = status(tmp_path)
    assert response.returncode == 0
    snapshot_data = json.loads(response.stdout)
    assert snapshot_data["interview"]["approved"] is None
    assert snapshot_data["decomposition"]["components"][0]["status"] is None
    run = snapshot_data["run"]
    assert run["status"] is None and run["phase"] is None
    assert [(v["status"], v["attempts"]) for v in run["component_tasks"]] == [
        (None, None), ("pending", 0),
    ]
