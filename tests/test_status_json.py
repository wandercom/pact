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
        "daemon": {"recorded_pid_alive": False, "fifo_exists": False, "worker_identity_verified": False},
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
        "observed-zero": TestResults(total=0, passed=0, failed=0, errors=0, timestamp="2026-12-26T12:04:00Z"),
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
    assert components["observed-zero"] == {
        "total": 0, "passed": 0, "failed": 0, "errors": 0, "timestamp": "2026-12-26T12:04:00Z",
    }
    assert components["observed-error"] == {"total": None, "passed": None, "failed": None, "errors": 1, "timestamp": None}
    assert components["partial"] == {"total": None, "passed": 2, "failed": None, "errors": None, "timestamp": None}
    assert snapshot(tmp_path) == before
