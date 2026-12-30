"""Offline contracts for issue hierarchy creation and status updates."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

from pact.human.linear import LinearClient, sync_tree_to_linear


def test_unconfigured_sync_does_not_read_tree_or_create_issues(tmp_path):
    client = MagicMock(spec=LinearClient)
    client.configured = False

    with patch.object(Path, "read_text") as read_tree:
        result = asyncio.run(sync_tree_to_linear(client, tmp_path / "tree.json", "team-7"))

    assert result == {}
    read_tree.assert_not_called()
    client.create_issue.assert_not_called()


def test_sync_creates_hierarchy_and_returns_internal_ids(tmp_path):
    tree_path = tmp_path / "tree.json"
    tree = {
        "root_id": "root",
        "nodes": {
            "parser": {
                "name": "Parser",
                "description": "Parse rows",
                "children": [],
            },
            "output": {
                "name": "Writer",
                "description": "Write results",
                "children": [],
            },
            "root": {
                "name": "Pipeline",
                "description": "Process files",
                "children": ["input", "output"],
            },
            "input": {
                "name": "Reader",
                "description": "Read files",
                "children": ["parser"],
            },
        },
    }
    tree_path.write_text(json.dumps(tree))
    client = MagicMock(spec=LinearClient)
    client.configured = True
    client.create_issue.side_effect = [
        {"id": "internal-a", "identifier": "TASK-10"},
        {"id": "internal-b", "identifier": "TASK-11"},
        {"id": "internal-c", "identifier": "TASK-12"},
        {"id": "internal-d", "identifier": "TASK-13"},
    ]

    result = asyncio.run(sync_tree_to_linear(client, tree_path, "team-7"))

    assert client.create_issue.await_args_list == [
        call(
            title="[CF] Pipeline",
            description="Process files",
            team_id="team-7",
            parent_id="",
        ),
        call(
            title="[CF] Reader",
            description="Read files",
            team_id="team-7",
            parent_id="internal-a",
        ),
        call(
            title="[CF] Parser",
            description="Parse rows",
            team_id="team-7",
            parent_id="internal-b",
        ),
        call(
            title="[CF] Writer",
            description="Write results",
            team_id="team-7",
            parent_id="internal-a",
        ),
    ]
    assert result == {
        "root": "internal-a",
        "input": "internal-b",
        "parser": "internal-c",
        "output": "internal-d",
    }


def _check_single_parent(tmp_path, parent_id):
    tree_path = tmp_path / "tree.json"
    tree = {
        "root_id": "r",
        "nodes": {
            "r": {
                "component_id": "r",
                "name": "R",
                "description": "Root",
                "children": ["c"],
            },
            "c": {
                "component_id": "c",
                "name": "C",
                "description": "Child",
                "depth": 1,
                "parent_id": parent_id,
                "children": [],
            },
        },
    }
    tree_path.write_text(json.dumps(tree))
    client = MagicMock(spec=LinearClient)
    client.configured = True
    client.create_issue.side_effect = [
        {"id": "I0", "identifier": "T-0"},
        {"id": "I1", "identifier": "T-1"},
    ]

    result = asyncio.run(sync_tree_to_linear(client, tree_path, "T"))

    assert result == {"r": "I0", "c": "I1"}
    assert client.create_issue.await_args_list == [
        call(title="[CF] R", description="Root", team_id="T", parent_id=""),
        call(title="[CF] C", description="Child", team_id="T", parent_id="I0"),
    ]


def test_sync_keeps_child_with_stale_parent_id(tmp_path):
    _check_single_parent(tmp_path, "old")


def test_sync_keeps_child_with_matching_parent_id(tmp_path):
    _check_single_parent(tmp_path, "r")


def _check_shared_child(tmp_path, root_children):
    tree_path = tmp_path / "tree.json"
    tree = {
        "root_id": "r",
        "nodes": {
            "r": {
                "component_id": "r",
                "name": "r",
                "description": "r",
                "children": root_children,
                "depth": 0,
                "parent_id": "",
            },
            "p": {
                "component_id": "p",
                "name": "p",
                "description": "p",
                "children": ["c"],
                "depth": 1,
                "parent_id": "r",
            },
            "c": {
                "component_id": "c",
                "name": "c",
                "description": "c",
                "children": [],
                "depth": 2,
                "parent_id": "p",
            },
        },
    }
    tree_path.write_text(json.dumps(tree))
    client = MagicMock(spec=LinearClient)
    client.configured = True
    client.create_issue.side_effect = [
        {"id": f"I{i}", "identifier": f"T-{i}"} for i in range(4)
    ]

    result = asyncio.run(sync_tree_to_linear(client, tree_path, "T"))

    assert client.create_issue.await_args_list == [
        call(title="[CF] r", description="r", team_id="T", parent_id=""),
        call(title="[CF] p", description="p", team_id="T", parent_id="I0"),
        call(title="[CF] c", description="c", team_id="T", parent_id="I1"),
    ]
    assert result == {"r": "I0", "p": "I1", "c": "I2"}


def test_shared_child_before_recorded_parent(tmp_path):
    _check_shared_child(tmp_path, ["c", "p"])


def test_shared_child_after_recorded_parent(tmp_path):
    _check_shared_child(tmp_path, ["p", "c"])


def _mock_http(response):
    http = MagicMock(HTTPError=ConnectionError)
    client = http.AsyncClient.return_value.__aenter__.return_value
    client.post = AsyncMock()
    client.post.return_value = MagicMock(is_success=True)
    client.post.return_value.json.return_value = response
    return http, client.post


def _sync_repeated_child(tmp_path, child_errors, parent_id="r"):
    tree_path = tmp_path / "tree.json"
    tree = {
        "root_id": "r",
        "nodes": {
            "r": {
                "component_id": "r",
                "name": "R",
                "description": "Root",
                "children": ["c", "c"],
            },
            "c": {
                "component_id": "c",
                "name": "C",
                "description": "Child",
                "parent_id": parent_id,
                "children": [],
            },
        },
    }
    if parent_id == "old":
        tree["nodes"]["c"]["depth"] = 1
    tree_path.write_text(json.dumps(tree))
    client = LinearClient(api_key="test-key")
    http, post = _mock_http(None)
    post.return_value.json.side_effect = [
        {"data": {"issueCreate": {"success": True, "issue": {"id": "R"}}}},
        *child_errors,
        {"data": {"issueCreate": {"success": True, "issue": {"id": "C"}}}},
    ]

    with patch.dict("sys.modules", {"httpx": http}):
        result = asyncio.run(sync_tree_to_linear(client, tree_path, "T"))

    assert result == {"r": "R", "c": "C"}
    return [args.kwargs["json"]["variables"]["input"] for args in post.await_args_list]


def test_sync_retries_repeated_child_after_creation_error(tmp_path):
    requests = _sync_repeated_child(tmp_path, [{"errors": [{"message": "Try again"}]}])
    assert len(requests) == 3
    assert requests[1] == requests[2] == {
        "title": "[CF] C",
        "description": "Child",
        "teamId": "T",
        "parentId": "R",
    }


def test_sync_skips_repeated_child_after_success(tmp_path):
    requests = _sync_repeated_child(tmp_path, [])
    assert len(requests) == 2
    assert requests[1]["parentId"] == "R"


def test_sync_retries_repeated_child_with_stale_parent_after_error(tmp_path):
    requests = _sync_repeated_child(
        tmp_path, [{"errors": [{"message": "Try again"}]}], parent_id="old"
    )
    assert len(requests) == 3
    assert requests[1] == requests[2] == {
        "title": "[CF] C",
        "description": "Child",
        "teamId": "T",
        "parentId": "R",
    }


def test_sync_skips_repeated_child_with_stale_parent_after_success(tmp_path):
    requests = _sync_repeated_child(tmp_path, [], parent_id="old")
    assert len(requests) == 2
    assert requests[1]["parentId"] == "R"


def test_create_issue_sends_team_and_parent_and_returns_issue_fields():
    client = LinearClient(api_key="test-key")
    issue = {
        "id": "internal-b",
        "identifier": "TASK-11",
        "url": "https://example.invalid/issues/TASK-11",
    }
    http, post = _mock_http({"data": {"issueCreate": {"success": True, "issue": issue}}})

    with patch.dict("sys.modules", {"httpx": http}):
        result = asyncio.run(
            client.create_issue(
                title="Reader",
                description="Read files",
                team_id="team-7",
                parent_id="internal-a",
            )
        )

    post.assert_awaited_once()
    assert post.await_args.kwargs["json"]["variables"]["input"] == {
        "title": "Reader",
        "description": "Read files",
        "teamId": "team-7",
        "parentId": "internal-a",
    }
    assert result == issue


def _update_status(response):
    client = LinearClient(api_key="test-key")
    http, post = _mock_http(response)
    with patch.dict("sys.modules", {"httpx": http}):
        result = asyncio.run(client.update_issue_status("internal-b", "state-3"))

    post.assert_awaited_once()
    assert post.await_args.kwargs["json"]["variables"] == {
        "id": "internal-b",
        "input": {"stateId": "state-3"},
    }
    return result


def test_status_update_succeeds_with_confirmation():
    assert _update_status({"data": {"issueUpdate": {"success": True}}}) is True


def test_status_update_rejected():
    assert _update_status({"data": {"issueUpdate": {"success": False}}}) is False


def test_status_update_missing_success():
    assert _update_status({"data": {"issueUpdate": {}}}) is False


def test_status_update_null_success():
    assert _update_status({"data": {"issueUpdate": {"success": None}}}) is False


def test_status_update_missing_result():
    assert _update_status({"data": {}}) is False


def test_status_update_null_result():
    assert _update_status({"data": {"issueUpdate": None}}) is False


def test_status_update_errors_without_data():
    assert _update_status({"errors": [{"message": "Update failed"}]}) is False


def test_status_update_null_data():
    assert _update_status({"data": None, "errors": [{"message": "Update failed"}]}) is False
