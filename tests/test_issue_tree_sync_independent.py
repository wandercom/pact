"""Offline checks for issue creation, recovery, and completion."""

from __future__ import annotations

import asyncio
import json
import re
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import httpx
import pytest

from pact.config import GlobalConfig, ProjectConfig
from pact.events import EventBus, PactEvent
from pact.human.linear import LinearClient, sync_tree_to_linear
from pact.project import ProjectManager
from pact.schemas import DecompositionTree


def _node(key, name, description, children, **fields):
    return {
        "component_id": key,
        "name": name,
        "description": description,
        "children": children,
        **fields,
    }


def _pair():
    return {
        "r": _node("r", "R", "Root", ["c", "c"]),
        "c": _node("c", "C", "Child", [], parent_id="r"),
    }


def _shared():
    return {
        "r": _node("r", "r", "r", ["c", "p"], depth=0, parent_id=""),
        "p": _node("p", "p", "p", ["c"], depth=1, parent_id="r"),
        "c": _node("c", "c", "c", [], depth=2, parent_id="p"),
    }


class _Tracker:
    def __init__(self):
        self.ids = iter(["R", "C"])
        self.outcomes = {}
        self.requests = []
        self.created = []
        self.events = []
        self.updates = []
        # Completion assertions check dispatch. A label is not a state UUID.
        self.status_response = {"errors": [{"message": "Expected a state UUID"}]}
        self.pending = None

    def post(self, url, *, json, **kwargs):
        query = json["query"]
        variables = json["variables"]
        response = MagicMock()
        if "issueCreate" in query:
            data = self.create(variables["input"])
        elif "issueUpdate" in query:
            self.updates.append((variables["id"], variables["input"]["stateId"]))
            data = self.status_response
        else:
            self.events.append("lookup")
            search = str(variables)
            assert "[CF] C" in search
            filters = variables["filter"]
            assert "issues(filter: $filter" in query
            assert filters["title"] == {"eq": "[CF] C"}
            assert filters["parent"] == {"id": {"eq": "R"}}
            assert filters["team"] == {"id": {"eq": "T"}}
            matches = [
                issue for issue in self.created
                if issue["title"] == filters["title"]["eq"]
                and issue["parent"] == {"id": filters["parent"]["id"]["eq"]}
                and issue["team"] == filters["team"]["id"]["eq"]
                and issue["request_id"] == filters["id"]["eq"]
            ]
            data = {"data": {"issues": {"nodes": matches[:1]}}}
            if self.pending:
                self.created.append(self.pending)
                self.pending = None
        response.json.return_value = data
        return response

    def create(self, fields):
        title = fields["title"]
        self.events.append(title)
        self.requests.append(fields.copy())
        outcomes = self.outcomes.get(title, [])
        outcome = outcomes.pop(0) if outcomes else "ok"
        if outcome == "refused":
            return {"errors": [{"message": "Try again"}]}
        if isinstance(outcome, dict):
            return outcome
        if outcome == "timeout":
            raise httpx.ReadTimeout("No answer")

        if any(issue["request_id"] == fields["id"] for issue in self.created):
            return {"errors": [{"message": "Duplicate ID"}]}
        assert title not in [issue["title"] for issue in self.created]
        issue_id = next(self.ids)
        parent = {"id": fields["parentId"]} if "parentId" in fields else None
        issue = {
            "id": issue_id, "title": title, "parent": parent,
            "request_id": fields["id"], "team": fields["teamId"],
        }
        if outcome == "late":
            self.pending = issue
            raise httpx.ReadTimeout("Still committing")
        self.created.append(issue)
        if outcome == "partial":
            return {
                "data": {"issueCreate": {"success": True, "issue": None}},
                "errors": [{"message": "Field failed", "path": ["issueCreate", "issue", "id"]}],
            }
        if outcome == "lost":
            raise httpx.ReadTimeout("No answer")
        return {"data": {"issueCreate": {"success": True, "issue": {"id": issue_id}}}}


@pytest.fixture
def tracker():
    tracker = _Tracker()
    with patch("httpx.AsyncClient") as client:
        http = AsyncMock()
        http.post.side_effect = tracker.post
        client.return_value.__aenter__.return_value = http
        yield tracker


def _sync(tmp_path, nodes):
    path = tmp_path / "tree.json"
    path.write_text(json.dumps({"root_id": "r", "nodes": nodes}))
    return asyncio.run(sync_tree_to_linear(LinearClient(api_key="test"), path, "T"))


def _complete(tmp_path, nodes):
    project = ProjectManager(tmp_path, audit_dir=tmp_path / ".pact")
    project.save_tree(DecompositionTree(root_id="r", nodes=nodes))
    config = ProjectConfig(linear_api_key="test", linear_team_id="T")
    with patch.dict("os.environ", {}, clear=True), patch("pact.events._is_git_repo", return_value=False):
        bus = EventBus(tmp_path, GlobalConfig(), config)
        asyncio.run(bus.emit(PactEvent("phase_complete", "test", detail="decompose")))
        for key in nodes:
            asyncio.run(bus.emit(PactEvent("component_complete", "test", component_id=key)))
    return bus._linear_issue_map


def test_tree_preserves_fields_and_creates_parents_first(tmp_path, tracker):
    nodes = _pair()
    nodes["r"]["children"] = ["c", "s"]
    nodes["c"]["children"] = ["g"]
    nodes["s"] = _node("s", "S", "Sibling", [], parent_id="r")
    nodes["g"] = _node("g", "G", "Grandchild", [], parent_id="c")
    tracker.ids = iter(["I0", "I1", "I2", "I3"])
    mapping = _sync(tmp_path, nodes)

    assert set(mapping) == set(nodes)
    assert len(tracker.requests) == 4
    seen = set()
    for index, fields in enumerate(tracker.requests):
        key = fields["title"].removeprefix("[CF] ").lower()
        node = nodes[key]
        assert fields["title"] == f"[CF] {node['name']}"
        assert fields["description"] == node["description"]
        assert fields["teamId"] == "T"
        assert mapping[key] == f"I{index}"
        if key == "r":
            assert not fields.get("parentId")
        else:
            assert node["parent_id"] in seen
            assert fields["parentId"] == mapping[node["parent_id"]]
        seen.add(key)
    assert seen == set(nodes)


def test_duplicate_child(tmp_path, tracker):
    tracker.ids = iter(["R", "C", "duplicate"])
    assert _sync(tmp_path, _pair()) == {"r": "R", "c": "C"}
    assert tracker.events == ["[CF] R", "[CF] C"]


def test_duplicate_child_refused_once(tmp_path, tracker):
    tracker.outcomes["[CF] C"] = ["refused"]
    assert _sync(tmp_path, _pair()) == {"r": "R", "c": "C"}
    assert tracker.events == ["[CF] R", "[CF] C", "[CF] C"]
    assert [req["parentId"] for req in tracker.requests[1:]] == ["R", "R"]


def test_creation_refusal_with_path_reaches_completion(tmp_path, tracker):
    tracker.ids = iter(["R1", "C1"])
    tracker.outcomes["[CF] C"] = [
        {"errors": [{"message": "Try again", "path": ["issueCreate"]}]},
    ]
    with patch.object(LinearClient, "find_issue_id", side_effect=httpx.ReadTimeout("No answer")) as lookup:
        assert _complete(tmp_path, _pair()) == {"r": "R1", "c": "C1"}
        lookup.assert_not_awaited()
    assert tracker.events == ["[CF] R", "[CF] C", "[CF] C"]
    assert [req["parentId"] for req in tracker.requests[1:]] == ["R1", "R1"]
    assert sorted(tracker.updates) == [("C1", "Done"), ("R1", "Done")]


def test_nested_field_error_with_failed_lookup_does_not_retry(tmp_path, tracker):
    tracker.outcomes["[CF] C"] = [
        {"errors": [{"message": "Field failed", "path": ["issueCreate", "issue", "id"]}]},
    ]
    with patch.object(LinearClient, "find_issue_id", side_effect=httpx.ReadTimeout("No answer")) as lookup:
        assert _sync(tmp_path, _pair()) == {"r": "R"}
        lookup.assert_awaited_once()
    assert tracker.events == ["[CF] R", "[CF] C"]


def test_shared_child_uses_recorded_parent(tmp_path, tracker):
    tracker.ids = iter(["I0", "I1", "I2", "I3"])
    assert _sync(tmp_path, _shared()) == {"r": "I0", "p": "I1", "c": "I2"}
    assert tracker.events == ["[CF] r", "[CF] p", "[CF] c"]
    assert [req["parentId"] for req in tracker.requests[1:]] == ["I0", "I1"]


@pytest.mark.parametrize("parent_fields", [{}, {"parent_id": "a"}])
def test_shared_child_retry_preserves_ancestor_parent(tmp_path, tracker, parent_fields):
    nodes = {
        "r": _node("r", "r", "r", ["c", "a"]),
        "a": _node("a", "a", "a", ["p"], parent_id="r"),
        "p": _node("p", "p", "p", ["c"], **parent_fields),
        "c": _node("c", "c", "c", [], parent_id="p"),
    }
    tracker.ids = iter(["I0", "I1", "I2", "I3"])
    tracker.outcomes["[CF] c"] = ["refused"]
    assert _sync(tmp_path, nodes) == {"r": "I0", "a": "I1", "p": "I2", "c": "I3"}
    assert tracker.events == ["[CF] r", "[CF] a", "[CF] p", "[CF] c", "[CF] c"]
    assert [req.get("parentId") for req in tracker.requests] == [None, "I0", "I1", "I2", "I2"]


def test_shared_child_retry_reaches_completion(tmp_path, tracker):
    tracker.ids = iter(["R1", "P1", "C1"])
    tracker.outcomes["[CF] c"] = ["refused"]
    assert _complete(tmp_path, _shared()) == {"r": "R1", "p": "P1", "c": "C1"}
    assert tracker.events == ["[CF] r", "[CF] p", "[CF] c", "[CF] c"]
    assert [req["parentId"] for req in tracker.requests[2:]] == ["P1", "P1"]
    assert sorted(tracker.updates) == [("C1", "Done"), ("P1", "Done"), ("R1", "Done")]


def test_refusal_retried_after_sibling_then_visits_descendants(tmp_path, tracker):
    nodes = _pair()
    nodes["r"]["children"] = ["c", "s"]
    nodes["s"] = _node("s", "S", "Sibling", [], parent_id="r")
    nodes["c"]["children"] = ["g"]
    nodes["g"] = _node("g", "G", "Grandchild", [], parent_id="c")
    tracker.ids = iter(["R", "S", "C", "G"])
    tracker.outcomes["[CF] C"] = ["refused"]
    assert _complete(tmp_path, nodes) == {"r": "R", "s": "S", "c": "C", "g": "G"}
    assert tracker.events == ["[CF] R", "[CF] C", "[CF] S", "[CF] C", "[CF] G"]
    assert tracker.requests[3]["parentId"] == "R"
    assert tracker.requests[4]["parentId"] == "C"
    assert sorted(tracker.updates) == [(key, "Done") for key in "CGRS"]


def test_lost_answer_adopts_existing_child(tmp_path, tracker):
    nodes = _pair()
    nodes["r"]["children"] = ["c"]
    tracker.outcomes["[CF] C"] = ["lost"]
    tracker.ids = iter(["R", "C", "duplicate"])
    assert _sync(tmp_path, nodes) == {"r": "R", "c": "C"}
    assert tracker.events == ["[CF] R", "[CF] C", "lookup"]


def test_timeout_without_matching_child_checks_before_retry(tmp_path, tracker):
    nodes = _pair()
    nodes["r"]["children"] = ["c"]
    tracker.outcomes["[CF] C"] = ["timeout"]
    assert _sync(tmp_path, nodes) == {"r": "R", "c": "C"}
    assert tracker.events == ["[CF] R", "[CF] C", "lookup", "[CF] C"]
    assert tracker.requests[2] == tracker.requests[1]
    assert tracker.requests[2]["parentId"] == "R"


def test_twice_refused_component_reported_while_rest_complete(tmp_path, tracker, caplog):
    nodes = _pair()
    nodes["r"]["children"] = ["missing_key", "missing_key", "c"]
    nodes["missing_key"] = _node("missing_key", "Unavailable", "Unavailable", [], parent_id="r")
    tracker.outcomes["[CF] Unavailable"] = ["refused", "refused"]
    assert _complete(tmp_path, nodes) == {"r": "R", "c": "C"}
    assert tracker.events == ["[CF] R", "[CF] Unavailable", "[CF] C", "[CF] Unavailable"]
    assert re.search(r"\bmissing_key\b", caplog.text)
    assert sorted(tracker.updates) == [("C", "Done"), ("R", "Done")]


@pytest.mark.parametrize("response", [
    {"errors": [{"message": "Refused"}]},
    {"data": {"issueUpdate": {}}},
    {"data": {"issueUpdate": {"success": False}}},
    {"data": {"issueUpdate": {"success": None}}},
    {"data": {"issueUpdate": None}},
    {"data": None},
])
def test_status_without_success_returns_false(tracker, response):
    tracker.status_response = response
    client = LinearClient(api_key="test")
    assert asyncio.run(client.update_issue_status("C", "Done")) is False
    assert tracker.updates == [("C", "Done")]


def test_parent_reached_only_by_recorded_chain(tmp_path, tracker):
    nodes = _shared()
    nodes["r"]["children"] = ["c"]
    nodes["p"]["parent_id"] = "a"
    nodes["a"] = _node("a", "a", "a", [], parent_id="r")
    tracker.ids = iter(["R", "A", "P", "C"])
    assert _sync(tmp_path, nodes) == {"r": "R", "a": "A", "p": "P", "c": "C"}
    assert [req.get("parentId") for req in tracker.requests] == [None, "R", "A", "P"]


def test_late_commit_before_retry(tmp_path, tracker):
    tracker.outcomes["[CF] C"] = ["late"]
    assert _sync(tmp_path, _pair()) == {"r": "R", "c": "C"}
    assert tracker.events == ["[CF] R", "[CF] C", "lookup", "[CF] C", "lookup"]
    assert UUID(tracker.requests[1]["id"]).version == 4
    assert tracker.requests[1] == tracker.requests[2]
    assert len(tracker.created) == 2


def test_partial_success_recovers_without_second_create(tmp_path, tracker):
    tracker.outcomes["[CF] C"] = ["partial"]
    assert _sync(tmp_path, _pair()) == {"r": "R", "c": "C"}
    assert tracker.events == ["[CF] R", "[CF] C", "lookup"]


def test_same_title_sibling_cannot_be_adopted(tmp_path, tracker):
    nodes = _pair()
    nodes["r"]["children"] = ["s", "c"]
    nodes["s"] = _node("s", "C", "Sibling", [], parent_id="r")
    original_create = tracker.create

    def create(fields):
        if fields["title"] != "[CF] C":
            return original_create(fields)
        tracker.requests.append(fields.copy())
        tracker.created.append({
            "id": fields["id"], "title": fields["title"], "request_id": fields["id"],
            "parent": {"id": fields["parentId"]}, "team": fields["teamId"],
        })
        if fields["description"] == "Child":
            raise httpx.ReadTimeout("No answer")
        return {"data": {"issueCreate": {"success": True, "issue": {"id": fields["id"]}}}}

    tracker.create = create
    mapping = _sync(tmp_path, nodes)
    root, sibling, child = tracker.requests
    assert len({root["id"], sibling["id"], child["id"]}) == 3
    assert mapping == {"r": "R", "s": sibling["id"], "c": child["id"]}


def test_restart_after_lost_reply_and_repeated_decomposition(tmp_path, tracker):
    issues = {}
    lookups = []
    original_post = tracker.post

    def post(url, *, json, **kwargs):
        query = json["query"]
        variables = json["variables"]
        if "issueCreate" in query:
            fields = variables["input"]
            tracker.requests.append(fields)
            issue_id = fields["id"]
            if issue_id in issues:
                return MagicMock(json=lambda: {"errors": [{"message": "Duplicate ID"}]})
            issues[issue_id] = fields
            if len(issues) == 2:
                raise SystemExit("Stopped after commit before reply")
            data = {"issueCreate": {"success": True, "issue": {"id": issue_id}}}
        elif "issues(filter:" in query:
            filters = variables["filter"]
            issue_id = filters["id"]["eq"]
            lookups.append(issue_id)
            fields = issues[issue_id]
            assert filters["team"]["id"]["eq"] == fields["teamId"]
            assert filters["title"]["eq"] == fields["title"]
            assert filters["parent"]["id"]["eq"] == fields["parentId"]
            data = {"issues": {"nodes": [{"id": issue_id}]}}
        else:
            return original_post(url, json=json, **kwargs)
        return MagicMock(json=lambda: {"data": data})

    with patch("httpx.AsyncClient") as client:
        client.return_value.__aenter__.return_value.post = AsyncMock(side_effect=post)
        with pytest.raises(SystemExit, match="Stopped after commit"):
            _complete(tmp_path, _pair())
        root, child = issues
        assert issues[child]["parentId"] == root
        for _ in range(2):
            assert _complete(tmp_path, _pair()) == {"r": root, "c": child}
        assert lookups == [child]
        assert len(issues) == len(tracker.requests) == 2
        assert tracker.updates == [(root, "Done"), (child, "Done")] * 2


def test_separate_projects_create_independent_issues(tmp_path, tracker):
    tracker.ids = iter(["R", "C", "R2", "C2"])
    with patch.object(tracker, "created", []):
        assert _sync(tmp_path, _pair()) == {"r": "R", "c": "C"}
    other = tmp_path / "other"
    other.mkdir()
    assert _sync(other, _pair()) == {"r": "R2", "c": "C2"}
    assert len({fields["id"] for fields in tracker.requests}) == 4
