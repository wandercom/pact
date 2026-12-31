"""Offline delivery, recovery and status tests for Linear issue trees."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import pytest

from pact.config import GlobalConfig, ProjectConfig
from pact.decomposer import run_decomposition
from pact.events import EventBus, PactEvent
from pact.human.linear import LinearClient, sync_tree_to_linear
from pact.project import ProjectManager
from pact.schemas import DecompositionNode, DecompositionTree, TestResults

SUCCESS = {"data": {"issueUpdate": {"success": True}}}
SHARED = "11111111-1111-4111-8111-111111111111"


class Tracker:
    """An input ID, when supplied, is the issue's actual primary key."""

    def __init__(self):
        self.requests = []
        self.issues = {}
        self.history = []
        self.attempts = []
        self.accepted = []
        self.status_reply = SUCCESS
        self.child_replies = []
        self.lookup_fault = None
        self.pending = None
        self.race = False

    async def post(self, url, *, json, **kwargs):
        query = json["query"]
        variables = json["variables"]
        if "issueCreate" in query:
            body = await self.create(deepcopy(variables["input"]))
        elif "issueUpdate" in query:
            attempt = (variables["id"], variables["input"]["stateId"])
            self.attempts.append(attempt)
            body = self.status_reply
            if body == "lost":
                raise httpx.ReadTimeout("lost status reply")
            if body == SUCCESS and body["data"]["issueUpdate"]["success"] is True:
                self.accepted.append(attempt)
        elif "commentCreate" in query:
            body = {"data": {"commentCreate": {"success": True}}}
        else:
            if "issues(" in query:
                assert "filter: $filter" in query
                body = self.lookup(variables["filter"]["id"]["eq"], query)
            else:
                assert re.search(r"\bissue\s*\(", query)
                body = self.lookup(variables["id"], query)
        return httpx.Response(200, content=encode(body), request=httpx.Request("POST", url))

    def lookup(self, key, query):
        self.history.append(("lookup", key))
        issue = deepcopy(self.issues.get(key))
        if self.pending and self.pending["id"] == key:
            # The original writer finishes just after this read took its snapshot.
            self.issues[key] = self.pending
            self.pending = None
        fault = self.lookup_fault if self.child_requests and key == self.child_requests[0].get("id") else None
        if fault == "lost":
            raise httpx.ReadTimeout("lookup unavailable")
        if fault == "errors":
            return {"data": {"issues": {"nodes": []}}, "errors": [{"message": "Unavailable"}]}
        if issue:
            if fault == "team":
                issue["team"] = {"id": "other"}
            elif fault == "parent":
                issue["parent"] = {"id": str(uuid4())}
            elif fault == "title":
                issue["title"] = "[CF] Other"
            elif fault == "id":
                issue["id"] = str(uuid4())
            for field in ("parent", "team", "title"):
                if not re.search(rf"\b{field}\b", query):
                    issue.pop(field)
        if "issues(" in query:
            return {"data": {"issues": {"nodes": [issue] if issue else []}}}
        if issue is None:
            return {"data": None, "errors": [{"message": "Entity not found: Issue"}]}
        return {"data": {"issue": issue}}

    async def create(self, data):
        self.requests.append(data)
        key = data.get("id") or (SHARED if self.race else str(uuid4()))
        self.history.append(("create", key))
        if self.race and (len(self.requests) == 1 or self.committed.is_set()):
            self.started.set()
            await self.committed.wait()
            return {"errors": [{"message": "Duplicate ID"}]}
        if key in self.issues:
            return {"errors": [{"message": "Duplicate ID"}]}
        action = None
        if data["description"] == "Child" and self.child_replies:
            action = self.child_replies.pop(0)
        if action == "refuse":
            return {"errors": [{"message": "Try again"}]}
        if action == "denied":
            return {"errors": [{"message": "Access denied\nAuthorization: Bearer sample-secret"}]}
        if action == "before":
            raise httpx.ReadTimeout("not committed")
        issue = {
            "id": key,
            "identifier": f"TEST-{len(self.issues) + 1}",
            "url": f"https://example.invalid/{key}",
            "title": data["title"],
            "description": data["description"],
            "team": {"id": data.get("teamId")},
            "parent": {"id": data["parentId"]} if data.get("parentId") else None,
        }
        if action == "late":
            self.pending = issue
            raise httpx.ReadTimeout("still running")
        self.issues[key] = issue
        if self.race:
            self.committed.set()
            await self.release.wait()
        if action == "interrupt":
            raise asyncio.CancelledError()
        if action == "after":
            raise httpx.ReadTimeout("committed")
        if action == "generic":
            return {"errors": [{"message": "Internal server error", "path": ["issueCreate"]}]}
        if action == "nested":
            return {
                "data": {"issueCreate": {"success": True, "issue": None}},
                "errors": [{"message": "Lost ID", "path": ["issueCreate", "issue", "id"]}],
            }
        return {"data": {"issueCreate": {"issue": issue, "success": True}}}

    @property
    def order(self):
        return [item["title"] for item in self.requests]

    @property
    def child_requests(self):
        return [item for item in self.requests if item["description"] == "Child"]


def encode(body):
    # httpx treats json=None as an empty body. Send a literal JSON null.
    return json.dumps(body).encode()


@pytest.fixture
def tracker(monkeypatch):
    monkeypatch.delenv("CF_SLACK_WEBHOOK", raising=False)
    monkeypatch.delenv("PACT_SLACK_BOT_TOKEN", raising=False)
    tracker = Tracker()
    with patch("httpx.AsyncClient.post", side_effect=tracker.post):
        yield tracker


def node(key, children="", parent=""):
    descriptions = {"r": "Root", "c": "Child", "s": "Sibling", "g": "Grandchild"}
    return DecompositionNode(
        component_id=key, name=key.upper(), description=descriptions.get(key, key),
        children=list(children), parent_id=parent,
    )


def save(tmp_path, *nodes):
    project = ProjectManager(tmp_path)
    project.save_tree(DecompositionTree(
        root_id="r", nodes={item.component_id: item for item in nodes},
    ))
    return project


def sync(project, team="T"):
    if project.has_audit_repo:
        return asyncio.run(sync_tree_to_linear(
            LinearClient("fake"), project.tree_path, team, project_dir=project.project_dir,
        ))
    return asyncio.run(sync_tree_to_linear(LinearClient("fake"), project.tree_path, team))


def bus(project):
    config = ProjectConfig(linear_api_key="fake", linear_team_id="T")
    return EventBus(project.project_dir, GlobalConfig(), config)


async def deliver(handler):
    await handler.emit(PactEvent(kind="phase_complete", project_name="sample", detail="decompose"))
    return dict(handler._linear_issue_map)


def complete(handler, keys, kind="component_complete"):
    for key in keys:
        asyncio.run(handler.emit(PactEvent(kind=kind, project_name="sample", component_id=key)))


def check_mapping(tracker, mapping, nodes):
    assert set(mapping) == {item.component_id for item in nodes}
    assert len(set(mapping.values())) == len(nodes)
    assert set(mapping.values()) == set(tracker.issues)
    for item in nodes:
        key = mapping[item.component_id]
        issue = tracker.issues[key]
        assert issue["team"] == {"id": "T"}
        assert issue["title"] == f"[CF] {item.name}"
        assert issue["description"] == item.description
        if item.parent_id:
            parent = mapping[item.parent_id]
            assert issue["parent"] == {"id": parent}
            assert list(tracker.issues).index(parent) < list(tracker.issues).index(key)
        else:
            assert issue["parent"] is None


@pytest.mark.parametrize("refuse", [False, True])
def test_saved_tree_delivery(tmp_path, tracker, refuse):
    nodes = [node("r", "cs"), node("c", "g", "r"), node("s", "", "r"), node("g", "", "c")]
    handler = bus(save(tmp_path, *nodes))
    if refuse:
        tracker.child_replies = ["refuse"]
    mapping = asyncio.run(deliver(handler))
    check_mapping(tracker, mapping, nodes)
    if refuse:
        assert tracker.order == ["[CF] R", "[CF] C", "[CF] S", "[CF] C", "[CF] G"]
    assert asyncio.run(deliver(handler)) == mapping
    assert len(tracker.requests) == 4 + int(refuse)
    complete(handler, "rcsg")
    assert tracker.attempts == [(mapping[k], "Done") for k in "rcsg"]


@pytest.mark.parametrize("refuse", [False, True])
def test_repeated_listing(tmp_path, tracker, refuse):
    nodes = [node("r", "cc"), node("c", "", "r")]
    project = save(tmp_path, *nodes)
    if refuse:
        tracker.child_replies = ["refuse"]
    mapping = sync(project)
    check_mapping(tracker, mapping, nodes)
    assert sync(project) == mapping
    assert tracker.order == ["[CF] R"] + ["[CF] C"] * (1 + int(refuse))
    assert all(req["parentId"] == mapping["r"] for req in tracker.child_requests)


@pytest.mark.parametrize("chain, refuse", [("rpc", False), ("rpc", True), ("rapc", True)])
def test_recorded_parent_wins(tmp_path, tracker, chain, refuse):
    nodes = [node("r", "c" + chain[1]), node("c", "", "p"), node("p", "c", chain[-3])]
    if "a" in chain:
        nodes.append(node("a", "p", "r"))
    project = save(tmp_path, *nodes)
    if "a" in chain:
        data = json.loads(project.tree_path.read_text())
        del data["nodes"]["p"]["parent_id"]
        project.tree_path.write_text(json.dumps(data))
    if refuse:
        tracker.child_replies = ["refuse"]
    mapping = sync(project)
    assert tracker.order == [f"[CF] {k.upper()}" for k in chain + ("c" if refuse else "")]
    assert mapping == dict(zip(chain, tracker.issues))
    check_mapping(tracker, mapping, nodes)
    assert all(req["parentId"] == mapping["p"] for req in tracker.child_requests)
    complete(bus(project), "c")
    assert tracker.attempts == [(mapping["c"], "Done")]


def test_required_ancestor_outside_listing(tmp_path, tracker):
    nodes = [node("r", "c"), node("p", "c", "r"), node("c", "", "p")]
    project = save(tmp_path, *nodes, node("z"))
    check_mapping(tracker, sync(project), nodes)


def reported(caplog, key):
    return any(re.search(rf"\b{key}\b", record.getMessage()) for record in caplog.records)


@pytest.mark.parametrize("extra", ["", "g"])
def test_exhaustion_and_later_recovery(tmp_path, tracker, caplog, extra):
    nodes = [node("r", "cs"), node("s", "", "r"), node("c", extra, "r")]
    if extra:
        nodes.append(node("g", "", "c"))
    project = save(tmp_path, *nodes)
    tracker.child_replies = ["refuse", "refuse"]
    partial = sync(project)
    check_mapping(tracker, partial, nodes[:2])
    assert tracker.order == ["[CF] R", "[CF] C", "[CF] S", "[CF] C"]
    assert all(req["parentId"] == partial["r"] for req in tracker.child_requests)
    for key in "c" + extra:
        assert reported(caplog, key)
    complete(bus(project), "rcs" + extra)
    assert tracker.attempts == [(partial[k], "Done") for k in "rs"]
    recovered = sync(project)
    check_mapping(tracker, recovered, nodes)
    assert partial.items() <= recovered.items()
    assert tracker.order[4:] == ["[CF] C"] + (["[CF] G"] if extra else [])
    assert all(req.get("id") == recovered["c"] for req in tracker.child_requests)


@pytest.mark.parametrize("fault", ["after", "before", "nested", "late", "generic"])
def test_uncertain_write(tmp_path, tracker, fault):
    nodes = [node("r", "cs"), node("c", "", "r"), node("s", "", "r")]
    project = save(tmp_path, *nodes)
    tracker.child_replies = [fault]
    mapping = sync(project)
    check_mapping(tracker, mapping, nodes)
    child = mapping["c"]
    start = tracker.history.index(("create", child))
    events = [op for op, key in tracker.history[start:] if key == child]
    assert events[:2] == ["create", "lookup"]
    retry = fault in ("before", "late")
    assert tracker.order == ["[CF] R", "[CF] C", "[CF] S"] + (["[CF] C"] if retry else [])
    assert all(req.get("id") == child for req in tracker.child_requests)
    assert all(req["parentId"] == mapping["r"] for req in tracker.child_requests)
    if fault == "late":
        assert "lookup" in events[events.index("create", 1) + 1:]


@pytest.mark.parametrize("fault", ["lost", "errors", "team", "title", "parent", "id", "absent"])
def test_unconfirmed_lookup(tmp_path, tracker, caplog, fault):
    project = save(tmp_path, node("r", "cs"), node("c", "", "r"), node("s", "", "r"))
    tracker.child_replies = ["before" if fault == "absent" else "after"]
    tracker.lookup_fault = "lost" if fault == "absent" else fault
    mapping = sync(project)
    assert set(mapping) == {"r", "s"}
    assert reported(caplog, "c")
    assert len(tracker.child_requests) == 1
    key = tracker.child_requests[0].get("id")
    assert (key in tracker.issues) is (fault != "absent")
    assert ("lookup", key) in tracker.history[tracker.history.index(("create", key)) + 1:]


def test_same_title_is_not_identity(tmp_path, tracker):
    sibling = node("s", "", "r")
    sibling.name = "C"
    nodes = [node("r", "sc"), sibling, node("c", "", "r")]
    tracker.child_replies = ["before"]
    mapping = sync(save(tmp_path, *nodes))
    check_mapping(tracker, mapping, nodes)
    assert len(tracker.child_requests) == 2


def test_interrupted_delivery(tmp_path, tracker):
    nodes = [node("r", "c"), node("c", "", "r")]
    project = save(tmp_path, *nodes)
    tracker.child_replies = ["interrupt"]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(deliver(bus(project)))
    original = dict(zip("rc", tracker.issues))
    check_mapping(tracker, original, nodes)
    complete(bus(project), "r")
    assert tracker.attempts == [(original["r"], "Done")]
    handler = bus(project)
    assert asyncio.run(deliver(handler)) == original
    assert asyncio.run(deliver(handler)) == original
    complete(bus(project), "c")
    assert tracker.attempts[-1] == (original["c"], "Done")
    assert len(tracker.requests) == len(tracker.issues) == 2


@pytest.mark.parametrize("clock_jump", [False, True])
def test_overlapping_deliveries(tmp_path, tracker, caplog, monkeypatch, clock_jump):
    project = save(tmp_path, node("r"))
    a, b = bus(project), bus(project)

    async def overlap():
        tracker.race = True
        tracker.started = asyncio.Event()
        tracker.committed = asyncio.Event()
        tracker.release = asyncio.Event()
        # Only seed A's reservation. B must recover it independently.
        with patch("pact.human.linear.uuid4", return_value=UUID(SHARED), create=True):
            tracker.first = asyncio.create_task(deliver(a))
            started = asyncio.create_task(tracker.started.wait())
            await asyncio.wait([started, tracker.first], return_when=asyncio.FIRST_COMPLETED)
        assert tracker.started.is_set(), "first delivery never attempted creation"
        if clock_jump:
            # Simulate a stalled runner while A waits, without sleeping.
            loop = asyncio.get_running_loop()
            now = loop.time
            monkeypatch.setattr(loop, "time", lambda: now() + 11)
        second = asyncio.create_task(deliver(b))
        committed = asyncio.create_task(tracker.committed.wait())
        try:
            await asyncio.wait([committed, second], return_when=asyncio.FIRST_COMPLETED)
            assert tracker.committed.is_set()
            first_result = await tracker.first
        finally:
            tracker.release.set()
        return first_result, await second

    first, second = asyncio.run(overlap())
    assert len(tracker.issues) == 1
    key = next(iter(tracker.issues))
    assert key == SHARED
    assert first == second == {"r": key}
    assert 2 <= len(tracker.requests) <= 3
    assert all(req.get("id") == key for req in tracker.requests)
    first_create = tracker.history.index(("create", key))
    second_create = tracker.history.index(("create", key), first_create + 1)
    assert ("lookup", key) in tracker.history[first_create + 1:second_create]
    last_create = len(tracker.history) - 1 - tracker.history[::-1].index(("create", key))
    assert ("lookup", key) in tracker.history[last_create + 1:]
    assert not reported(caplog, "r")
    complete(a, "r")
    complete(b, "r")
    assert tracker.attempts == [(key, "Done")] * 2


def test_unary_tasks(tmp_path, tracker):
    project = ProjectManager(tmp_path)
    tasks = ["Parse dates", "Export reports"]
    ids = {}
    for task in tasks:
        result = asyncio.run(run_decomposition(MagicMock(), task, build_mode="unary"))
        project.save_tree(result.tree)
        handler = bus(project)
        mapping = asyncio.run(deliver(handler))
        assert set(mapping) == {"root"}
        ids[task] = mapping["root"]
        assert tracker.issues[ids[task]]["description"] == task
        assert tracker.issues[ids[task]]["title"] == "[CF] Main"
        assert asyncio.run(deliver(handler)) == mapping
        complete(bus(project), ["root"])
    assert len(set(ids.values())) == len(tracker.issues) == len(tracker.requests) == 2
    assert tracker.attempts == [(ids[task], "Done") for task in tasks]


def test_generated_empty_root(tmp_path, tracker):
    agent = MagicMock()
    response = SimpleNamespace(
        components=[{"id": "", "name": "Main"}], is_trivial=True, decisions=[],
    )
    agent.assess = AsyncMock(return_value=(response, 0, 0))
    result = asyncio.run(run_decomposition(agent, "Parse dates"))
    project = ProjectManager(tmp_path)
    project.save_tree(result.tree)
    mapping = sync(project)
    assert set(mapping) == {""}
    assert sync(project) == mapping
    assert list(tracker.issues) == [mapping[""]]
    assert len(tracker.requests) == 1


@pytest.mark.parametrize("change", ["team", "project", "name", "description"])
def test_identity_scope(tmp_path, tracker, change):
    root = node("r")
    project = save(tmp_path, root)
    first = sync(project)
    if change in ("name", "description"):
        setattr(root, change, "Revised")
    path = tmp_path / "other" if change == "project" else tmp_path
    project = save(path, root)
    team = "U" if change == "team" else "T"
    second = sync(project, team)
    assert first["r"] != second["r"]
    assert tracker.issues[second["r"]]["team"] == {"id": team}
    assert sync(project, team) == second
    assert len(tracker.issues) == 2


def test_task_change_with_identical_tree(tmp_path, tracker):
    project = save(tmp_path, node("r"))
    project.task_path.write_text("Parse dates")
    first = sync(project)
    assert sync(project) == first
    project.task_path.write_text("Export reports")
    second = sync(project)
    assert first["r"] != second["r"]
    assert sync(project) == second
    project.task_path.write_text("Parse dates")
    assert sync(project) == first
    assert len(tracker.requests) == len(tracker.issues) == 2


@pytest.mark.parametrize("audit_dir", ["", "audit"])
def test_task_owner_with_identical_saved_tree(tmp_path, tracker, audit_dir):
    code = tmp_path / "code"
    code.mkdir()
    project = ProjectManager(code, audit_dir=tmp_path / audit_dir if audit_dir else None)
    config = ProjectConfig(
        linear_api_key="fake", linear_team_id="T",
        audit_dir=str(project.audit_root) if audit_dir else "",
    )
    mappings = []
    for task in ("Parse dates", "Export reports"):
        project.task_path.write_text(task)
        project.save_tree(DecompositionTree(root_id="r", nodes={"r": node("r")}))
        mappings.append(sync(project))
    assert mappings[0]["r"] != mappings[1]["r"]
    assert asyncio.run(deliver(EventBus(code, GlobalConfig(), config))) == mappings[1]
    complete(EventBus(code, GlobalConfig(), config), "r")
    assert tracker.attempts == [(mappings[1]["r"], "Done")]
    assert len(tracker.requests) == len(tracker.issues) == 2


@pytest.mark.parametrize("audit_dir", ["../audit", "audit"])
def test_fresh_audit_handlers(tmp_path, tracker, monkeypatch, audit_dir):
    monkeypatch.chdir(tmp_path)
    code = tmp_path / "code"
    code.mkdir()
    project = ProjectManager(code, audit_dir=tmp_path / "audit")
    config = ProjectConfig(linear_api_key="fake", linear_team_id="T", audit_dir=audit_dir)
    ids = []
    for task in ("Parse dates", "Export reports"):
        project.task_path.write_text(task)
        project.save_tree(DecompositionTree(root_id="r", nodes={"r": node("r")}))
        mapping = asyncio.run(deliver(EventBus(code, GlobalConfig(), config)))
        assert set(mapping) == {"r"}
        ids.append(mapping["r"])
        complete(EventBus(code, GlobalConfig(), config), "r")
    assert len(set(ids)) == len(tracker.requests) == 2
    assert tracker.attempts == [(key, "Done") for key in ids]


def test_projects_sharing_linked_audit_tree(tmp_path, tracker):
    audit = tmp_path / "Shared Audit"
    save(audit, node("r"))
    link = tmp_path / "link"
    link.symlink_to(audit, target_is_directory=True)
    config = ProjectConfig(linear_api_key="fake", linear_team_id="T", audit_dir=str(link))
    ids = []
    for name in ("first", "second"):
        code = tmp_path / name
        save(code, node("r", "s"), node("s", parent="r"))
        project = ProjectManager(code, audit_dir=audit)
        project.task_path.write_text("Parse dates")
        mapping = sync(project)
        ids.append(mapping["r"])
        (audit / "task.md").write_text(name)
        assert asyncio.run(deliver(EventBus(code, GlobalConfig(), config))) == mapping
        complete(EventBus(code, GlobalConfig(), config), "r")
    assert len(set(ids)) == len(tracker.requests) == 2
    assert tracker.attempts == [(key, "Done") for key in ids]
    assert not (audit / ".pact-linear").exists()


def test_copied_project_does_not_adopt_original_ledger(tmp_path, tracker):
    project = save(tmp_path / "original", node("r"))
    original = sync(project)
    copy = ProjectManager(shutil.copytree(project.project_dir, tmp_path / "copy"))
    complete(bus(copy), "r")
    assert tracker.attempts == []
    copied = sync(copy)
    assert copied["r"] != original["r"]
    alias = tmp_path / "alias"
    alias.symlink_to(copy.project_dir, target_is_directory=True)
    config = ProjectConfig(linear_api_key="fake", linear_team_id="T")
    assert asyncio.run(deliver(EventBus(alias, GlobalConfig(), config))) == copied
    complete(bus(copy), "r")
    complete(bus(project), "r")
    assert tracker.attempts == [(copied["r"], "Done"), (original["r"], "Done")]
    assert len(tracker.requests) == 2


@pytest.mark.parametrize("legacy", [True, False])
def test_pact_directory_as_legacy_layout_or_code_root(tmp_path, tracker, legacy):
    saved = save(tmp_path / ".pact", node("r"))
    code = tmp_path if legacy else saved.project_dir
    project = ProjectManager(code)
    ids = []
    for task in ("Parse dates", "Export reports"):
        project.task_path.write_text(task)
        mapping = sync(saved)
        ids.append(mapping["r"])
        assert asyncio.run(deliver(bus(project))) == mapping
        complete(bus(project), "r")
    assert len(set(ids)) == len(tracker.requests) == 2
    assert tracker.attempts == [(key, "Done") for key in ids]


@pytest.mark.parametrize("link", ["tree", "directory"])
def test_linked_tree_keeps_project_identity(tmp_path, tracker, link):
    shared = save(tmp_path / "shared", node("r"))
    ids = []
    for name in ("first", "second"):
        project = ProjectManager(tmp_path / name)
        project.project_dir.mkdir()
        if link == "tree":
            project.tree_path.parent.mkdir()
            project.tree_path.symlink_to(shared.tree_path)
        else:
            project.tree_path.parent.symlink_to(shared.tree_path.parent)
        for task in ("Parse dates", "Export reports"):
            project.task_path.write_text(task)
            mapping = asyncio.run(deliver(bus(project)))
            ids.append(mapping["r"])
            assert sync(project) == mapping
            complete(bus(project), ["r"])
    assert len(set(ids)) == len(tracker.requests) == 4
    assert tracker.attempts == [(key, "Done") for key in ids]


def test_progress_preserves_identity(tmp_path, tracker):
    root = node("r")
    project = save(tmp_path, root)
    original = sync(project)
    root.implementation_status = "tested"
    root.test_results = TestResults(total=1, passed=1)
    save(tmp_path, root)
    assert sync(project) == original
    complete(bus(project), "r", kind="component_failed")
    assert tracker.attempts == [(original["r"], "In Progress")]
    assert len(tracker.requests) == 1


@pytest.mark.parametrize("reply", [
    "lost",
    None,
    {"data": None},
    {"data": {"issueUpdate": None}},
    {"data": {"issueUpdate": {}}},
    {"errors": [{"message": "Rejected"}]},
    {"data": {"issueUpdate": {"success": False}}},
    {"data": {"issueUpdate": {"success": None}}},
    {"data": {"issueUpdate": {"success": 1}}},
    {"data": {"issueUpdate": {"success": "true"}}},
    SUCCESS,
], ids=[
    "lost", "null", "null-data", "null-update", "missing", "errors",
    "false", "null-success", "integer", "string", "true",
])
def test_status_requires_boolean_success(tracker, reply):
    tracker.status_reply = reply
    result = asyncio.run(LinearClient("fake").update_issue_status("C", "Done"))
    assert tracker.attempts == [("C", "Done")]
    assert result is (reply is SUCCESS)
    assert tracker.accepted == (tracker.attempts if reply is SUCCESS else [])


def test_component_keys_preserved(tmp_path, tracker):
    root = node("r")
    root.children = ["c", " c ", "C"]
    nodes = [root] + [node(key, "", "r") for key in root.children]
    project = save(tmp_path, *nodes)
    mapping = sync(project)
    check_mapping(tracker, mapping, nodes)
    assert sync(project) == mapping
    assert len(tracker.requests) == 4


def test_reserved_absence_after_failed_lookup(tmp_path, tracker):
    nodes = [node("r", "c"), node("c", "", "r")]
    project = save(tmp_path, *nodes)
    tracker.child_replies = ["before"]
    tracker.lookup_fault = "errors"
    assert set(sync(project)) == {"r"}
    tracker.lookup_fault = None
    mapping = sync(project)
    check_mapping(tracker, mapping, nodes)
    assert [req["id"] for req in tracker.child_requests] == [mapping["c"]] * 2


@pytest.mark.parametrize("leaf_id", ["", "s"], ids=["empty", "ordinary"])
def test_saved_default_parents(tmp_path, tracker, leaf_id):
    root = node("r", [leaf_id, "c"])
    leaf = DecompositionNode(component_id=leaf_id, name="Leaf", description="Leaf")
    child = DecompositionNode(component_id="c", name="C", description="Child")
    project = save(tmp_path, root, leaf, child)
    mapping = sync(project)
    assert set(mapping) == {"r", leaf_id, "c"}
    assert tracker.issues[mapping["r"]]["parent"] is None
    for key in (leaf_id, "c"):
        assert tracker.issues[mapping[key]]["parent"] == {"id": mapping["r"]}
    assert sync(project) == mapping
    assert tracker.order == ["[CF] R", "[CF] Leaf", "[CF] C"]
    complete(bus(project), [leaf_id, "c"])
    assert tracker.attempts == [(mapping[key], "Done") for key in (leaf_id, "c")]


@pytest.mark.parametrize("root_id", ["r", ""])
def test_nested_default_parents(tmp_path, tracker, root_id):
    middle = "" if root_id else "p"
    nodes = [node(root_id, [middle]), node(middle, "c"), node("c")]
    project = ProjectManager(tmp_path)
    project.save_tree(DecompositionTree(
        root_id=root_id, nodes={item.component_id: item for item in nodes},
    ))
    mapping = sync(project)
    assert set(mapping) == {root_id, middle, "c"}
    assert tracker.issues[mapping[middle]]["parent"] == {"id": mapping[root_id]}
    assert tracker.issues[mapping["c"]]["parent"] == {"id": mapping[middle]}
    assert sync(project) == mapping
    assert len(tracker.requests) == 3


def test_disconnected_empty_id_is_not_a_default_parent(tmp_path, tracker):
    project = save(
        tmp_path, node("r", "a"), node("a", "b"), node("b", "p"),
        node("p", "c"), node("", "c"), node("c"),
    )
    mapping = sync(project)
    assert set(mapping) == set("rabpc")
    assert tracker.issues[mapping["c"]]["parent"] == {"id": mapping["p"]}


def test_empty_parent_also_lists_child(tmp_path, tracker):
    project = save(tmp_path, node("r", ["c", ""]), node("", "c", "r"), node("c", parent=""))
    mapping = sync(project)
    assert set(mapping) == {"r", "", "c"}
    assert tracker.issues[mapping[""]]["parent"] == {"id": mapping["r"]}
    assert tracker.issues[mapping["c"]]["parent"] == {"id": mapping[""]}


@pytest.mark.parametrize("disconnected", [False, True])
def test_connected_listing(tmp_path, tracker, disconnected):
    nodes = [node("r", "c"), node("c")]
    if disconnected:
        nodes.insert(0, node("z", "c"))
    project = save(tmp_path, *nodes)
    data = json.loads(project.tree_path.read_text())
    del data["nodes"]["c"]["parent_id"]
    project.tree_path.write_text(json.dumps(data))
    mapping = sync(project)
    assert set(mapping) == {"r", "c"}
    assert tracker.issues[mapping["c"]]["parent"] == {"id": mapping["r"]}


def test_force_new_preserves_issues(tmp_path, tracker):
    project = save(tmp_path, node("r"))
    original = sync(project)
    assert sync(project) == original
    project.clear_state()
    assert sync(project) == original
    assert len(tracker.requests) == 1


def test_late_unary_completion(tmp_path, tracker):
    project = ProjectManager(tmp_path)
    handlers = []
    for task in ("Parse dates", "Export reports"):
        result = asyncio.run(run_decomposition(MagicMock(), task, build_mode="unary"))
        project.save_tree(result.tree)
        handler = bus(project)
        handlers.append(handler)
        asyncio.run(deliver(handler))
    first, second = tracker.issues
    complete(handlers[0], ["root"])
    complete(handlers[1], ["root"])
    complete(bus(project), ["root"])
    assert tracker.attempts == [(key, "Done") for key in (first, second, second)]


@pytest.mark.parametrize("rewrite", [False, True])
def test_mapping_reload_keeps_git_commit(tmp_path, tracker, rewrite):
    project = save(tmp_path, node("r"))
    original = sync(project)
    handler = bus(project)
    handler._git_auto_commit = True
    handler.git = MagicMock(commit=AsyncMock())
    if rewrite:
        project.tree_path.write_text("{")
    complete(handler, "r")
    handler.git.commit.assert_awaited_once()
    assert tracker.attempts == ([] if rewrite else [(original["r"], "Done")])


def test_refusal_warning(tmp_path, tracker, caplog):
    project = save(tmp_path, node("r", "c"), node("c", "", "r"))
    tracker.child_replies = ["refuse", "refuse"]
    assert set(sync(project)) == {"r"}
    assert any("'c'" in r.getMessage() and "Try again" in r.getMessage() for r in caplog.records)
    caplog.clear()
    assert set(sync(project)) == {"r", "c"}
    assert not reported(caplog, "c")


def test_sanitized_refusal(tmp_path, tracker, caplog):
    project = save(tmp_path, node("r", "c"), node("c", "", "r"))
    tracker.child_replies = ["denied", "denied"]
    assert set(sync(project)) == {"r"}
    assert "Access denied" in caplog.text
    assert "sample-secret" not in caplog.text
