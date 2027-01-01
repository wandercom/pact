"""Linear integration — issue creation and tracking.

Maps decomposition tree to parent/child Linear issues.
Updates issue status as components progress.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
from collections import deque
from contextlib import closing
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


class LinearClient:
    """Minimal Linear API client for issue management."""

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key or os.environ.get("LINEAR_API_KEY", "")
        self._base_url = "https://api.linear.app/graphql"

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    async def create_issue(
        self,
        title: str,
        description: str = "",
        team_id: str = "",
        parent_id: str = "",
        labels: list[str] | None = None,
        issue_id: str = "",
    ) -> dict:
        """Create a Linear issue. Returns {id, identifier, url}."""
        if not self.configured:
            logger.warning("Linear not configured — skipping issue creation")
            return {"id": "", "identifier": "", "url": ""}

        try:
            import httpx
        except ImportError:
            logger.warning("httpx not installed — skipping Linear integration")
            return {"id": "", "identifier": "", "url": ""}

        mutation = """
        mutation CreateIssue($input: IssueCreateInput!) {
            issueCreate(input: $input) {
                success
                issue {
                    id
                    identifier
                    url
                }
            }
        }
        """

        variables: dict = {
            "input": {
                "title": title,
                "description": description,
            }
        }
        # Linear IssueCreateInput.id is a client-supplied UUID. Keep it in
        # the typed input so GraphQL rejects an unsupported field before execution.
        if issue_id:
            variables["input"]["id"] = issue_id
        if team_id:
            variables["input"]["teamId"] = team_id
        if parent_id:
            variables["input"]["parentId"] = parent_id

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                self._base_url,
                json={"query": mutation, "variables": variables},
                headers={
                    "Authorization": self._api_key,
                    "Content-Type": "application/json",
                },
            )
            data = resp.json()

        payload = ((data or {}).get("data") or {}).get("issueCreate") or {}
        result = payload.get("issue") or {}
        if issue_id and (not result.get("id") or payload.get("success") is False):
            errors = (data or {}).get("errors") or []
            # A resolver can fail after committing, even at the mutation root.
            refused = payload.get("success") is False or bool(errors)
            for error in errors:
                if len(error.get("path") or []) > 1 or error.get("message") != "Try again":
                    refused = False
            return {"id": "", "errors": errors, "refused": refused}
        return {
            "id": result.get("id", ""),
            "identifier": result.get("identifier", ""),
            "url": result.get("url", ""),
        }

    async def lookup_issue(self, issue_id: str) -> dict | None:
        """Only an error-free empty collection confirms absence."""
        import httpx

        query = """
        query LookupIssue($filter: IssueFilter!) {
            issues(filter: $filter, includeArchived: true) {
                nodes {
                    id
                    title
                    team { id }
                    parent { id }
                }
            }
        }
        """
        variables = {"filter": {"id": {"eq": issue_id}}}
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                self._base_url,
                json={"query": query, "variables": variables},
                headers={
                    "Authorization": self._api_key,
                    "Content-Type": "application/json",
                },
            )
            data = resp.json()
        if data.get("errors"):
            raise ValueError("Linear issue lookup failed")
        nodes = data["data"]["issues"]["nodes"]
        if nodes == []:
            return None
        if not isinstance(nodes, list) or len(nodes) != 1 or not isinstance(nodes[0], dict):
            raise ValueError("Invalid Linear issue lookup")
        return nodes[0]

    async def get_issue(self, issue_id: str) -> dict:
        """Get a Linear issue by ID. Returns {id, title, description, state, comments}."""
        if not self.configured:
            return {}

        try:
            import httpx
        except ImportError:
            return {}

        query = """
        query GetIssue($id: String!) {
            issue(id: $id) {
                id
                title
                description
                state { name }
                comments {
                    nodes {
                        body
                        createdAt
                        user { name }
                    }
                }
            }
        }
        """

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._base_url,
                    json={"query": query, "variables": {"id": issue_id}},
                    headers={
                        "Authorization": self._api_key,
                        "Content-Type": "application/json",
                    },
                )
                data = resp.json()
        except Exception:
            logger.debug("Failed to get Linear issue %s", issue_id)
            return {}

        issue = (data or {}).get("data") or {}
        issue = issue.get("issue")
        if not issue:
            return {}

        comments_raw = issue.get("comments", {}).get("nodes", [])
        comments = [
            {
                "body": c.get("body", ""),
                "createdAt": c.get("createdAt", ""),
                "userName": (c.get("user") or {}).get("name", ""),
            }
            for c in comments_raw
        ]

        return {
            "id": issue.get("id", ""),
            "title": issue.get("title", ""),
            "description": issue.get("description", ""),
            "state": (issue.get("state") or {}).get("name", ""),
            "comments": comments,
        }

    async def get_issue_comments(
        self, issue_id: str, since: str = "",
    ) -> list[dict]:
        """Get comments on a Linear issue, optionally filtered by timestamp."""
        if not self.configured:
            return []

        try:
            import httpx
        except ImportError:
            return []

        query = """
        query GetComments($id: String!) {
            issue(id: $id) {
                comments {
                    nodes {
                        body
                        createdAt
                        user { name }
                    }
                }
            }
        }
        """

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._base_url,
                    json={"query": query, "variables": {"id": issue_id}},
                    headers={
                        "Authorization": self._api_key,
                        "Content-Type": "application/json",
                    },
                )
                data = resp.json()
        except Exception:
            logger.debug("Failed to get comments for %s", issue_id)
            return []

        nodes = (
            ((data or {}).get("data") or {})
            .get("issue") or {}
        ).get("comments", {}).get("nodes", [])

        comments = [
            {
                "body": c.get("body", ""),
                "createdAt": c.get("createdAt", ""),
                "userName": (c.get("user") or {}).get("name", ""),
            }
            for c in nodes
        ]

        if since:
            comments = [c for c in comments if c["createdAt"] > since]

        return comments

    async def add_comment(self, issue_id: str, body: str) -> bool:
        """Post a markdown comment on a Linear issue."""
        if not self.configured:
            return False

        try:
            import httpx
        except ImportError:
            return False

        mutation = """
        mutation AddComment($input: CommentCreateInput!) {
            commentCreate(input: $input) {
                success
            }
        }
        """

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._base_url,
                    json={
                        "query": mutation,
                        "variables": {
                            "input": {
                                "issueId": issue_id,
                                "body": body,
                            },
                        },
                    },
                    headers={
                        "Authorization": self._api_key,
                        "Content-Type": "application/json",
                    },
                )
                data = resp.json()
        except Exception:
            logger.debug("Failed to add comment to %s", issue_id)
            return False

        return data.get("data", {}).get("commentCreate", {}).get("success", False)

    async def search_issues(
        self, query: str, team_id: str = "", limit: int = 5,
    ) -> list[dict]:
        """Search Linear issues. Returns [{id, identifier, title, description, state}]."""
        if not self.configured:
            return []

        try:
            import httpx
        except ImportError:
            return []

        gql = """
        query SearchIssues($query: String!, $first: Int) {
            issueSearch(query: $query, first: $first) {
                nodes {
                    id
                    identifier
                    title
                    description
                    state { name }
                }
            }
        }
        """

        search_query = query
        if team_id:
            search_query = f"team:{team_id} {query}"

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._base_url,
                    json={
                        "query": gql,
                        "variables": {"query": search_query, "first": limit},
                    },
                    headers={
                        "Authorization": self._api_key,
                        "Content-Type": "application/json",
                    },
                )
                data = resp.json()
        except Exception:
            logger.debug("Failed to search Linear issues")
            return []

        nodes = data.get("data", {}).get("issueSearch", {}).get("nodes", [])
        return [
            {
                "id": n.get("id", ""),
                "identifier": n.get("identifier", ""),
                "title": n.get("title", ""),
                "description": n.get("description", ""),
                "state": (n.get("state") or {}).get("name", ""),
            }
            for n in nodes
        ]

    async def update_issue_status(
        self,
        issue_id: str,
        status: str,
    ) -> bool:
        """Update a Linear issue's status. Returns success."""
        if not self.configured:
            return False

        try:
            import httpx
        except ImportError:
            return False

        mutation = """
        mutation UpdateIssue($id: String!, $input: IssueUpdateInput!) {
            issueUpdate(id: $id, input: $input) {
                success
            }
        }
        """

        # Note: status must be a state ID in Linear's API
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._base_url,
                    json={
                        "query": mutation,
                        "variables": {
                            "id": issue_id,
                            "input": {"stateId": status},
                        },
                    },
                    headers={
                        "Authorization": self._api_key,
                        "Content-Type": "application/json",
                    },
                )
                data = resp.json()
            return data["data"]["issueUpdate"]["success"] is True
        except Exception:
            logger.debug("Failed to update Linear issue %s", issue_id)
            return False


def _issue_plan(
    tree_path: Path, team_id: str, *, project_dir: Path | None = None,
) -> tuple[Path, dict]:
    """Resolve listing edges before following any recorded parent chains."""
    tree = json.loads(tree_path.read_text())
    nodes = tree["nodes"]
    root = tree["root_id"]
    listed_by = {}
    empty_id_children = set()
    connected = deque([root])
    visited = set()
    while connected:
        node_id = connected.popleft()
        if node_id in visited:
            continue
        visited.add(node_id)
        node = nodes.get(node_id, {})
        if node_id == "":
            empty_id_children = set(node.get("children", []))
        for child in node.get("children", []):
            listed_by.setdefault(child, node_id)
            connected.append(child)
        # Required ancestors may themselves list children outside the root walk.
        parent = node.get("parent_id")
        if node_id != root and parent and parent in nodes:
            connected.append(parent)

    plan = {}
    queue = deque([root])
    while queue:
        key = queue.popleft()
        if key in plan:
            continue
        node = nodes.get(key)
        if node is None:
            plan[key] = None
            continue
        parent = None
        if key != root:
            parent = node.get("parent_id")
            # save_tree writes "" for an omitted parent. Only treat it as an
            # ID when a reachable node with that ID actually lists this child.
            if parent is None or (parent == "" and key not in empty_id_children):
                parent = listed_by.get(key)
            if parent is None:
                plan[key] = None
                continue
            queue.append(parent)
        plan[key] = (parent, f"[CF] {node.get('name', key)}", node.get("description", ""))
        queue.extend(node.get("children", []))

    # An audit tree may be shared. Only infer the owner for local layouts,
    # stripping the layout before resolving any linked tree or directory.
    if project_dir is None:
        project_dir = tree_path.parent
        if project_dir.name == "decomposition":
            project_dir = project_dir.parent
        if project_dir.name == ".pact" and not (project_dir / "task.md").exists():
            project_dir = project_dir.parent
    project = project_dir.resolve()
    task_path = project / "task.md"
    task = task_path.read_text() if task_path.exists() else ""
    # A copied checkout can contain another project's ledger. Scope it to
    # the resolved owner, team, task and issue content, never progress or results.
    content = json.dumps([str(project), team_id, task, plan], sort_keys=True)
    digest = hashlib.sha256(content.encode()).hexdigest()
    return project / ".pact-linear" / f"{digest}.sqlite3", plan


def _confirmed(db: sqlite3.Connection) -> dict[str, str]:
    return dict(db.execute("SELECT component, issue FROM issues WHERE issue IS NOT NULL"))


def load_linear_issue_map(
    tree_path: Path, team_id: str, *, project_dir: Path | None = None,
) -> dict[str, str]:
    path, _ = _issue_plan(tree_path, team_id, project_dir=project_dir)
    return load_linear_ledger(path)


def load_linear_ledger(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as db:
        return _confirmed(db)


async def _attempt_issue(
    client: LinearClient,
    identity: str,
    team_id: str,
    title: str,
    description: str,
    parent_id: str,
    pending: bool,
    last: bool,
    reasons: list[str],
) -> tuple[str, bool]:
    """Return a confirmed ID and whether another create is safe."""
    async def reconcile() -> tuple[str, bool]:
        try:
            issue = await client.lookup_issue(identity)
            if issue is None:
                return "", True
            parent = issue["parent"]
            if (
                issue["id"] == identity
                and issue["team"]["id"] == team_id
                and issue["title"] == title
                and (parent["id"] if parent is not None else "") == parent_id
            ):
                return identity, False
        except Exception:
            logger.debug("Could not reconcile Linear issue %s", identity)
        return "", False

    if pending:
        found, absent = await reconcile()
        if not absent:
            return found, False

    try:
        result = await client.create_issue(
            title=title, description=description, team_id=team_id,
            parent_id=parent_id, issue_id=identity,
        )
        issue_id = result.get("id")
        if isinstance(issue_id, str) and issue_id.strip():
            return issue_id, False
        for error in result.get("errors") or []:
            # Keep a short diagnostic without headers, tokens or stack traces.
            message = str(error.get("message") or "").partition("\n")[0]
            message = re.split(
                r"(?i)\b(?:authorization|bearer|api[_ -]?key|token|password|lin_api_\w+)",
                message,
            )[0]
            message = "".join(c for c in message if c.isprintable()).strip()
            if message:
                reasons.append(message[:160])
        if result.get("refused") and not last:
            return "", True
    except Exception:
        logger.debug("Lost create reply for Linear issue %s", identity)
    return await reconcile()


async def sync_tree_to_linear(
    client: LinearClient,
    tree_path: Path,
    team_id: str,
    *,
    project_dir: Path | None = None,
) -> dict[str, str]:
    """Reserve IDs before sending creates and checkpoint each confirmation.

    For a separate audit tree, pass the code project's directory as project_dir.
    """
    if not client.configured:
        return {}

    path, plan = _issue_plan(tree_path, team_id, project_dir=project_dir)
    return await sync_linear_plan(client, path, plan, team_id)


async def sync_linear_plan(
    client: LinearClient, path: Path, plan: dict, team_id: str,
) -> dict[str, str]:
    reasons: dict[str, list[str]] = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    # GitManager stages the entire project. Reservations belong to this checkout.
    try:
        with (path.parent / ".gitignore").open("x") as ignore:
            ignore.write("*\n")
    except FileExistsError:
        pass
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS issues ("
            "component TEXT PRIMARY KEY, identity TEXT NOT NULL, issue TEXT)"
        )
        confirmed = _confirmed(db)
        ready = deque()
        retries = deque()
        waiting: dict[str, list[str]] = {}
        for key, spec in plan.items():
            if spec is None or key in confirmed:
                continue
            parent = spec[0]
            if parent is None or parent in confirmed:
                ready.append(key)
            else:
                waiting.setdefault(parent, []).append(key)

        while ready or retries:
            retry = not ready
            key = retries.popleft() if retry else ready.popleft()
            parent, title, description = plan[key]
            parent_id = confirmed[parent] if parent is not None else ""
            # Serialize only reservation, never the network round trip.
            with db:
                inserted = db.execute(
                    "INSERT OR IGNORE INTO issues(component, identity) VALUES (?, ?)",
                    (key, str(uuid4())),
                ).rowcount
                identity, issue_id = db.execute(
                    "SELECT identity, issue FROM issues WHERE component = ?", (key,),
                ).fetchone()
            if issue_id is None:
                issue_id, safe = await _attempt_issue(
                    client, identity, team_id, title, description, parent_id,
                    pending=not inserted and not retry, last=retry,
                    reasons=reasons.setdefault(key, []),
                )
                if not issue_id and safe and not retry:
                    retries.append(key)
                    continue
                if not issue_id:
                    continue
                with db:
                    db.execute(
                        "UPDATE issues SET issue = ? WHERE component = ?",
                        (issue_id, key),
                    )
            confirmed[key] = issue_id
            ready.extend(waiting.pop(key, []))

        confirmed = _confirmed(db)
        for key in plan.keys() - confirmed.keys():
            detail = ", ".join(dict.fromkeys(reasons.get(key, [])))
            logger.warning(
                "Unresolved Linear issue for component %r%s", key, f": {detail}" if detail else "",
            )
        return confirmed
