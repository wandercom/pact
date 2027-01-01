"""Linear integration — issue creation and tracking.

Maps decomposition tree to parent/child Linear issues.
Updates issue status as components progress.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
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

        creation = ((data or {}).get("data") or {}).get("issueCreate") or {}
        result = creation.get("issue") or {}
        # A field error can hide the ID of an already committed mutation.
        errors = (data or {}).get("errors") or []
        refused = creation.get("success") is False or (
            errors and not creation and all(
                not error.get("path") or ("data" not in data and error["path"] == ["issueCreate"])
                for error in errors
            )
        )
        if not result.get("id") and not refused:
            raise ValueError("Issue creation returned no confirmation")
        return {
            "id": result.get("id", ""),
            "identifier": result.get("identifier", ""),
            "url": result.get("url", ""),
        }

    async def find_issue_id(
        self, title: str, parent_id: str, team_id: str, issue_id: str,
    ) -> str:
        """Return the matching ID or an empty string on confirmed absence."""
        if not self.configured:
            raise ValueError("Issue lookup requires a configured client")

        import httpx

        query = """
        query FindIssue($filter: IssueFilter!) {
            issues(filter: $filter, first: 1) {
                nodes { id }
            }
        }
        """
        filters: dict = {
            "id": {"eq": issue_id},
            "title": {"eq": title},
            "parent": {"id": {"eq": parent_id}} if parent_id else {"null": True},
        }
        if team_id:
            filters["team"] = {"id": {"eq": team_id}}

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                self._base_url,
                json={"query": query, "variables": {"filter": filters}},
                headers={
                    "Authorization": self._api_key,
                    "Content-Type": "application/json",
                },
            )
            data = resp.json()

        if data.get("errors"):
            raise ValueError("Issue lookup failed")
        matches = data["data"]["issues"]["nodes"]
        if matches == []:
            return ""
        issue_id = matches[0]["id"]
        if not issue_id:
            raise ValueError("Issue lookup returned an empty ID")
        return issue_id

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
            update = (data.get("data") or {}).get("issueUpdate") or {}
            return update.get("success") is True
        except Exception:
            logger.debug("Failed to update issue %s", issue_id)
            return False


async def sync_tree_to_linear(
    client: LinearClient,
    tree_path: Path,
    team_id: str,
) -> dict[str, str]:
    """Create Linear issues mirroring the decomposition tree.

    Returns:
        Dict of component_id -> linear_issue_id.
    """
    if not client.configured:
        return {}

    tree_data = json.loads(tree_path.read_text())
    nodes = tree_data.get("nodes", {})
    issue_map: dict[str, str] = {}

    root_id = tree_data.get("root_id", "")
    if not root_id:
        return {}

    # Discover reachable nodes independently of creation. A cross-edge can
    # precede the edge from the recorded parent, or be the only path in.
    listed_parents: dict[str, str] = {}
    discovered_from = {root_id: ""}
    pending = [root_id]
    while pending:
        node_id = pending.pop()
        for child_id in nodes.get(node_id, {}).get("children", []):
            listed_parents.setdefault(child_id, node_id)
            # Follow recorded ancestors even when a child list omits them.
            while child_id not in discovered_from:
                discovered_from[child_id] = node_id
                pending.append(child_id)
                parent = nodes.get(child_id, {}).get("parent_id")
                if not parent:
                    break
                child_id = parent

    # An ancestor discovered through a cross-edge may be listed later.
    children: dict[str, list[str]] = {}
    for child_id, origin in discovered_from.items():
        if child_id == root_id:
            continue
        parent = nodes.get(child_id, {}).get("parent_id") or listed_parents.get(child_id, origin)
        children.setdefault(parent, []).append(child_id)

    # Commit the proposed issue UUID before sending the mutation. A new
    # caller can then reconcile an interrupted write under the same parent.
    journal = tree_path.with_suffix(".issues.sqlite3")
    with closing(sqlite3.connect(journal)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS issues ("
            "scope TEXT PRIMARY KEY, proposed TEXT NOT NULL, confirmed TEXT)"
        )

    uncertain: set[str] = set()

    async def create(
        node_id: str, parent_issue_id: str, proposed: str, reconcile: bool,
    ) -> str | None:
        """Return an ID, an empty string for refusal, or None if uncertain."""
        node = nodes[node_id]
        title = f"[CF] {node.get('name', node_id)}"

        async def lookup() -> str | None:
            uncertain.add(node_id)
            try:
                return await client.find_issue_id(title, parent_issue_id, team_id, proposed)
            except Exception:
                logger.warning("Could not verify issue for component %s", node_id)
                return None

        if reconcile:
            recovered = await lookup()
            if recovered != "":
                return recovered

        try:
            result = await client.create_issue(
                title=title,
                description=node.get("description", ""),
                team_id=team_id,
                parent_id=parent_issue_id,
                issue_id=proposed,
            )
            if result and result.get("id"):
                return result["id"]
            if node_id not in uncertain and result and ("id" in result or result.get("errors")):
                return ""
        except Exception:
            logger.debug("Lost creation response for %s", node_id)

        # A retry refusal may mean that the first attempt just committed.
        return await lookup()

    # Defer refusals until all other ready nodes have had their first try.
    # A recovered parent unlocks fresh children with their own retry budget.
    retries: dict[str, str] = {}
    ready = [(root_id, "", False)]
    while ready or retries:
        if not ready:
            ready = [(child, parent, True) for child, parent in reversed(retries.items())]
            retries.clear()
        node_id, parent_issue_id, retry = ready.pop()
        if node_id not in nodes:
            continue
        scope = json.dumps([team_id, root_id, node_id, parent_issue_id])
        with closing(sqlite3.connect(journal)) as db, db:
            inserted = db.execute(
                "INSERT OR IGNORE INTO issues (scope, proposed) VALUES (?, ?)",
                (scope, str(uuid4())),
            ).rowcount
            proposed, confirmed = db.execute(
                "SELECT proposed, confirmed FROM issues WHERE scope = ?", (scope,),
            ).fetchone()
        issue_id = confirmed or await create(
            node_id, parent_issue_id, proposed, reconcile=not inserted and not retry,
        )
        if issue_id and not confirmed:
            with closing(sqlite3.connect(journal)) as db, db:
                db.execute(
                    "UPDATE issues SET confirmed = ? WHERE scope = ? AND confirmed IS NULL",
                    (issue_id, scope),
                )
        if issue_id:
            issue_map[node_id] = issue_id
            for child_id in reversed(children.get(node_id, [])):
                ready.append((child_id, issue_id, False))
        elif issue_id == "" and not retry:
            retries[node_id] = parent_issue_id

    for node_id in discovered_from:
        if node_id not in issue_map:
            logger.warning("Missing issue for component %s", node_id)
    return issue_map
