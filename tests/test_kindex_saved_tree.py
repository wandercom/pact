"""Tests for publishing saved and nested decomposition trees to Kindex."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from pact import kindex_integration as ki
from pact.project import ProjectManager
from pact.schemas import DecompositionNode, DecompositionTree
from tests.test_project import tmp_project as tmp_project
from tests.test_wavefront import _make_tree


@pytest.fixture
def mock_store(monkeypatch):
    store = MagicMock()
    store.add_node.return_value = "node-123"
    monkeypatch.setattr(ki, "_store", store)
    monkeypatch.setattr(ki, "_checked", True)
    return store


def _writes(mock_store):
    nodes = (call.kwargs for call in mock_store.add_node.call_args_list)
    return sorted(
        (node["title"], node["content"], node["node_type"], node["domains"])
        for node in nodes
    )


def _titles(mock_store):
    return sorted(call.kwargs["title"] for call in mock_store.add_node.call_args_list)


class TestPublishSavedTree:
    def test_publishes_project_tree_file(self, tmp_project: ProjectManager, mock_store):
        tree = DecompositionTree(
            root_id="harbor",
            nodes={
                "harbor": DecompositionNode(
                    component_id="harbor", name="Harbor", description="Routes parcels",
                ),
            },
        )
        tmp_project.save_tree(tree)
        tree_json = tmp_project.tree_path.read_text(encoding="utf-8")

        count = ki.publish_decomposition(tree_json, tags=["pact", "quay"])

        assert _writes(mock_store) == [
            ("Component: harbor", "Routes parcels", "concept", ["pact", "quay", "harbor"]),
        ]
        assert count == 1

    @pytest.mark.parametrize("outer", [
        {"description": "Overview", "children": ["Dock"]},
        {"name": "Overview"},
        {"id": "overview"},
    ], ids=["description-and-children", "name", "id"])
    def test_table_takes_precedence_over_outer_fields(self, mock_store, outer):
        tree_json = json.dumps({
            "root_id": "port",
            "nodes": {
                "port": {
                    "component_id": "port", "name": "Port", "description": "Routes boats",
                    "children": ["Dock"],
                },
                "Dock": {
                    "component_id": "dock", "name": "Dock", "description": "Loads cargo",
                    "parent_id": "port", "depth": 1,
                },
            },
            **outer,
        })

        count = ki.publish_decomposition(tree_json, tags=["pact", "quay"])

        assert _writes(mock_store) == [
            ("Component: dock", "Loads cargo", "concept", ["pact", "quay", "dock"]),
            ("Component: port", "Routes boats", "concept", ["pact", "quay", "port"]),
        ]
        assert count == 2

    def test_publishes_grandchildren_once(self, mock_store):
        tree = _make_tree([
            ("loom", "", ["frame"]),
            ("frame", "loom", ["reed", "shuttle"]),
            ("reed", "frame", []),
            ("shuttle", "frame", []),
        ])

        count = ki.publish_decomposition(tree.model_dump_json())

        assert _titles(mock_store) == [
            "Component: frame", "Component: loom", "Component: reed", "Component: shuttle",
        ]
        assert count == 4

    def test_same_name_keeps_distinct_component_ids(self, mock_store):
        tree = DecompositionTree(root_id="north", nodes={
            "north": DecompositionNode(
                component_id="north", name="Panel", description="Reads temperature",
                children=["south"],
            ),
            "south": DecompositionNode(
                component_id="south", name="Panel", description="Reads pressure",
                parent_id="north", depth=1,
            ),
        })

        count = ki.publish_decomposition(tree.model_dump_json(), tags=["pact", "station"])

        assert _writes(mock_store) == [
            ("Component: north", "Reads temperature", "concept", ["pact", "station", "north"]),
            ("Component: south", "Reads pressure", "concept", ["pact", "station", "south"]),
        ]
        assert count == 2

    def test_shared_child_published_once(self, mock_store):
        tree = _make_tree([
            ("mill", "", ["east", "west"]),
            ("east", "mill", ["wheel"]),
            ("west", "mill", ["wheel"]),
            ("wheel", "east", []),
        ])

        count = ki.publish_decomposition(tree.model_dump_json())

        assert _titles(mock_store) == [
            "Component: east", "Component: mill", "Component: west", "Component: wheel",
        ]
        assert count == 4

    def test_includes_rows_unreachable_from_root(self, mock_store):
        tree = _make_tree([
            ("lake", "", ["boat"]),
            ("boat", "lake", []),
            ("shore", "lake", []),
        ])

        count = ki.publish_decomposition(tree.model_dump_json())

        assert _writes(mock_store) == [
            (f"Component: {cid}", tree.nodes[cid].description, "concept", [cid])
            for cid in ("boat", "lake", "shore")
        ]
        assert count == 3

    def test_distinct_keys_for_same_component_are_deduplicated_per_call(self, mock_store):
        tree = _make_tree([
            ("book", "", ["page", "insert"]),
            ("page", "book", []),
        ])
        tree.nodes["insert"] = tree.nodes["page"]
        tree_json = tree.model_dump_json()

        for _ in range(2):
            mock_store.reset_mock()
            count = ki.publish_decomposition(tree_json)
            assert _titles(mock_store) == ["Component: book", "Component: page"]
            assert count == 2

    def test_store_exception_does_not_count_or_stop_other_writes(self, mock_store):
        tree = _make_tree([
            ("field", "", ["row"]),
            ("row", "field", ["seed"]),
            ("seed", "row", []),
        ])
        written = []

        def add_node(*, title, **kwargs):
            if title == "Component: row":
                raise RuntimeError("Could not store row")
            written.append(title)
            return f"node-{len(written)}"

        mock_store.add_node.side_effect = add_node
        count = ki.publish_decomposition(tree.model_dump_json())

        assert _titles(mock_store) == ["Component: field", "Component: row", "Component: seed"]
        assert sorted(written) == ["Component: field", "Component: seed"]
        assert count == 2

    def test_empty_table_makes_no_store_calls(self, mock_store):
        tree_json = json.dumps({"root_id": "dune", "nodes": {}})

        count = ki.publish_decomposition(tree_json)

        assert mock_store.mock_calls == []
        assert count == 0


def test_nested_missing_node_id_does_not_count_or_stop_other_writes(mock_store):
    tree_json = json.dumps({
        "id": "garden",
        "description": "Grows plants",
        "children": [
            {"name": "rake", "description": "Gathers leaves"},
            {"name": "spade", "description": "Digs soil"},
        ],
    })
    written = []

    def add_node(*, title, **kwargs):
        if title == "Component: rake":
            return None
        written.append(title)
        return f"node-{len(written)}"

    mock_store.add_node.side_effect = add_node
    count = ki.publish_decomposition(tree_json, tags=["pact"])

    assert _writes(mock_store) == [
        ("Component: garden", "Grows plants", "concept", ["pact", "garden"]),
        ("Component: rake", "Gathers leaves", "concept", ["pact", "rake"]),
        ("Component: spade", "Digs soil", "concept", ["pact", "spade"]),
    ]
    assert sorted(written) == ["Component: garden", "Component: spade"]
    assert count == 2
