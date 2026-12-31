"""Kindex publishing of Pact's saved decomposition trees."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from pact import kindex_integration as ki
from pact.project import ProjectManager
from pact.schemas import DecompositionTree
from tests.test_project import tmp_project as tmp_project
from tests.test_wavefront import _make_tree


@pytest.fixture
def mock_store(monkeypatch):
    store = MagicMock()
    store.add_node.return_value = "node-123"
    monkeypatch.setattr(ki, "_store", store)
    monkeypatch.setattr(ki, "_checked", True)
    return store


@pytest.fixture
def field_tree() -> DecompositionTree:
    return _make_tree([
        ("field", "", ["row"]),
        ("row", "field", ["seed"]),
        ("seed", "row", []),
    ])


def _publish_saved(project: ProjectManager, tree: DecompositionTree) -> int:
    project.save_tree(tree)
    return ki.publish_decomposition(
        project.tree_path.read_text(encoding="utf-8"),
        tags=["pact", project.project_dir.name],
    )


def _assert_components(mock_store, expected: dict[str, str]):
    writes = [call.kwargs for call in mock_store.add_node.call_args_list]
    assert sorted(write["title"] for write in writes) == sorted(
        f"Component: {cid}" for cid in expected
    )
    for write in writes:
        cid = write["title"].removeprefix("Component: ")
        assert write["content"] == expected[cid]
        assert set(write["domains"]) == {"pact", "test-project", cid}


def _assert_tree_writes(mock_store, tree: DecompositionTree):
    _assert_components(mock_store, {cid: node.description for cid, node in tree.nodes.items()})


class TestPublishSavedTree:
    def test_single_component_uses_id_and_description(self, tmp_project, mock_store):
        tree = _make_tree([("harbor", "", [])])
        tree.nodes["harbor"].name = "Parcel hub"
        tree.nodes["harbor"].description = "Routes parcels"

        count = _publish_saved(tmp_project, tree)

        _assert_components(mock_store, {"harbor": "Routes parcels"})
        assert count == 1

    @pytest.mark.parametrize("extra", [
        {},
        {"children": []},
        {"children": [{"id": "unrelated"}]},
        {"id": "summary"},
        {"name": "Overview"},
        {"description": "Overview"},
    ])
    def test_saved_tree_ignores_extra_root_fields(self, mock_store, extra):
        tree = {
            "root_id": "harbor",
            "nodes": {
                "harbor": {"component_id": "harbor", "name": "Hub", "description": "Routes parcels"},
            },
            **extra,
        }

        tree_json = json.dumps(tree, separators=(",", ":"))
        count = ki.publish_decomposition(tree_json, tags=["pact", "quay"])

        assert count == 1
        mock_store.add_node.assert_called_once()
        write = mock_store.add_node.call_args.kwargs
        assert write["title"] == "Component: harbor"
        assert write["content"] == "Routes parcels"
        assert write["domains"] == ["pact", "quay", "harbor"]

    @pytest.mark.parametrize("nodes", [{}, {"orchard": {"count": 2}}])
    def test_nested_tree_with_unrelated_node_metadata(self, mock_store, nodes):
        tree = {
            "name": "orchard",
            "description": "Grows fruit",
            "root_id": "orchard",
            "nodes": nodes,
            "children": [{"id": "basket", "description": "Holds fruit"}],
        }

        count = ki.publish_decomposition(json.dumps(tree), tags=["pact", "test-project"])

        _assert_components(mock_store, {"orchard": "Grows fruit", "basket": "Holds fruit"})
        assert count == 2

    def test_unnamed_nested_leaf_keeps_its_description(self, mock_store):
        tree = {"description": "Grows fruit", "nodes": {"orchard": {"count": 2}}}

        count = ki.publish_decomposition(json.dumps(tree), tags=["pact", "test-project"])

        _assert_components(mock_store, {"?": "Grows fruit"})
        assert count == 1

    @pytest.mark.parametrize(("component_id", "expected"), [
        ("orchard", {"orchard": "Holds fruit"}),
        ("basket", {"orchard": "Grows fruit", "basket": "Holds fruit"}),
    ])
    def test_saved_root_must_identify_itself(self, mock_store, component_id, expected):
        tree = {
            "name": "orchard",
            "description": "Grows fruit",
            "root_id": "orchard",
            "nodes": {
                "orchard": {
                    "component_id": component_id,
                    "name": "Basket",
                    "description": "Holds fruit",
                },
            },
            "children": [{"id": "basket", "description": "Holds fruit"}],
        }

        tree_json = json.dumps(tree, separators=(",", ":"))
        count = ki.publish_decomposition(tree_json, tags=["pact", "test-project"])

        _assert_components(mock_store, expected)
        assert count == len(expected)

    @pytest.mark.parametrize(("child_key", "description"), [
        ("basket", "Stores fruit"),
        ("Basket", "Grows fruit"),
    ])
    def test_saved_child_key_must_match_its_id(self, mock_store, child_key, description):
        tree = _make_tree([("orchard", "", [child_key]), (child_key, "orchard", [])])
        tree.nodes["orchard"].description = "Stores fruit"
        tree.nodes[child_key].component_id = "basket"
        tree.nodes[child_key].description = "Holds fruit"
        data = {
            **tree.model_dump(mode="json"),
            "name": "orchard",
            "description": "Grows fruit",
            "children": [{"id": "basket", "description": "Holds fruit"}],
        }

        count = ki.publish_decomposition(json.dumps(data), tags=["pact", "test-project"])

        _assert_components(mock_store, {"orchard": description, "basket": "Holds fruit"})
        assert count == 2

    def test_publishes_root_intermediate_and_leaves_once(self, tmp_project, mock_store):
        tree = _make_tree([
            ("loom", "", ["frame"]),
            ("frame", "loom", ["reed", "shuttle"]),
            ("reed", "frame", []),
            ("shuttle", "frame", []),
        ])

        count = _publish_saved(tmp_project, tree)

        _assert_tree_writes(mock_store, tree)
        assert count == 4

    def test_same_display_name_keeps_distinct_ids_and_tags(self, tmp_project, mock_store):
        tree = _make_tree([("north", "", ["south"]), ("south", "north", [])])
        tree.nodes["north"].name = tree.nodes["south"].name = "Panel"
        tree.nodes["north"].description = "Shows arrivals"
        tree.nodes["south"].description = "Shows departures"

        count = _publish_saved(tmp_project, tree)

        _assert_components(mock_store, {"north": "Shows arrivals", "south": "Shows departures"})
        assert count == 2

    @pytest.mark.parametrize("component_id", ["South", "south", ""])
    def test_saved_child_uses_declared_id(self, tmp_path, mock_store, component_id):
        project = ProjectManager(tmp_path / "quay")
        tree = _make_tree([("north", "", ["South"]), ("South", "north", [])])
        tree.nodes["north"].name = tree.nodes["South"].name = "Panel"
        tree.nodes["north"].description = "Shows arrivals"
        tree.nodes["South"].component_id = component_id
        tree.nodes["South"].description = "Shows departures"

        count = _publish_saved(project, tree)

        assert count == 2
        writes = [call.kwargs for call in mock_store.add_node.call_args_list]
        assert len(writes) == 2
        assert {write["title"]: (write["content"], write["domains"]) for write in writes} == {
            "Component: north": ("Shows arrivals", ["pact", "quay", "north"]),
            f"Component: {component_id}": ("Shows departures", ["pact", "quay", component_id]),
        }

    @pytest.mark.parametrize(("children", "expected"), [
        ([{"id": "basket", "description": "Holds fruit"}], {"?": "", "basket": "Holds fruit"}),
        ([], {"harbor": "Routes parcels"}),
        (None, {"harbor": "Routes parcels"}),
        (["Harbor"], {"harbor": "Routes parcels"}),
    ])
    def test_saved_alias_with_extra_children(self, mock_store, children, expected):
        data = {
            "root_id": "Harbor",
            "nodes": {
                "Harbor": {"component_id": "harbor", "name": "Hub", "description": "Routes parcels"},
            },
            "children": children,
        }

        count = ki.publish_decomposition(json.dumps(data), tags=["pact", "test-project"])

        _assert_components(mock_store, expected)
        assert count == len(expected)

    def test_saved_aliases_publish_each_case_sensitive_id_once(self, tmp_project, mock_store):
        tree = _make_tree([
            ("dock", "", ["east", "west"]),
            ("east", "dock", []),
            ("west", "dock", []),
        ])
        tree.nodes["dock"].component_id = "Port"
        tree.nodes["dock"].description = "Routes ships"
        tree.nodes["east"].component_id = tree.nodes["west"].component_id = "port"
        tree.nodes["east"].description = "Loads cargo"
        tree.nodes["west"].description = "Unloads cargo"

        count = _publish_saved(tmp_project, tree)

        _assert_components(mock_store, {"Port": "Routes ships", "port": "Loads cargo"})
        assert count == 2

    def test_nested_components_with_repeated_names_stay_separate(self, mock_store):
        tree = {
            "name": "Panel",
            "description": "Shows arrivals",
            "children": [{"id": "", "name": "Panel", "description": "Shows departures"}],
        }

        count = ki.publish_decomposition(json.dumps(tree), tags=["pact", "quay"])

        assert count == 2
        writes = [call.kwargs for call in mock_store.add_node.call_args_list]
        assert [write["content"] for write in writes] == ["Shows arrivals", "Shows departures"]
        for write in writes:
            assert write["title"] == "Component: Panel"
            assert write["domains"] == ["pact", "quay", "Panel"]

    def test_shared_child_is_published_and_counted_once(self, tmp_project, mock_store):
        tree = _make_tree([
            ("mill", "", ["drive", "grinder"]),
            ("drive", "mill", ["wheel"]),
            ("grinder", "mill", ["wheel"]),
            ("wheel", "grinder", []),
        ])

        count = _publish_saved(tmp_project, tree)

        _assert_tree_writes(mock_store, tree)
        assert count == 4

    def test_refused_row_keeps_field_and_seed(self, tmp_project, mock_store, field_tree):
        published = []

        def add_node(*, title, **kwargs):
            if title == "Component: row":
                raise RuntimeError("write refused")
            published.append(title)
            return f"node-{len(published)}"

        mock_store.add_node.side_effect = add_node
        count = _publish_saved(tmp_project, field_tree)

        _assert_tree_writes(mock_store, field_tree)
        assert sorted(published) == ["Component: field", "Component: seed"]
        assert count == 2

    def test_no_id_on_second_write_is_not_counted(self, tmp_project, mock_store, field_tree):
        mock_store.add_node.side_effect = ["node-1", None, "node-3"]

        count = _publish_saved(tmp_project, field_tree)

        _assert_tree_writes(mock_store, field_tree)
        assert count == 2

    def test_unavailable_store_is_a_noop(self, tmp_project, mock_store):
        tree = _make_tree([("harbor", "", [])])
        with patch.object(ki, "is_available", return_value=False):
            assert _publish_saved(tmp_project, tree) == 0
        mock_store.add_node.assert_not_called()

    def test_nested_tree_still_publishes_components(self, mock_store):
        tree_json = (
            '{"id": "orchard", "description": "Grows fruit", "children": ['
            '{"id": "basket", "description": "Holds fruit"}]}'
        )

        count = ki.publish_decomposition(tree_json, tags=["pact", "test-project"])

        _assert_components(mock_store, {"orchard": "Grows fruit", "basket": "Holds fruit"})
        assert count == 2
