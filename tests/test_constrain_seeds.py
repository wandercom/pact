"""Fixed component IDs from Constrain must survive decomposition."""

from typing import get_type_hints

import pytest

from pact import constrain_seeds
from pact.boundary_register import contains_token
from pact.constrain import get_seeded_component_names, load_constrain_artifacts
from pact.constrain_seeds import validate_constrain_seeds
from pact.schemas import ConstrainContext, DecompositionTree
from tests.test_wavefront import _make_tree


def test_public_seed_validator():
    checks = constrain_seeds.__all__
    assert len(checks) == 1, list(checks)
    assert checks == ["validate_constrain_seeds"]
    assert validate_constrain_seeds.__module__ == constrain_seeds.__name__
    assert get_type_hints(validate_constrain_seeds) == {
        "ctx": ConstrainContext,
        "tree": DecompositionTree,
        "return": list[str],
    }


def _reported_ids(tmp_path, tree, *seeds):
    (tmp_path / "component_map.yaml").write_text(
        "components:\n" + "".join(f"  - id: {cid}\n" for cid in seeds)
    )
    ctx = load_constrain_artifacts(tmp_path)
    assert get_seeded_component_names(ctx) == list(seeds)

    # Match whole IDs without prescribing diagnostic wording or report order.
    fixed = set(seeds)
    reported = []
    for issue in validate_constrain_seeds(ctx, tree):
        matches = [cid for cid in fixed if contains_token(str(issue), cid)]
        assert len(matches) == 1, issue
        reported.extend(matches)
    return sorted(reported)


def test_reports_only_missing_writer_and_allows_sorter(tmp_path):
    tree = _make_tree([
        ("reader", "", ["sorter"]),
        ("sorter", "reader", []),
    ])

    assert _reported_ids(tmp_path, tree, "reader", "writer") == ["writer"]


def test_display_name_does_not_replace_fixed_id(tmp_path):
    tree = _make_tree([("leaf_counter", "", [])])
    tree.nodes["leaf_counter"].name = "leaf_count"

    assert _reported_ids(tmp_path, tree, "leaf_count") == ["leaf_count"]


def test_case_only_rename_preserves_original_spelling_in_report(tmp_path):
    tree = _make_tree([("cedar", "", [])])

    assert _reported_ids(tmp_path, tree, "Cedar") == ["Cedar"]


def test_reports_each_missing_id_once_and_allows_cart(tmp_path):
    tree = _make_tree([
        ("tray", "", ["cart"]),
        ("cart", "tray", []),
    ])

    assert _reported_ids(tmp_path, tree, "tray", "shelf", "bin") == ["bin", "shelf"]


def test_matching_index_with_mismatched_component_id(tmp_path):
    tree = _make_tree([("sorter", "", [])])
    tree.nodes["sorter"].component_id = "mixer"

    assert _reported_ids(tmp_path, tree, "sorter") == ["sorter"]


def test_mismatch_diagnostic_identifies_both_ids():
    ctx = ConstrainContext(component_map={"components": [{"id": "sorter"}]})
    tree = _make_tree([("sorter", "", [])])
    tree.nodes["sorter"].component_id = "mixer"

    (issue,) = validate_constrain_seeds(ctx, tree)
    assert "mismatch" in issue
    assert "missing" not in issue
    assert contains_token(issue, "sorter")
    assert contains_token(issue, "mixer")


def test_nested_seed_beneath_added_routing_component(tmp_path):
    tree = _make_tree([
        ("root", "", ["routing"]),
        ("routing", "root", ["south"]),
        ("south", "routing", []),
    ])

    assert _reported_ids(tmp_path, tree, "north", "south") == ["north"]


def test_extra_component_with_all_fixed_ids_present(tmp_path):
    tree = _make_tree([
        ("reader", "", ["sorter", "writer"]),
        ("sorter", "reader", []),
        ("writer", "reader", []),
    ])
    tree.nodes["writer"].name = "Output stage"

    assert _reported_ids(tmp_path, tree, "reader", "writer") == []


def test_repeated_missing_id_is_reported_once(tmp_path):
    tree = _make_tree([("tray", "", [])])

    assert _reported_ids(tmp_path, tree, "shelf", "tray", "shelf") == ["shelf"]


def test_repeated_mismatched_id_is_reported_once(tmp_path):
    tree = _make_tree([("sorter", "", [])])
    tree.nodes["sorter"].component_id = "mixer"

    assert _reported_ids(tmp_path, tree, "sorter", "sorter") == ["sorter"]


def test_matching_component_id_under_a_different_index(tmp_path):
    tree = _make_tree([("mixer", "", [])])
    tree.nodes["mixer"].component_id = "sorter"

    assert _reported_ids(tmp_path, tree, "sorter") == ["sorter"]


def test_two_nodes_cannot_swap_identities(tmp_path):
    tree = _make_tree([
        ("sorter", "", ["mixer"]),
        ("mixer", "sorter", []),
    ])
    tree.nodes["sorter"].component_id = "mixer"
    tree.nodes["mixer"].component_id = "sorter"

    assert _reported_ids(tmp_path, tree, "sorter") == ["sorter"]


def test_missing_id_does_not_hide_a_mismatched_id(tmp_path):
    tree = _make_tree([
        ("reader", "", ["sorter"]),
        ("sorter", "reader", []),
    ])
    tree.nodes["sorter"].component_id = "mixer"

    reported = _reported_ids(tmp_path, tree, "reader", "writer", "sorter")
    assert reported == ["sorter", "writer"]


def test_optional_component_map_absent(tmp_path):
    ctx = load_constrain_artifacts(tmp_path)
    tree = _make_tree([("reader", "", [])])

    assert list(validate_constrain_seeds(ctx, tree)) == []


@pytest.mark.parametrize(
    "entry",
    [
        "id: 0",
        "id: false",
        "id: null",
        "id: []",
        "id: {}",
        "id: ''",
        "id: '   '",
        "id: [reader]",
        "id: 7",
        "name: reader",
        "reader",
    ],
)
def test_invalid_component_is_reported_before_extraction(tmp_path, entry):
    (tmp_path / "component_map.yaml").write_text(f"components:\n  - {entry}\n")
    ctx = load_constrain_artifacts(tmp_path)
    tree = _make_tree([("reader", "", [])])

    (issue,) = validate_constrain_seeds(ctx, tree)
    assert "component_map.yaml" in issue
    assert "component[0]" in issue
    assert "nonempty string" in issue


@pytest.mark.parametrize("seed", ["0", "false", " Cedar "])
def test_quoted_id_is_compared_verbatim(tmp_path, seed):
    (tmp_path / "component_map.yaml").write_text(f"components:\n  - id: '{seed}'\n")
    ctx = load_constrain_artifacts(tmp_path)
    tree = _make_tree([("Cedar", "", [])])

    (issue,) = validate_constrain_seeds(ctx, tree)
    assert "missing" in issue
    assert f"'{seed}'" in issue


def test_invalid_entries_do_not_hide_valid_seeds(tmp_path):
    (tmp_path / "component_map.yaml").write_text(
        "components:\n  - id: '0'\n  - id: false\n  - id: 'false'\n  - id: 'false'\n"
    )
    ctx = load_constrain_artifacts(tmp_path)
    tree = _make_tree([("0", "", [])])

    issues = validate_constrain_seeds(ctx, tree)
    assert len(issues) == 2
    assert any("component[1]" in issue for issue in issues)
    assert any("'false'" in issue and "missing" in issue for issue in issues)
