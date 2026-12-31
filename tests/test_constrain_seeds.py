"""Fixed component IDs from Constrain must survive decomposition."""

import inspect

from pact.boundary_register import contains_token
from pact.constrain import get_seeded_component_names, load_constrain_artifacts
from pact.schemas import ConstrainContext, DecompositionTree
from tests.test_wavefront import _make_tree


def _compare(ctx: ConstrainContext, tree: DecompositionTree):
    from pact import constrain_seeds

    # The standalone check is specified by its module and input types.
    inputs = {ConstrainContext: ctx, DecompositionTree: tree}
    checks = {}
    for name, func in inspect.getmembers(constrain_seeds, inspect.isfunction):
        if name.startswith("_") or func.__module__ != constrain_seeds.__name__:
            continue
        params = inspect.signature(func, eval_str=True).parameters
        if {p.annotation for p in params.values()} == inputs.keys():
            checks[func] = {key: inputs[p.annotation] for key, p in params.items()}
    assert len(checks) == 1, list(checks)
    check, kwargs = checks.popitem()
    return check(**kwargs)


def _reported_ids(tmp_path, tree, *seeds):
    (tmp_path / "component_map.yaml").write_text(
        "components:\n" + "".join(f"  - id: {cid}\n" for cid in seeds)
    )
    ctx = load_constrain_artifacts(tmp_path)
    assert get_seeded_component_names(ctx) == list(seeds)

    # Match whole IDs without prescribing diagnostic wording or report order.
    fixed = set(seeds)
    reported = []
    for issue in _compare(ctx, tree):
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

    assert list(_compare(ctx, tree)) == []
