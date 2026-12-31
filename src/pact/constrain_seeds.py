"""Check that a proposed decomposition preserves Constrain component IDs."""

from __future__ import annotations

from pact.constrain import get_seeded_component_names
from pact.schemas import ConstrainContext, DecompositionTree


def validate_constrain_seeds(
    ctx: ConstrainContext,
    tree: DecompositionTree,
) -> list[str]:
    """Return one error per missing or mismatched ID in component map order.

    The tree indexes nodes at every depth. A seed must match both the index
    key and the node's declared ID exactly. Additional components are allowed.
    Invalid map shapes and non-string IDs are reported separately.
    """
    # The loader assigns raw YAML after constructing the context.
    if not isinstance(ctx.component_map, dict):
        return ["component_map.yaml: must be a YAML mapping"]
    if not isinstance(ctx.component_map.get("components", []), list):
        return ["component_map.yaml: 'components' must be a list"]

    errors: list[str] = []
    seeds = get_seeded_component_names(ctx)
    if any(not isinstance(seed, str) for seed in seeds):
        errors.append("component_map.yaml: component IDs must be strings")
        seeds = [seed for seed in seeds if isinstance(seed, str)]

    for seed_id in dict.fromkeys(seeds):
        node = tree.nodes.get(seed_id)
        if node is None:
            errors.append(f"Constrain component '{seed_id}' is missing from the tree")
        elif node.component_id != seed_id:
            errors.append(
                f"Constrain component '{seed_id}' has a mismatched component_id "
                f"'{node.component_id}'"
            )
    return errors
