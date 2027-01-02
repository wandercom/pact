"""Check that a proposed decomposition preserves Constrain component IDs."""

from __future__ import annotations

from pact.constrain import get_seeded_component_names
from pact.schemas import ConstrainContext, DecompositionTree

__all__ = ["validate_constrain_seeds"]


def _valid_seed_id(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_constrain_seeds(
    ctx: ConstrainContext,
    tree: DecompositionTree,
) -> list[str]:
    """Return one error per missing or mismatched ID in component map order.

    The tree indexes nodes at every depth. A seed must match both the index
    key and the node's declared ID exactly. Additional components are allowed.
    Report malformed entries separately and still check the valid seeds.
    """
    # The loader assigns raw YAML after constructing the context.
    if not isinstance(ctx.component_map, dict):
        return ["component_map.yaml: must be a YAML mapping"]
    components = ctx.component_map.get("components", [])
    if not isinstance(components, list):
        return ["component_map.yaml: 'components' must be a list"]

    # The extractor skips falsy IDs, including YAML 0 and false.
    errors: list[str] = []
    for i, component in enumerate(components):
        if not isinstance(component, dict) or not _valid_seed_id(component.get("id")):
            errors.append(
                f"component_map.yaml: component[{i}] must have a nonempty string id"
            )

    seeds = get_seeded_component_names(ctx)
    if errors:
        seeds = [seed for seed in seeds if _valid_seed_id(seed)]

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
