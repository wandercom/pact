"""Constrain integration — load and validate Constrain output artifacts.

When --constrain-dir is provided, Pact uses Constrain artifacts to seed
decomposition: prompt.md augments task.md, constraints.yaml adds contract
constraints, component_map.yaml seeds the component list, and trust_policy.yaml
is passed through to access_graph.json.
"""

from __future__ import annotations

import logging
import stat
from pathlib import Path

import yaml

from pact.component_name import canonical_component_name, component_name_cache
from pact.schemas import ConstrainContext

logger = logging.getLogger(__name__)


@component_name_cache()
def load_constrain_artifacts(constrain_dir: str | Path) -> ConstrainContext:
    """Load all Constrain artifacts from a directory.

    Expected files (all optional):
    - prompt.md: replaces or augments task.md
    - constraints.yaml: additional contract constraints
    - component_map.yaml: seeds component list
    - trust_policy.yaml: passed through to access_graph.json
    """
    d = Path(constrain_dir).resolve()
    root = d.parent if d.name == "production" else d
    ctx = ConstrainContext()

    prompt_path = d / "prompt.md"
    if prompt_path.exists():
        ctx.prompt = prompt_path.read_text()
        logger.info("Loaded constrain prompt.md (%d chars)", len(ctx.prompt))

    for name, attr in [
        ("constraints.yaml", "constraints"),
        ("component_map.yaml", "component_map"),
        ("trust_policy.yaml", "trust_policy"),
    ]:
        path = d / name
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            if attr == "component_map":
                for component in data.get("components", []):
                    if isinstance(component, dict) and "id" in component:
                        component["id"] = canonical_component_name(component["id"], root)
                for edge in data.get("edges", []):
                    for field in ("from", "to", "source", "target"):
                        if field in edge:
                            edge[field] = canonical_component_name(edge[field], root)
            setattr(ctx, attr, data)
            logger.info("Loaded constrain %s", name)

    return ctx


def validate_constrain_artifacts(ctx: ConstrainContext) -> list[str]:
    """Validate loaded Constrain artifacts.

    Returns list of error messages (empty = valid).
    """
    errors: list[str] = []

    if ctx.component_map:
        components = ctx.component_map.get("components", [])
        if not isinstance(components, list):
            errors.append("component_map.yaml: 'components' must be a list")
        for i, comp in enumerate(components):
            if isinstance(comp, dict) and not comp.get("id"):
                errors.append(f"component_map.yaml: component[{i}] missing 'id'")

    if ctx.constraints:
        if not isinstance(ctx.constraints, dict):
            errors.append("constraints.yaml: must be a YAML mapping")

    return errors


def merge_constrain_into_task(task_text: str, ctx: ConstrainContext) -> str:
    """Merge Constrain prompt with existing task.md text.

    If constrain prompt exists, it replaces the task description but preserves
    any user-added context sections.
    """
    if not ctx.prompt:
        return task_text

    # Use constrain prompt as primary, append original task as context
    return f"""{ctx.prompt}

---
## Original Task Context

{task_text}
"""


def get_seeded_component_names(ctx: ConstrainContext) -> list[str]:
    """Extract component names from component_map.yaml.

    These names are fixed — the decomposition agent may add new components
    but must not rename or remove these.
    """
    if not ctx.component_map:
        return []
    components = ctx.component_map.get("components", [])
    return [c.get("id", "") for c in components if isinstance(c, dict) and c.get("id")]


# Diagnostic only: this is not a contract, trust, or production gate.
_INSPECT_FILES = ("prompt.md", "constraints.yaml", "component_map.yaml", "trust_policy.yaml")
_INSPECT_LIMIT = 1024 * 1024


def inspect_constrain_artifacts(constrain_dir: str | Path) -> dict:
    """Report the shape of explicitly selected, known local Constrain artifacts.

    Never print payload contents or execute them. Missing artifacts are reported
    as optional, but an empty bundle is not a usable inspection target.
    """
    root = Path(constrain_dir)
    report = {
        "schema": "pact-constrain-inspection/1",
        "assessment": "shape-only",
        "shape_valid": False,
        "files": {},
        "errors": [],
    }
    if not root.is_dir():
        report["errors"].append("Expected an existing bundle directory.")
        return report

    for name in _INSPECT_FILES:
        path = root / name
        item = {"status": "missing", "optional": True}
        report["files"][name] = item
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            item.update(status="invalid", reason="Cannot inspect artifact.")
            continue
        if not stat.S_ISREG(info.st_mode):
            item.update(status="invalid", reason="Expected a regular file, not a link.")
            continue
        try:
            with path.open("rb") as handle:
                data = handle.read(_INSPECT_LIMIT + 1)
            if len(data) > _INSPECT_LIMIT:
                item.update(status="invalid", reason="Artifact exceeds 1 MiB inspection limit.")
                continue
            item["bytes"] = len(data)
            content = data.decode("utf-8")
            if name == "prompt.md":
                item["status"] = "present"
                continue
            parsed = yaml.safe_load(content)
        except (OSError, UnicodeError, yaml.YAMLError):
            item.update(status="invalid", reason="Cannot read UTF-8 artifact or parse YAML.")
            continue

        if parsed is None:
            parsed = {}
        if not isinstance(parsed, dict):
            item.update(status="invalid", reason="Expected a YAML mapping.")
            continue
        if name == "component_map.yaml":
            components = parsed.get("components", [])
            if not isinstance(components, list):
                item.update(status="invalid", reason="'components' must be a list.")
                continue
            if any(
                not isinstance(component, dict)
                or not isinstance(component.get("id"), str)
                or not component["id"].strip()
                for component in components
            ):
                item.update(status="invalid", reason="Each component must have a nonempty string id.")
                continue
            item["component_count"] = len(components)
        item["status"] = "present"

    report["errors"].extend(
        name for name, item in report["files"].items()
        if item["status"] == "invalid"
    )
    if all(item["status"] == "missing" for item in report["files"].values()):
        report["errors"].append("No known Constrain artifacts found.")
    report["shape_valid"] = not report["errors"]
    return report
