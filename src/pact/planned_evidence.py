"""Read-only checks for the artifacts required by a Pact decomposition."""

from __future__ import annotations

import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pact.project import ProjectManager, _fingerprint, open_implementation_file


EvidenceSource = Literal["plan", "contracts", "contract_tests", "goodhart_tests"]
GapReason = Literal["missing", "not_file", "blank", "empty", "unreadable", "invalid"]


@dataclass(frozen=True)
class PlannedEvidenceGap:
    """One gap, keyed by production evidence source or by the plan itself."""

    component_id: str | None
    kind: EvidenceSource
    reason: GapReason
    path: Path


def _file_problem(path: Path) -> GapReason | None:
    try:
        # A link in the audit tree must not substitute another component's files.
        if path.parent.resolve() != path.parent:
            return "not_file"
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return "not_file"
        with open_implementation_file(path, _fingerprint(info), "r") as source:
            while chunk := source.read(64 * 1024):
                if not chunk.isspace():
                    return None
        return "blank"
    except FileNotFoundError:
        return "missing"
    except NotADirectoryError:
        return "not_file"
    except (OSError, RuntimeError, ValueError):
        return "unreadable"


def check_planned_evidence(project: ProjectManager) -> list[PlannedEvidenceGap]:
    """Report gaps for every planned node, including parents, in component ID order.

    Missing and empty plans produce a single gap with no component ID.
    An empty list means the expected audit files contain non-whitespace text.
    This check neither executes tests nor assesses their results.
    """
    plan = project.tree_path
    problem = _file_problem(plan)
    if problem:
        return [PlannedEvidenceGap(None, "plan", problem, plan)]
    try:
        tree = project.load_tree()
    except (OSError, ValueError):
        return [PlannedEvidenceGap(None, "plan", "unreadable", plan)]
    if tree is None:
        return [PlannedEvidenceGap(None, "plan", "missing", plan)]
    if not tree.nodes:
        return [PlannedEvidenceGap(None, "plan", "empty", plan)]

    # ProjectManager.contract_dir() would create a missing directory.
    contracts = project.audit_root / "contracts"
    gaps: list[PlannedEvidenceGap] = []
    for component_id in sorted(tree.nodes):
        component = Path(component_id)
        if component.is_absolute() or ".." in component.parts:
            gaps.append(PlannedEvidenceGap(component_id, "plan", "invalid", plan))
            continue

        paths: dict[EvidenceSource, Path] = {
            "contracts": contracts / component_id / "interface.json",
            "contract_tests": project.test_code_path(component_id),
            "goodhart_tests": project.goodhart_test_code_path(component_id),
        }
        for kind, path in paths.items():
            problem = _file_problem(path)
            if problem:
                gaps.append(PlannedEvidenceGap(component_id, kind, problem, path))
    return gaps
