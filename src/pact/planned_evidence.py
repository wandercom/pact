"""Read-only checks for the artifacts required by a Pact decomposition."""

from __future__ import annotations

import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from pact.project import ProjectManager, _fingerprint, open_implementation_file
from pact.schemas import DecompositionTree


EvidenceSource = Literal["plan", "project_config", "contracts", "contract_tests", "goodhart_tests"]
GapReason = Literal["missing", "not_file", "blank", "empty", "unreadable", "invalid"]

# Match test_harness.select_test_files, which only returns paths that already exist.
_TEST_EXTENSIONS = {
    "python": ".py",
    "javascript": ".py",
    "typescript": ".test.ts",
    "rust": ".rs",
}


@dataclass(frozen=True)
class PlannedEvidenceGap:
    """One gap in the plan, project configuration, or a component's evidence."""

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


def _invalid_component_ids(tree: DecompositionTree, audit_root: Path) -> set[str]:
    """Require one unambiguous directory name per planned node."""
    invalid = {
        cid for cid, node in tree.nodes.items()
        if (
            node.component_id != cid
            or Path(cid).parts != (cid,)
            or cid == ".."
            or not cid.strip()
            or "\\" in cid
            or "\x00" in cid
        )
    }

    # On a case-insensitive volume, a second spelling can open the same directory.
    # Compare actual names so distinct directories on case-sensitive volumes work.
    for parent in (audit_root / "contracts", audit_root / "tests"):
        try:
            if parent.is_symlink():
                continue
            names = {entry.name for entry in parent.iterdir()}
        except OSError:
            # Individual file checks below report missing or inaccessible paths.
            continue
        for cid in tree.nodes.keys() - invalid - names:
            try:
                if (parent / cid).is_dir():
                    invalid.add(cid)
            except OSError:
                continue
    return invalid


def check_planned_evidence(project: ProjectManager) -> list[PlannedEvidenceGap]:
    """Report gaps for every planned node, including parents, in component ID order.

    Missing and empty plans produce a single gap with no component ID.
    A configuration error prevents test selection but leaves contracts checkable.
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

    gaps: list[PlannedEvidenceGap] = []
    config = project.config_path
    test_ext = None
    try:
        if config.is_symlink() or (config.exists() and not config.is_file()):
            gaps.append(PlannedEvidenceGap(None, "project_config", "not_file", config))
        else:
            test_ext = _TEST_EXTENSIONS[project.language]
    except (OSError, UnicodeError):
        gaps.append(PlannedEvidenceGap(None, "project_config", "unreadable", config))
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError, yaml.YAMLError):
        gaps.append(PlannedEvidenceGap(None, "project_config", "invalid", config))

    # ProjectManager.contract_dir() would create a missing directory.
    contracts = project.audit_root / "contracts"
    invalid = _invalid_component_ids(tree, project.audit_root)
    for component_id in sorted(tree.nodes):
        if component_id in invalid:
            gaps.append(PlannedEvidenceGap(component_id, "plan", "invalid", plan))
            continue

        paths: dict[EvidenceSource, Path] = {
            "contracts": contracts / component_id / "interface.json",
        }
        if test_ext is not None:
            tests = project.audit_root / "tests" / component_id
            paths["contract_tests"] = tests / f"contract_test{test_ext}"
            paths["goodhart_tests"] = tests / "goodhart" / f"goodhart_test{test_ext}"
        for kind, path in paths.items():
            problem = _file_problem(path)
            if problem:
                gaps.append(PlannedEvidenceGap(component_id, kind, problem, path))
    return gaps
