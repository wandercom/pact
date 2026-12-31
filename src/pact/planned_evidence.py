"""Read-only checks for the artifacts required by a Pact decomposition."""

from __future__ import annotations

import errno
import hashlib
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from pact.production_templates import _resolve_source_link
from pact.project import FileFingerprint, ProjectManager, _fingerprint, open_implementation_file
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


def _file_state(path: Path, *, config: bool = False) -> FileFingerprint | GapReason:
    try:
        if path.parent.resolve() != path.parent:
            return "not_file"
        if config and path.is_symlink():
            # Only pact.yaml may link to a file. Check every hop as production
            # does, then stat the original path so an unopenable chain fails.
            target = _resolve_source_link(hashlib.sha256(), path.parent, path, set())
            if target is None or (target.exists() and not target.is_file()):
                return "not_file"
            info = path.stat()
        else:
            info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return "not_file"
        return _fingerprint(info)
    except FileNotFoundError:
        return "missing"
    except NotADirectoryError:
        return "missing" if config else "not_file"
    except RuntimeError:  # Symlink loop.
        return "not_file" if config else "unreadable"
    except OSError as exc:
        return "not_file" if exc.errno == errno.ELOOP else "unreadable"
    except ValueError:
        return "unreadable"


def _file_problem(path: Path, state: FileFingerprint | GapReason) -> GapReason | None:
    if isinstance(state, str):
        return state
    try:
        with open_implementation_file(path, state, "r") as source:
            blank = True
            while chunk := source.read(64 * 1024):
                # Keep decoding even after finding text, in case the tail is unreadable.
                blank = blank and chunk.isspace()
        return "blank" if blank else None
    except FileNotFoundError:
        return "missing"
    except NotADirectoryError:
        return "not_file"
    except (OSError, RuntimeError, ValueError):
        return "unreadable"


def _invalid_component_ids(tree: DecompositionTree) -> set[str]:
    """Reject malformed component names before looking up any evidence paths."""
    return {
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


def _directory_aliases(candidates: set[str], audit_root: Path) -> set[str]:
    """A case-only rename is valid unless two planned IDs share a directory."""
    invalid: set[str] = set()
    if len(candidates) < 2:
        return invalid
    for parent in (audit_root / "contracts", audit_root / "tests"):
        try:
            if parent.is_symlink():
                continue
        except OSError:
            # Individual file checks below report missing or inaccessible paths.
            continue
        owners: dict[tuple[int, int], str] = {}
        aliases: set[str] = set()
        for cid in candidates:
            try:
                info = (parent / cid).lstat()
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode):
                owner = owners.setdefault((info.st_dev, info.st_ino), cid)
                if owner != cid:
                    aliases.update((owner, cid))
        if aliases:
            try:
                names = {entry.name for entry in parent.iterdir()}
            except OSError:
                # Without the stored spelling no owner can be distinguished.
                names = set()
            invalid.update(aliases - names)
    return invalid


def check_planned_evidence(project: ProjectManager) -> list[PlannedEvidenceGap]:
    """Report gaps for every planned node, including parents, in component ID order.

    Missing and empty plans produce a single gap with no component ID.
    A configuration error prevents test selection but leaves contracts checkable.
    An empty list means the expected audit files contain non-whitespace text.
    This check neither executes tests nor assesses their results.
    """
    plan = project.tree_path
    plan_state = _file_state(plan)
    problem = _file_problem(plan, plan_state)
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
    config_state = _file_state(config, config=True)
    test_ext = None
    try:
        if isinstance(config_state, str) and config_state != "missing":
            gaps.append(PlannedEvidenceGap(None, "project_config", config_state, config))
        else:
            # The wizard accepts any case, but select_test_files uses the saved
            # spelling and falls back to .py for mixed-case names.
            language = project.language
            if not isinstance(language, str) or language.lower() not in _TEST_EXTENSIONS:
                raise ValueError("Unsupported project language")
            test_ext = _TEST_EXTENSIONS.get(language, ".py")
    except (OSError, UnicodeError):
        gaps.append(PlannedEvidenceGap(None, "project_config", "unreadable", config))
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError, yaml.YAMLError):
        gaps.append(PlannedEvidenceGap(None, "project_config", "invalid", config))

    # ProjectManager.contract_dir() would create a missing directory.
    contracts = project.audit_root / "contracts"
    invalid = _invalid_component_ids(tree)
    component_ids = sorted(tree.nodes)
    # Capture every identity before opening any evidence. A file moved between
    # lookups cannot then count as both the visible and the hidden executable.
    checks: dict[str, list[tuple[EvidenceSource, Path, FileFingerprint | GapReason]]] = {}
    for component_id in component_ids:
        if component_id in invalid:
            continue

        paths: dict[EvidenceSource, Path] = {
            "contracts": contracts / component_id / "interface.json",
        }
        if test_ext is not None:
            tests = project.audit_root / "tests" / component_id
            paths["contract_tests"] = tests / f"contract_test{test_ext}"
            paths["goodhart_tests"] = tests / "goodhart" / f"goodhart_test{test_ext}"
        checks[component_id] = [(kind, path, _file_state(path)) for kind, path in paths.items()]

    # A concurrent first save can make aliases visible during the lookups above.
    invalid.update(_directory_aliases(set(checks), project.audit_root))
    for component_id in component_ids:
        if component_id in invalid:
            gaps.append(PlannedEvidenceGap(component_id, "plan", "invalid", plan))
            continue
        for kind, path, state in checks[component_id]:
            problem = _file_problem(path, state)
            if problem:
                gaps.append(PlannedEvidenceGap(component_id, kind, problem, path))

    # Avoid reporting coverage against a stale set of nodes or test filenames.
    current_plan = _file_state(plan)
    if current_plan != plan_state:
        problem = current_plan if isinstance(current_plan, str) else "unreadable"
        return [PlannedEvidenceGap(None, "plan", problem, plan)]
    if test_ext is not None:
        current_config = _file_state(config, config=True)
        if current_config != config_state:
            problem = "not_file" if current_config == "not_file" else "unreadable"
            gaps = [gap for gap in gaps if gap.kind in ("plan", "contracts")]
            gaps.insert(0, PlannedEvidenceGap(None, "project_config", problem, config))
    return gaps
