"""Drift detection, staleness tracking, and diff-based test selection.

Captures hash baselines after successful builds and detects when
artifacts have been modified without updating related artifacts.

Diff-based test selection: given a set of changed files or components,
determines the minimal set of test suites that need re-running by
tracing the dependency graph.

Storage: .pact/baselines/{component_id}.json
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ArtifactBaseline(BaseModel):
    """Hash baseline for drift detection."""
    component_id: str
    contract_hash: str = Field(default="", description="SHA256 of interface.json")
    test_hash: str = Field(default="", description="SHA256 of contract_test.py")
    impl_hash: str = Field(default="", description="SHA256 of implementation files concatenated")
    captured_at: str = Field(default="", description="ISO 8601 timestamp")
    test_passed: bool = Field(default=False, description="Whether tests passed at capture time")

    @classmethod
    def from_component(cls, component_id: str, project_dir: Path) -> "ArtifactBaseline":
        """Capture current hashes for a component's artifacts."""
        # Visible deliverables
        contract_hash = _hash_file(project_dir / "contracts" / component_id / "interface.json")
        test_hash = _hash_file(project_dir / "tests" / component_id / "contract_test.py")

        # Hash all implementation files concatenated (excluding test files)
        impl_dir = project_dir / "src" / component_id
        impl_hash = _hash_directory(impl_dir, exclude_prefixes=("contract_test",)) if impl_dir.exists() else ""
        
        return cls(
            component_id=component_id,
            contract_hash=contract_hash,
            test_hash=test_hash,
            impl_hash=impl_hash,
            captured_at=datetime.now(timezone.utc).isoformat(),
        )


def _hash_file(path: Path) -> str:
    """SHA256 hash of a file. Returns empty string if file doesn't exist."""
    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_directory(
    directory: Path,
    exclude_prefixes: tuple[str, ...] = (),
) -> str:
    """SHA256 hash of all files in a directory, sorted by name."""
    if not directory.exists():
        return ""
    hasher = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            if exclude_prefixes and any(path.name.startswith(p) for p in exclude_prefixes):
                continue
            hasher.update(path.name.encode())
            hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _component_key(component_id: str) -> str:
    """Collapse relative spellings without conflating the empty ID with '.'."""
    return os.path.normpath(component_id) if component_id else ""


def _resolve_id(raw: str, known: set[str]) -> str | None:
    """Match normalized paths in contract validation order, rejecting ties."""
    if raw in known:
        return raw
    lower = raw.lower()
    matches = [name for name in known if name.lower() == lower]
    if not matches and "_" in lower:
        parts = sorted(lower.split("_"))
        matches = [name for name in known if sorted(name.lower().split("_")) == parts]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous component {raw!r} matches {sorted(matches)}")
    return matches[0] if matches else None


def _snapshot_paths(project_dir: Path, extra: str | None = None) -> dict[str, Path | None]:
    """Pair live components with saved files, reserving exact matches first."""
    contracts = project_dir / "contracts"
    live = {d.name for d in contracts.glob("*") if d.is_dir()}
    if extra is not None:
        live.add(extra)
    directory = project_dir / ".pact" / "baselines"
    saved = {p.name[:-5]: p for p in directory.glob("*.json")}
    # A surviving implementation or test suite reserves its own snapshot.
    # On a folded filesystem an old spelling can still open the live
    # contract directory after a case-only rename.
    for old in saved.keys() - live:
        if (contracts / old).is_dir():
            continue
        # Replacement can leave the old filename casing on disk. Once the
        # contract is gone, use the captured ID if it opens that same entry.
        baseline = load_baseline(old, project_dir)
        name = _component_key(baseline.component_id) if baseline else old
        if (
            name not in saved
            and name.lower() == old.lower()
            and (directory / f"{name}.json").exists()
        ):
            saved[name] = saved.pop(old)
        else:
            name = old
        suite = project_dir / "tests" / name / "contract_test.py"
        if (project_dir / "src" / name).is_dir() or suite.is_file():
            live.add(name)
    paths: dict[str, Path | None] = {name: saved.get(name) for name in live}
    missing = live - saved.keys()
    orphaned = saved.keys() - live
    for old in orphaned:
        match = _resolve_id(old, missing)
        if match is not None and _resolve_id(match, orphaned) == old:
            paths[match] = saved[old]
        else:
            paths[old] = saved[old]
    return paths


def capture_baseline(component_id: str, project_dir: Path, test_passed: bool = True) -> ArtifactBaseline:
    """Capture and save current hashes for a component's artifacts.
    
    Saves to .pact/baselines/{component_id}.json
    """
    name = _component_key(component_id)
    directory = project_dir / ".pact" / "baselines"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    previous = _snapshot_paths(project_dir, name)[name]
    try:
        original = previous.lstat() if previous is not None else None
    except FileNotFoundError:
        original = None

    baseline = ArtifactBaseline.from_component(component_id, project_dir)
    baseline.test_passed = test_passed
    if not test_passed and original is not None:
        return baseline

    # Stage outside the lock. A failed first run is publishable only while
    # there is still no record, including one saved under an older spelling.
    target = path.resolve() if path.is_symlink() else path
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(baseline.model_dump_json(indent=2))
        fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            current = _snapshot_paths(project_dir, name)[name]
            if not test_passed and (current is not None or path.exists()):
                return baseline
            replacing = path.exists()
            source = path if replacing else current
            if source is not None and source.exists():
                metadata = source.stat()
                staged = pending.stat()
                if (staged.st_uid, staged.st_gid) != (metadata.st_uid, metadata.st_gid):
                    os.chown(pending, metadata.st_uid, metadata.st_gid)
                pending.chmod(stat.S_IMODE(metadata.st_mode))

            # Retire only the alias we saw before hashing. Its name may have
            # been reused by another successful capture in the meantime.
            retire = (
                not replacing
                and previous is not None
                and previous != path
                and previous == current
                and original is not None
                and previous.exists()
                and os.path.samestat(original, previous.lstat())
            )
            pending.replace(target)
            if retire and previous is not None:
                try:
                    previous.unlink()
                except BaseException:
                    # Undo the new name under the lock. With both names on
                    # disk a retry would treat them as distinct components.
                    if previous.exists():
                        target.replace(pending)
                    raise
        finally:
            os.close(fd)
    finally:
        pending.unlink(missing_ok=True)
    return baseline


def load_baseline(component_id: str, project_dir: Path) -> ArtifactBaseline | None:
    """Load a saved baseline. Return None for missing or incomplete records."""
    path = project_dir / ".pact" / "baselines" / f"{_component_key(component_id)}.json"
    if not path.exists():
        return None
    try:
        baseline = ArtifactBaseline.model_validate_json(path.read_text())
        if not {"contract_hash", "test_hash", "impl_hash"} <= baseline.model_fields_set:
            return None
        return baseline
    except Exception:
        return None


def detect_drift(
    baseline: ArtifactBaseline,
    project_dir: Path,
) -> list[str]:
    """Compare current file hashes against baseline.

    Returns:
      List of drift descriptions, e.g.:
        ["implementation changed (hash mismatch) but contract version unchanged"]
    """
    current = ArtifactBaseline.from_component(baseline.component_id, project_dir)
    drifts = []

    # Contract changed
    contract_changed = (
        baseline.contract_hash and current.contract_hash and
        baseline.contract_hash != current.contract_hash
    )
    
    # Test changed
    test_changed = (
        baseline.test_hash and current.test_hash and
        baseline.test_hash != current.test_hash
    )
    
    # Implementation changed
    impl_changed = (
        baseline.impl_hash and current.impl_hash and
        baseline.impl_hash != current.impl_hash
    )

    if contract_changed and not test_changed:
        drifts.append(
            f"Contract for '{baseline.component_id}' changed but tests were not updated"
        )
    
    if impl_changed and not contract_changed:
        drifts.append(
            f"Implementation of '{baseline.component_id}' changed but contract version unchanged"
        )
    
    if contract_changed and not impl_changed:
        drifts.append(
            f"Contract for '{baseline.component_id}' changed but implementation not updated"
        )

    return drifts


class StalenessCheck(BaseModel):
    """Result of checking a component's staleness."""
    component_id: str
    status: Literal["fresh", "aging", "stale"] = "fresh"
    reason: str = ""
    days_since_verification: int = 0
    dependency_updates_since: int = 0


def check_staleness(
    component_id: str,
    baseline: ArtifactBaseline,
    dependency_baselines: dict[str, ArtifactBaseline] | None = None,
    staleness_window_days: int = 90,
) -> StalenessCheck:
    """Determine if a component's contract is stale.

    Rules:
      - fresh: verified within staleness_window, no dependency changes
      - aging: verified within staleness_window, but dependencies have changed
      - stale: not verified within staleness_window OR dependencies changed + not re-verified
    """
    now = datetime.now(timezone.utc)
    
    # Parse captured_at timestamp
    try:
        captured = datetime.fromisoformat(baseline.captured_at.replace("Z", "+00:00"))
        if captured.tzinfo is None:
            captured = captured.replace(tzinfo=timezone.utc)
        days_since = (now - captured).days
    except (ValueError, AttributeError):
        days_since = staleness_window_days + 1  # Treat unparseable as stale
    
    # Count dependency updates since baseline
    dep_updates = 0
    if dependency_baselines:
        for dep_id, dep_baseline in dependency_baselines.items():
            try:
                dep_captured = datetime.fromisoformat(
                    dep_baseline.captured_at.replace("Z", "+00:00")
                )
                if dep_captured.tzinfo is None:
                    dep_captured = dep_captured.replace(tzinfo=timezone.utc)
                baseline_captured = datetime.fromisoformat(
                    baseline.captured_at.replace("Z", "+00:00")
                )
                if baseline_captured.tzinfo is None:
                    baseline_captured = baseline_captured.replace(tzinfo=timezone.utc)
                if dep_captured > baseline_captured:
                    dep_updates += 1
            except (ValueError, AttributeError):
                continue
    
    # Determine status
    if days_since > staleness_window_days:
        return StalenessCheck(
            component_id=component_id,
            status="stale",
            reason=f"Not verified in {days_since} days (window: {staleness_window_days})",
            days_since_verification=days_since,
            dependency_updates_since=dep_updates,
        )
    
    if dep_updates > 0:
        return StalenessCheck(
            component_id=component_id,
            status="aging",
            reason=f"{dep_updates} dependencies updated since last verification",
            days_since_verification=days_since,
            dependency_updates_since=dep_updates,
        )
    
    return StalenessCheck(
        component_id=component_id,
        status="fresh",
        reason=f"Verified {days_since} days ago, no dependency changes",
        days_since_verification=days_since,
        dependency_updates_since=0,
    )


# ── Diff-Based Test Selection ────────────────────────────────────────


def detect_changed_components(project_dir: Path) -> list[str]:
    """Detect which components have changed since their last baseline.

    Compares current file hashes against saved baselines for each
    component.  Returns component IDs whose implementation, contract,
    or tests have changed.

    Components with no saved baseline are always included (first run).
    """
    changed = []
    for name, path in _snapshot_paths(project_dir).items():
        baseline = load_baseline(path.name[:-5], project_dir) if path else None
        if baseline is None or _component_key(baseline.component_id) != name:
            changed.append(name)
            continue
        if not baseline.test_passed:
            changed.append(baseline.component_id)
            continue
        current = ArtifactBaseline.from_component(name, project_dir)
        if (
            baseline.contract_hash != current.contract_hash
            or baseline.test_hash != current.test_hash
            or baseline.impl_hash != current.impl_hash
        ):
            changed.append(baseline.component_id)

    return sorted(changed)


def select_affected_tests(
    changed_components: list[str],
    dependency_graph: dict[str, list[str]],
) -> list[str]:
    """Given changed components, select all test suites that need re-running.

    A component's tests need re-running if:
    1. The component itself changed, OR
    2. Any of its dependencies changed (transitive)

    Args:
        changed_components: Component IDs whose files have changed.
        dependency_graph: Maps component_id -> list of dependency component_ids.
            Built from contracts (ComponentContract.dependencies).

    Returns:
        Sorted list of component IDs whose tests should be run.
    """
    # Keep the caller's spelling for output, even when a cycle leads
    # back to a changed component through a different relative path.
    labels = {_component_key(cid): cid for cid in dependency_graph}
    changed_set = set()
    for cid in changed_components:
        name = _component_key(cid)
        labels[name] = cid
        changed_set.add(name)
    known = set(labels)
    affected = set(changed_set)
    reverse_deps: dict[str, set[str]] = {}
    for cid, deps in dependency_graph.items():
        for dep in deps:
            if isinstance(dep, str):
                resolved = _resolve_id(_component_key(dep), known)
                if resolved is not None:
                    reverse_deps.setdefault(resolved, set()).add(_component_key(cid))

    # Traverse: for each changed component, propagate upward to dependents
    queue = list(changed_set)
    while queue:
        current = queue.pop()
        for dependent in reverse_deps.get(current, []):
            if dependent not in affected:
                affected.add(dependent)
                queue.append(dependent)

    return sorted(labels[name] for name in affected)


def build_dependency_graph_from_contracts(
    contracts_dir: Path,
) -> dict[str, list[str]]:
    """Build a dependency graph from contract JSON files on disk.

    Reads contracts/{cid}/interface.json and extracts the dependencies list.

    Returns:
        Dict mapping component_id -> list of dependency component_ids.
    """
    # Even a clean component without a contract reserves its exact name
    # when resolving dependencies on other, similarly named components.
    graph: dict[str, list[str]] = {}
    if contracts_dir.name == "contracts":
        graph = {name: [] for name in _snapshot_paths(contracts_dir.parent)}
    if not contracts_dir.exists():
        return graph

    for comp_dir in contracts_dir.iterdir():
        if not comp_dir.is_dir():
            continue
        interface_path = comp_dir / "interface.json"
        if not interface_path.exists():
            graph[comp_dir.name] = []
            continue
        try:
            # Numeric entries are never edges, even beyond Python's int limit.
            data = json.loads(interface_path.read_text(), parse_int=lambda _: None)
            deps = data.get("dependencies") if isinstance(data, dict) else None
            graph[comp_dir.name] = (
                [dep for dep in deps if isinstance(dep, str)] if isinstance(deps, list) else []
            )
        except (OSError, ValueError):
            graph[comp_dir.name] = []

    return graph
