"""Drift detection, staleness tracking, and diff-based test selection.

Captures hash baselines after successful builds and detects when
artifacts have been modified without updating related artifacts.

Diff-based test selection: given a set of changed files or components,
determines the minimal set of test suites that need re-running by
tracing the dependency graph.

Storage: .pact/baselines/{component_id}.json
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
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


def capture_baseline(component_id: str, project_dir: Path, test_passed: bool = True) -> ArtifactBaseline:
    """Record a first failure for discovery, but only replace a baseline on success."""
    baseline = ArtifactBaseline.from_component(component_id, project_dir)
    baseline.test_passed = test_passed
    
    baselines_dir = project_dir / ".pact" / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)
    
    path = baselines_dir / f"{component_id}.json"
    payload = baseline.model_dump_json(indent=2)
    with NamedTemporaryFile(dir=baselines_dir, delete_on_close=False) as stream:
        stream.write(payload.encode())
        stream.close()
        pending = Path(stream.name)
        if test_passed:
            if path.exists():
                pending.chmod(path.stat().st_mode & 0o777)
            pending.replace(path)
        else:
            # Publish a complete first failure only if no capture won the race.
            try:
                path.hardlink_to(pending)
            except FileExistsError:
                pass
            except OSError as error:
                if error.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
                    raise
                # Exclusive creation cannot overwrite a concurrent success.
                # A partial failure record also selects the component for rerun.
                try:
                    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
                        out.write(payload.encode())
                except FileExistsError:
                    pass
    
    return baseline


def load_baseline(component_id: str, project_dir: Path) -> ArtifactBaseline | None:
    """Load a saved baseline. Returns None if not found."""
    path = project_dir / ".pact" / "baselines" / f"{component_id}.json"
    if not path.exists():
        return None
    try:
        return ArtifactBaseline.model_validate_json(path.read_text())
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
    baselines_dir = project_dir / ".pact" / "baselines"
    contracts_dir = project_dir / "contracts"
    contracts = set()
    if contracts_dir.exists():
        contracts = {d.name for d in contracts_dir.iterdir() if d.is_dir()}
    if not baselines_dir.exists():
        return sorted(contracts)

    spellings = {name.casefold(): name for name in contracts}
    for directory in (project_dir / "src", project_dir / "tests"):
        if directory.is_dir():
            for entry in directory.iterdir():
                if entry.is_dir():
                    spellings.setdefault(entry.name.casefold(), entry.name)
    changed = set()
    # Check all components that have baselines
    for baseline_path in baselines_dir.glob("*.json"):
        component_id = baseline_path.name.removesuffix(".json")
        baseline = load_baseline(component_id, project_dir)
        if baseline is None:
            changed.add(component_id)
            continue
        # Validate the filename separately from the exact ID used by dependencies.
        saved_id = str(Path(f"{baseline.component_id}.json")).removesuffix(".json")
        # A case-only rename can leave the old directory entry on disk.
        if saved_id != component_id and saved_id.casefold() == component_id.casefold():
            alias = baselines_dir / f"{saved_id}.json"
            if alias.exists() and alias.samefile(baseline_path):
                component_id = saved_id
        if saved_id != component_id:
            changed.add(component_id)
            continue
        component_id = baseline.component_id
        # A failed recapture keeps the old JSON. Prefer the live component's
        # spelling only when both names still identify the same baseline.
        live_id = spellings.get(saved_id.casefold())
        if live_id is not None and live_id != saved_id and saved_id not in contracts:
            live_path = baselines_dir / f"{live_id}.json"
            if live_path.exists() and live_path.samefile(baseline_path):
                component_id = live_id
        if not baseline.test_passed:
            changed.add(component_id)
            continue
        # Coordinated changes can require reruns without producing drift warnings.
        current = ArtifactBaseline.from_component(component_id, project_dir)
        if (
            current.contract_hash != baseline.contract_hash
            or current.test_hash != baseline.test_hash
            or current.impl_hash != baseline.impl_hash
        ):
            changed.add(component_id)

    # Also include components WITHOUT baselines (new or never verified)
    for name in contracts - changed:
        if not (baselines_dir / f"{name}.json").exists():
            changed.add(name)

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
    changed_set = set(changed_components)
    affected: set[str] = set(changed_set)

    # Match equivalent relative paths while preserving the IDs returned to callers.
    reverse_deps: dict[Path, list[str]] = {}
    for cid, deps in dependency_graph.items():
        for dep in deps:
            reverse_deps.setdefault(Path(dep), []).append(cid)

    # BFS: for each changed component, propagate upward to dependents
    queue = list(changed_set)
    while queue:
        current = queue.pop(0)
        for dependent in reverse_deps.get(Path(current), []):
            if dependent not in affected:
                affected.add(dependent)
                queue.append(dependent)

    return sorted(affected)


def build_dependency_graph_from_contracts(
    contracts_dir: Path,
) -> dict[str, list[str]]:
    """Build a dependency graph from contract JSON files on disk.

    Reads contracts/{cid}/interface.json and extracts the dependencies list.

    Returns:
        Dict mapping component_id -> list of dependency component_ids.
    """
    graph: dict[str, list[str]] = {}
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
            data = json.loads(interface_path.read_text())
            graph[comp_dir.name] = data.get("dependencies", [])
        except (json.JSONDecodeError, KeyError):
            graph[comp_dir.name] = []

    return graph
