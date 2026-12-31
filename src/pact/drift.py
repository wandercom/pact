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
from contextlib import ExitStack, contextmanager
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


def _resolve(name: str, known: set[str]) -> str | None:
    """Match normalized paths first, then only unique contract aliases."""
    key = os.path.normpath(name)
    if key in known:
        return key
    lower = key.lower()
    matches = [cid for cid in known if cid.lower() == lower]
    if not matches:
        words = sorted(lower.split("_"))
        matches = [cid for cid in known if sorted(cid.lower().split("_")) == words]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous component {name!r} matches {sorted(matches)}")
    return matches[0] if matches else None


def _component_paths(project_dir: Path, requested: str | None = None) -> dict[str, Path]:
    """Pair live directories and saved records without merging distinct IDs."""
    root = project_dir / ".pact" / "baselines"
    contracts = project_dir / "contracts"
    saved = {
        str(p.relative_to(root).with_suffix(""))
        for pattern in ("*.json", "*.failed")
        for p in root.rglob(pattern)
    }
    live = {d.name for d in contracts.glob("*") if d.is_dir()}
    # A directory containing nested components can be just a namespace.
    nested = {
        str(p.parent.relative_to(contracts))
        for p in contracts.glob("*/*/**/interface.json")
    }
    for cid in saved | nested:
        if "/" in cid:
            parent = cid.split("/", 1)[0]
            if parent not in saved and not (contracts / parent / "interface.json").exists():
                live.discard(parent)
            if (contracts / cid).is_dir():
                live.add(cid)
    # A removed contract can still have a distinct implementation. Only
    # consider source directories for known components, not unrelated code.
    sources = {d.name for d in (project_dir / "src").glob("*") if d.is_dir()}
    live.update(sources & saved)
    if requested is not None and requested in sources:
        live.add(requested)
    # Separate suites distinguish components even without source or contracts.
    # A case-only rename can leave a single suite under the old spelling.
    suites = {d.name for d in (project_dir / "tests").glob("*") if d.is_dir()}
    candidates = saved & suites
    if requested is not None and requested in suites:
        candidates.add(requested)
    live.update({cid for cid in candidates - live if _resolve(cid, live) in suites})
    # A first failure can finish linking the old name after a renamed
    # success is already visible. Ignore only superseded failures, never
    # unlink a file that another writer could have replaced with a pass.
    for cid in saved - live:
        match = _resolve(cid, live)
        if match in saved:
            current = _read_baseline(root / f"{match}.json")
            old = root / f"{cid}.json"
            previous = _read_baseline(old)
            if current and current.test_passed and (
                not old.exists() or (previous and not previous.test_passed)
            ):
                saved.remove(cid)

    paths = {cid: root / f"{cid}.json" for cid in live}
    for cid in saved:
        match = _resolve(cid, live)
        # Require a one-to-one match in both directions for a rename.
        if match is None or _resolve(match, saved) != cid:
            match = cid
        paths[match] = root / f"{cid}.json"
    return paths


def _baseline_target(component_id: str, project_dir: Path) -> tuple[str, Path]:
    key = os.path.normpath(component_id)
    paths = _component_paths(project_dir, key)
    match = _resolve(key, set(paths))
    path = project_dir / ".pact" / "baselines" / f"{key}.json"
    if match is None:
        return component_id, path
    if match != key:
        return match, paths[match]
    return component_id, paths[match]


@contextmanager
def _locked_snapshot(path: Path):
    """Serialize replacement and retirement of an existing snapshot inode."""
    while True:
        try:
            handle = path.open("rb")
        except FileNotFoundError:
            yield None
            return
        with handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            info = os.fstat(handle.fileno())
            try:
                current = path.stat()
            except FileNotFoundError:
                continue
            if os.path.samestat(info, current):
                yield info
                return


def capture_baseline(component_id: str, project_dir: Path, test_passed: bool = True) -> ArtifactBaseline:
    """Capture and save current hashes for a component's artifacts.
    
    Saves to .pact/baselines/{component_id}.json
    """
    component_id, path = _baseline_target(component_id, project_dir)
    baseline = ArtifactBaseline.from_component(component_id, project_dir)
    baseline.test_passed = test_passed

    path.parent.mkdir(parents=True, exist_ok=True)
    if not test_passed and path.exists():
        return baseline

    # Stage on the same filesystem so readers only see complete records.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(baseline.model_dump_json(indent=2), encoding="utf-8")
        if test_passed:
            root = project_dir / ".pact" / "baselines"
            target = root / f"{os.path.normpath(component_id)}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            with ExitStack() as stack:
                # Pin the old inode without locking it during publication.
                # Another writer can reuse the name, but not the inode.
                previous = None
                if path != target:
                    try:
                        handle = stack.enter_context(path.open("rb"))
                        previous = os.fstat(handle.fileno())
                    except FileNotFoundError:
                        pass
                try:
                    with _locked_snapshot(target) as existing:
                        mode_source = existing or previous
                        if mode_source is not None:
                            pending.chmod(stat.S_IMODE(mode_source.st_mode))
                        os.replace(pending, target)
                finally:
                    # Replace can complete just before an interruption.
                    if previous is not None and not pending.exists():
                        with _locked_snapshot(path) as current:
                            if current is not None and os.path.samestat(previous, current):
                                path.unlink()
            path.with_suffix(".failed").unlink(missing_ok=True)
            if path != target:
                target.with_suffix(".failed").unlink(missing_ok=True)
        else:
            # A concurrent success must win even after the existence check.
            try:
                os.link(pending, path)
            except FileExistsError:
                pass
            except (OSError, NotImplementedError):
                # Filesystems without hard links need only a discovery marker.
                if not path.exists():
                    path.with_suffix(".failed").touch()
    finally:
        pending.unlink(missing_ok=True)
    return baseline


def load_baseline(component_id: str, project_dir: Path) -> ArtifactBaseline | None:
    """Load a saved baseline. Returns None if not found."""
    _, path = _baseline_target(component_id, project_dir)
    return _read_baseline(path)


def _read_baseline(path: Path) -> ArtifactBaseline | None:
    if not path.exists():
        return None
    try:
        try:
            data = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Older versions wrote snapshots using the platform encoding.
            data = path.read_text()
        return ArtifactBaseline.model_validate_json(data)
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
    required = {"contract_hash", "test_hash", "impl_hash"}
    root = project_dir / ".pact" / "baselines"
    changed = []
    for cid, path in _component_paths(project_dir).items():
        baseline = _read_baseline(path)
        if baseline is None:
            changed.append(cid)
            continue

        # Keep saved relative spellings, but use the live ID after a rename.
        if os.path.normpath(baseline.component_id) == cid:
            cid = baseline.component_id
        if (
            not baseline.test_passed
            or not required.issubset(baseline.model_fields_set)
            or _resolve(baseline.component_id, {str(path.relative_to(root).with_suffix(""))}) is None
        ):
            changed.append(cid)
            continue

        current = ArtifactBaseline.from_component(cid, project_dir)
        if (
            current.contract_hash != baseline.contract_hash
            or current.test_hash != baseline.test_hash
            or current.impl_hash != baseline.impl_hash
        ):
            changed.append(cid)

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
    # Use path keys internally so cycles cannot reintroduce a relative alias.
    names = {os.path.normpath(cid): cid for cid in dependency_graph}
    names.update({os.path.normpath(cid): cid for cid in changed_components})
    known = set(names)
    changed_set = {os.path.normpath(cid) for cid in changed_components}
    affected = set(changed_set)

    reverse_deps: dict[str, set[str]] = {}
    for cid, deps in dependency_graph.items():
        for dep in deps:
            if isinstance(dep, str):
                key = _resolve(dep, known)
                if key is not None:
                    reverse_deps.setdefault(key, set()).add(os.path.normpath(cid))

    # BFS: for each changed component, propagate upward to dependents
    queue = list(changed_set)
    while queue:
        current = queue.pop(0)
        for dependent in reverse_deps.get(current, set()):
            if dependent not in affected:
                affected.add(dependent)
                queue.append(dependent)

    return sorted(names[key] for key in affected)


def build_dependency_graph_from_contracts(
    contracts_dir: Path,
) -> dict[str, list[str]]:
    """Build a dependency graph from contract JSON files on disk.

    Reads contracts/{cid}/interface.json and extracts the dependencies list.

    Returns:
        Dict mapping component_id -> list of dependency component_ids.
    """
    # Exact dependency targets include clean components without contracts.
    graph: dict[str, list[str]] = {}
    if contracts_dir.name == "contracts":
        graph.update({cid: [] for cid in _component_paths(contracts_dir.parent)})
    if not contracts_dir.exists():
        return graph

    if contracts_dir.name != "contracts":
        graph.update({d.name: [] for d in contracts_dir.iterdir() if d.is_dir()})
    for cid in graph:
        interface_path = contracts_dir / cid / "interface.json"
        if not interface_path.exists():
            continue
        try:
            data = json.loads(interface_path.read_text())
            deps = data.get("dependencies") if isinstance(data, dict) else None
            graph[cid] = (
                [dep for dep in deps if isinstance(dep, str)]
                if isinstance(deps, list) else []
            )
        except (OSError, ValueError):
            graph[cid] = []

    return graph
