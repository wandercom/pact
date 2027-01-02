"""Wavefront scheduling — dependency-driven execution.

Instead of phase-locked execution (all contracts, then all tests, then all implementations),
wavefront scheduling advances each component through its own phase pipeline as soon as
its dependencies are satisfied.

Example for tree with components A(root), B(leaf), C(leaf), D(depends on B):
  Wave 1: Contract B, Contract C (parallel - both are leaves, no deps)
  Wave 2: Test B, Test C, Contract D (parallel - B,C contracts done; D deps satisfied)
  Wave 3: Implement B, Implement C, Test D (parallel)
  Wave 4: Implement D (B done, D tests done)
  Wave 5: Integrate A (all children done)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from threading import RLock

from pact.schemas import DecompositionTree


class ComponentPhase(StrEnum):
    """Phases a component progresses through."""
    PENDING = "pending"
    CONTRACT = "contract"
    TEST = "test"
    IMPLEMENT = "implement"
    INTEGRATE = "integrate"
    COMPLETE = "complete"


# Phase ordering for progression
PHASE_ORDER = [
    ComponentPhase.PENDING,
    ComponentPhase.CONTRACT,
    ComponentPhase.TEST,
    ComponentPhase.IMPLEMENT,
    ComponentPhase.INTEGRATE,
    ComponentPhase.COMPLETE,
]


def _freeze(value: object) -> object:
    """Keep YAML keys and scalars intact while freezing nested containers."""
    if isinstance(value, dict):
        return (dict, frozenset((_freeze(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_freeze(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return (set, frozenset(_freeze(item) for item in value))
    return value


@dataclass
class ComponentState:
    """Tracks a single component's phase progress."""
    component_id: str
    current_phase: ComponentPhase = ComponentPhase.PENDING
    is_leaf: bool = True
    dependencies: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    contract_snapshot: object = field(default=None, repr=False)


class WavefrontScheduler:
    """Dependency-driven execution scheduler.

    Fan out independent work, serialize dependencies.
    """

    def __init__(
        self,
        tree: DecompositionTree,
        max_concurrent: int = 4,
    ):
        self._advance_lock = RLock()
        # Contract serialization can call back into readiness from another
        # thread. Only guard publication of the changes that affect a scan.
        self._ready_lock = RLock()
        self._ready_revision = 0
        self._registered_dependencies: dict[str, tuple[str, ...]] = {}
        self.tree = tree
        self.max_concurrent = max_concurrent
        self.states: dict[str, ComponentState] = {}

        # Initialize component states from tree
        for node_id, node in tree.nodes.items():
            # Children gate integration. Contract dependencies are registered separately.
            self.states[node_id] = ComponentState(
                component_id=node_id,
                current_phase=ComponentPhase.PENDING,
                is_leaf=len(node.children) == 0,
                dependencies=[],  # Set externally via set_dependencies
                children=list(node.children),
            )

    def set_dependencies(self, component_id: str, deps: list[str]) -> None:
        """Set contract-level dependencies for a component."""
        with self._ready_lock:
            state = self.states.get(component_id)
            if state is None:
                return
            # The live list may already have been edited. Check both its last
            # registration and its current contents against the new decision.
            registered = tuple(deps)
            phase = self._next_phase(state)
            if phase == ComponentPhase.CONTRACT or phase == ComponentPhase.IMPLEMENT:
                previous = self._registered_dependencies.get(component_id, ())
                allowed = self._dependencies_ready(registered, phase)
                if (
                    self._dependencies_ready(previous, phase) != allowed
                    or self._dependencies_ready(tuple(state.dependencies), phase) != allowed
                ):
                    self._ready_revision += 1
            self._registered_dependencies[component_id] = registered
            state.dependencies = deps

    def compute_ready_set(self) -> list[tuple[str, str]]:
        """Return list of (component_id, phase) pairs ready to execute.

        A component is ready for its next phase when:
          - CONTRACT: component is PENDING and all registered dependencies
                      in the scheduler have completed CONTRACT
          - TEST: component's CONTRACT phase is complete
          - IMPLEMENT: component's TEST phase is complete AND
                       all dependencies have completed IMPLEMENT
          - INTEGRATE: parent has implemented and all children are complete
          - COMPLETE: automatic after leaf implementation, otherwise after integration

        Postconditions:
          - No two entries have a blocking dependency relationship
          - Max concurrency respects max_concurrent_agents
          - Result is sorted by dependency depth (leaves first)
        """
        # A callback can unblock a component we already skipped. Let updates
        # run during the scan, but only return a result from one revision.
        while True:
            with self._ready_lock:
                revision = self._ready_revision

            ready: list[tuple[str, str]] = []
            dependency_checks: list[tuple[str, ComponentPhase, bool]] = []
            for cid, state in self.states.items():
                if state.current_phase == ComponentPhase.COMPLETE:
                    continue

                next_phase = self._next_phase(state)
                if next_phase is None:
                    continue

                allowed = self._can_advance(cid, next_phase)
                if next_phase in (ComponentPhase.CONTRACT, ComponentPhase.IMPLEMENT):
                    dependency_checks.append((cid, next_phase, allowed))
                if allowed:
                    ready.append((cid, next_phase.value))

            if not self._dependencies_unchanged(dependency_checks):
                continue
            with self._ready_lock:
                if revision == self._ready_revision:
                    break

        # Sort by depth (leaves first = higher depth first in tree, or just by phase priority)
        # Sort leaves before parents, then alphabetically for stability
        ready.sort(key=lambda x: (
            0 if self.states[x[0]].is_leaf else 1,
            PHASE_ORDER.index(ComponentPhase(x[1])),
            x[0],
        ))

        # Respect max_concurrent
        if len(ready) > self.max_concurrent:
            ready = ready[:self.max_concurrent]

        return ready

    def advance(self, component_id: str, completed_phase: str) -> None:
        """Record phase completion for a component.

        Side effects:
          - Updates component state
          - May unblock downstream components
        """
        with self._advance_lock:
            self._advance(component_id, completed_phase)

    def _advance(self, component_id: str, completed_phase: str) -> None:
        if component_id not in self.states:
            return

        phase = ComponentPhase(completed_phase)
        snapshot = None
        if phase == ComponentPhase.CONTRACT:
            contract = self.tree.nodes[component_id].contract
            if contract is not None:
                snapshot = _freeze(contract.model_dump())

        # Snapshotting can itself trigger another completion. Compare against
        # the latest state and keep the comparison and update under one lock.
        state = self.states[component_id]
        if state.is_leaf and not state.children:
            if phase == ComponentPhase.INTEGRATE:
                return
            if phase == ComponentPhase.IMPLEMENT:
                phase = ComponentPhase.COMPLETE

        if phase == ComponentPhase.CONTRACT:
            if snapshot != state.contract_snapshot:
                # Publish both together so a retry cannot see stale progress
                # paired with the replacement contract.
                with self._ready_lock:
                    self._ready_revision += 1
                    self.states[component_id] = replace(
                        state,
                        current_phase=ComponentPhase.CONTRACT,
                        contract_snapshot=snapshot,
                    )
                return

        if PHASE_ORDER.index(phase) > PHASE_ORDER.index(state.current_phase):
            with self._ready_lock:
                self._ready_revision += 1
                state.current_phase = phase

    def is_complete(self) -> bool:
        """Check if all components have completed."""
        return all(
            s.current_phase == ComponentPhase.COMPLETE
            for s in self.states.values()
        )

    def _next_phase(self, state: ComponentState) -> ComponentPhase | None:
        """Determine the next phase for a component."""
        current_idx = PHASE_ORDER.index(state.current_phase)
        if current_idx >= len(PHASE_ORDER) - 1:
            return None

        next_phase = PHASE_ORDER[current_idx + 1]

        # Skip INTEGRATE for leaves (they go straight to COMPLETE after IMPLEMENT)
        if next_phase == ComponentPhase.INTEGRATE and state.is_leaf and not state.children:
            next_phase = ComponentPhase.COMPLETE

        return next_phase

    def _dependencies_unchanged(self, checks: list[tuple[str, ComponentPhase, bool]]) -> bool:
        # In-place edits can bypass set_dependencies and repeat during both
        # scans. Recheck all users of a shared list against one read, keeping
        # the live references to catch edits while we check other lists.
        observed: dict[int, tuple[str, ...]] = {}
        sources: list[tuple[ComponentState, list[str], ComponentPhase, bool]] = []
        for cid, phase, allowed in checks:
            state = self.states[cid]
            deps = state.dependencies
            key = id(deps)
            if key not in observed:
                observed[key] = tuple(deps)
            if self._dependencies_ready(observed[key], phase) != allowed:
                return False
            sources.append((state, deps, phase, allowed))

        for state, deps, phase, allowed in sources:
            # Follow a replacement even if it was equal when registered.
            latest = tuple(deps)
            current = state.dependencies
            if current is not deps:
                latest = tuple(current)
            if latest != observed[id(deps)] and self._dependencies_ready(latest, phase) != allowed:
                return False
        return True

    def _dependencies_ready(self, deps: tuple[str, ...], phase: ComponentPhase) -> bool:
        """Check a fixed sequence of IDs against live prerequisite phases."""
        required = PHASE_ORDER.index(phase)
        for dep_id in deps:
            dep = self.states.get(dep_id)
            if dep is not None and PHASE_ORDER.index(dep.current_phase) < required:
                return False
        return True

    def _can_advance(self, component_id: str, target_phase: ComponentPhase) -> bool:
        """Check if a component can advance to target_phase."""
        state = self.states[component_id]

        if target_phase == ComponentPhase.CONTRACT:
            if state.current_phase != ComponentPhase.PENDING:
                return False
            return self._dependencies_ready(tuple(state.dependencies), target_phase)

        if target_phase == ComponentPhase.TEST:
            # Must have completed CONTRACT
            return state.current_phase == ComponentPhase.CONTRACT

        if target_phase == ComponentPhase.IMPLEMENT:
            # Must have completed TEST, and all deps must be IMPLEMENT or beyond
            if state.current_phase != ComponentPhase.TEST:
                return False
            return self._dependencies_ready(tuple(state.dependencies), target_phase)

        if target_phase == ComponentPhase.INTEGRATE:
            # For parents: all children must be COMPLETE
            if state.current_phase != ComponentPhase.IMPLEMENT:
                return False
            for child_id in state.children:
                child = self.states.get(child_id)
                if child and child.current_phase != ComponentPhase.COMPLETE:
                    return False
            return True

        if target_phase == ComponentPhase.COMPLETE:
            # Leaves: after IMPLEMENT. Parents: after INTEGRATE.
            if state.is_leaf and not state.children:
                return state.current_phase == ComponentPhase.IMPLEMENT
            return state.current_phase == ComponentPhase.INTEGRATE

        return False
