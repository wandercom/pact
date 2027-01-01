"""Architectural assessment engine — mechanical codebase analysis.

Analyzes a Python codebase for structural friction: shallow modules,
hub dependencies, tight coupling, scattered logic, and test coverage
gaps. No LLM calls required. Uses stdlib ast for parsing.

Usage:
    from pact.assessor import assess_codebase, render_assessment_markdown
    report = assess_codebase(Path("src/myproject"))
    print(render_assessment_markdown(report))
"""

from __future__ import annotations

import ast
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.util import resolve_name
from pathlib import Path

from pact.schemas_assess import (
    AssessmentCategory,
    AssessmentFinding,
    AssessmentReport,
    ModuleMetrics,
)
from pact.schemas_tasks import FindingSeverity

logger = logging.getLogger(__name__)

# Directories to skip during discovery
SKIP_DIRS = frozenset({
    "__pycache__", ".git", ".hg", ".svn", "node_modules", "venv", ".venv",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
    "egg-info", ".eggs", ".pact",
})

# Default thresholds for findings
DEFAULT_THRESHOLDS: dict[str, float] = {
    "shallow_depth_ratio": 5.0,
    "shallow_min_interface": 3,
    "hub_fan_in_warning": 8,
    "hub_fan_in_error": 15,
    "scattered_import_info": 5,
    "scattered_import_warning": 10,
}


def _next_id(counter: list[int]) -> str:
    counter[0] += 1
    return f"A{counter[0]:03d}"


# ── Module Discovery ───────────────────────────────────────────────


def _discover_modules(root: Path) -> list[Path]:
    """Walk directory tree and return Python source files."""
    modules: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        # Skip files in excluded directories
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        # Skip empty __init__.py files (they're structural, not modules)
        if path.name == "__init__.py" and path.stat().st_size < 50:
            continue
        modules.append(path)
    return modules


# ── Module Parsing ─────────────────────────────────────────────────


def _count_loc(source: str) -> int:
    """Count non-empty, non-comment lines."""
    count = 0
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            count += 1
    return count


def _extract_imports(tree: ast.Module) -> list[tuple[str, list[str]]]:
    """Extract import statements from an AST.

    Returns list of (module_name, [imported_names]) tuples.
    For `import X`, imported_names is empty.
    For `from X import a, b`, imported_names is ['a', 'b'].
    Relative bases retain their leading dots, including a bare `.` or `..`.
    """
    imports: list[tuple[str, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((alias.name, []))
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            imports.append((module, [alias.name for alias in node.names]))
    return imports


def _parse_module(path: Path, root: Path) -> ModuleMetrics:
    """Parse a Python module and compute metrics."""
    rel_path = str(path.relative_to(root))
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ModuleMetrics(path=rel_path)

    loc = _count_loc(source)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ModuleMetrics(path=rel_path, loc=loc)

    public_functions = 0
    public_classes = 0

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                public_functions += 1
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                public_classes += 1

    interface_size = public_functions + public_classes
    depth_ratio = loc / max(1, interface_size)

    return ModuleMetrics(
        path=rel_path,
        loc=loc,
        public_functions=public_functions,
        public_classes=public_classes,
        interface_size=interface_size,
        depth_ratio=depth_ratio,
    )


# ── Import Graph ───────────────────────────────────────────────────


def _module_path_to_import_name(path: Path, root: Path) -> str:
    """Convert a file path to a dotted module name relative to root.

    e.g., src/pact/health.py relative to src/pact -> health
    """
    rel = path.relative_to(root)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import(
    module_name: str,
    known_modules: dict[str, str],
) -> str | None:
    """Resolve a dotted import name to a file path if it's intra-project.

    known_modules maps dotted module names to relative file paths.
    Returns the file path if found, None if it's external.
    """
    # Direct match
    if module_name in known_modules:
        return known_modules[module_name]

    # Try progressively shorter prefixes (e.g., pact.health -> pact)
    parts = module_name.split(".")
    for i in range(len(parts), 0, -1):
        prefix = ".".join(parts[:i])
        if prefix in known_modules:
            return known_modules[prefix]

    return None


def _import_base(module: str, package: str, root_alias: str | None) -> str:
    """Normalize imports to dotted paths relative to the assessed directory."""
    if module.startswith("."):
        # Anchor relative imports even when the package is the root itself.
        anchor = f"root.{package}" if package else "root"
        return resolve_name(module, anchor).partition(".")[2]
    prefix, _, rest = module.partition(".")
    return rest if prefix == root_alias else module


@dataclass(frozen=True)
class _Child:
    """A module re-exported by its own package."""

    name: str
    conditional: bool = False


@dataclass(frozen=True, eq=False)
class _Choice:
    """Short-circuit paths may agree on truth but select different objects."""

    truth: bool | None
    options: tuple[object, ...]


def _either(a: object, b: object) -> object:
    """What two paths agree on. Code that can still run stays a possible value."""
    # Equal but distinct dictionaries can be mutated through different aliases.
    if a is b or (not isinstance(a, dict) and a == b):
        return a
    options = {
        id(item): item for value in (a, b)
        for item in (value.options if isinstance(value, _Choice) else (value,))
    }
    if not any(isinstance(item, (ast.FunctionDef, ast.GeneratorExp)) for item in options.values()):
        return None
    if isinstance(a, _Choice) and len(a.options) == len(options):
        return a  # Nothing new, and the same object lets repeated merges settle.
    return _Choice(None, tuple(options.values()))


@dataclass
class _BindingState:
    """One possible point in an initializer, including its import cache."""

    names: dict[str, object] = field(default_factory=dict)
    loaded: set[str] = field(default_factory=set)
    local: dict[str, object] = field(default_factory=dict)
    # What code that left the analysis can still rebind, and what it can reach.
    writers: set[str] = field(default_factory=set)
    shared: set[object] = field(default_factory=set)

    def copy(self) -> _BindingState:
        return _BindingState(
            self.names.copy(), self.loaded.copy(), self.local.copy(),
            self.writers.copy(), self.shared.copy(),
        )

    def export(self, name: str) -> object:
        if name in self.names:
            return self.names[name]
        if "*" in self.names or "__getattr__" in self.names:
            return None
        return _Child(name)

    def child_on_import(self, name: str) -> bool:
        """An explicit import only replaces a value on the first load."""
        value = self.export(name)
        first = name not in self.loaded and "*" not in self.loaded
        return first or (isinstance(value, _Child) and value.name == name)

    def merge(self, other: _BindingState) -> _BindingState:
        """Keep a child only if every reachable branch leaves it available."""
        names = {
            name: _either(self.export(name), other.export(name))
            for name in self.names.keys() | other.names.keys()
        }
        loaded = self.loaded | other.loaded
        for name in loaded & names.keys():
            # If only the paths that haven't loaded the child still shadow
            # it, a subsequent unconditional import will expose it everywhere.
            if names[name] is None and self.child_on_import(name) and other.child_on_import(name):
                names[name] = _Child(name, conditional=True)
        local = {
            name: _either(self.local.get(name), other.local.get(name))
            for name in self.local.keys() | other.local.keys()
        }
        return _BindingState(
            names, loaded, local, self.writers | other.writers, self.shared | other.shared,
        )


class _Flow(dict[str, _BindingState]):
    """Merge paths with the same exit and retain the others for their handlers."""

    def add(self, reason: str, state: _BindingState) -> None:
        self[reason] = self[reason].merge(state) if reason in self else state

    def include(self, paths: _Flow) -> None:
        for reason, state in paths.items():
            self.add(reason, state)

    def redirect(self, reason: str, destination: str) -> None:
        if reason in self:
            self.add(destination, self.pop(reason))


class _TooComplex(Exception):
    """The initializer needs more steps than the analysis is willing to take."""


class _Element(ast.Expr):
    """What a comprehension hands to its container or its consumer."""


_Comprehension = (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)
_Definition = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class _PackageBindings(ast.NodeVisitor):
    """Track possible runtime bindings in an initializer, without importing it.

    An absent name or a same-name child lets a reader depend on the child.
    Any other value, including an unknown one (None), belongs to the package.
    Retain simple guard values so type-only branches do not introduce bindings.

    Only a name that no reachable path can bind goes to the child. Whatever
    the analysis does not follow is treated as code that may fail where it
    stands, and that may use any function, mapping or namespace handed to it.
    """

    _typing = object()
    _namespace = object()
    _consumers = frozenset({
        "all", "any", "dict", "frozenset", "list", "max", "min", "next",
        "set", "sorted", "sum", "tuple",
    })
    # Ways to reach a module namespace other than by assigning a name.
    _dynamic = frozenset({
        "__builtins__", "__delattr__", "__dict__", "__globals__", "__import__",
        "__setattr__", "delattr", "eval", "exec", "f_globals", "f_locals", "globals",
        "import_module", "locals", "modules", "setattr", "vars",
    })
    _readers = frozenset({"copy", "get", "items", "keys", "values"})
    # Nodes that neither call anything nor fail once their parts are evaluated.
    _quiet = (
        ast.Delete, ast.Expr, ast.Global, ast.List, ast.Nonlocal, ast.Pass, ast.Slice, ast.Tuple,
    )
    _rounds = 64
    _steps = 200_000

    def __init__(
        self, package: str, root_alias: str | None, project: frozenset[str] = frozenset(),
    ) -> None:
        self.package = package
        self.root_alias = root_alias
        self.project = project
        self.imported_children: set[str] = set()
        self.flow = _Flow(normal=_BindingState())
        self._try_depth = 0
        self._calls: set[ast.AST] = set()
        self._globals: set[str] | None = None
        self._shadowed: frozenset[str] = frozenset()
        self._origin: dict[ast.AST, set[str] | None] = {}
        self._reached: dict[ast.AST, tuple[set[str], set[str]]] = {}
        self._budget = self._steps

    @property
    def state(self) -> _BindingState:
        return self.flow["normal"]

    def _scope(self, name: str, state: _BindingState | None = None) -> dict[str, object]:
        if state is None:
            state = self.state
        if self._globals is None or name in self._globals:
            return state.names
        return state.local

    def _lookup(self, name: str) -> object:
        return self._scope(name).get(name, self.state.names.get(name))

    def _bound(self, name: str) -> bool:
        return name in self._scope(name) or name in self.state.names

    def exposes_child(self, name: str) -> bool:
        return "normal" in self.flow and self.state.export(name) == _Child(name)

    def visit(self, node: ast.AST) -> object:
        self._budget -= 1
        if self._budget < 0:
            raise _TooComplex
        return super().visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        # The parts are evaluated in order, and their values go out of sight.
        for child in ast.iter_child_nodes(node):
            self._escape(self.visit(child))
        if isinstance(node, (ast.expr, ast.stmt)) and not isinstance(node, self._quiet):
            self._risk()

    def _visit_all(self, nodes: Sequence[ast.AST]) -> None:
        for node in nodes:
            if "normal" not in self.flow:
                break
            self.visit(node)

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_all(node.body)

    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)

    def visit__Element(self, node: _Element) -> None:
        self._escape(self.visit(node.value))

    # ── Code outside the analysis ──────────────────────────────────

    def _may_raise(self) -> None:
        # A handler sees the bindings as they are when the operation fails.
        if self._try_depth and "normal" in self.flow:
            self.flow.add("raise", self.state.copy())

    def _risk(self) -> None:
        """Unknown code runs here. It can fail, or use whatever has escaped."""
        if "normal" not in self.flow:
            return
        for item in list(self.state.shared):
            self._escape(self._lookup(item) if isinstance(item, str) else item)
        # Each value it can replace is released first, which can add to the list.
        released: set[str] = set()
        while "*" not in self.state.writers and self.state.writers - released:
            for name in self.state.writers - released:
                released.add(name)
                self._unbind(name)
        if "*" in self.state.writers:
            self._forget()
        self._may_raise()

    def _unbind(self, name: str) -> None:
        """Other code may have replaced this package name, or removed it."""
        self._escape(self.state.names.get(name))
        self.state.names[name] = None

    def _forget(self) -> None:
        """Nothing is known about any package name, only what their values can still do."""
        state = self.state
        values = list(state.names.values())
        state.names = {"*": None}
        for value in values:
            self._escape(value)

    def _open_namespace(self) -> None:
        """The package namespace can now be changed behind the analysis."""
        self.state.writers.add("*")
        self._forget()

    def _escape(self, value: object) -> None:
        """Code outside the analysis may keep this value and use it at any time."""
        if "normal" not in self.flow:
            return
        pending = [value]
        seen: set[int] = set()
        while pending:
            item = pending.pop()
            if item is None or id(item) in seen:
                continue
            seen.add(id(item))
            if isinstance(item, _Choice):
                pending.extend(item.options)
            elif item is self._namespace:
                self._open_namespace()
            elif isinstance(item, dict):
                self._replace_mapping(item)
            elif isinstance(item, ast.GeneratorExp):
                self.state.shared.add(item)
                self._maybe(lambda node=item: self._consume(node))
            elif isinstance(item, (*_Definition, ast.Lambda)):
                # It can run whenever unknown code does: record what it can
                # rebind, and follow the names it can reach from then on.
                writes, reads = self._reach(item)
                state = self.state
                state.writers |= writes
                state.shared |= reads
                pending.extend(self._lookup(name) for name in reads)

    def _escape_contents(self, value: object) -> None:
        """A read-only method hands out what a mapping holds, not the mapping."""
        for item in value.options if isinstance(value, _Choice) else (value,):
            if isinstance(item, dict):
                for inner in list(item.values()):
                    self._escape(inner)
            elif item is not self._namespace:
                self._escape(item)

    def _reach(self, node: ast.AST) -> tuple[set[str], set[str]]:
        """Globals a definition can rebind, and the names its code refers to."""
        if node in self._reached:
            return self._reached[node]
        writes: set[str] = set()
        reads: set[str] = set()
        for item in ast.walk(node):
            if isinstance(item, ast.Global):
                writes.update(item.names)
            elif isinstance(item, ast.Name):
                reads.add(item.id)
                if item.id in self._dynamic:
                    writes.add("*")
            elif isinstance(item, ast.Attribute):
                if item.attr in self._dynamic:
                    writes.add("*")
                elif not isinstance(item.ctx, ast.Load):
                    writes.add(item.attr)  # The object may be this package.
            elif isinstance(item, ast.ImportFrom):
                if any(alias.name in self._dynamic or alias.name == "*" for alias in item.names):
                    writes.add("*")
        self._reached[node] = writes, reads
        return writes, reads

    def _branch(self, start: _BindingState, run: Callable[[], object]) -> _Flow:
        outer = self.flow
        paths = self.flow = _Flow(normal=start)
        try:
            run()
        finally:
            self.flow = outer
        return paths

    def _block(self, nodes: Sequence[ast.AST], start: _BindingState) -> _Flow:
        return self._branch(start, lambda: self._visit_all(nodes))

    def _maybe(self, run: Callable[[], object]) -> None:
        """Unknown code may do this, or leave everything as it is."""
        before = self.flow.pop("normal")
        paths = self._branch(before.copy(), run)
        paths.add("normal", before)
        self.flow.include(paths)

    def _alternatives(self, *branches: Sequence[ast.AST]) -> None:
        before = self.flow.pop("normal")
        for branch in branches:
            self.flow.include(self._block(branch, before.copy()))

    def _apply_effect(self, value: object, effect: Callable[[object], None]) -> None:
        """A call, iteration or write can act on any selected operand."""
        if not isinstance(value, _Choice):
            effect(value)
            return
        outer = self.flow
        before = outer.pop("normal")
        try:
            for option in value.options:
                self.flow = _Flow(normal=before.copy())
                effect(option)
                outer.include(self.flow)
        finally:
            self.flow = outer

    # ── Conditions and loops ───────────────────────────────────────

    def _truth(self, value: object) -> bool | None:
        if isinstance(value, ast.Constant):
            return bool(value.value)
        if isinstance(value, _Choice):
            return value.truth
        if isinstance(value, dict):
            return bool(value)
        if value is self._typing or value is self._namespace:
            return True
        if isinstance(value, _Child) and not value.conditional:
            return True
        if isinstance(value, (ast.GeneratorExp, ast.FunctionDef)):
            return True
        return value if isinstance(value, bool) else None

    def _test(self, node: ast.expr) -> bool | None:
        truth = self._truth(self.visit(node))
        if truth is None:
            self._risk()  # Truth of an unknown object is decided by its own code.
        return truth

    def visit_If(self, node: ast.If) -> None:
        test = self._test(node.test)
        if test is not None:
            self._visit_all(node.body if test else node.orelse)
        else:
            self._alternatives(node.body, node.orelse)

    def visit_IfExp(self, node: ast.IfExp) -> object:
        test = self._test(node.test)
        if test is not None:
            return self.visit(node.body if test else node.orelse)
        for branch in (node.body, node.orelse):
            self._maybe(lambda part=branch: self._escape(self.visit(part)))
        return None

    def visit_Break(self, node: ast.Break) -> None:
        self.flow.redirect("normal", "break")

    def visit_Continue(self, node: ast.Continue) -> None:
        self.flow.redirect("normal", "continue")

    def _iteration(
        self, node: ast.While | ast.For | ast.AsyncFor, head: _BindingState, first: bool,
    ) -> tuple[_Flow, _BindingState | None]:
        """Follow one pass. Return its exits and the bindings that start the next."""

        def run() -> None:
            if isinstance(node, ast.While):
                enters = self._test(node.test)
            else:
                enters = self._nonempty(node.iter)
                if enters is None:
                    self._risk()  # An unknown iterator produces each item with its own code.
                elif enters and not first:
                    enters = None
            if "normal" not in self.flow:
                return
            if enters is not True:
                self.flow.add("else", self.state.copy())
                if enters is False:
                    del self.flow["normal"]
                    return
            if not isinstance(node, ast.While):
                if not isinstance(node.target, ast.Name):
                    self._may_raise()
                self.visit(node.target)
            self._visit_all(node.body)

        paths = self._branch(head.copy(), run)
        paths.redirect("continue", "normal")
        return paths, paths.pop("normal", None)

    def _loop(self, node: ast.While | ast.For | ast.AsyncFor) -> None:
        # A later pass starts from what an earlier one left behind, so follow
        # the changed bindings until they stabilize.
        head = self.flow.pop("normal")
        exits = _Flow()
        first = True
        for _ in range(self._rounds):
            paths, again = self._iteration(node, head, first)
            exits.include(paths)
            if again is None:
                break
            merged = again if first else head.merge(again)
            if not first and merged == head:
                break
            head, first = merged, False
        else:
            raise _TooComplex

        ended = exits.pop("else", None)
        stopped = exits.pop("break", None)
        if ended is not None:
            exits.include(self._block(node.orelse, ended))
        if stopped is not None:
            exits.add("normal", stopped)
        self.flow.include(exits)

    def visit_While(self, node: ast.While) -> None:
        self._loop(node)

    @staticmethod
    def _nonempty(iterable: ast.expr) -> bool | None:
        if isinstance(iterable, (ast.List, ast.Tuple, ast.Set)):
            if not iterable.elts:
                return False
            if any(not isinstance(item, ast.Starred) for item in iterable.elts):
                return True
        return None

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        iterable = self.visit(node.iter)
        self._apply_effect(iterable, self._drain)
        if "normal" in self.flow:
            self._loop(node)

    visit_AsyncFor = visit_For

    def visit_Match(self, node: ast.Match) -> None:
        self._escape(self.visit(node.subject))
        self._risk()
        # A pattern that does not match, or a false guard, falls through to
        # the next case together with whatever the guard changed.
        state = self.flow.pop("normal")
        for case in node.cases:
            paths = self._block([case], state.copy())
            missed = paths.pop("miss", None)
            if missed is not None:
                state = state.merge(missed)
            self.flow.include(paths)
        self.flow.add("normal", state)

    def visit_match_case(self, node: ast.match_case) -> None:
        for pattern in ast.walk(node.pattern):
            if isinstance(pattern, (ast.MatchAs, ast.MatchStar)) and pattern.name:
                self._scope(pattern.name)[pattern.name] = None
            elif isinstance(pattern, ast.MatchMapping) and pattern.rest:
                self._scope(pattern.rest)[pattern.rest] = None
            elif isinstance(pattern, (ast.MatchValue, ast.MatchClass)):
                # Comparing with a value or a class runs the subject's own code.
                self.visit(pattern.value if isinstance(pattern, ast.MatchValue) else pattern.cls)
                self._risk()
        if node.guard is not None:
            test = self._test(node.guard)
            if test is not True:
                self.flow.add("miss", self.state.copy())
                if test is False:
                    del self.flow["normal"]
        self._visit_all(node.body)

    # ── Failures ───────────────────────────────────────────────────

    def visit_Raise(self, node: ast.Raise) -> None:
        self.generic_visit(node)
        self.flow.redirect("normal", "raise")

    @staticmethod
    def _catches_all(exc: ast.expr | None, state: _BindingState) -> bool:
        if exc is None:
            return True
        if not isinstance(exc, ast.Name) or exc.id != "BaseException":
            return False
        # The package may have given the name another meaning.
        return not any(
            name in scope for scope in (state.names, state.local) for name in (exc.id, "*")
        )

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        self._try_depth += 1
        try:
            paths = self._block(node.body, self.flow.pop("normal"))
        finally:
            self._try_depth -= 1
        # Any operation in the suite may be the one that fails, with any
        # exception, so every handler can start from any of those points.
        failure = paths.pop("raise", None) if node.handlers else None
        if "normal" in paths:
            paths.include(self._block(node.orelse, paths.pop("normal")))
        for handler in node.handlers:
            if failure is None:
                break
            paths.include(self._block([handler], failure.copy()))
            if self._catches_all(handler.type, failure):
                failure = None
        if failure is not None:
            paths.add("raise", failure)  # No handler is certain to catch it.

        if not node.finalbody:
            self.flow.include(paths)
            return
        # A finally suite also runs when leaving through a break or return.
        for reason, state in paths.items():
            exits = self._block(node.finalbody, state)
            if reason != "normal":
                exits.redirect("normal", reason)
            self.flow.include(exits)

    visit_TryStar = visit_Try

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self._escape(self.visit(node.type))
        if node.name:
            self._scope(node.name)[node.name] = None
        self._visit_all(node.body)
        if node.name:
            for state in self.flow.values():
                self._scope(node.name, state).pop(node.name, None)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            self._escape(self.visit(item.context_expr))
            self._risk()
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
        if "normal" not in self.flow:
            return
        # Leaving the suite calls the manager, which can swallow a failure
        # raised anywhere inside it. The statements after that point are skipped.
        self._try_depth += 1
        try:
            paths = self._block(node.body, self.flow.pop("normal"))
        finally:
            self._try_depth -= 1
        if "raise" in paths:
            paths.add("normal", paths["raise"].copy())
        self.flow.include(paths)
        self._risk()

    visit_AsyncWith = visit_With

    # ── Imports and names ──────────────────────────────────────────

    def _in_project(self, module: str) -> bool:
        top = module.partition(".")[0]
        return not top or top == self.root_alias or top in self.project

    def _load_child(self, module: str) -> object:
        """The first explicit load installs the child on its parent package."""
        base = _import_base(module, self.package, self.root_alias)
        prefix = f"{self.package}." if self.package else ""
        if not base.startswith(prefix) or (not prefix and module == base):
            return None
        name, _, nested = base.removeprefix(prefix).partition(".")
        if not name:
            return None
        state = self.state
        if state.child_on_import(name):
            state.names[name] = _Child(name)
        elif name not in state.loaded:
            state.names[name] = None  # Other project code may have loaded it already.
        state.loaded.add(name)
        return None if nested else state.export(name)

    def _is_typing(self, module: str) -> bool:
        return module in ("typing", "typing_extensions") and module not in self.project

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._risk()
            local = alias.asname or alias.name.split(".")[0]
            child = self._load_child(alias.name)
            if self._in_project(alias.name):
                self.state.loaded.add("*")  # A project module can import any other.
            if self._is_typing(alias.name):
                value = self._typing
            else:
                value = child if alias.asname else None
            self._scope(local)[local] = value

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        source = "." * node.level + (node.module or "")
        module = _import_base(source, self.package, self.root_alias)
        self._risk()
        self._load_child(source)
        if self._in_project(source):
            self.state.loaded.add("*")
        for index, alias in enumerate(node.names):
            if index:
                self._risk()
            local = alias.asname or alias.name
            if alias.name == "*":
                self._forget()
                continue
            if alias.name in self._dynamic:
                self._open_namespace()
            if self._is_typing(source) and alias.name == "TYPE_CHECKING":
                value = False
            elif module == self.package:
                value = self.state.export(alias.name)
                if value == _Child(alias.name):
                    self.imported_children.add(alias.name)
                    self.state.names[alias.name] = value
                if value is None or isinstance(value, _Child):
                    self.state.loaded.add(alias.name)  # Loaded now, unless it was bound.
            else:
                value = None
            self._scope(local)[local] = value

    def visit_Name(self, node: ast.Name) -> object:
        name = node.id
        if name in self._shadowed:  # The variable of a comprehension stays inside it.
            return None
        scope = self._scope(name)
        if isinstance(node.ctx, ast.Store):
            scope[name] = None
            return None
        value = self._lookup(name)
        for option in value.options if isinstance(value, _Choice) else (value,):
            if option is None or isinstance(option, _Child):
                self._may_raise()  # It may not be bound on every path that gets here.
                break
        if isinstance(node.ctx, ast.Del):
            scope.pop(name, None)
            return None
        if name in self._dynamic and not self._bound(name):
            self._open_namespace()
        return value

    def _bind(self, target: ast.expr, value: object) -> None:
        if isinstance(target, ast.Name) and target.id not in self._shadowed:
            self._scope(target.id)[target.id] = value
        elif isinstance(target, ast.Subscript):
            self._assign_item(target, value)
        else:
            self._escape(value)
            if not isinstance(target, ast.Attribute):
                self._may_raise()  # Unpacking fails before anything is bound.
            self.visit(target)

    def visit_Assign(self, node: ast.Assign | ast.NamedExpr) -> object:
        value = self.visit(node.value)
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            self._bind(target, value)
        return value

    visit_NamedExpr = visit_Assign

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        # An annotation alone does not assign a value. Evaluating it still runs code.
        if node.value is not None:
            self._bind(node.target, self.visit(node.value))
        self._escape(self.visit(node.annotation))

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        # An in-place operator can change the old object, which other names may share.
        target = node.target
        if isinstance(target, ast.Name):
            self._escape(self.visit(ast.Name(id=target.id, ctx=ast.Load())))
        self._escape(self.visit(node.value))
        self._risk()
        self.visit(target)

    def _assign_item(self, target: ast.Subscript, value: object) -> None:
        mapping = self.visit(target.value)
        key = self.visit(target.slice)
        known = isinstance(key, ast.Constant)

        def assign(item: object) -> None:
            if item is self._namespace:
                if known and isinstance(key.value, str):
                    self.state.names[key.value] = value
                else:
                    self._forget()
            elif isinstance(item, dict):
                self._replace_mapping(item, {**item, key.value: value} if known else None)
                if not known:
                    self._escape(value)
            else:
                self._escape(value)  # Stored in an object the analysis does not follow.

        self._apply_effect(mapping, assign)
        if not known or not (isinstance(mapping, dict) or mapping is self._namespace):
            self._risk()

    def _replace_mapping(
        self, mapping: object, updated: dict[object, object] | None = None,
    ) -> None:
        if not isinstance(mapping, dict):
            return

        def holds(value: object, seen: set[int]) -> bool:
            if id(value) in seen:
                return False
            seen.add(id(value))
            if isinstance(value, _Choice):
                return any(v is mapping or holds(v, seen) for v in value.options)
            if isinstance(value, dict):
                return any(v is mapping or holds(v, seen) for v in value.values())
            return False

        # A mutation affects every alias in this branch, but no other branch.
        lost = [mapping] if updated is None else []
        for scope in (self.state.names, self.state.local):
            for name, current in scope.items():
                if current is mapping:
                    scope[name] = updated
                elif holds(current, set()):
                    scope[name] = None
                    lost.append(current)
        # What an unknown value held can still be reached through it.
        for value in lost:
            for item in value.options if isinstance(value, _Choice) else value.values():
                if item is not mapping:
                    self._escape(item)

    # ── Definitions ────────────────────────────────────────────────

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            self._escape(self.visit(decorator))
        self.visit(node.args)
        if node.returns is not None:
            self._escape(self.visit(node.returns))
        # Save plain synchronous helpers for direct calls. Defining one does
        # not execute its body, nor does constructing a coroutine. A decorator
        # receives the function and decides what the name refers to.
        helper = isinstance(node, ast.FunctionDef) and not node.decorator_list
        if not helper:
            self._escape(node)
            if node.decorator_list:
                self._risk()
        self._scope(node.name)[node.name] = node if helper else None

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        self._escape(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for part in (*node.decorator_list, *node.bases):
            self._escape(self.visit(part))
        self._visit_all(node.keywords)
        # The suite runs now, in a namespace of its own. Only a name it
        # declares global reaches the package.
        declared, bound, _ = self._scope_names(node.body)
        caller = self._suspend()
        start = self.flow.pop("normal")
        start.local = caller.copy()

        def suite() -> None:
            self._visit_all(node.body)
            for name in bound:  # Its attributes are reachable through the class.
                if "normal" in self.flow:
                    self._escape(self.state.local.get(name))

        outer = self._globals
        self._globals = declared
        try:
            paths = self._branch(start, suite)
        finally:
            self._globals = outer
        for state in paths.values():
            state.local = caller.copy()
        self.flow.include(paths)
        if "normal" in self.flow:
            self._escape(node)  # Creating the class and using it run its methods.
            self._risk()
            self._scope(node.name)[node.name] = None

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.GeneratorExp:
        # Only the outermost iterable is evaluated when creating a generator.
        first = node.generators[0].iter
        self._escape(self.visit(first))
        if self._nonempty(first) is None:
            self._risk()
        self._origin[node] = self._globals
        return node

    def visit_ListComp(self, node: ast.ListComp | ast.SetComp | ast.DictComp) -> None:
        self._origin[node] = self._globals
        self._consume(node)
        if not isinstance(node, ast.ListComp):
            self._risk()  # A set or a mapping hashes what it collects.

    visit_SetComp = visit_ListComp
    visit_DictComp = visit_ListComp

    def _drain(self, node: object) -> None:
        """A consumer or a loop runs a generator, unless something already has."""
        if not isinstance(node, ast.GeneratorExp):
            return
        if node in self.state.shared:
            self._maybe(lambda: self._consume(node))
        else:
            self._consume(node)
            if "normal" in self.flow:
                self.state.shared.add(node)

    def _consume(self, node: object) -> None:
        """Run a comprehension as the loops it stands for, where it was written."""
        if not isinstance(node, _Comprehension) or node in self._calls:
            return
        parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        body: list[ast.stmt] = [_Element(value=part) for part in parts]
        targets: set[str] = set()
        for clause in reversed(node.generators):
            targets.update(n.id for n in ast.walk(clause.target) if isinstance(n, ast.Name))
            for condition in reversed(clause.ifs):
                body = [ast.If(test=condition, body=body, orelse=[])]
            body = [ast.For(target=clause.target, iter=clause.iter, body=body, orelse=[])]

        outer = self._globals, self._shadowed
        # The loop variables are local, so they neither bind nor read a package name.
        self._globals = self._origin.get(node, self._globals)
        self._shadowed = self._shadowed | targets
        self._calls.add(node)
        try:
            self._visit_all(body)
        finally:
            self._calls.discard(node)
            self._globals, self._shadowed = outer

    # ── Values ─────────────────────────────────────────────────────

    def visit_Constant(self, node: ast.Constant) -> ast.Constant | bool:
        return node.value if isinstance(node.value, bool) else node

    def visit_Attribute(self, node: ast.Attribute) -> bool | None:
        value = self.visit(node.value)
        if node.attr in self._dynamic:
            self._open_namespace()
        if not isinstance(node.ctx, ast.Load):
            # The object may be this package, however it was obtained.
            self._escape(value)
            self._unbind(node.attr)
            self._risk()
            return None
        if value is self._typing and node.attr == "TYPE_CHECKING":
            return False
        # Any other method can change its object or hand it to other code.
        if node.attr in self._readers:
            self._escape_contents(value)
        else:
            self._escape(value)
        self._risk()
        return None

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.Constant | bool | None:
        value = self.visit(node.operand)
        if isinstance(node.op, ast.Not):
            truth = self._truth(value)
            if truth is None:
                self._risk()
                return None
            return not truth
        # A signed number is a unary expression, even for a literal like -1.
        number = value.value if isinstance(value, ast.Constant) else value
        if isinstance(number, (int, float, complex)):
            if isinstance(node.op, ast.USub):
                return ast.Constant(value=-number)
            if isinstance(node.op, ast.UAdd):
                return ast.Constant(value=+number)
        self._escape(value)
        self._risk()
        return None

    def visit_BoolOp(self, node: ast.BoolOp | ast.Compare) -> object:
        # Chained comparisons short-circuit like "and", reusing the middle operand.
        if isinstance(node, ast.Compare):
            left = self.visit(node.left)
            operands = node.comparators
            stop = False
        else:
            left = None
            operands = node.values
            stop = isinstance(node.op, ast.Or)
        skipped = None
        choices: list[object] = []
        value = None
        for index, operand in enumerate(operands):
            value = self.visit(operand)
            if isinstance(node, ast.Compare):
                value, left = self._compare(left, node.ops[index], value), value
            if index == len(operands) - 1:
                break
            truth = self._truth(value)
            if truth is None and isinstance(node, ast.BoolOp):
                # Literal size decides this step only. The container can change.
                truth = self._nonempty(operand)
            if truth is stop:
                break
            if truth is None:
                self._risk()
                # A later assignment expression may be short-circuited.
                choices.append(value)
                if skipped is None:
                    skipped = self.state.copy()
                else:
                    skipped = skipped.merge(self.state)

        # and/or return an operand. Its truth alone cannot stand in for its value.
        if skipped is None:
            return value
        self.flow["normal"] = skipped.merge(self.state)
        # Flatten repeated choices by identity so distinct mutable aliases survive.
        options = {
            id(item): item for choice in [*choices, value]
            for item in (choice.options if isinstance(choice, _Choice) else (choice,))
        }
        return _Choice(stop if self._truth(value) is stop else None, tuple(options.values()))

    visit_Compare = visit_BoolOp

    def _compare(self, left: object, op: ast.cmpop, right: object) -> bool | None:
        result = self._compare_known(left, op, right)
        if result is None and not isinstance(op, (ast.Is, ast.IsNot)):
            # Anything but identity is answered by the operands' own code,
            # and a membership test runs through a generator.
            self._escape(left)
            self._escape(right)
            self._risk()
        return result

    def _compare_known(self, left: object, op: ast.cmpop, right: object) -> bool | None:
        if isinstance(op, (ast.Is, ast.IsNot)):
            # Even an unknown operand cannot be identical to one of opposite truth.
            a, b = self._truth(left), self._truth(right)
            if a is not None and b is not None and a != b:
                return isinstance(op, ast.IsNot)
        if not all(isinstance(v, (ast.Constant, bool)) for v in (left, right)):
            return None
        left, right = (v.value if isinstance(v, ast.Constant) else v for v in (left, right))
        if isinstance(op, (ast.Is, ast.IsNot)):
            # Only infer identity against singletons. For example, 0 == False
            # but the two are distinct objects.
            if not any(v is None or v is ... or isinstance(v, bool) for v in (left, right)):
                return None
            return left is right if isinstance(op, ast.Is) else left is not right
        if isinstance(op, ast.Eq):
            return left == right
        if isinstance(op, ast.NotEq):
            return left != right
        return None

    def visit_Dict(self, node: ast.Dict) -> dict[object, object] | None:
        mapping = {}
        known = True
        for key, expr in zip(node.keys, node.values):
            index = self.visit(key) if key is not None else None
            value = self.visit(expr)
            if isinstance(index, ast.Constant):
                mapping[index.value] = value
            else:
                known = False  # Unpacking or a computed key may override another entry.
                self._escape(index)
                self._escape(value)
        if known:
            return mapping
        for value in mapping.values():
            self._escape(value)
        self._risk()
        return None

    def visit_Subscript(self, node: ast.Subscript) -> object:
        mapping = self.visit(node.value)
        key = self.visit(node.slice)
        if not isinstance(node.ctx, ast.Load):

            def change(item: object) -> None:
                if item is self._namespace:
                    self._forget()
                else:
                    self._replace_mapping(item)

            self._apply_effect(mapping, change)
            self._risk()
            return None
        if isinstance(key, ast.Constant):
            if isinstance(mapping, dict) and key.value in mapping:
                return mapping[key.value]
            if mapping is self._namespace and isinstance(key.value, str):
                value = self.state.names.get(key.value)
                self._may_raise()
                return None if isinstance(value, _Child) else value
        # A computed or missing key: the item is unknown, and may be any
        # value the mapping holds.
        self._escape_contents(mapping)
        self._escape(key)
        self._risk()
        return None

    # ── Calls ──────────────────────────────────────────────────────

    def visit_Return(self, node: ast.Return) -> None:
        if node.value:
            self._escape(self.visit(node.value))
        self.flow.redirect("normal", "return")

    @staticmethod
    def _scope_names(body: Sequence[ast.AST]) -> tuple[set[str], set[str], bool]:
        """Names a suite declares global, names it binds itself, and whether it yields."""
        declared: set[str] = set()
        bound: set[str] = set()
        yields = False
        pending: list[ast.AST] = list(body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                yields = True
            elif isinstance(node, ast.Global):
                declared.update(node.names)
            elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                bound.add(node.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                bound.update((a.asname or a.name).partition(".")[0] for a in node.names)
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
                bound.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                bound.add(node.rest)
            # Nested definitions have their own scope. Only what is evaluated
            # while defining them belongs to this one.
            if isinstance(node, _Definition):
                bound.add(node.name)
                pending.extend(node.decorator_list)
                if isinstance(node, ast.ClassDef):
                    pending.extend([*node.bases, *node.keywords])
                else:
                    pending.append(node.args)
            elif isinstance(node, ast.Lambda):
                pending.append(node.args)
            else:
                pending.extend(ast.iter_child_nodes(node))
        return declared, bound - declared, yields

    def _suspend(self, everything: bool = False) -> dict[str, object]:
        """Leave the calling scope. A suite may change the mappings it holds."""
        for value in list(self.state.local.values()):
            options = value.options if isinstance(value, _Choice) else (value,)
            if everything or any(isinstance(option, dict) for option in options):
                self._escape(value)
        return self.state.local

    def _call_helper(
        self, function: ast.FunctionDef, args: list[object], keywords: dict[str, object],
    ) -> None:
        # Global declarations apply throughout this scope, including when
        # nested under a condition.
        declared, bound, yields = self._scope_names(function.body)
        if yields or function in self._calls:
            # A generator runs when it is consumed, and a call that is already
            # being followed repeats with other arguments: both are left to
            # run as unknown code.
            self._escape(function)
            self._risk()
            return

        spec = function.args
        params = [*spec.posonlyargs, *spec.args]
        every = [*params, *spec.kwonlyargs, *filter(None, (spec.vararg, spec.kwarg))]
        rebinds = any(isinstance(node, ast.Nonlocal) for node in ast.walk(function))
        caller = self._suspend(everything=rebinds)
        start = self.state.copy()
        # A nested helper reads its enclosing scope, but this one may not be
        # nested: keep only the code it could call there.
        start.local = {name: _either(value, None) for name, value in caller.items()}
        start.local.update(dict.fromkeys([*bound, *(param.arg for param in every)]))
        start.local.update((param.arg, arg) for param, arg in zip(params, args))
        start.local.update(
            (name, value) for name, value in keywords.items()
            if any(param.arg == name for param in [*spec.args, *spec.kwonlyargs])
        )
        outer = self._globals, self._shadowed
        self._globals, self._shadowed = declared, frozenset()
        self._calls.add(function)
        try:
            paths = self._block(function.body, start)
        finally:
            self._calls.discard(function)
            self._globals, self._shadowed = outer

        for state in paths.values():
            state.local = dict.fromkeys(caller) if rebinds else caller.copy()
        paths.redirect("return", "normal")
        if "normal" in paths:
            self.flow.pop("normal")
        self.flow.include(paths)

    def visit_Call(self, node: ast.Call) -> object:
        func = node.func
        name = func.id if isinstance(func, ast.Name) and not self._bound(func.id) else None
        plain = not node.args and not node.keywords
        if name == "globals" and plain:
            return self._namespace
        if name in ("locals", "vars") and plain:
            return self._namespace if self._globals is None else None
        if (
            isinstance(func, ast.Attribute) and func.attr == "get"
            and len(node.args) in (1, 2) and not node.keywords
        ):
            mapping = self.visit(func.value)
            key = self.visit(node.args[0])
            default = self.visit(node.args[1]) if len(node.args) == 2 else ast.Constant(value=None)
            if isinstance(mapping, dict) and isinstance(key, ast.Constant):
                return mapping.get(key.value, default)
            self._escape_contents(mapping)
            self._escape(default)
            self._risk()
            return None

        function = None if name in self._dynamic or name == "getattr" else self.visit(func)
        args = [self.visit(arg) for arg in node.args]
        keywords = {}
        spread = any(isinstance(arg, ast.Starred) for arg in node.args)
        for keyword in node.keywords:
            value = self.visit(keyword.value)
            if keyword.arg is not None:
                keywords[keyword.arg] = value
            else:
                spread = True
                self._escape(value)

        attribute = args[1] if len(args) > 1 else None
        if isinstance(attribute, ast.Constant) and isinstance(attribute.value, str):
            attribute = attribute.value
        if name in ("setattr", "delattr") and isinstance(attribute, str):
            self._unbind(attribute)  # The object may be this package.
        elif name in self._dynamic:
            self._open_namespace()
        elif name == "getattr" and (not isinstance(attribute, str) or attribute in self._dynamic):
            self._open_namespace()

        def call(target: object) -> None:
            if isinstance(target, ast.FunctionDef):
                self._may_raise()  # The arguments may not fit.
                if spread:
                    self._call_helper(target, [], {})
                else:
                    self._call_helper(target, args, keywords)
                return
            consumed = name in self._consumers and bool(args)
            if consumed:
                self._apply_effect(args[0], self._drain)
            for value in [*args[consumed:], *keywords.values()]:
                self._escape(value)
            if "normal" in self.flow:
                self.state.loaded.add("*")  # It may import any module of the project.
                self._risk()

        self._apply_effect(function, call)
        return None


def _package_bindings(
    init: Path, root: Path, root_alias: str | None, project: frozenset[str] = frozenset(),
) -> _PackageBindings:
    """Find names that may shadow child modules, even in a tiny __init__.py."""
    package = _module_path_to_import_name(init, root)
    bindings = _PackageBindings(package, root_alias, project)
    try:
        if init.is_file():
            tree = ast.parse(init.read_text(encoding="utf-8", errors="replace"))
            bindings.visit(tree)
            return bindings
    except Exception:
        # Whatever stops the analysis, the answer is the one that needs none.
        logger.debug("Could not analyze package bindings in %s", init)
    # Cannot rule out a package binding.
    bindings.flow = _Flow(normal=_BindingState(names={"*": None}))
    bindings.imported_children.clear()
    return bindings


def _build_import_graph(
    root: Path,
    modules: list[Path],
    metrics: dict[str, ModuleMetrics],
) -> dict[str, set[str]]:
    """Build intra-project import adjacency list.

    Returns dict mapping relative file path -> set of imported file paths.
    Only includes imports that resolve to files within the project.
    """
    # Structural initializers can supply names without having a metrics row.
    initializers = (
        path for path in root.rglob("__init__.py")
        if not any(part in SKIP_DIRS for part in path.parts)
    )
    known_modules = {
        _module_path_to_import_name(path, root): str(path.relative_to(root))
        for path in [*modules, *initializers]
    }
    # A checkout can contain a real package with the same name. Only use
    # the directory name as a package alias when it cannot shadow that tree.
    top_level = {name.partition(".")[0] for name in known_modules}
    root_alias = None if root.name in top_level else root.name

    bindings: dict[str, _PackageBindings] = {}

    def resolve(module: str, name: str | None, importer: str) -> str | None:
        if not name or name == "*":
            return _resolve_import(module, known_modules)
        child = known_modules.get(f"{module}.{name}" if module else name)
        if child is None:
            return _resolve_import(module, known_modules)
        base = known_modules.get(module)
        if not base:  # Namespace package without an initializer.
            return child
        if Path(base).name != "__init__.py":
            return base
        if base not in bindings:
            bindings[base] = _package_bindings(
                root / base, root, root_alias, frozenset(top_level),
            )
        package = bindings[base]
        if importer == base:
            # The initializer saw the value at the import statement. Later
            # assignments and deletions affect only its external readers.
            return child if name in package.imported_children else base
        return child if package.exposes_child(name) else base

    graph: dict[str, set[str]] = {m.path: set() for m in metrics.values()}
    for mod_path in modules:
        rel = str(mod_path.relative_to(root))
        try:
            source = mod_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (SyntaxError, Exception):
            continue

        package = ".".join(mod_path.parent.relative_to(root).parts)
        for module_name, names in _extract_imports(tree):
            try:
                module_name = _import_base(module_name, package, root_alias)
            except ImportError:  # Relative import beyond the assessed root.
                continue
            for name in names or [None]:
                resolved = resolve(module_name, name, rel)
                if resolved and resolved != rel:
                    graph.setdefault(rel, set()).add(resolved)

    return graph


def _compute_fan_metrics(
    graph: dict[str, set[str]],
    metrics: dict[str, ModuleMetrics],
) -> None:
    """Compute fan-in and fan-out for each module, mutating metrics in place."""
    # Fan-out: how many modules this one imports
    for path, imports in graph.items():
        if path in metrics:
            metrics[path].fan_out = len(imports)
            metrics[path].imports = sorted(imports)

    # Fan-in: how many modules import this one
    fan_in_counts: dict[str, int] = {}
    for _source, targets in graph.items():
        for target in targets:
            fan_in_counts[target] = fan_in_counts.get(target, 0) + 1

    for path, count in fan_in_counts.items():
        if path in metrics:
            metrics[path].fan_in = count


# ── Check Functions ────────────────────────────────────────────────


def _check_shallow_modules(
    metrics: dict[str, ModuleMetrics],
    counter: list[int],
    thresholds: dict[str, float],
) -> list[AssessmentFinding]:
    """Flag modules where interface complexity rivals implementation complexity."""
    findings: list[AssessmentFinding] = []
    depth_threshold = thresholds.get("shallow_depth_ratio", 5.0)
    min_interface = int(thresholds.get("shallow_min_interface", 3))

    for m in metrics.values():
        if m.interface_size < min_interface:
            continue
        if m.depth_ratio < depth_threshold:
            findings.append(AssessmentFinding(
                id=_next_id(counter),
                severity=FindingSeverity.warning,
                category=AssessmentCategory.shallow_module,
                module_path=m.path,
                description=(
                    f"{m.path}: depth ratio {m.depth_ratio:.1f} "
                    f"({m.loc} LOC / {m.interface_size} public names). "
                    f"Interface is nearly as complex as implementation."
                ),
                suggestion=(
                    "Consider deepening this module by consolidating related "
                    "functionality or hiding complexity behind fewer entry points."
                ),
                metric_value=m.depth_ratio,
            ))

    return findings


def _check_hub_dependencies(
    metrics: dict[str, ModuleMetrics],
    counter: list[int],
    thresholds: dict[str, float],
) -> list[AssessmentFinding]:
    """Flag modules with excessively high fan-in (many dependents)."""
    findings: list[AssessmentFinding] = []
    warn_threshold = int(thresholds.get("hub_fan_in_warning", 8))
    error_threshold = int(thresholds.get("hub_fan_in_error", 15))

    for m in metrics.values():
        if m.fan_in >= error_threshold:
            findings.append(AssessmentFinding(
                id=_next_id(counter),
                severity=FindingSeverity.error,
                category=AssessmentCategory.hub_dependency,
                module_path=m.path,
                description=(
                    f"{m.path}: fan-in of {m.fan_in} — "
                    f"{m.fan_in} other modules depend on this one. "
                    f"Changes here have wide blast radius."
                ),
                suggestion=(
                    "Consider splitting into focused submodules or defining "
                    "a narrower public interface to reduce coupling."
                ),
                metric_value=float(m.fan_in),
            ))
        elif m.fan_in >= warn_threshold:
            findings.append(AssessmentFinding(
                id=_next_id(counter),
                severity=FindingSeverity.warning,
                category=AssessmentCategory.hub_dependency,
                module_path=m.path,
                description=(
                    f"{m.path}: fan-in of {m.fan_in}. "
                    f"Becoming a hub dependency."
                ),
                suggestion=(
                    "Monitor growth. If fan-in increases, consider splitting "
                    "responsibilities."
                ),
                metric_value=float(m.fan_in),
            ))

    return findings


def _check_tight_coupling(
    graph: dict[str, set[str]],
    counter: list[int],
    thresholds: dict[str, float],
) -> list[AssessmentFinding]:
    """Detect mutual imports and strongly connected components."""
    findings: list[AssessmentFinding] = []
    seen_pairs: set[tuple[str, str]] = set()

    # Detect mutual imports (A imports B AND B imports A)
    for source, targets in graph.items():
        for target in targets:
            if target in graph and source in graph[target]:
                pair = tuple(sorted([source, target]))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    findings.append(AssessmentFinding(
                        id=_next_id(counter),
                        severity=FindingSeverity.warning,
                        category=AssessmentCategory.tight_coupling,
                        module_path=pair[0],
                        description=(
                            f"Mutual import: {pair[0]} <-> {pair[1]}. "
                            f"These modules are tightly coupled."
                        ),
                        suggestion=(
                            "Extract shared concepts into a third module, or "
                            "merge if they represent the same responsibility."
                        ),
                        related_modules=[pair[1]],
                    ))

    # Detect strongly connected components (cycles of 3+)
    # Simple iterative DFS-based SCC detection
    all_nodes = set(graph.keys())
    for targets in graph.values():
        all_nodes.update(targets)

    sccs = _find_sccs(graph, all_nodes)
    for scc in sccs:
        if len(scc) >= 3:
            sorted_scc = sorted(scc)
            findings.append(AssessmentFinding(
                id=_next_id(counter),
                severity=FindingSeverity.error,
                category=AssessmentCategory.tight_coupling,
                module_path=sorted_scc[0],
                description=(
                    f"Circular dependency cluster ({len(scc)} modules): "
                    f"{', '.join(sorted_scc[:5])}"
                    f"{'...' if len(scc) > 5 else ''}. "
                    f"These modules cannot be understood or tested independently."
                ),
                suggestion=(
                    "Break the cycle by extracting shared types/interfaces "
                    "into a separate module with no intra-cluster imports."
                ),
                related_modules=sorted_scc[1:],
            ))

    return findings


def _find_sccs(
    graph: dict[str, set[str]],
    all_nodes: set[str],
) -> list[list[str]]:
    """Find strongly connected components using iterative Tarjan's algorithm."""
    index_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    result: list[list[str]] = []

    def strongconnect(v: str) -> None:
        # Iterative version using an explicit work stack
        work: list[tuple[str, list[str], int]] = []
        work.append((v, sorted(graph.get(v, set())), 0))
        indices[v] = lowlinks[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)

        while work:
            node, neighbors, ni = work[-1]

            if ni < len(neighbors):
                work[-1] = (node, neighbors, ni + 1)
                w = neighbors[ni]
                if w not in indices:
                    indices[w] = lowlinks[w] = index_counter[0]
                    index_counter[0] += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, sorted(graph.get(w, set())), 0))
                elif w in on_stack:
                    lowlinks[node] = min(lowlinks[node], indices[w])
            else:
                # Done with this node's neighbors
                if lowlinks[node] == indices[node]:
                    scc: list[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        scc.append(w)
                        if w == node:
                            break
                    if len(scc) > 1:
                        result.append(scc)
                work.pop()
                if work:
                    parent = work[-1][0]
                    lowlinks[parent] = min(lowlinks[parent], lowlinks[node])

    for node in sorted(all_nodes):
        if node not in indices:
            strongconnect(node)

    return result


def _check_scattered_logic(
    root: Path,
    modules: list[Path],
    known_modules: set[str],
    counter: list[int],
    thresholds: dict[str, float],
) -> list[AssessmentFinding]:
    """Flag specific intra-project imports that appear in many files."""
    findings: list[AssessmentFinding] = []
    info_threshold = int(thresholds.get("scattered_import_info", 5))
    warn_threshold = int(thresholds.get("scattered_import_warning", 10))

    # Track: (module, name) -> set of files that import it
    import_sites: dict[tuple[str, str], set[str]] = {}

    for mod_path in modules:
        rel = str(mod_path.relative_to(root))
        try:
            source = mod_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (SyntaxError, Exception):
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                # Only track intra-project imports
                top_pkg = node.module.split(".")[0]
                if top_pkg not in known_modules:
                    continue
                for alias in node.names:
                    key = (node.module, alias.name)
                    import_sites.setdefault(key, set()).add(rel)

    for (module_name, name), files in sorted(import_sites.items()):
        count = len(files)
        if count >= warn_threshold:
            severity = FindingSeverity.warning
        elif count >= info_threshold:
            severity = FindingSeverity.info
        else:
            continue

        findings.append(AssessmentFinding(
            id=_next_id(counter),
            severity=severity,
            category=AssessmentCategory.scattered_logic,
            module_path=f"{module_name}",
            description=(
                f"`from {module_name} import {name}` appears in {count} files. "
                f"This concept may be scattered rather than centralized."
            ),
            suggestion=(
                "If these callers share logic around this import, consider "
                "creating a higher-level abstraction they can use instead."
            ),
            metric_value=float(count),
            related_modules=sorted(files)[:10],
        ))

    return findings


def _check_test_gaps(
    root: Path,
    modules: list[Path],
    counter: list[int],
    thresholds: dict[str, float],
) -> list[AssessmentFinding]:
    """Flag source modules that have no corresponding test file."""
    findings: list[AssessmentFinding] = []

    # Find all test files in the project
    test_files: set[str] = set()
    for path in root.parent.rglob("test_*.py"):
        test_files.add(path.stem)  # e.g., "test_health"
    for path in root.parent.rglob("*_test.py"):
        test_files.add(path.stem)

    # Also check a tests/ directory at the same level as root
    tests_dir = root.parent / "tests"
    if tests_dir.exists():
        for path in tests_dir.rglob("test_*.py"):
            test_files.add(path.stem)

    for mod_path in modules:
        if mod_path.name.startswith("test_"):
            continue
        stem = mod_path.stem
        expected_test = f"test_{stem}"
        if expected_test not in test_files:
            rel = str(mod_path.relative_to(root))
            findings.append(AssessmentFinding(
                id=_next_id(counter),
                severity=FindingSeverity.info,
                category=AssessmentCategory.test_gap,
                module_path=rel,
                description=(
                    f"{rel}: no test file found (expected {expected_test}.py)."
                ),
                suggestion="Add tests to improve coverage and catch regressions.",
                metric_value=0.0,
            ))

    return findings


# ── Main Entry Point ───────────────────────────────────────────────


def assess_codebase(
    root: Path,
    language: str = "python",
    thresholds: dict[str, float] | None = None,
) -> AssessmentReport:
    """Assess a codebase for architectural friction.

    Args:
        root: Root directory of the codebase to analyze.
        language: Programming language (currently only "python" supported).
        thresholds: Override default thresholds for finding sensitivity.

    Returns:
        AssessmentReport with findings and per-module metrics.
    """
    effective_thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    root = root.resolve()

    # Discover and parse modules
    modules = _discover_modules(root)
    if not modules:
        return AssessmentReport(
            root_path=str(root),
            language=language,
            summary="No Python modules found.",
        )

    metrics: dict[str, ModuleMetrics] = {}
    for mod_path in modules:
        m = _parse_module(mod_path, root)
        metrics[m.path] = m

    # Build import graph and compute fan metrics
    graph = _build_import_graph(root, modules, metrics)
    _compute_fan_metrics(graph, metrics)

    # Collect top-level package names for filtering intra-project imports
    known_top_packages: set[str] = {root.name}
    for mod_path in modules:
        rel = mod_path.relative_to(root)
        known_top_packages.add(rel.parts[0].replace(".py", ""))

    # Run checks
    counter = [0]
    findings: list[AssessmentFinding] = []
    findings.extend(_check_shallow_modules(metrics, counter, effective_thresholds))
    findings.extend(_check_hub_dependencies(metrics, counter, effective_thresholds))
    findings.extend(_check_tight_coupling(graph, counter, effective_thresholds))
    findings.extend(_check_scattered_logic(root, modules, known_top_packages, counter, effective_thresholds))
    findings.extend(_check_test_gaps(root, modules, counter, effective_thresholds))

    # Sort by severity (error > warning > info), then by ID
    severity_order = {FindingSeverity.error: 0, FindingSeverity.warning: 1, FindingSeverity.info: 2}
    findings.sort(key=lambda f: (severity_order.get(f.severity, 9), f.id))

    # Build summary
    error_count = sum(1 for f in findings if f.severity == FindingSeverity.error)
    warn_count = sum(1 for f in findings if f.severity == FindingSeverity.warning)
    info_count = sum(1 for f in findings if f.severity == FindingSeverity.info)
    summary = (
        f"{len(modules)} modules analyzed. "
        f"{error_count} error(s), {warn_count} warning(s), {info_count} info(s)."
    )

    return AssessmentReport(
        root_path=str(root),
        language=language,
        findings=findings,
        module_metrics=sorted(metrics.values(), key=lambda m: m.path),
        summary=summary,
    )


# ── Markdown Rendering ─────────────────────────────────────────────


def render_assessment_markdown(report: AssessmentReport) -> str:
    """Render an AssessmentReport as human-readable markdown."""
    lines: list[str] = []
    lines.append(f"# Architectural Assessment: {report.root_path}")
    lines.append("")
    lines.append(f"**{report.summary}**")
    lines.append("")

    if not report.findings:
        lines.append("No architectural findings.")
        if report.module_metrics:
            lines.append("")

    # Group by severity
    for severity, label in [
        (FindingSeverity.error, "Errors"),
        (FindingSeverity.warning, "Warnings"),
        (FindingSeverity.info, "Info"),
    ]:
        group = [f for f in report.findings if f.severity == severity]
        if not group:
            continue
        lines.append(f"## {label} ({len(group)})")
        lines.append("")
        for f in group:
            lines.append(f"- **[{f.id}]** ({f.category}) {f.description}")
            if f.suggestion:
                lines.append(f"  - Suggestion: {f.suggestion}")
        lines.append("")

    # Module metrics table (top 20 by fan_in, descending)
    top_modules = sorted(report.module_metrics, key=lambda m: m.fan_in, reverse=True)[:20]
    if top_modules:
        lines.append("## Top Modules by Fan-In")
        lines.append("")
        lines.append("| Module | LOC | Public | Depth | Fan-In | Fan-Out |")
        lines.append("|--------|-----|--------|-------|--------|---------|")
        for m in top_modules:
            lines.append(
                f"| {m.path} | {m.loc} | {m.interface_size} "
                f"| {m.depth_ratio:.1f} | {m.fan_in} | {m.fan_out} |"
            )
        lines.append("")

    return "\n".join(lines)
