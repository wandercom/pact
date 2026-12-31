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
import builtins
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


@dataclass
class _BindingState:
    """One possible point in an initializer, including its import cache."""

    names: dict[str, object] = field(default_factory=dict)
    loaded: set[str] = field(default_factory=set)
    local: dict[str, object] = field(default_factory=dict)

    def copy(self) -> _BindingState:
        return _BindingState(self.names.copy(), self.loaded.copy(), self.local.copy())

    def export(self, name: str) -> object:
        if name in self.names:
            return self.names[name]
        if "*" in self.names or "__getattr__" in self.names:
            return None
        return _Child(name)

    def child_on_import(self, name: str) -> bool:
        """An explicit import only replaces a value on the first load."""
        value = self.export(name)
        return name not in self.loaded or (isinstance(value, _Child) and value.name == name)

    def merge(self, other: _BindingState) -> _BindingState:
        """Keep a child only if every reachable branch leaves it available."""

        def common(a: object, b: object) -> object:
            # Equal but distinct dictionaries can be mutated through different aliases.
            if a is b or (not isinstance(a, dict) and a == b):
                return a
            return None

        names = {
            name: common(self.export(name), other.export(name))
            for name in self.names.keys() | other.names.keys()
        }
        loaded = self.loaded | other.loaded
        for name in loaded & names.keys():
            # If only the paths that haven't loaded the child still shadow
            # it, a subsequent unconditional import will expose it everywhere.
            if names[name] is None and self.child_on_import(name) and other.child_on_import(name):
                names[name] = _Child(name, conditional=True)
        local = {
            name: common(self.local.get(name), other.local.get(name))
            for name in self.local.keys() | other.local.keys()
        }
        return _BindingState(names, loaded, local)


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


class _PackageBindings(ast.NodeVisitor):
    """Track possible runtime bindings in an initializer, without importing it.

    An absent name or a same-name child lets a reader depend on the child.
    Any other value, including an unknown one (None), belongs to the package.
    Retain simple guard values so type-only branches do not introduce bindings.
    """

    _typing = object()
    _namespace = object()
    _consumers = frozenset({
        "all", "any", "dict", "frozenset", "list", "max", "min", "next",
        "set", "sorted", "sum", "tuple",
    })

    def __init__(self, package: str, root_alias: str | None) -> None:
        self.package = package
        self.root_alias = root_alias
        self.imported_children: set[str] = set()
        self.flow = _Flow(normal=_BindingState())
        self._try_depth = 0
        self._calls: set[ast.FunctionDef] = set()
        self._globals: set[str] | None = None

    @property
    def state(self) -> _BindingState:
        return self.flow["normal"]

    def _scope(self, name: str, state: _BindingState | None = None) -> dict[str, object]:
        if state is None:
            state = self.state
        if self._globals is None or name in self._globals:
            return state.names
        return state.local

    def exposes_child(self, name: str) -> bool:
        return "normal" in self.flow and self.state.export(name) == _Child(name)

    def _visit_all(self, nodes: Sequence[ast.AST]) -> None:
        for node in nodes:
            if "normal" not in self.flow:
                break
            self.visit(node)

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_all(node.body)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        self._visit_all(node.items)
        self._visit_all(node.body)

    visit_AsyncWith = visit_With

    def _block(self, nodes: Sequence[ast.AST], start: _BindingState) -> _Flow:
        outer = self.flow
        self.flow = _Flow(normal=start)
        try:
            self._visit_all(nodes)
            return self.flow
        finally:
            self.flow = outer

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
        if isinstance(value, ast.GeneratorExp):
            return True
        if isinstance(value, ast.FunctionDef) and not value.decorator_list:
            return True
        return value if isinstance(value, bool) else None

    def visit_If(self, node: ast.If) -> None:
        test = self._truth(self.visit(node.test))
        if test is not None:
            self._visit_all(node.body if test else node.orelse)
        else:
            self._alternatives(node.body, node.orelse)

    def visit_IfExp(self, node: ast.IfExp) -> object:
        test = self._truth(self.visit(node.test))
        if test is not None:
            return self.visit(node.body if test else node.orelse)
        self._alternatives([node.body], [node.orelse])
        return None

    def visit_Break(self, node: ast.Break) -> None:
        self.flow.redirect("normal", "break")

    def visit_Continue(self, node: ast.Continue) -> None:
        self.flow.redirect("normal", "continue")

    def _loop(
        self, node: ast.While | ast.For | ast.AsyncFor, enters: bool | None,
    ) -> None:
        if enters is False:
            self._visit_all(node.orelse)
            return

        body: Sequence[ast.AST] = node.body
        if not isinstance(node, ast.While):
            body = [node.target, *node.body]
        before = self.flow.pop("normal")
        exits = self._block(body, before.copy())
        exits.redirect("continue", "normal")

        # In a constant true loop, reaching the end starts another iteration.
        # Follow changed bindings until they stabilize. Only a break can exit.
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant):
            while "normal" in exits:
                entry = before.merge(exits.pop("normal"))
                if entry == before:
                    break
                before = entry
                exits.include(self._block(body, before.copy()))
                exits.redirect("continue", "normal")

        stopped = exits.pop("break", None)
        if enters is None:
            exits.add("normal", before)
        if "normal" in exits:
            exits.include(self._block(node.orelse, exits.pop("normal")))
        if stopped is not None:
            exits.add("normal", stopped)
        self.flow.include(exits)

    def visit_While(self, node: ast.While) -> None:
        self._loop(node, self._truth(self.visit(node.test)))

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
        self._apply_effect(iterable, self._consume_generator)
        self._loop(node, self._nonempty(node.iter))

    visit_AsyncFor = visit_For

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        self._alternatives([], *([case] for case in node.cases))

    def visit_match_case(self, node: ast.match_case) -> None:
        for pattern in ast.walk(node.pattern):
            if isinstance(pattern, (ast.MatchAs, ast.MatchStar)) and pattern.name:
                self._scope(pattern.name)[pattern.name] = None
            elif isinstance(pattern, ast.MatchMapping) and pattern.rest:
                self._scope(pattern.rest)[pattern.rest] = None
        if node.guard is None or self._truth(self.visit(node.guard)) is not False:
            self._visit_all(node.body)

    def visit_Raise(self, node: ast.Raise) -> None:
        self.generic_visit(node)
        exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        missing = isinstance(exc, ast.Name) and exc.id == "ImportError"
        self.flow.redirect("normal", "import_error" if missing else "raise")

    @staticmethod
    def _handles_import(exc: ast.expr | None) -> bool | None:
        """Can this handler catch all, none, or some possible import failures?"""
        if exc is None:
            return True
        if isinstance(exc, ast.Tuple):
            matches = [_PackageBindings._handles_import(item) for item in exc.elts]
            if True in matches:
                return True
            return None if None in matches else False
        if isinstance(exc, ast.Name):
            error = vars(builtins).get(exc.id)
            if isinstance(error, type) and issubclass(error, BaseException):
                if issubclass(ImportError, error):
                    return True
                if not issubclass(error, ImportError):
                    return False
        return None

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        self._try_depth += 1
        paths = self._block(node.body, self.flow.pop("normal"))
        self._try_depth -= 1
        failure = paths.pop("raise", None) if node.handlers else None
        missing = paths.pop("import_error", None) if node.handlers else None
        if "normal" in paths:
            paths.include(self._block(node.orelse, paths.pop("normal")))
        for handler in node.handlers:
            start = failure
            if missing is not None:
                catches = self._handles_import(handler.type)
                if catches is not False:
                    start = missing.merge(start) if start is not None else missing
                if catches:
                    missing = None
            if start is not None:
                paths.include(self._block([handler], start.copy()))
        if missing is not None:
            paths.add("import_error", missing)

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
        if node.name:
            self._scope(node.name)[node.name] = None
        self._visit_all(node.body)
        if node.name:
            for state in self.flow.values():
                self._scope(node.name, state).pop(node.name, None)

    def _possible_failure(self, reason: str) -> None:
        # Even a known module can lack an imported name. Record the bindings
        # here, inside any nested branch, before the successful import binds.
        if self._try_depth:
            self.flow.add(reason, self.state.copy())

    def _load_child(self, module: str) -> object:
        """The first explicit load installs the child on its parent package."""
        base = _import_base(module, self.package, self.root_alias)
        prefix = f"{self.package}." if self.package else ""
        if not base.startswith(prefix) or (not prefix and module == base):
            return None
        name, _, nested = base.removeprefix(prefix).partition(".")
        if not name:
            return None
        if self.state.child_on_import(name):
            self.state.names[name] = _Child(name)
            self.state.loaded.add(name)
        return None if nested else self.state.export(name)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._possible_failure("import_error")
            local = alias.asname or alias.name.split(".")[0]
            child = self._load_child(alias.name)
            if alias.name in ("typing", "typing_extensions"):
                value = self._typing
            else:
                value = child if alias.asname else None
            self._scope(local)[local] = value

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        source = "." * node.level + (node.module or "")
        module = _import_base(source, self.package, self.root_alias)
        self._possible_failure("import_error")
        self._load_child(source)
        for index, alias in enumerate(node.names):
            if index:
                self._possible_failure("import_error")
            local = alias.asname or alias.name
            if alias.name == "*":
                self.state.names = {"*": None}
                continue
            if source in ("typing", "typing_extensions") and alias.name == "TYPE_CHECKING":
                value = False
            elif module == self.package:
                value = self.state.export(alias.name)
                if value == _Child(alias.name):
                    self.imported_children.add(alias.name)
                    self.state.loaded.add(alias.name)
                    self.state.names[alias.name] = value
            else:
                value = None
            self._scope(local)[local] = value

    def visit_Name(self, node: ast.Name) -> object:
        scope = self._scope(node.id)
        if isinstance(node.ctx, ast.Store):
            scope[node.id] = None
        elif isinstance(node.ctx, ast.Del):
            scope.pop(node.id, None)
        return scope.get(node.id, self.state.names.get(node.id))

    def visit_Assign(self, node: ast.Assign | ast.AnnAssign | ast.NamedExpr) -> object:
        if node.value is None:  # An annotation alone does not assign a value.
            return None
        value = self.visit(node.value)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                self._scope(target.id)[target.id] = value
            elif isinstance(target, ast.Subscript):
                self._assign_item(target, value)
            else:
                self.visit(target)
        return value

    visit_AnnAssign = visit_Assign
    visit_NamedExpr = visit_Assign

    def _assign_item(self, target: ast.Subscript, value: object) -> None:
        mapping = self.visit(target.value)
        key = self.visit(target.slice)

        def assign(item: object) -> None:
            if item is self._namespace:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    self.state.names[key.value] = value
                else:
                    self.state.names = {"*": None}
            elif isinstance(item, dict):
                updated = {**item, key.value: value} if isinstance(key, ast.Constant) else None
                self._replace_mapping(item, updated)

        self._apply_effect(mapping, assign)

    def _replace_mapping(
        self, mapping: object, updated: dict[object, object] | None = None,
    ) -> None:
        if not isinstance(mapping, dict):
            return
        # A mutation affects every alias in this branch, but no other branch.
        for scope in (self.state.names, self.state.local):
            for name, current in scope.items():
                if current is mapping:
                    scope[name] = updated
                elif isinstance(current, _Choice) and any(v is mapping for v in current.options):
                    scope[name] = None

    def visit_FunctionDef(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> None:
        self._visit_all(node.decorator_list)
        if isinstance(node, ast.ClassDef):
            self._visit_all(node.bases)
            self._visit_all(node.keywords)
        else:
            self.visit(node.args)
        # Save synchronous helpers for direct calls. Defining one does not
        # execute its body, nor does constructing a coroutine or generator.
        self._scope(node.name)[node.name] = node if isinstance(node, ast.FunctionDef) else None

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.GeneratorExp:
        # Only the outermost iterable is evaluated when creating a generator.
        self.visit(node.generators[0].iter)
        return node

    def _consume_generator(self, node: object) -> None:
        if not isinstance(node, ast.GeneratorExp):
            return
        before = self.state.copy()
        can_skip = False
        for index, clause in enumerate(node.generators):
            if index:
                self.visit(clause.iter)
            nonempty = self._nonempty(clause.iter)
            if nonempty is False:
                return
            can_skip |= nonempty is None
            for condition in clause.ifs:
                test = self._truth(self.visit(condition))
                if test is False:
                    return
                can_skip |= test is None
        self.visit(node.elt)
        if can_skip:
            self.flow["normal"] = before.merge(self.state)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        # The loop target is local to the comprehension.
        self.visit(node.iter)
        self._visit_all(node.ifs)

    def visit_Constant(self, node: ast.Constant) -> ast.Constant | bool:
        return node.value if isinstance(node.value, bool) else node

    def visit_Attribute(self, node: ast.Attribute) -> bool | None:
        value = self.visit(node.value)
        if value is self._typing and node.attr == "TYPE_CHECKING":
            return False
        if node.attr in (
            "clear", "pop", "popitem", "setdefault", "update", "__setitem__", "__delitem__",
        ):
            self._apply_effect(value, self._replace_mapping)
        return None

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.Constant | bool | None:
        value = self.visit(node.operand)
        if isinstance(node.op, ast.Not):
            truth = self._truth(value)
            return not truth if truth is not None else None
        # A signed number is a unary expression, even for a literal like -1.
        number = value.value if isinstance(value, ast.Constant) else value
        if isinstance(number, (int, float, complex)):
            if isinstance(node.op, ast.USub):
                return ast.Constant(value=-number)
            if isinstance(node.op, ast.UAdd):
                return ast.Constant(value=+number)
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
        return mapping if known else None

    def visit_Subscript(self, node: ast.Subscript) -> object:
        mapping = self.visit(node.value)
        key = self.visit(node.slice)
        if not isinstance(node.ctx, ast.Load):
            self._apply_effect(mapping, self._replace_mapping)
        elif isinstance(mapping, dict) and isinstance(key, ast.Constant):
            return mapping.get(key.value)
        return None

    def visit_Return(self, node: ast.Return) -> None:
        if node.value:
            self.visit(node.value)
        self.flow.redirect("normal", "return")

    def _call_helper(
        self, function: ast.FunctionDef, args: list[object], keywords: dict[str, object],
    ) -> None:
        if function in self._calls:
            return

        # Global declarations apply throughout this scope, including when
        # nested under a condition. Nested definitions have their own scope.
        declared: set[str] = set()
        pending: list[ast.AST] = list(function.body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                return
            if isinstance(node, ast.Global):
                declared.update(node.names)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            pending.extend(ast.iter_child_nodes(node))

        params = [*function.args.posonlyargs, *function.args.args]
        start = self.state.copy()
        start.local = {param.arg: None for param in [*params, *function.args.kwonlyargs]}
        start.local.update((param.arg, arg) for param, arg in zip(params, args))
        start.local.update(keywords)
        outer = self._globals
        self._globals = declared
        self._calls.add(function)
        paths = self._block(function.body, start)
        self._calls.remove(function)
        self._globals = outer

        for state in paths.values():
            state.local = self.state.local.copy()
        paths.redirect("return", "normal")
        if "normal" in paths:
            self.flow.pop("normal")
        self.flow.include(paths)

    def visit_Call(self, node: ast.Call) -> object:
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name == "globals":
            return self._namespace
        if name == "locals":
            return self._namespace if self._globals is None else None
        if (
            isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and len(node.args) in (1, 2) and not node.keywords
        ):
            mapping = self.visit(node.func.value)
            key = self.visit(node.args[0])
            default = self.visit(node.args[1]) if len(node.args) == 2 else ast.Constant(value=None)
            if isinstance(mapping, dict) and isinstance(key, ast.Constant):
                return mapping.get(key.value, default)
            return None

        function = self.visit(node.func)
        args = [self.visit(arg) for arg in node.args]
        keywords = {}
        for keyword in node.keywords:
            value = self.visit(keyword.value)
            if keyword.arg is not None:
                keywords[keyword.arg] = value

        def call(target: object) -> None:
            if isinstance(target, ast.FunctionDef):
                self._call_helper(target, args, keywords)
            else:
                if name in self._consumers and args:
                    self._apply_effect(args[0], self._consume_generator)
                self._possible_failure("raise")

        self._apply_effect(function, call)
        return None


def _package_bindings(init: Path, root: Path, root_alias: str | None) -> _PackageBindings:
    """Find names that may shadow child modules, even in a tiny __init__.py."""
    package = _module_path_to_import_name(init, root)
    bindings = _PackageBindings(package, root_alias)
    try:
        if init.is_file():
            tree = ast.parse(init.read_text(encoding="utf-8", errors="replace"))
            bindings.visit(tree)
            return bindings
    except (OSError, SyntaxError, ImportError, RecursionError):
        logger.debug("Could not analyze package bindings in %s", init)
    # Cannot rule out a package binding.
    bindings.flow = _Flow(normal=_BindingState(names={"*": None}))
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
            bindings[base] = _package_bindings(root / base, root, root_alias)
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
