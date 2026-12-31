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
import operator
from collections.abc import Generator, Iterator
from dataclasses import dataclass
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


def _discover_modules(root: Path, *, small_inits: list[Path] | None = None) -> list[Path]:
    """Find modules, optionally retaining small initializers for import resolution."""
    modules: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        # Skip files in excluded directories
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        # A small initializer may supply package attributes without a metrics row.
        if path.name == "__init__.py":
            try:
                if path.stat().st_size < 50:
                    if small_inits is not None and path.is_file():
                        small_inits.append(path)
                    continue
            except OSError:
                continue  # A stale link or a file removed during discovery.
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


@dataclass(eq=False)
class _ModuleRef:
    """One identity per module, shared by its aliases within an assessment."""

    name: str
    path: str | None = None
    exports: _Bindings | None = None
    loading: bool = False
    failure: type[BaseException] | type[ast.Raise] | None = None


@dataclass(frozen=True)
class _ExceptionValue:
    """Remember a constructed exception's type without calling its constructor."""

    cls: type[BaseException]


# An unknown value still binds a name. Absence from the mapping means unbound.
_UNKNOWN = object()
_MISSING = object()
_Bindings = dict[str, object]
# A scan suspends at imports so the graph can initialize the dependency first.
_Scan = Generator[_ModuleRef, None, _Bindings | None]
# Bound computed expansions (e.g. repeated doubling), not literal source lists.
_MAX_EXPANSION = 4096
_COMPARISONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
    ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
}


def _exception_class(name: str) -> object:
    """Recognize built-in exception classes without importing any project code."""
    cls = getattr(builtins, name, None)
    if isinstance(cls, type) and issubclass(cls, BaseException):
        return cls
    return _UNKNOWN


def _common_value(left: object, right: object) -> object:
    if left is right:
        return left
    # Avoid recursively comparing arbitrarily nested containers of aliases.
    if type(left) is type(right) and not isinstance(left, (list, tuple)) and left == right:
        return left
    return _UNKNOWN


def _binary_value(left: object, op: ast.operator, right: object) -> object:
    if isinstance(left, int) and isinstance(right, int):
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
    if isinstance(op, ast.Add) and isinstance(left, (list, tuple, str, bytes)):
        if isinstance(right, type(left)) and len(left) + len(right) <= _MAX_EXPANSION:
            return operator.add(left, right)
    return _UNKNOWN


def _merge_bindings(paths: list[_Bindings | None]) -> _Bindings | None:
    """Keep names bound on every path that can complete normally."""
    live = [path for path in paths if path is not None]
    if not live:
        return None
    result = live[0].copy()
    for path in live[1:]:
        for name in list(result):
            if name not in path:
                del result[name]
            else:
                result[name] = _common_value(result[name], path[name])
    return result


def _truth(value: object) -> bool | None:
    if value is _UNKNOWN:
        return None
    return bool(value)


def _compare(left: object, op: ast.cmpop, right: object) -> object:
    for item in (left, right):
        if _truth(item) is None:
            return _UNKNOWN
        if isinstance(item, (tuple, list)) and any(
            _truth(x) is None or isinstance(x, (tuple, list)) for x in item
        ):
            return _UNKNOWN
    try:
        if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, (str, bytes, tuple, list)):
            return (left in right) == isinstance(op, ast.In)
        compare = _COMPARISONS.get(type(op))
        if compare:
            return compare(left, right)
    except (TypeError, ValueError, OverflowError):
        pass  # Incomparable literals.
    return _UNKNOWN


def _builtin_value(name: str, args: list[object]) -> object:
    """Model simple guards over literals without expanding ranges or calling user functions."""
    if name == "range" and 1 <= len(args) <= 3:
        numbers = [a for a in args if isinstance(a, int)]
        if len(numbers) == len(args) and (len(numbers) < 3 or numbers[2]):
            return range(*numbers)
    if not args:
        empty = {"list": [], "tuple": (), "set": set(), "dict": {}, "bool": False}
        return empty.get(name, _UNKNOWN)
    if len(args) != 1:
        return _UNKNOWN
    arg = args[0]
    if name == "bool" and _truth(arg) is not None:
        return bool(arg)
    if name == "len" and isinstance(arg, (list, tuple, str, bytes, set, dict)):
        return len(arg)
    if name in ("all", "any") and isinstance(arg, (list, tuple)):
        stop = name == "any"
        tests = [_truth(item) for item in arg]
        if stop in tests:
            return stop
        return _UNKNOWN if None in tests else not stop
    return _UNKNOWN


def _bind_target(target: ast.expr, value: object, bindings: _Bindings) -> None:
    """Only assignment targets in the current scope introduce names."""
    if isinstance(target, ast.Name):
        if isinstance(target.ctx, ast.Del):
            bindings.pop(target.id, None)
        else:
            bindings[target.id] = value
    elif isinstance(target, (ast.List, ast.Tuple)):
        for i, item in enumerate(target.elts):
            part = _UNKNOWN
            if isinstance(value, (tuple, list)) and len(value) == len(target.elts):
                part = value[i]
            _bind_target(item, part, bindings)
    elif isinstance(target, ast.Starred):
        _bind_target(target.value, _UNKNOWN, bindings)


class _ImportGraph:
    """Index local modules before traversing their imports in initialization order."""

    def __init__(self, root: Path, modules: list[Path], metrics: dict[str, ModuleMetrics]) -> None:
        self.root = root
        self.local: dict[str, _ModuleRef] = {}
        self.external: dict[str, _ModuleRef] = {}
        self.edges: dict[str, set[str]] = {path: set() for path in metrics}
        self.deferred: list[tuple[_ModuleImports, ast.Import | ast.ImportFrom]] = []
        root_is_package = (root / "__init__.py").is_file()
        for path in modules:
            dotted = _module_path_to_import_name(path, root)
            qualified = f"{root.name}.{dotted}" if dotted else root.name
            name, alias = (qualified, dotted) if root_is_package else (dotted, qualified)
            module = _ModuleRef(name, str(path.relative_to(root)))
            self.local[name] = module
            if alias:
                self.local.setdefault(alias, module)

        # A directory without an initializer can still be a namespace package.
        for name in list(self.local):
            parent = name.rpartition(".")[0]
            while parent and parent not in self.local:
                self.local[parent] = _ModuleRef(parent, exports={})
                parent = parent.rpartition(".")[0]

    def resolve(self, name: str, *, relative: bool = False) -> _ModuleRef | None:
        """Distinguish a missing local module from an unknown external dependency."""
        if name in self.local:
            return self.local[name]
        if relative or name.partition(".")[0] in self.local:
            return None
        return self.external.setdefault(name, _ModuleRef(name))

    def roots(self) -> Iterator[_ModuleRef]:
        yield from self.local.values()
        # Function bodies can depend on names bound later in the initializer.
        for analysis, node in self.deferred:
            yield from analysis.import_statement(node, None)

    def visit(self, module: _ModuleRef) -> Iterator[_ModuleRef]:
        if module.path is None or module.exports is not None:
            return
        parent = self.local.get(module.name.rpartition(".")[0])
        if parent is not None and parent is not module:
            yield parent
            if module.exports is not None:
                return  # The initializer imported this module itself.

        path = self.root / module.path
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError, ValueError, RecursionError):
            module.exports = {}
            return
        package = module.name if path.name == "__init__.py" else module.name.rpartition(".")[0]
        analysis = _ModuleImports(self, module, package or self.root.name)
        initial: _Bindings = {"__package__": analysis.package, "__name__": module.name}
        # Publish before descending. Circular imports see the live namespace,
        # while later imports see the result after the last statement.
        module.exports = initial
        module.loading = True
        result = yield from analysis.scan(tree.body, initial)
        module.loading = False
        module.exports = result or {}
        if result is None:
            module.failure = analysis.failure()


class _ModuleImports:
    """Track module bindings and record each dependency at its import site."""

    def __init__(self, graph: _ImportGraph, module: _ModuleRef, package: str) -> None:
        self.graph = graph
        self.module = module
        self.package = package
        self.deferred_annotations = False
        self._exits: dict[type, _Bindings] = {}
        self._exception: type = ast.Raise
        # Share the expansion limit across nested loops to avoid multiplying work.
        self._loop_steps = 64

    def _member(self, base: _ModuleRef, name: str, bindings: _Bindings | None) -> object:
        exports = bindings if base is self.module and bindings is not None else base.exports
        if exports is not None:
            if name in exports:
                return exports[name]
            child = self.graph.local.get(f"{base.name}.{name}")
            if child is not None:
                return child
            return _UNKNOWN if "__getattr__" in exports else _MISSING
        if base.name in ("typing", "typing_extensions") and name == "TYPE_CHECKING":
            return False
        if base.name == "builtins":
            return _exception_class(name)
        return _UNKNOWN

    def _defaults(self, args: ast.arguments, bindings: _Bindings) -> None:
        for default in args.defaults + args.kw_defaults:
            if default is not None:
                self._value(default, bindings)

    def _value(self, node: ast.expr, bindings: _Bindings) -> object:
        """Propagate literals, module aliases and guard values, never calling project code."""
        try:
            value = self._evaluate(node, bindings)
        except RecursionError:
            # ast.parse accepts deeper expressions than a recursive visitor can follow.
            return _UNKNOWN
        if isinstance(node, (ast.Call, ast.Attribute, ast.Subscript)) and _truth(value) is None:
            self._exit(ast.Raise, bindings)
        return value

    def _evaluate(self, node: ast.expr, bindings: _Bindings) -> object:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in bindings:
                return bindings[node.id]
            return _exception_class(node.id)
        if isinstance(node, ast.NamedExpr):
            value = self._evaluate(node.value, bindings)
            _bind_target(node.target, value, bindings)
            return value
        if isinstance(node, ast.Attribute):
            base = self._evaluate(node.value, bindings)
            if isinstance(base, _ModuleRef):
                value = self._member(base, node.attr, bindings)
                if value is not _MISSING:
                    return value
            return _UNKNOWN
        if isinstance(node, (ast.Tuple, ast.List)):
            items = []
            for item in node.elts:
                if isinstance(item, ast.Starred):
                    extra = self._evaluate(item.value, bindings)
                    if not isinstance(extra, (list, tuple)):
                        return _UNKNOWN
                    if len(items) + len(extra) > _MAX_EXPANSION:
                        return _UNKNOWN
                    items.extend(extra)
                else:
                    items.append(self._evaluate(item, bindings))
            return tuple(items) if isinstance(node, ast.Tuple) else items
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            self._comprehension(node, bindings)
            return _UNKNOWN
        if isinstance(node, ast.Subscript):
            seq = self._evaluate(node.value, bindings)
            index = self._evaluate(node.slice, bindings)
            if isinstance(seq, (tuple, list, str, bytes)) and isinstance(index, int):
                if -len(seq) <= index < len(seq):
                    return seq[index]
        if isinstance(node, ast.UnaryOp):
            operand = self._evaluate(node.operand, bindings)
            if isinstance(node.op, ast.Not) and _truth(operand) is not None:
                return not operand
            if isinstance(operand, (int, float, complex)):
                if isinstance(node.op, ast.USub):
                    return -operand
                if isinstance(node.op, ast.UAdd):
                    return +operand
        if isinstance(node, ast.BoolOp):
            stop = isinstance(node.op, ast.Or)
            scope = bindings
            value: object = _UNKNOWN
            for expr in node.values:
                value = self._evaluate(expr, scope)
                truth = _truth(value)
                if truth == stop:
                    return value if scope is bindings else stop
                if truth is None and scope is bindings:
                    # Later operands may be skipped. Their assignments are conditional.
                    scope = bindings.copy()
            return value if scope is bindings else _UNKNOWN
        if isinstance(node, ast.Compare):
            left = self._evaluate(node.left, bindings)
            result: object = True
            for op, expr in zip(node.ops, node.comparators):
                right = self._evaluate(expr, bindings if result is True else bindings.copy())
                comparison = _compare(left, op, right)
                if comparison is False:
                    return False
                if comparison is _UNKNOWN:
                    result = _UNKNOWN
                left = right
            return result
        if isinstance(node, ast.IfExp):
            test = _truth(self._evaluate(node.test, bindings))
            if test is not None:
                return self._evaluate(node.body if test else node.orelse, bindings)
            left_scope, right_scope = bindings.copy(), bindings.copy()
            left = self._evaluate(node.body, left_scope)
            right = self._evaluate(node.orelse, right_scope)
            bindings.update(_merge_bindings([left_scope, right_scope]) or {})
            return _common_value(left, right)
        if isinstance(node, ast.Call):
            func = self._evaluate(node.func, bindings)
            args = [self._evaluate(arg, bindings) for arg in node.args]
            for keyword in node.keywords:
                self._evaluate(keyword.value, bindings)
            if isinstance(func, type) and issubclass(func, BaseException):
                return _ExceptionValue(func)
            if isinstance(node.func, ast.Name) and not node.keywords:
                if node.func.id not in bindings:
                    return _builtin_value(node.func.id, args)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                name = node.func.value.id
                items = bindings.get(name)
                if isinstance(items, list) and len(args) == 1 and not node.keywords:
                    if node.func.attr == "append":
                        bindings[name] = _binary_value(items, ast.Add(), args)
                        return None
                    if node.func.attr == "extend" and isinstance(args[0], (list, tuple)):
                        bindings[name] = _binary_value(items, ast.Add(), list(args[0]))
                        return None
        elif isinstance(node, ast.Lambda):
            self._defaults(node.args, bindings)
        elif isinstance(node, ast.Dict):
            if not node.keys:
                return {}
            for key, value in zip(node.keys, node.values):
                if key is not None:
                    self._evaluate(key, bindings)
                self._evaluate(value, bindings)
        elif isinstance(node, ast.BinOp):
            left = self._evaluate(node.left, bindings)
            right = self._evaluate(node.right, bindings)
            return _binary_value(left, node.op, right)
        elif isinstance(node, (ast.Set, ast.JoinedStr, ast.FormattedValue, ast.Starred)):
            # Eager operands can bind names even when the result is unknown.
            for part in ast.iter_child_nodes(node):
                if isinstance(part, ast.expr):
                    self._evaluate(part, bindings)
        return _UNKNOWN

    def _comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp, bindings: _Bindings,
    ) -> None:
        # Iteration targets are local. A walrus in an eager comprehension
        # binds in the enclosing scope if its expression runs.
        local = bindings.copy()
        for gen in node.generators:
            if _truth(self._evaluate(gen.iter, local)) is not True:
                break
            _bind_target(gen.target, _UNKNOWN, local)
            if any(_truth(self._evaluate(test, local)) is not True for test in gen.ifs):
                break
        else:
            if isinstance(node, ast.DictComp):
                self._evaluate(node.key, local)
                self._evaluate(node.value, local)
            else:
                self._evaluate(node.elt, local)

        for expr in ast.walk(node):
            if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
                if expr.target.id in local:
                    bindings[expr.target.id] = local[expr.target.id]

    def _record(self, provider: _ModuleRef, value: object = None) -> None:
        target = value if isinstance(value, _ModuleRef) and value.path else provider
        source = self.module.path
        if source is None or source not in self.graph.edges:
            return
        if target.path and target.path != source:
            self.graph.edges[source].add(target.path)

    def _load(
        self, module: _ModuleRef | None, bindings: _Bindings | None,
    ) -> Generator[_ModuleRef, None, bool]:
        if module is None:
            self._exit(ModuleNotFoundError, bindings)
            return False
        yield module
        if module.failure:
            self._exit(module.failure, bindings)
            return False
        if module.exports is None:
            # An external dependency may be unavailable on the target system.
            self._exit(ModuleNotFoundError, bindings)
        parent_name, _, name = module.name.rpartition(".")
        parent = self.graph.local.get(parent_name)
        if parent and parent.loading and parent.exports is not None and not module.loading:
            # First load installs the child, even via an indirect import. A later
            # import of the cached module must not undo a subsequent assignment.
            if module.name not in parent.exports:
                parent.exports[module.name] = parent.exports[name] = module
        return True

    def _star_names(self, base: _ModuleRef) -> list[str]:
        exports = base.exports
        if exports is None:
            return ["TYPE_CHECKING"] if base.name in ("typing", "typing_extensions") else []
        names = exports.get("__all__")
        if isinstance(names, (list, tuple)):
            return [name for name in names if isinstance(name, str)]
        return [name for name in exports if name.isidentifier() and not name.startswith("_")]

    def import_statement(
        self, node: ast.Import | ast.ImportFrom, bindings: _Bindings | None,
    ) -> Generator[_ModuleRef, None, bool]:
        """Return whether this statement has a reachable success path."""
        if bindings is not None:
            self.module.exports = bindings
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = self.graph.resolve(alias.name)
                if module is not None:
                    self._record(module)
                if not (yield from self._load(module, bindings)):
                    return False
                if bindings is not None:
                    if alias.asname:
                        bindings[alias.asname] = module
                    else:
                        name = alias.name.partition(".")[0]
                        bindings[name] = self.graph.resolve(name)
            return True

        try:
            dotted = resolve_name("." * node.level + (node.module or ""), self.package)
        except ImportError:
            self._exit(ImportError, bindings)
            return False
        base = self.graph.resolve(dotted, relative=bool(node.level))
        if not (yield from self._load(base, bindings)) or base is None:
            if base is not None:
                # An existing module is still a dependency if its own import
                # fails, notably when a cycle reads a not-yet-bound name.
                self._record(base)
            return False
        if dotted == "__future__" and any(alias.name == "annotations" for alias in node.names):
            self.deferred_annotations = True
        aliases = node.names
        if aliases[0].name == "*":
            aliases = [ast.alias(name=name) for name in self._star_names(base)]
            if not aliases:
                self._record(base)
        for alias in aliases:
            name = alias.name
            value = self._member(base, name, bindings)
            self._record(base, value)
            if value is _MISSING:
                self._exit(ImportError, bindings)
                return False
            if isinstance(value, _ModuleRef) and value.path:
                if not (yield from self._load(value, bindings)):
                    return False
            if bindings is not None:
                bindings[alias.asname or name] = value
        return True

    def _conditional(self, node: ast.If, bindings: _Bindings) -> _Scan:
        # The AST represents elif as a nested If. Walk the chain iteratively.
        paths = []
        while True:
            test = _truth(self._value(node.test, bindings))
            if test is not False:
                branch = bindings.copy() if test is None else bindings
                paths.append((yield from self.scan(node.body, branch)))
            if test is True:
                break
            if len(node.orelse) != 1 or not isinstance(node.orelse[0], ast.If):
                paths.append((yield from self.scan(node.orelse, bindings)))
                break
            node = node.orelse[0]
        return _merge_bindings(paths)

    def _exit(self, reason: type, bindings: _Bindings | None) -> None:
        """Keep abrupt exits separate until the enclosing loop or try handles them."""
        if bindings is not None:
            self._exits[reason] = _merge_bindings([self._exits.get(reason), bindings]) or {}

    def failure(self) -> type[BaseException] | type[ast.Raise]:
        if len(self._exits) == 1:
            return next(iter(self._exits))
        return ast.Raise  # Unknown exception type.

    def _block(
        self, body: list[ast.stmt], bindings: _Bindings,
    ) -> Generator[_ModuleRef, None, tuple[_Bindings | None, dict[type, _Bindings]]]:
        outer, self._exits = self._exits, {}
        result = yield from self.scan(body, bindings)
        exits, self._exits = self._exits, outer
        return result, exits

    def _catches(self, handler: ast.ExceptHandler, reason: type, scope: _Bindings) -> bool | None:
        if handler.type is None:
            return True
        value = self._evaluate(handler.type, scope)
        classes = value if isinstance(value, tuple) else (value,)
        unknown = False
        for cls in classes:
            if not isinstance(cls, type) or not issubclass(cls, BaseException):
                unknown = True
            elif reason is ast.Raise:
                if cls is BaseException:
                    return True
                unknown = True
            elif issubclass(reason, cls):
                return True
        return None if unknown else False

    def _try(self, node: ast.Try | ast.TryStar, bindings: _Bindings) -> _Scan:
        success, pending = yield from self._block(node.body, bindings)
        outer, self._exits = self._exits, {}
        paths = [(yield from self.scan(node.orelse, success))]
        for handler in node.handlers:
            caught = {}
            for reason, scope in list(pending.items()):
                if reason in (ast.Break, ast.Continue):
                    continue
                matches = self._catches(handler, reason, scope)
                if matches is not False:
                    caught[reason] = scope
                if matches is True:
                    del pending[reason]  # Only the first matching handler runs.
            fallback = _merge_bindings(list(caught.values()))
            if fallback is None:
                continue
            previous = self._exception
            self._exception = next(iter(caught)) if len(caught) == 1 else ast.Raise
            if handler.name:
                fallback[handler.name] = _UNKNOWN
                if self._exception is not ast.Raise:
                    fallback[handler.name] = _ExceptionValue(self._exception)
            result, exits = yield from self._block(handler.body, fallback)
            self._exception = previous
            if handler.name:
                for scope in [result, *exits.values()]:
                    if scope is not None:
                        scope.pop(handler.name, None)
            paths.append(result)
            for reason, scope in exits.items():
                self._exit(reason, scope)

        for reason, scope in pending.items():
            self._exit(reason, scope)
        exits, self._exits = self._exits, outer
        for reason, scope in exits.items():
            remaining = yield from self.scan(node.finalbody, scope)
            self._exit(reason, remaining)
        return (yield from self.scan(node.finalbody, _merge_bindings(paths)))

    def _match(self, node: ast.Match, bindings: _Bindings) -> _Scan:
        subject = self._value(node.subject, bindings)
        paths = []
        for case in node.cases:
            pattern = case.pattern
            while isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
                pattern = pattern.pattern
            matches: object = _UNKNOWN
            if isinstance(pattern, ast.MatchSingleton):
                matches = _compare(subject, ast.Is(), pattern.value)
            elif isinstance(pattern, ast.MatchValue):
                matches = _compare(subject, ast.Eq(), self._value(pattern.value, bindings))
            elif isinstance(pattern, ast.MatchAs) and pattern.pattern is None:
                matches = True
            if matches is False:
                continue
            branch = bindings.copy()
            for part in ast.walk(case.pattern):
                if isinstance(part, (ast.MatchAs, ast.MatchStar)) and part.name:
                    branch[part.name] = subject if part is case.pattern else _UNKNOWN
                elif isinstance(part, ast.MatchMapping) and part.rest:
                    branch[part.rest] = _UNKNOWN
            guard = _truth(self._value(case.guard, branch)) if case.guard else True
            if guard is not False:
                paths.append((yield from self.scan(case.body, branch.copy())))
            if matches is True and guard is True:
                break
            if guard is not True:
                # Captures happen before the guard. A failed guard does not
                # undo them, but an unsuccessful pattern never made them.
                if matches is True:
                    bindings = branch
                else:
                    bindings = _merge_bindings([bindings, branch]) or {}
        else:
            paths.append(bindings)
        return _merge_bindings(paths)

    def _loop(
        self, node: ast.For | ast.AsyncFor | ast.While, bindings: _Bindings,
    ) -> _Scan:
        """Follow small known iterables, summarizing unknown or large tails once."""
        expr = node.test if isinstance(node, ast.While) else node.iter
        iterable = self._value(expr, bindings)
        runs = _truth(iterable)
        if runs is False:
            return (yield from self.scan(node.orelse, bindings))

        loop: _Bindings | None = bindings.copy()
        broken = None
        items = iterable if isinstance(iterable, (list, tuple, str, bytes, range)) else [_UNKNOWN]
        if isinstance(node, ast.While):
            items = [_UNKNOWN]
        for item in items:
            if loop is None:
                break
            summarize = self._loop_steps == 0
            if isinstance(node, (ast.For, ast.AsyncFor)):
                if not summarize:
                    self._loop_steps -= 1
                _bind_target(node.target, _UNKNOWN if summarize else item, loop)
            normal, exits = yield from self._block(node.body, loop)
            broken = _merge_bindings([broken, exits.pop(ast.Break, None)])
            loop = _merge_bindings([normal, exits.pop(ast.Continue, None)])
            for reason, scope in exits.items():
                self._exit(reason, scope)
            if summarize:
                break
        if isinstance(node, ast.While) and isinstance(expr, ast.Constant) and runs:
            return broken  # A constant true condition cannot reach the else clause.
        end = _merge_bindings([loop, None if runs else bindings])
        exhausted = yield from self.scan(node.orelse, end)
        return _merge_bindings([broken, exhausted])

    def scan(self, body: list[ast.stmt], bindings: _Bindings | None) -> _Scan:
        for node in body:
            if bindings is None:
                break
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not (yield from self.import_statement(node, bindings)):
                    return None
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for decorator in node.decorator_list:
                    self._value(decorator, bindings)
                if not isinstance(node, ast.ClassDef):
                    self._defaults(node.args, bindings)
                    if not self.deferred_annotations:
                        args = node.args
                        for arg in [
                            *args.posonlyargs, *args.args, args.vararg,
                            *args.kwonlyargs, args.kwarg,
                        ]:
                            if arg and arg.annotation:
                                self._value(arg.annotation, bindings)
                        if node.returns:
                            self._value(node.returns, bindings)
                bindings[node.name] = _UNKNOWN
                # Nested imports contribute dependencies, but not package attributes.
                for nested in ast.walk(node):
                    if isinstance(nested, (ast.Import, ast.ImportFrom)):
                        self.graph.deferred.append((self, nested))
            elif isinstance(node, ast.Assign):
                value = self._value(node.value, bindings)
                for target in node.targets:
                    _bind_target(target, value, bindings)
            elif isinstance(node, ast.AnnAssign):
                if node.value is not None:
                    _bind_target(node.target, self._value(node.value, bindings), bindings)
                if not self.deferred_annotations:
                    self._value(node.annotation, bindings)
            elif isinstance(node, ast.AugAssign):
                left = self._value(node.target, bindings)
                right = self._value(node.value, bindings)
                _bind_target(node.target, _binary_value(left, node.op, right), bindings)
            elif isinstance(node, ast.TypeAlias):
                _bind_target(node.name, _UNKNOWN, bindings)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    _bind_target(target, _UNKNOWN, bindings)
            elif isinstance(node, ast.Expr):
                self._value(node.value, bindings)
            elif isinstance(node, ast.Assert):
                self._value(node.test, bindings)
            elif isinstance(node, ast.If):
                bindings = yield from self._conditional(node, bindings)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                bindings = yield from self._try(node, bindings)
            elif isinstance(node, ast.Match):
                bindings = yield from self._match(node, bindings)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    self._value(item.context_expr, bindings)
                    if item.optional_vars:
                        _bind_target(item.optional_vars, _UNKNOWN, bindings)
                bindings = yield from self.scan(node.body, bindings)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                bindings = yield from self._loop(node, bindings)
            elif isinstance(node, (ast.Break, ast.Continue)):
                self._exit(type(node), bindings)
                return None
            elif isinstance(node, ast.Raise):
                reason = self._exception
                if node.exc is not None:
                    exc = self._value(node.exc, bindings)
                    if isinstance(exc, _ExceptionValue):
                        reason = exc.cls
                    elif isinstance(exc, type) and issubclass(exc, BaseException):
                        reason = exc
                    else:
                        reason = ast.Raise
                self._exit(reason, bindings)
                return None
        return bindings


def _build_import_graph(
    root: Path,
    modules: list[Path],
    metrics: dict[str, ModuleMetrics],
) -> dict[str, set[str]]:
    """Visit modules once, including initializers too small for a metrics row."""
    graph = _ImportGraph(root, modules, metrics)
    # Keep import chains off the Python call stack. An in-progress dependency
    # already has a namespace, so a cycle can resume immediately.
    stack = [graph.roots()]
    while stack:
        module = next(stack[-1], None)
        if module is None:
            stack.pop()
        elif module.path is not None and module.exports is None:
            stack.append(graph.visit(module))
    return graph.edges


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
    small_inits: list[Path] = []
    modules = _discover_modules(root, small_inits=small_inits)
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
    graph = _build_import_graph(root, modules + small_inits, metrics)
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
