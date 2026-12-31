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
import operator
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


@dataclass(frozen=True)
class _ModuleRef:
    """A direct module or a member to resolve once package bindings are known."""

    name: str
    member: str = ""


# An unknown value still binds a name. Absence from the mapping means unbound.
_UNKNOWN = object()
_Bindings = dict[str, object]
_COMPARISONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
    ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
}


def _common_value(left: object, right: object) -> object:
    if left is right:
        return left
    # Avoid recursively comparing arbitrarily nested containers of aliases.
    if type(left) is type(right) and not isinstance(left, (list, tuple)) and left == right:
        return left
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
    if value is _UNKNOWN or (isinstance(value, _ModuleRef) and value.member):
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


class _ModuleImports:
    """Collect reachable imports and track module-level bindings in statement order.

    Unknown guards admit both branches. Only names bound on every continuing
    path shadow a child. References to other packages stay symbolic until all
    initializers have been scanned, including in circular imports.
    """

    def __init__(self, path: str, package: str, modules: dict[str, str]) -> None:
        self.path = path
        self.package = package
        self.modules = modules
        self.imports: set[_ModuleRef] = set()
        self._try_failures: list[_Bindings | None] = []

    def _member(self, base: str, name: str, bindings: _Bindings) -> object:
        if base in ("typing", "typing_extensions") and name == "TYPE_CHECKING":
            return False
        if self.modules.get(base) != self.path:
            return _ModuleRef(base, name)
        # A package importing from itself sees only earlier bindings.
        if name in bindings:
            return bindings[name]
        child = f"{self.package}.{name}"
        return _ModuleRef(child) if child in self.modules else _UNKNOWN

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
            self._possible_failure(bindings)
        return value

    def _evaluate(self, node: ast.expr, bindings: _Bindings) -> object:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return bindings.get(node.id, _UNKNOWN)
        if isinstance(node, ast.NamedExpr):
            value = self._evaluate(node.value, bindings)
            _bind_target(node.target, value, bindings)
            return value
        if isinstance(node, ast.Attribute):
            base = self._evaluate(node.value, bindings)
            if isinstance(base, _ModuleRef) and not base.member:
                return self._member(base.name, node.attr, bindings)
            return _UNKNOWN
        if isinstance(node, (ast.Tuple, ast.List)):
            items = []
            for item in node.elts:
                if isinstance(item, ast.Starred) and isinstance(item.value, (ast.Tuple, ast.List)):
                    items.extend(self._evaluate(x, bindings) for x in item.value.elts)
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
            self._evaluate(node.func, bindings)
            args = [self._evaluate(arg, bindings) for arg in node.args]
            for keyword in node.keywords:
                self._evaluate(keyword.value, bindings)
            if isinstance(node.func, ast.Name) and not node.keywords:
                if node.func.id not in bindings:
                    return _builtin_value(node.func.id, args)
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
            if isinstance(left, int) and isinstance(right, int):
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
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

    def _load(self, module: str, bindings: _Bindings) -> _ModuleRef:
        """Loading a submodule sets its parent's attribute on first import."""
        parent, _, name = module.rpartition(".")
        if parent and self.modules.get(parent) == self.path and module in self.modules:
            # Qualified keys track loads independently of assignments to short names.
            module = f"{self.package}.{name}"
            if module not in bindings:
                bindings[module] = bindings[name] = _ModuleRef(module)
        return _ModuleRef(module)

    def _import(self, node: ast.Import | ast.ImportFrom, bindings: _Bindings | None) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                self.imports.add(_ModuleRef(alias.name))
                if bindings is not None:
                    module = self._load(alias.name, bindings)
                    if alias.asname:
                        bindings[alias.asname] = module
                    else:
                        name = alias.name.split(".")[0]
                        bindings[name] = _ModuleRef(name)
            return

        try:
            base = resolve_name("." * node.level + (node.module or ""), self.package)
        except ImportError:
            return  # Relative import beyond the package root.

        if bindings is not None:
            self._load(base, bindings)
        for alias in node.names:
            name = alias.name
            if bindings is None:
                self.imports.add(_ModuleRef(base, name))
                continue
            value = self._member(base, name, bindings)
            if self.modules.get(base) != self.path:
                self.imports.add(_ModuleRef(base, name))
            elif isinstance(value, _ModuleRef):
                self._load(value.name, bindings)
                self.imports.add(value)
            if name != "*":
                bindings[alias.asname or name] = value
            elif base in ("typing", "typing_extensions"):
                bindings["TYPE_CHECKING"] = False

    def _conditional(self, node: ast.If, bindings: _Bindings) -> _Bindings | None:
        # The AST represents elif as a nested If. Walk the chain iteratively.
        paths = []
        while True:
            test = _truth(self._value(node.test, bindings))
            if test is not False:
                paths.append(self.scan(node.body, bindings.copy() if test is None else bindings))
            if test is True:
                break
            if len(node.orelse) != 1 or not isinstance(node.orelse[0], ast.If):
                paths.append(self.scan(node.orelse, bindings))
                break
            node = node.orelse[0]
        return _merge_bindings(paths)

    def _possible_failure(self, bindings: _Bindings) -> None:
        # Record the state at reachable failure sites, before the import binds
        # its alias. Assignments earlier in the same branch still apply.
        if self._try_failures:
            self._try_failures[-1] = _merge_bindings([self._try_failures[-1], bindings])

    def _try(self, node: ast.Try | ast.TryStar, bindings: _Bindings) -> _Bindings | None:
        if not node.handlers:
            return self.scan(node.finalbody, self.scan(node.body, bindings))
        self._try_failures.append(None)
        success = self.scan(node.body, bindings)
        failure = self._try_failures.pop()
        paths = [self.scan(node.orelse, success)]
        if failure is not None:
            for handler in node.handlers:
                fallback = failure.copy()
                if handler.name:
                    fallback[handler.name] = _UNKNOWN
                result = self.scan(handler.body, fallback)
                if result is not None and handler.name:
                    result.pop(handler.name, None)
                paths.append(result)
        return self.scan(node.finalbody, _merge_bindings(paths))

    def _match(self, node: ast.Match, bindings: _Bindings) -> _Bindings | None:
        subject = self._value(node.subject, bindings)
        paths = []
        for case in node.cases:
            pattern = case.pattern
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
            for part in ast.walk(pattern):
                if isinstance(part, (ast.MatchAs, ast.MatchStar)) and part.name:
                    branch[part.name] = subject if part is pattern else _UNKNOWN
                elif isinstance(part, ast.MatchMapping) and part.rest:
                    branch[part.rest] = _UNKNOWN
            guard = _truth(self._value(case.guard, branch)) if case.guard else True
            if guard is not False:
                paths.append(self.scan(case.body, branch))
            if matches is True and guard is True:
                break
        else:
            paths.append(bindings)
        return _merge_bindings(paths)

    def _loop(
        self, node: ast.For | ast.AsyncFor | ast.While, bindings: _Bindings,
    ) -> _Bindings | None:
        """Inspect the body at most once, even for a huge or unbounded loop."""
        expr = node.test if isinstance(node, ast.While) else node.iter
        runs = _truth(self._value(expr, bindings))
        if runs is False:
            return self.scan(node.orelse, bindings)

        loop: _Bindings | None = bindings.copy()
        if isinstance(node, (ast.For, ast.AsyncFor)):
            _bind_target(node.target, _UNKNOWN, loop)
        for stmt in node.body:
            if isinstance(stmt, ast.Break):
                if runs:
                    return loop
                return _merge_bindings([loop, self.scan(node.orelse, bindings)])
            if isinstance(stmt, ast.Continue):
                break
            loop = self.scan([stmt], loop)
        end = loop if runs else _merge_bindings([bindings, loop])
        return self.scan(node.orelse, end)

    def scan(self, body: list[ast.stmt], bindings: _Bindings | None) -> _Bindings | None:
        for node in body:
            if bindings is None:
                break
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._possible_failure(bindings)
                self._import(node, bindings)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for decorator in node.decorator_list:
                    self._value(decorator, bindings)
                if not isinstance(node, ast.ClassDef):
                    self._defaults(node.args, bindings)
                bindings[node.name] = _UNKNOWN
                # Nested imports contribute dependencies, but not package attributes.
                for nested in ast.walk(node):
                    if isinstance(nested, (ast.Import, ast.ImportFrom)):
                        self._import(nested, None)
            elif isinstance(node, ast.Assign):
                value = self._value(node.value, bindings)
                for target in node.targets:
                    _bind_target(target, value, bindings)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                _bind_target(node.target, self._value(node.value, bindings), bindings)
            elif isinstance(node, ast.AugAssign):
                self._value(node.value, bindings)
                _bind_target(node.target, _UNKNOWN, bindings)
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
                bindings = self._conditional(node, bindings)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                bindings = self._try(node, bindings)
            elif isinstance(node, ast.Match):
                bindings = self._match(node, bindings)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    self._value(item.context_expr, bindings)
                    if item.optional_vars:
                        _bind_target(item.optional_vars, _UNKNOWN, bindings)
                bindings = self.scan(node.body, bindings)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                bindings = self._loop(node, bindings)
            elif isinstance(node, ast.Raise):
                self._possible_failure(bindings)
                return None
        return bindings


def _import_target(
    ref: _ModuleRef,
    modules: dict[str, str],
    packages: dict[str, _Bindings],
) -> str | None:
    """Follow module re-exports. Other values belong to the original provider."""
    provider = _resolve_import(ref.name, modules)
    if not ref.member or ref.member == "*":
        return provider

    seen: set[_ModuleRef] = set()
    while ref.member:
        if ref in seen:
            return provider
        seen.add(ref)
        path = modules.get(ref.name)
        if path is not None and path not in packages:
            return provider  # Ordinary module attribute.
        exports = packages.get(path, {}) if path is not None else {}
        if ref.member not in exports:
            return modules.get(f"{ref.name}.{ref.member}", provider)
        value = exports[ref.member]
        if not isinstance(value, _ModuleRef):
            return provider
        ref = value

    return modules.get(ref.name, provider)


def _build_import_graph(
    root: Path,
    modules: list[Path],
    metrics: dict[str, ModuleMetrics],
) -> dict[str, set[str]]:
    """Build intra-project import adjacency list.

    Returns dict mapping relative file path -> set of imported file paths.
    Only includes imports that resolve to files within the project.
    """
    # Build lookup: dotted name -> relative path
    # Register both the bare name (e.g., "health") and with root dir as
    # package prefix (e.g., "pact.health") so we match either style.
    known_modules: dict[str, str] = {}
    root_pkg = root.name  # e.g., "pact" if root is src/pact

    for mod_path in modules:
        dotted = _module_path_to_import_name(mod_path, root)
        rel = str(mod_path.relative_to(root))
        known_modules[dotted] = rel
        # Also register with parent package prefix
        if dotted:
            known_modules[f"{root_pkg}.{dotted}"] = rel

    # Register the root package itself
    root_is_package = (root / "__init__.py").exists()
    if root_is_package:
        known_modules[root_pkg] = "__init__.py"

    # Resolve from-imports after all initializers have been inspected, regardless
    # of discovery order. Small initializers supply bindings but no graph edges.
    packages: dict[str, _Bindings] = {}
    imports: dict[str, set[_ModuleRef]] = {}
    for mod_path in modules:
        rel = str(mod_path.relative_to(root))
        if mod_path.name == "__init__.py":
            packages[rel] = {}
        try:
            source = mod_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except Exception:
            continue

        parents = mod_path.parent.relative_to(root).parts
        package = ".".join((root_pkg, *parents))
        analysis = _ModuleImports(rel, package, known_modules)
        # A source directory above the packages is usually absent from __name__.
        package_name = package if root_is_package or not parents else ".".join(parents)
        initial: _Bindings = {"__package__": package_name}
        if rel in packages:
            initial["__name__"] = package_name
        bindings = analysis.scan(tree.body, initial)
        if rel in packages:
            packages[rel] = bindings or {}
        if rel in metrics:
            imports[rel] = analysis.imports

    graph: dict[str, set[str]] = {m.path: set() for m in metrics.values()}
    for rel, dependencies in imports.items():
        for ref in dependencies:
            resolved = _import_target(ref, known_modules, packages)
            if resolved and resolved != rel:
                graph[rel].add(resolved)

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
