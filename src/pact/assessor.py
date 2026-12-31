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
from collections.abc import Sequence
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


@dataclass(frozen=True)
class _Child:
    """A module re-exported by its own package."""

    name: str


class _PackageBindings(ast.NodeVisitor):
    """Track possible runtime bindings in an initializer, without importing it.

    An absent name or a same-name child lets a reader depend on the child.
    Any other value, including an unknown one (None), belongs to the package.
    Retain simple guard values so type-only branches do not introduce bindings.
    """

    _typing = object()
    _namespace = object()

    def __init__(self, package: str, bare: str) -> None:
        self.package = package
        self.bare = bare
        self.values: dict[str, object] = {}
        self.imported_children: set[str] = set()

    @staticmethod
    def _export(values: dict[str, object], name: str) -> object:
        if name in values:
            return values[name]
        if "*" in values or "__getattr__" in values:
            return None
        return _Child(name)

    def exposes_child(self, name: str) -> bool:
        return self._export(self.values, name) == _Child(name)

    def _visit_all(self, nodes: Sequence[ast.AST]) -> None:
        for node in nodes:
            self.visit(node)

    def _merge(self, *outcomes: dict[str, object]) -> dict[str, object]:
        """Keep a child only if every reachable branch leaves it available."""
        merged = {}
        for name in {key for outcome in outcomes for key in outcome}:
            values = [self._export(outcome, name) for outcome in outcomes]
            first = values[0]
            # Equal but distinct dictionaries can be mutated through different aliases.
            if isinstance(first, dict):
                agreed = all(v is first for v in values)
            else:
                agreed = all(v == first for v in values)
            merged[name] = first if agreed else None
        return merged

    def _alternatives(self, *branches: Sequence[ast.AST]) -> None:
        before = self.values
        outcomes = []
        for branch in branches:
            self.values = before.copy()
            self._visit_all(branch)
            outcomes.append(self.values)
        self.values = self._merge(*outcomes)

    @staticmethod
    def _truth(value: object) -> bool | None:
        if isinstance(value, ast.Constant):
            return bool(value.value)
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

    def visit_While(self, node: ast.While) -> None:
        if self._truth(self.visit(node.test)) is not False:
            self._alternatives([], node.body)
        self._visit_all(node.orelse)

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        if not (isinstance(node.iter, (ast.List, ast.Tuple)) and not node.iter.elts):
            self._alternatives([], [node.target, *node.body])
        self._visit_all(node.orelse)

    visit_AsyncFor = visit_For

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        self._alternatives([], *([case] for case in node.cases))

    def visit_match_case(self, node: ast.match_case) -> None:
        for pattern in ast.walk(node.pattern):
            if isinstance(pattern, (ast.MatchAs, ast.MatchStar)) and pattern.name:
                self.values[pattern.name] = None
            elif isinstance(pattern, ast.MatchMapping) and pattern.rest:
                self.values[pattern.rest] = None
        if node.guard is None or self._truth(self.visit(node.guard)) is not False:
            self._visit_all(node.body)

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        # An import can fail even when its module exists (missing attribute).
        failure = self.values.copy()
        for statement in node.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom, ast.Raise)):
                failure = self._merge(failure, self.values)
            self.visit(statement)
        self._visit_all(node.orelse)
        if node.handlers:
            success = self.values
            self.values = failure
            self._alternatives(*([h] for h in node.handlers))
            self.values = self._merge(success, self.values)
        self._visit_all(node.finalbody)

    visit_TryStar = visit_Try

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.values[node.name] = None
        self._visit_all(node.body)
        if node.name:
            self.values.pop(node.name, None)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            package, _, name = alias.name.rpartition(".")
            local = alias.asname or alias.name.split(".")[0]
            if alias.name in ("typing", "typing_extensions"):
                self.values[local] = self._typing
            elif alias.asname and package and package in (self.package, self.bare):
                self.values[local] = _Child(name)
            else:
                self.values[local] = None

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = resolve_name("." * node.level + (node.module or ""), self.package)
        for alias in node.names:
            local = alias.asname or alias.name
            if alias.name == "*":
                self.values = {"*": None}
            elif module in ("typing", "typing_extensions") and alias.name == "TYPE_CHECKING":
                self.values[local] = False
            elif module in (self.package, self.bare):
                # An initializer can import a child and later replace its value.
                value = self._export(self.values, alias.name)
                if value == _Child(alias.name):
                    self.imported_children.add(alias.name)
                    self.values[alias.name] = value
                self.values[local] = value
            else:
                self.values[local] = None

    def visit_Name(self, node: ast.Name) -> object:
        if isinstance(node.ctx, ast.Store):
            self.values[node.id] = None
        elif isinstance(node.ctx, ast.Del):
            self.values.pop(node.id, None)
        return self.values.get(node.id)

    def visit_Assign(self, node: ast.Assign | ast.AnnAssign | ast.NamedExpr) -> object:
        if node.value is None:  # An annotation alone does not assign a value.
            return None
        value = self.visit(node.value)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                self.values[target.id] = value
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
        if mapping is self._namespace:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                self.values[key.value] = value
            else:
                self.values = {"*": None}
        elif isinstance(mapping, dict):
            updated = {**mapping, key.value: value} if isinstance(key, ast.Constant) else None
            self._replace_mapping(mapping, updated)

    def _replace_mapping(
        self, mapping: dict[object, object], updated: dict[object, object] | None,
    ) -> None:
        # A mutation affects every alias in this branch, but no other branch.
        for name, current in self.values.items():
            if current is mapping:
                self.values[name] = updated

    def visit_FunctionDef(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> None:
        self._visit_all(node.decorator_list)
        if isinstance(node, ast.ClassDef):
            self._visit_all(node.bases)
            self._visit_all(node.keywords)
        else:
            self.visit(node.args)
        self.values[node.name] = None  # The body has its own scope.

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)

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
        if isinstance(value, dict) and node.attr in (
            "clear", "pop", "popitem", "setdefault", "update", "__setitem__", "__delitem__",
        ):
            self._replace_mapping(value, None)
        return None

    def visit_UnaryOp(self, node: ast.UnaryOp) -> bool | None:
        value = self._truth(self.visit(node.operand))
        if isinstance(node.op, ast.Not) and value is not None:
            return not value
        return None

    def visit_BoolOp(self, node: ast.BoolOp) -> bool | None:
        stop = isinstance(node.op, ast.Or)
        result: bool | None = not stop
        skipped = None
        for operand in node.values:
            value = self._truth(self.visit(operand))
            if value is stop:
                result = stop
                break
            if value is None:
                # A later assignment expression may be short-circuited.
                if skipped is None:
                    skipped = self.values.copy()
                else:
                    skipped = self._merge(skipped, self.values)
                result = None
        if skipped is not None:
            self.values = self._merge(skipped, self.values)
        return result

    def visit_Compare(self, node: ast.Compare) -> bool | None:
        values = [self.visit(node.left), *(self.visit(expr) for expr in node.comparators)]
        if len(values) != 2 or not all(isinstance(v, (ast.Constant, bool)) for v in values):
            return None
        left, right = (v.value if isinstance(v, ast.Constant) else v for v in values)
        op = node.ops[0]
        if isinstance(op, (ast.Is, ast.IsNot)) and not all(isinstance(v, bool) for v in values):
            return None
        if isinstance(op, (ast.Eq, ast.Is)):
            return left == right
        if isinstance(op, (ast.NotEq, ast.IsNot)):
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
        if isinstance(mapping, dict):
            if not isinstance(node.ctx, ast.Load):
                self._replace_mapping(mapping, None)
            elif isinstance(key, ast.Constant):
                return mapping.get(key.value)
        return None

    def visit_Call(self, node: ast.Call) -> object:
        if isinstance(node.func, ast.Name) and node.func.id in ("globals", "locals"):
            return self._namespace
        if (
            isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and len(node.args) in (1, 2) and not node.keywords
        ):
            mapping = self.visit(node.func.value)
            key = self.visit(node.args[0])
            default = self.visit(node.args[1]) if len(node.args) == 2 else ast.Constant(value=None)
            if isinstance(mapping, dict) and isinstance(key, ast.Constant):
                return mapping.get(key.value, default)
        else:
            self.generic_visit(node)
        return None


def _package_bindings(init: Path, root: Path) -> _PackageBindings:
    """Find names that may shadow child modules, even in a tiny __init__.py."""
    bare = _module_path_to_import_name(init, root)
    package = f"{root.name}.{bare}" if bare else root.name
    bindings = _PackageBindings(package, bare)
    try:
        if init.is_file():
            tree = ast.parse(init.read_text(encoding="utf-8", errors="replace"))
            bindings.visit(tree)
            return bindings
    except (OSError, SyntaxError, ImportError, RecursionError):
        logger.debug("Could not analyze package bindings in %s", init)
    bindings.values = {"*": None}  # Cannot rule out a package binding.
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
    # Build lookup: dotted name -> relative path
    # Register both the bare name (e.g., "health") and with root dir as
    # package prefix (e.g., "pact.health") so we match either style.
    root_pkg = root.name  # e.g., "pact" if root is src/pact

    # Structural initializers can supply names without having a metrics row.
    initializers = (
        path for path in root.rglob("__init__.py")
        if not any(part in SKIP_DIRS for part in path.parts)
    )
    known_modules = {
        _module_path_to_import_name(path, root): str(path.relative_to(root))
        for path in [*modules, *initializers]
    }
    known_modules.update({
        f"{root_pkg}.{name}" if name else root_pkg: path
        for name, path in known_modules.items()
    })

    bindings: dict[str, _PackageBindings] = {}

    def resolve(module: str, name: str | None, importer: str) -> str | None:
        if not name or name == "*":
            return _resolve_import(module, known_modules)
        child = known_modules.get(f"{module}.{name}")
        if child is None:
            return _resolve_import(module, known_modules)
        base = known_modules.get(module)
        if not base:  # Namespace package without an initializer.
            return child
        if Path(base).name != "__init__.py":
            return base
        if base not in bindings:
            bindings[base] = _package_bindings(root / base, root)
        package = bindings[base]
        if importer == base and name in package.imported_children:
            return child
        return child if package.exposes_child(name) else base

    graph: dict[str, set[str]] = {m.path: set() for m in metrics.values()}
    for mod_path in modules:
        rel = str(mod_path.relative_to(root))
        try:
            source = mod_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (SyntaxError, Exception):
            continue

        package = ".".join((root_pkg, *mod_path.parent.relative_to(root).parts))
        for module_name, names in _extract_imports(tree):
            try:
                module_name = resolve_name(module_name, package)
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
