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

import abc
import ast
import builtins
import collections.abc
import enum
import functools
import importlib
import itertools
import json
import logging
import math
import operator
import os
import pathlib
import sys
import tokenize
import tomllib
import types
import typing
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from importlib.util import resolve_name
from io import BytesIO
from pathlib import Path
from pkgutil import iter_modules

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


def _read_source(path: Path) -> str:
    """Use Python's source encoding rules for metrics, imports and scattered logic."""
    # Universal newlines must be recognized before looking at the first two
    # physical lines. Latin-1 preserves every other byte one-to-one.
    data = path.read_text(encoding="latin-1").encode("latin-1")
    try:
        encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
        return data.decode(encoding, errors="replace")
    except (SyntaxError, LookupError, UnicodeError):
        # Keep best-effort metrics for malformed or unknown encoding declarations.
        return data.decode("utf-8-sig", errors="replace")


def _count_loc(source: str) -> int:
    """Count non-empty, non-comment lines."""
    count = 0
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            count += 1
    return count


def _parse_module(
    path: Path, root: Path, read_source: Callable[[Path], str] = _read_source,
) -> ModuleMetrics:
    """Parse a Python module and compute metrics."""
    rel_path = str(path.relative_to(root))
    try:
        source = read_source(path)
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
    unparsed: bool = False
    failure: _Exit | None = None


@dataclass(frozen=True)
class _ModuleDict:
    """A reference to an analyzed namespace, never the interpreter's globals."""

    module: _ModuleRef


@dataclass(eq=False)
class _LocalException:
    """Nominal identity and ancestry, without constructing a project class."""

    parents: set[_Exit]


_Exit = type | _LocalException


def _is_exception(value: object) -> typing.TypeGuard[_Exit]:
    return isinstance(value, _LocalException) or (
        isinstance(value, type) and issubclass(value, BaseException)
    )


class _EvaluationError(Exception):
    """Stop a path at a statically known expression failure."""

    def __init__(self, reason: type[BaseException]) -> None:
        self.reason = reason


@dataclass(frozen=True)
class _ExceptionValue:
    """Remember a constructed exception's type without calling its constructor."""

    cls: _Exit


@dataclass(frozen=True)
class _Matches:
    """Equality and finite membership impose constraints on the same value."""

    source: object
    choices: frozenset[object]

    def implied_by(self, facts: dict[object, bool]) -> bool | None:
        allowed = None
        excluded = set()
        for test, positive in facts.items():
            if not isinstance(test, _Matches) or test.source != self.source:
                continue
            if positive:
                allowed = test.choices if allowed is None else allowed & test.choices
            else:
                excluded.update(test.choices)
        if self.choices <= excluded:
            return False
        if allowed is not None:
            remaining = allowed - excluded
            if remaining <= self.choices:
                return True
            if remaining.isdisjoint(self.choices):
                return False
        return None


@dataclass(frozen=True)
class _Version:
    """Lower bound on sys.version_info or a leading portion of it."""

    minimum: int | tuple[int, ...]
    full: bool = False

    def compare(self, op: ast.cmpop, other: object, *, reverse: bool) -> bool | None:
        if isinstance(op, (ast.In, ast.NotIn)):
            return None
        if isinstance(self.minimum, int) and isinstance(other, int):
            greater = self.minimum > other
        elif isinstance(self.minimum, tuple) and isinstance(other, tuple):
            if not all(isinstance(part, int) for part in other):
                return None
            # Full version_info has release level and serial after the micro version.
            greater = self.minimum > other or (self.full and self.minimum == other)
        else:
            return None
        higher = (ast.Lt, ast.LtE) if reverse else (ast.Gt, ast.GtE)
        if greater:
            return isinstance(op, (*higher, ast.NotEq, ast.IsNot))
        if self.minimum == other:
            if isinstance(op, higher[1]):
                return True
            if isinstance(op, ast.Gt if reverse else ast.Lt):
                return False
        return None


@dataclass(frozen=True)
class _Symbol:
    """An unknown value whose truth can be tested more than once."""

    key: object
    negated: bool = False
    truth: bool | None = None
    boolean: bool = False

    def inverse(self) -> _Symbol:
        truth = None if self.truth is None else not self.truth
        return _Symbol(self.key, not self.negated, truth, boolean=True)


class _Namespace(_Symbol):
    """A SimpleNamespace created from statically known keyword arguments."""


class _Bindings(dict[str, object]):
    """A live namespace and the conditions known on the way to it."""

    def __init__(self, **names: object) -> None:
        super().__init__(names)
        self.facts: dict[object, bool] = {}
        self.guarded: dict[str, tuple[object, bool, object]] = {}
        self.attributes: dict[tuple[_ModuleRef | _Symbol, str], object] = {}
        self.retained: dict[ast.AST, object] = {}
        self.enclosing: _Bindings | None = None
        self.unknown_exports = False

    def __setitem__(self, name: str, value: object) -> None:
        self.guarded.pop(name, None)
        super().__setitem__(name, value)

    def copy(self) -> _Bindings:
        result = _Bindings()
        result.update(self)
        result.facts = self.facts.copy()
        result.guarded = self.guarded.copy()
        result.attributes = self.attributes.copy()
        result.retained = self.retained.copy()
        result.unknown_exports = self.unknown_exports
        return result

    def truth(self, value: object) -> bool | None:
        if isinstance(value, _Symbol):
            if value.key in self.facts:
                return self.facts[value.key] != value.negated
            if isinstance(value.key, _Matches):
                known = value.key.implied_by(self.facts)
                if known is not None:
                    return known != value.negated
        return _truth(value)

    def assume(self, key: object, truth: bool) -> None:
        self.facts[key] = truth
        for name, (guard, positive, value) in list(self.guarded.items()):
            if key == guard:
                del self.guarded[name]
                if truth == positive:
                    self[name] = value

    def fork(self, value: object) -> tuple[_Bindings | None, _Bindings | None]:
        """Split only an undecided test. Remember its truth in each live scope."""
        truth = self.truth(value)
        if truth is True:
            return self, None
        if truth is False:
            return None, self
        branch = self.copy()
        if isinstance(value, _Symbol):
            branch.assume(value.key, not value.negated)
            self.assume(value.key, value.negated)
        return branch, self

    def replace_aliases(self, original: object, updated: object) -> None:
        """Keep mutations local to this path, including writes through an alias."""
        # Comprehensions have local targets but still mutate enclosing objects.
        scopes = []
        owner: _Bindings | None = self
        while owner is not None:
            scopes.extend((owner, owner.attributes, owner.retained))
            owner = owner.enclosing

        # Copy affected ancestors bottom-up. Shared or deeply nested containers
        # must not duplicate work or consume the interpreter's recursion limit.
        containers = (list, tuple, dict)
        replacements = {id(original): updated}
        pending = [
            (value, False) for scope in scopes for value in scope.values()
            if isinstance(value, containers)
        ]
        # A list may be assigned to one of its own elements, directly or
        # through a nested container. Point the new cycle at the new list.
        if isinstance(updated, list):
            pending.extend((item, False) for item in updated if isinstance(item, containers))
        while pending:
            value, ready = pending.pop()
            key = id(value)
            items = value.values() if isinstance(value, dict) else value
            if not ready:
                if key in replacements:
                    continue
                replacements[key] = value
                pending.append((value, True))
                pending.extend((item, False) for item in items if isinstance(item, containers))
                continue
            parts = [replacements.get(id(item), item) for item in items]
            if any(a is not b for a, b in zip(items, parts)):
                if isinstance(value, dict):
                    replacements[key] = dict(zip(value, parts))
                else:
                    replacements[key] = tuple(parts) if isinstance(value, tuple) else parts

        if isinstance(updated, list):
            updated[:] = [replacements.get(id(item), item) for item in updated]
        for scope in scopes:
            for name, value in scope.items():
                replacement = replacements.get(id(value), value)
                if replacement is not value:
                    scope[name] = replacement


# An unknown value still binds a name. Absence from the mapping means unbound.
_UNKNOWN = object()
_MISSING = object()
_MODULES = object()
_NAMESPACE = object()
# The minimum supported release in pyproject.toml, independent of the host.
_PYTHON_FLOOR = (3, 12, 0)
_VERSION_INFO = _Version(_PYTHON_FLOOR, full=True)
# Snapshot names on trusted interpreter modules. Never import a name from
# inspected code or consult the values of platform-dependent attributes.
_LIBRARY_NAMES = {
    module.__name__: frozenset(vars(module)) for module in (
        abc, ast, builtins, collections, collections.abc, enum, functools, importlib,
        itertools, json, json.decoder, json.encoder, math, operator, os, pathlib,
        sys, tokenize, tomllib, types, typing,
    )
}
_LIBRARY_NAMES["os.path"] = frozenset(vars(os.path))
_SCALARS = (str, bytes, int, float, complex, type(None), type(Ellipsis))
_LITERALS = _SCALARS + (list, tuple, dict, set, range)
_ITERATORS = {"enumerate": enumerate, "zip": zip, "reversed": reversed}
_Iterable = list | tuple | str | bytes | range | Iterator[object]
# A scan suspends at imports so the graph can initialize the dependency first.
_Paths = Generator[_ModuleRef, None, list[_Bindings]]
# Independent tests can double the number of paths. Beyond this limit
# keep common bindings and the guards that determine child shadowing.
_MAX_PATHS = 16
# Bound computed expansions and total iterations across nested loops.
_MAX_EXPANSION = 4096
_LOOP_PROBES = 64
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
    if type(left) is type(right) and not isinstance(left, (list, tuple, dict)) and left == right:
        return left
    return _UNKNOWN


def _binary_value(left: object, op: ast.operator, right: object) -> object:
    if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
        if isinstance(left, (int, float)) and isinstance(right, (int, float)) and right == 0:
            raise _EvaluationError(ZeroDivisionError)
    if isinstance(left, int) and isinstance(right, int):
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.FloorDiv):
            return left // right
        if isinstance(op, ast.Mod):
            return left % right
        # Guard the size before multiplying or raising to a computed power.
        if isinstance(op, ast.Mult) and left.bit_length() + right.bit_length() <= _MAX_EXPANSION:
            return left * right
        if isinstance(op, ast.Pow) and 0 <= right <= _MAX_EXPANSION // max(1, left.bit_length()):
            return left ** right
    if isinstance(op, ast.Add) and isinstance(left, (list, tuple, str, bytes)):
        if isinstance(right, type(left)) and len(left) + len(right) <= _MAX_EXPANSION:
            return operator.add(left, right)
    if isinstance(op, ast.Mult):
        if isinstance(right, (list, tuple, str, bytes)):
            left, right = right, left
        if isinstance(left, (list, tuple, str, bytes)) and isinstance(right, _LITERALS):
            if not isinstance(right, int):
                raise _EvaluationError(TypeError)
            if not -sys.maxsize - 1 <= right <= sys.maxsize:
                raise _EvaluationError(OverflowError)
            if not left or right <= 0:
                return left[:0]
            if len(left) * right <= _MAX_EXPANSION:
                return operator.mul(left, right)
    return _UNKNOWN


def _merge_bindings(paths: list[_Bindings]) -> _Bindings:
    """Keep names bound on every path that can complete normally."""
    if not paths:
        return _Bindings()
    result = paths[0].copy()
    for path in paths[1:]:
        result.unknown_exports |= path.unknown_exports
        for key in list(result.facts):
            if result.facts[key] != path.facts.get(key):
                del result.facts[key]
        for name in list(result.guarded):
            if result.guarded[name] is not path.guarded.get(name):
                del result.guarded[name]
        for target, source in (
            (result, path),
            (result.attributes, path.attributes),
            (result.retained, path.retained),
        ):
            for name in list(target):
                if name not in source:
                    del target[name]
                else:
                    target[name] = _common_value(target[name], source[name])
    return result


def _truth(value: object) -> bool | None:
    if value is _UNKNOWN:
        return None
    if isinstance(value, _Symbol):
        return value.truth
    return bool(value)


def _sequence(
    value: object, *, limit: int | None = None,
) -> list | tuple | str | bytes | range | None:
    """Return only iterables built by the static evaluator, leaving ranges lazy."""
    if isinstance(value, (dict, set)):
        value = tuple(value)
    if isinstance(value, (list, tuple, str, bytes, range)):
        if limit is not None and value[limit:limit + 1]:
            return None
        return value
    if isinstance(value, _SCALARS):
        raise _EvaluationError(TypeError)
    return None


def _unpack(targets: list[ast.expr], value: object) -> list[object]:
    """Check arity before writing targets, including the variable-length middle."""
    items = _sequence(value)
    if items is None:
        return [_UNKNOWN] * len(targets)
    star = next((i for i, t in enumerate(targets) if isinstance(t, ast.Starred)), None)
    # A range may have more than sys.maxsize items. Only inspect the prefix
    # needed to check arity and the suffix needed by the trailing targets.
    size = len(items[:len(targets) + 1])
    if star is None:
        if size != len(targets):
            raise _EvaluationError(ValueError)
        return list(items)
    if size < len(targets) - 1:
        raise _EvaluationError(ValueError)
    end = star + 1 - len(targets)
    middle = items[star:end or None]
    rest = _UNKNOWN if isinstance(middle, range) and middle[_MAX_EXPANSION:] else list(middle)
    return [*items[:star], rest, *(items[end:] if end else ())]


def _list_update(items: list, index: object, value: object) -> object:
    """Apply indexing and slice rules to a copy, including Python's failure modes."""
    if not isinstance(index, (int, slice)):
        if isinstance(index, _LITERALS):
            raise _EvaluationError(TypeError)
        return _UNKNOWN
    updated = items.copy()
    try:
        if value is _MISSING:
            del updated[index]
        elif isinstance(index, slice):
            index.indices(len(items))  # Invalid slices fail before unpacking the RHS.
            parts = _sequence(value, limit=_MAX_EXPANSION)
            if parts is None:
                return _UNKNOWN
            updated[index] = parts
            if len(updated) > max(len(items), _MAX_EXPANSION):
                return _UNKNOWN
        else:
            updated[index] = value
    except (IndexError, ValueError, TypeError) as error:
        raise _EvaluationError(type(error)) from error
    return updated


def _compare(left: object, op: ast.cmpop, right: object) -> object:
    if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(left, (list, dict, set)):
        # Identity doesn't depend on the contents, which can even be cyclic.
        if right is not _UNKNOWN:
            return (left is right) == isinstance(op, ast.Is)
    for item in (left, right):
        if _truth(item) is None:
            return _UNKNOWN
        if isinstance(item, (tuple, list, dict)):
            if item is right and isinstance(item, dict) and isinstance(op, (ast.In, ast.NotIn)):
                continue  # Only the scalar keys matter.
            items = item.values() if isinstance(item, dict) else item
            if any(_truth(x) is None or isinstance(x, (tuple, list, dict)) for x in items):
                return _UNKNOWN
    try:
        if isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(right, range) and isinstance(left, int):
                return (int(left) in right) == isinstance(op, ast.In)
            if isinstance(right, (str, bytes, tuple, list, dict, set)):
                return (left in right) == isinstance(op, ast.In)
        compare = _COMPARISONS.get(type(op))
        if compare:
            return compare(left, right)
    except (TypeError, ValueError, OverflowError):
        pass  # Incomparable literals.
    return _UNKNOWN


def _builtin_value(name: str, args: list[object]) -> object:
    """Model simple guards over literals without expanding ranges or calling user functions."""
    if name == "range":
        if not 1 <= len(args) <= 3 or any(
            isinstance(arg, _LITERALS) and not isinstance(arg, int) for arg in args
        ):
            raise _EvaluationError(TypeError)
        numbers = [a for a in args if isinstance(a, int)]
        if len(numbers) == len(args):
            if len(numbers) == 3 and numbers[2] == 0:
                raise _EvaluationError(ValueError)
            return range(*numbers)
    if not args:
        empty = {"list": [], "tuple": (), "set": set(), "dict": {}, "bool": False}
        return empty.get(name, _UNKNOWN)
    if len(args) != 1:
        if name in ("list", "tuple"):
            raise _EvaluationError(TypeError)
        return _UNKNOWN
    arg = args[0]
    if name == "bool":
        truth = _truth(arg)
        if truth is not None:
            return truth
        if isinstance(arg, _Symbol):
            return _Symbol(arg.key, arg.negated, boolean=True)
    if name == "len" and isinstance(arg, (list, tuple, str, bytes, set, dict, range)):
        try:
            return len(arg)
        except OverflowError as error:
            raise _EvaluationError(OverflowError) from error
    if name in ("list", "tuple"):
        items = _sequence(arg, limit=_MAX_EXPANSION)
        if items is not None:
            return list(items) if name == "list" else tuple(items)
    if name in ("all", "any") and isinstance(arg, (list, tuple)):
        stop = name == "any"
        tests = [_truth(item) for item in arg]
        if stop in tests:
            return stop
        return _UNKNOWN if None in tests else not stop
    return _UNKNOWN


def _library_children(package: str) -> frozenset[str]:
    """Find importable children in the standard library, without loading them."""
    if package == "os":
        return frozenset({"path"})  # An alias registered without a package directory.
    parts = package.split(".")
    if parts[0] not in sys.stdlib_module_names or not all(p.isidentifier() for p in parts):
        return frozenset()
    directory = Path(ast.__file__).parent.joinpath(*parts)
    if not directory.is_dir():
        return frozenset()
    # Enumerating actual names preserves import case even on a case-insensitive disk.
    return frozenset(info.name for info in iter_modules([str(directory)]))


class _ImportGraph:
    """Index local modules before traversing their imports in initialization order."""

    def __init__(self, root: Path, modules: list[Path], metrics: dict[str, ModuleMetrics]) -> None:
        self.root = root
        self.local: dict[str, _ModuleRef] = {}
        self.external: dict[str, _ModuleRef] = {}
        self.library_children = cache(_library_children)
        self.children: dict[str, set[str]] = {}
        self.edges: dict[str, set[str]] = {path: set() for path in metrics}
        self.deferred: list[tuple[_ModuleImports, ast.Import | ast.ImportFrom]] = []
        root_is_package = (root / "__init__.py").is_file()
        for path in modules:
            dotted = _module_path_to_import_name(path, root)
            qualified = f"{root.name}.{dotted}" if dotted else root.name
            name, alias = (qualified, dotted) if root_is_package else (dotted, qualified)
            module = _ModuleRef(name, str(path.relative_to(root)))
            self.local[name] = module
            # Preserve bare project imports, but a package's own typing.py
            # (for example) is not the top-level library named typing.
            top = alias.partition(".")[0]
            library = top in sys.stdlib_module_names or top == "typing_extensions"
            if alias and not (root_is_package and library):
                self.local.setdefault(alias, module)

        # A directory without an initializer can still be a namespace package.
        for name in list(self.local):
            parent, _, child = name.rpartition(".")
            while parent:
                self.children.setdefault(parent, set()).add(child)
                if parent in self.local:
                    break
                self.local[parent] = _ModuleRef(parent, exports=_Bindings())
                parent, _, child = parent.rpartition(".")

    def resolve(self, name: str, *, relative: bool = False) -> _ModuleRef | None:
        """Distinguish a missing local module from an unknown external dependency."""
        if not relative and name in sys.builtin_module_names:
            return self.external.setdefault(name, _ModuleRef(name))
        if not relative and "." in name and name.partition(".")[0] in sys.builtin_module_names:
            return None  # A built-in module has no package search path.
        if name in self.local:
            return self.local[name]
        if relative or name.partition(".")[0] in self.local:
            return None
        parent, *parts = name.split(".")
        if parent in sys.stdlib_module_names:
            for part in parts:
                if part not in self.library_children(parent):
                    return None
                parent += "." + part
        return self.external.setdefault(name, _ModuleRef(name))

    def roots(self) -> Iterator[_ModuleRef]:
        yield from self.local.values()
        # Function bodies can depend on names bound later in the initializer.
        for analysis, node in self.deferred:
            yield from analysis.import_statement(node, None)

    def visit(self, module: _ModuleRef, read_source: Callable[[Path], str]) -> Iterator[_ModuleRef]:
        if module.path is None or module.exports is not None:
            return
        parent = self.local.get(module.name.rpartition(".")[0])
        if parent is not None and parent is not module:
            yield parent
            if module.exports is not None:
                return  # The initializer imported this module itself.

        path = self.root / module.path
        try:
            tree = ast.parse(read_source(path))
        except (OSError, SyntaxError, ValueError, RecursionError):
            module.exports = _Bindings()
            module.unparsed = True
            return
        package = module.name if path.name == "__init__.py" else module.name.rpartition(".")[0]
        analysis = _ModuleImports(self, module, package or self.root.name)
        initial = _Bindings(__package__=analysis.package, __name__=module.name)
        # Publish before descending. Circular imports see the live namespace,
        # while later imports see the result after the last statement.
        module.exports = initial
        module.loading = True
        paths = yield from analysis.scan(tree.body, [initial])
        module.loading = False
        module.exports = _merge_bindings(paths)
        if not paths:
            module.failure = analysis.failure()


class _ModuleImports:
    """Track module bindings and record each dependency at its import site."""

    def __init__(self, graph: _ImportGraph, module: _ModuleRef, package: str) -> None:
        self.graph = graph
        self.module = module
        self.package = package
        self.deferred_annotations = False
        self._exits: dict[_Exit, list[_Bindings]] = {}
        self._exception: _Exit = ast.Raise
        self._symbols: dict[tuple[object, ...], object] = {}
        self._children = graph.children.get(module.name, set())
        self._loop_depth = 0
        self._loop_steps = _MAX_EXPANSION

    @contextmanager
    def _iteration_budget(self) -> Iterator[None]:
        """Share a limit across nested loops, never across unrelated paths."""
        if not self._loop_depth:
            self._loop_steps = _MAX_EXPANSION
        self._loop_depth += 1
        try:
            yield
        finally:
            self._loop_depth -= 1

    def _bounded(self, paths: list[_Bindings]) -> list[_Bindings]:
        """Merge unrelated alternatives first, preserving child shadowing."""
        if len(paths) <= _MAX_PATHS:
            return paths
        groups: dict[frozenset[str], list[_Bindings]] = {}
        for path in paths:
            names = frozenset(self._children.intersection(path))
            groups.setdefault(names, []).append(path)
        if len(groups) <= _MAX_PATHS:
            return [_merge_bindings(group) for group in groups.values()]

        # Factor independent guards instead of keeping the Cartesian product
        # of all shadowed children. Restore a binding only when a single fact
        # exactly predicts its presence on every path.
        common = _merge_bindings(paths)
        for name in self._children.difference(common):
            present = [path for path in paths if name in path]
            if not present:
                continue
            for key, truth in present[0].facts.items():
                if all(
                    path.facts.get(key) == (truth if name in path else not truth)
                    for path in paths
                ):
                    value = present[0][name]
                    for path in present[1:]:
                        value = _common_value(value, path[name])
                    common.guarded[name] = (key, truth, value)
                    break
        return [common]

    def _member(
        self, base: _ModuleRef, name: str, bindings: _Bindings | None, *, importing: bool = False,
    ) -> object:
        if name == "__dict__":
            return _ModuleDict(base)
        if bindings is not None and (base, name) in bindings.attributes:
            return bindings.attributes[base, name]
        exports = bindings if base is self.module and bindings is not None else base.exports
        if exports is not None:
            if name in exports:
                return exports[name]
            if base.unparsed:
                # A read failure gives no evidence that a child is unshadowed.
                return _UNKNOWN
            child = self.graph.local.get(f"{base.name}.{name}")
            if child is not None and (importing or not base.loading):
                return child
            return _UNKNOWN if exports.unknown_exports or "__getattr__" in exports else _MISSING
        if base.name in ("typing", "typing_extensions") and name == "TYPE_CHECKING":
            return False
        if importing and name in self.graph.library_children(base.name):
            return self.graph.resolve(f"{base.name}.{name}")
        if base.name in _LIBRARY_NAMES and name not in _LIBRARY_NAMES[base.name]:
            return _MISSING
        if base.name == "builtins":
            return _exception_class(name)
        if base.name == "sys":
            if name == "modules":
                return _MODULES
            if name == "version_info":
                return _Symbol(_VERSION_INFO, truth=True)
            if name == "platform":
                return _Symbol((base, name), truth=True)
        if base.name == "types" and name == "SimpleNamespace":
            return _NAMESPACE
        return _Symbol((base, name))

    def _write(
        self, base: object, name: str, value: object, bindings: _Bindings,
        missing: type[BaseException] = AttributeError,
    ) -> None:
        """Bare names, module attributes and dictionary keys share one binding."""
        if value is _UNKNOWN:
            value = _Symbol(object())
        if base is self.module:
            if value is not _MISSING:
                bindings[name] = value
            elif bindings.pop(name, _MISSING) is _MISSING:
                raise _EvaluationError(missing)
        elif isinstance(base, (_ModuleRef, _Symbol)):
            bindings.attributes[base, name] = value

    def _store_item(
        self, mapping: object, index: object, value: object, bindings: _Bindings,
    ) -> None:
        if isinstance(mapping, _ModuleDict) and isinstance(index, str):
            self._write(mapping.module, index, value, bindings, KeyError)
        elif isinstance(mapping, list):
            bindings.replace_aliases(mapping, _list_update(mapping, index, value))
        elif isinstance(mapping, dict) and isinstance(index, _SCALARS):
            updated = mapping.copy()
            if value is not _MISSING:
                updated[index] = value
            elif updated.pop(index, _MISSING) is _MISSING:
                raise _EvaluationError(KeyError)
            bindings.replace_aliases(mapping, updated)

    def _bind_target(self, target: ast.expr, value: object, bindings: _Bindings) -> None:
        if isinstance(target, (ast.Name, ast.Attribute, ast.Subscript)):
            if isinstance(target.ctx, ast.Del):
                value = _MISSING
            if isinstance(target, ast.Name):
                self._write(self.module, target.id, value, bindings, NameError)
            elif isinstance(target, ast.Attribute):
                base = self._value(target.value, bindings)
                self._write(base, target.attr, value, bindings)
            else:
                mapping = self._value(target.value, bindings)
                index = self._value(target.slice, bindings)
                self._store_item(mapping, index, value, bindings)
        elif isinstance(target, (ast.List, ast.Tuple)):
            for item, part in zip(target.elts, _unpack(target.elts, value)):
                self._bind_target(item, part, bindings)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value, value, bindings)

    def _augment(self, node: ast.AugAssign, bindings: _Bindings) -> None:
        # Augmented assignments evaluate the receiver and index just once,
        # before the right hand side. A slice returns a new list to store back.
        target = node.target
        if isinstance(target, ast.Subscript):
            base = self._value(target.value, bindings)
            index = self._value(target.slice, bindings)
            left = self._item(base, index, bindings)
        elif isinstance(target, ast.Attribute):
            base = self._value(target.value, bindings)
            left = self._attribute(base, target.attr, bindings)
        else:
            left = self._value(target, bindings)
        if isinstance(target, ast.Subscript):
            bindings.retained[target] = base
            try:
                right = self._value(node.value, bindings)
            finally:
                base = bindings.retained.pop(target)
        else:
            right = self._value(node.value, bindings)
        if isinstance(left, list) and isinstance(node.op, ast.Add):
            updated = _list_update(left, slice(len(left), None), right)
        else:
            updated = _binary_value(left, node.op, right)
        if isinstance(left, list) and isinstance(node.op, (ast.Add, ast.Mult)):
            bindings.replace_aliases(left, updated)
        if isinstance(target, ast.Subscript):
            self._store_item(base, index, updated, bindings)
        elif isinstance(target, ast.Attribute):
            self._write(base, target.attr, updated, bindings)
        else:
            self._bind_target(target, updated, bindings)

    def _symbol(self, op: object, *values: object, boolean: bool = False) -> object:
        """Intern pure operations on stable inputs without nesting expression trees."""
        key = [op]
        for value in values:
            if isinstance(value, (tuple, list)):
                if any(
                    item is _UNKNOWN or isinstance(item, (tuple, list, dict, set))
                    for item in value
                ):
                    return _UNKNOWN
                value = (type(value), tuple(value))
            elif isinstance(value, (dict, set)) and op is ast.In:
                value = frozenset(value)
            elif value is _UNKNOWN or isinstance(value, (dict, set)):
                return _UNKNOWN
            key.append(value)
        return _Symbol(self._symbols.setdefault(tuple(key), object()), boolean=boolean)

    def _boolean(self, values: list[object], *, disjunction: bool = False) -> object:
        """Normalize `a or b` and `not a and not b` to opposite tests."""
        terms = set()
        for value in values:
            if not isinstance(value, _Symbol):
                return _UNKNOWN
            sign = value.negated != disjunction
            if (value.key, not sign) in terms:
                return disjunction
            terms.add((value.key, sign))
        if len(terms) == 1:
            return values[0]
        key = self._symbols.setdefault((ast.And, frozenset(terms)), object())
        return _Symbol(key, disjunction, boolean=True)

    def _comparison(self, left: object, op: ast.cmpop, right: object) -> object:
        if not isinstance(left, _Symbol) and not isinstance(right, _Symbol):
            return _compare(left, op, right)
        for operand, other, reverse in ((left, right, False), (right, left, True)):
            if isinstance(operand, _Symbol) and isinstance(operand.key, _Version):
                known = operand.key.compare(op, other, reverse=reverse)
                if known is not None:
                    return known
        if isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
            if isinstance(right, _Symbol) and not isinstance(left, _Symbol):
                left, right = right, left
        if isinstance(left, _Symbol) and left.boolean and not isinstance(right, _Symbol):
            # A Boolean has just two possible values, including for numeric
            # comparisons and membership. Retain its original guard identity.
            low = _compare(False, op, right)
            high = _compare(True, op, right)
            if isinstance(low, bool) and isinstance(high, bool):
                if low == high:
                    return low
                return left if high else left.inverse()
        # Give complementary tests one identity, including reversed operands.
        if isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
            kind = ast.Eq if isinstance(op, (ast.Eq, ast.NotEq)) else ast.Is
            positive = isinstance(op, (ast.Is, ast.Eq))
            if left == right:
                return positive
            if _truth(left) is not None and _truth(right) is not None:
                if _truth(left) != _truth(right):
                    return not positive
            if kind is ast.Eq and isinstance(right, _SCALARS):
                return _Symbol(_Matches(left, frozenset([right])), not positive, boolean=True)
            if isinstance(right, _Symbol):
                left, right = frozenset((left, right)), None
        elif isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(right, (tuple, list, dict, set, range)) and not right:
                return isinstance(op, ast.NotIn)
            if isinstance(left, _Symbol) and isinstance(right, (tuple, list, dict, set)):
                if all(isinstance(item, _SCALARS) for item in right):
                    key = _Matches(left, frozenset(right))
                    return _Symbol(key, isinstance(op, ast.NotIn), boolean=True)
            kind = ast.In
        else:
            if isinstance(op, (ast.Gt, ast.LtE)):
                left, right = right, left
            kind = ast.Lt
        result = self._symbol(kind, left, right, boolean=True)
        if isinstance(result, _Symbol) and isinstance(
            op, (ast.NotEq, ast.IsNot, ast.NotIn, ast.LtE, ast.GtE),
        ):
            return result.inverse()
        return result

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
        if isinstance(node, (ast.Call, ast.Attribute, ast.Subscript)) and value is _UNKNOWN:
            self._exit(ast.Raise, bindings)
        return value

    def _attribute(self, base: object, name: str, bindings: _Bindings) -> object:
        if isinstance(base, list) and not hasattr(base, name):
            raise _EvaluationError(AttributeError)
        if isinstance(base, _ModuleRef):
            value = self._member(base, name, bindings)
            if value is not _MISSING:
                return value
            if not name.startswith("__"):
                raise _EvaluationError(AttributeError)
        if isinstance(base, _Symbol):
            if (base, name) in bindings.attributes:
                value = bindings.attributes[base, name]
                if value is _MISSING:
                    raise _EvaluationError(AttributeError)
                return value
            if isinstance(base, _Namespace) and not name.startswith("__"):
                raise _EvaluationError(AttributeError)
            if base.key == _VERSION_INFO and name == "major":
                return _Symbol(_Version(_PYTHON_FLOOR[0]), truth=True)
            return self._symbol(ast.Attribute, base, name)
        return _UNKNOWN

    def _item(self, seq: object, index: object, bindings: _Bindings) -> object:
        if seq is _MODULES and index == self.module.name:
            return self.module
        if isinstance(seq, _ModuleDict) and isinstance(index, str):
            value = self._member(seq.module, index, bindings)
            if value is _MISSING:
                raise _EvaluationError(KeyError)
            return value
        if isinstance(seq, dict) and isinstance(index, _SCALARS):
            if index not in seq:
                raise _EvaluationError(KeyError)
            return seq[index]
        if isinstance(index, slice) and isinstance(index.step, int) and index.step == 0:
            raise _EvaluationError(ValueError)
        if isinstance(seq, _Symbol):
            if seq.key == _VERSION_INFO:
                fields = range(5)
                if isinstance(index, int):
                    if not -len(fields) <= index < len(fields):
                        raise _EvaluationError(IndexError)
                    if fields[index] == 0:
                        return _Symbol(_Version(_PYTHON_FLOOR[0]), truth=True)
                elif isinstance(index, slice):
                    try:
                        indices = fields[index]
                    except TypeError as error:
                        raise _EvaluationError(TypeError) from error
                    if not indices:
                        return ()
                    if indices == fields:
                        return seq
                    start, stop, step = index.indices(len(fields))
                    if start == 0 and step == 1 and stop <= len(_PYTHON_FLOOR):
                        return _Symbol(_Version(_PYTHON_FLOOR[:stop]), truth=True)
            return self._symbol(ast.Subscript, seq, index)
        if isinstance(seq, (tuple, list, str, bytes, range)):
            if isinstance(index, (int, slice)):
                try:
                    return seq[index]
                except (IndexError, ValueError, TypeError) as error:
                    raise _EvaluationError(type(error)) from error
            if isinstance(index, _LITERALS):
                raise _EvaluationError(TypeError)
        return _UNKNOWN

    def _evaluate(self, node: ast.expr, bindings: _Bindings) -> object:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in bindings:
                return bindings[node.id]
            if not bindings.unknown_exports and not node.id.startswith("__"):
                if node.id not in _LIBRARY_NAMES["builtins"]:
                    raise _EvaluationError(NameError)
            return _exception_class(node.id)
        if isinstance(node, ast.NamedExpr):
            value = self._evaluate(node.value, bindings)
            if value is _UNKNOWN:
                value = _Symbol(object())
            self._bind_target(node.target, value, bindings)
            return value
        if isinstance(node, ast.Attribute):
            return self._attribute(self._evaluate(node.value, bindings), node.attr, bindings)
        if isinstance(node, (ast.Tuple, ast.List)):
            items = []
            for item in node.elts:
                if isinstance(item, ast.Starred):
                    extra = _sequence(self._evaluate(item.value, bindings), limit=_MAX_EXPANSION)
                    if extra is None or len(items) + len(extra) > _MAX_EXPANSION:
                        return _UNKNOWN
                    items.extend(extra)
                else:
                    items.append(self._evaluate(item, bindings))
            return tuple(items) if isinstance(node, ast.Tuple) else items
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return self._comprehension(node, bindings)
        if isinstance(node, ast.Subscript):
            seq = self._evaluate(node.value, bindings)
            index = self._evaluate(node.slice, bindings)
            return self._item(seq, index, bindings)
        if isinstance(node, ast.Slice):
            parts = [self._evaluate(expr, bindings) if expr else None
                     for expr in (node.lower, node.upper, node.step)]
            if all(isinstance(part, _SCALARS) for part in parts):
                return slice(*parts)
        if isinstance(node, ast.UnaryOp):
            operand = self._evaluate(node.operand, bindings)
            if isinstance(node.op, ast.Not) and isinstance(operand, _Symbol):
                return operand.inverse()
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
            unknowns = []
            for expr in node.values:
                value = self._evaluate(expr, scope)
                truth = scope.truth(value)
                if truth == stop:
                    return value if scope is bindings else stop
                if truth is None:
                    unknowns.append(value)
                    # Later operands may be skipped. Their assignments are conditional.
                    if scope is bindings:
                        scope = bindings.copy()
            if not unknowns:
                return value
            return self._boolean(unknowns, disjunction=stop)
        if isinstance(node, ast.Compare):
            left = self._evaluate(node.left, bindings)
            unknowns = []
            for op, expr in zip(node.ops, node.comparators):
                right = self._evaluate(expr, bindings.copy() if unknowns else bindings)
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, _ModuleDict):
                    if not isinstance(left, str):
                        return _UNKNOWN
                    present = self._member(right.module, left, bindings) is not _MISSING
                    comparison = present == isinstance(op, ast.In)
                else:
                    comparison = self._comparison(left, op, right)
                truth = bindings.truth(comparison)
                if truth is False:
                    return False
                if truth is None:
                    unknowns.append(comparison)
                left = right
            return self._boolean(unknowns) if unknowns else True
        if isinstance(node, ast.IfExp):
            test = bindings.truth(self._evaluate(node.test, bindings))
            if test is not None:
                return self._evaluate(node.body if test else node.orelse, bindings)
            left_scope, right_scope = bindings.copy(), bindings.copy()
            left = self._evaluate(node.body, left_scope)
            right = self._evaluate(node.orelse, right_scope)
            bindings.update(_merge_bindings([left_scope, right_scope]))
            return _common_value(left, right)
        if isinstance(node, ast.Call):
            return self._call(node, bindings)
        elif isinstance(node, ast.Lambda):
            self._defaults(node.args, bindings)
        elif isinstance(node, ast.Set):
            elements = [self._evaluate(item, bindings) for item in node.elts]
            if all(isinstance(item, _SCALARS) for item in elements):
                return set(elements)
        elif isinstance(node, ast.Dict):
            entries = {}
            known = True
            for key, value in zip(node.keys, node.values):
                name = self._evaluate(key, bindings) if key is not None else _UNKNOWN
                item = self._evaluate(value, bindings)
                if key is None and isinstance(item, dict):
                    entries.update(item)
                elif isinstance(name, _SCALARS):
                    entries[name] = item
                else:
                    known = False
            if known:
                return entries
        elif isinstance(node, ast.BinOp):
            left = self._evaluate(node.left, bindings)
            right = self._evaluate(node.right, bindings)
            return _binary_value(left, node.op, right)
        elif isinstance(node, (ast.JoinedStr, ast.FormattedValue, ast.Starred)):
            # Eager operands can bind names even when the result is unknown.
            for part in ast.iter_child_nodes(node):
                if isinstance(part, ast.expr):
                    self._evaluate(part, bindings)
        return _UNKNOWN

    def _builtin(self, name: str, args: list[object], bindings: _Bindings) -> object:
        if name == "len" and len(args) == 1 and isinstance(args[0], _Symbol):
            return self._symbol("len", args[0])
        if name in ("globals", "locals", "vars") and not args:
            return _ModuleDict(self.module)
        if name == "vars" and len(args) == 1 and isinstance(args[0], _ModuleRef):
            return _ModuleDict(args[0])
        if (
            name in ("getattr", "hasattr", "setattr", "delattr")
            and len(args) in (2, 3)
            and isinstance(args[0], _ModuleRef)
            and isinstance(args[1], str)
        ):
            base, member = args[0], args[1]
            if name in ("setattr", "delattr"):
                if len(args) != (3 if name == "setattr" else 2):
                    raise _EvaluationError(TypeError)
                self._write(base, member, args[2] if name == "setattr" else _MISSING, bindings)
                return None
            value = self._member(base, member, bindings)
            if name == "hasattr":
                return value is not _MISSING
            if value is not _MISSING:
                return value
            if len(args) == 3:
                return args[2]
            raise _EvaluationError(AttributeError)
        return _builtin_value(name, args)

    def _call(self, node: ast.Call, bindings: _Bindings, *, iterating: bool = False) -> object:
        """Read arguments in order. Only model known functions on static values."""
        receiver = None
        if isinstance(node.func, ast.Attribute):
            receiver = self._evaluate(node.func.value, bindings)
            func = self._attribute(receiver, node.func.attr, bindings)
        else:
            func = self._evaluate(node.func, bindings)
        builtin = None
        if isinstance(node.func, ast.Name) and node.func.id not in bindings:
            builtin = node.func.id
        iterator = _ITERATORS.get(builtin) if iterating and builtin else None

        def operand(expr: ast.expr) -> object:
            if iterator and isinstance(expr, ast.Call):
                return self._call(expr, bindings, iterating=True)
            return self._evaluate(expr, bindings)

        args: list[object] = []
        keywords: dict[str, object] = {}
        known = True
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                parts = _sequence(operand(arg.value), limit=_MAX_EXPANSION)
                if parts is None or len(args) + len(parts) > _MAX_EXPANSION:
                    known = False
                else:
                    args.extend(parts)
            else:
                args.append(operand(arg))
        for keyword in node.keywords:
            value = operand(keyword.value)
            if keyword.arg is not None:
                if keyword.arg in keywords:
                    raise _EvaluationError(TypeError)
                keywords[keyword.arg] = value
            elif isinstance(value, dict):
                if any(not isinstance(k, str) or k in keywords for k in value):
                    raise _EvaluationError(TypeError)
                keywords.update(value)
            elif isinstance(value, _LITERALS):
                raise _EvaluationError(TypeError)
            else:
                known = False
        if _is_exception(func):
            return _ExceptionValue(func)
        if not known:
            return _UNKNOWN
        if iterator:
            # Only these built-ins, on values produced here. Leave consumption
            # lazy so a break can precede a strict zip length mismatch.
            if any(
                not isinstance(value, _LITERALS + (Iterator,))
                for value in (*args, *keywords.values())
            ):
                return _UNKNOWN
            try:
                return iterator(*args, **keywords)
            except (TypeError, OverflowError) as error:
                raise _EvaluationError(type(error)) from error
        if func is _NAMESPACE:
            namespace = _Namespace(object(), truth=True)
            for key, value in keywords.items():
                if isinstance(key, str):
                    bindings.attributes[namespace, key] = value
            return namespace
        if builtin:
            if not keywords:
                return self._builtin(builtin, args, bindings)
            if builtin in ("list", "tuple", "range"):
                raise _EvaluationError(TypeError)
        if not isinstance(node.func, ast.Attribute):
            return _UNKNOWN
        method = node.func.attr
        if isinstance(receiver, _ModuleDict):
            if method == "update" and (not args or len(args) == 1 and isinstance(args[0], dict)):
                for key, value in {**(args[0] if args else {}), **keywords}.items():
                    if isinstance(key, str):
                        self._write(receiver.module, key, value, bindings)
                return None
            if method in ("get", "setdefault") and len(args) in (1, 2) and isinstance(args[0], str):
                value = self._member(receiver.module, args[0], bindings)
                if value is _MISSING:
                    value = args[1] if len(args) == 2 else None
                    if method == "setdefault":
                        self._write(receiver.module, args[0], value, bindings)
                return value
        if isinstance(receiver, list):
            return self._list_call(receiver, method, args, keywords, bindings)
        if keywords:
            return _UNKNOWN
        if isinstance(receiver, str) and not args:
            if method == "upper":
                return receiver.upper()
            if method == "lower":
                return receiver.lower()
            if method == "casefold":
                return receiver.casefold()
        if isinstance(func, _Symbol) and method in (
            "startswith", "endswith", "upper", "lower", "casefold",
        ):
            return self._symbol(
                ast.Call, func, *args, boolean=method in ("startswith", "endswith"),
            )
        return _UNKNOWN

    def _list_call(
        self, items: list, method: str, args: list[object], keywords: dict[str, object],
        bindings: _Bindings,
    ) -> object:
        """Apply only built-in list operations, on a path-local copy."""
        if method not in (
            "append", "insert", "extend", "pop", "remove", "clear", "reverse", "sort", "copy",
        ):
            return _UNKNOWN
        if method in ("pop", "insert") and args and not isinstance(args[0], _LITERALS):
            return _UNKNOWN
        if method == "sort":
            # Never invoke a key function. Sorting no items never calls it.
            key = keywords.pop("key", None)
            if items and key is not None:
                if isinstance(key, _LITERALS):
                    raise _EvaluationError(TypeError)
                return _UNKNOWN
            if "reverse" in keywords and isinstance(keywords["reverse"], _LITERALS):
                keywords["reverse"] = bool(keywords["reverse"])
        if method in ("sort", "remove"):
            # Do not recursively compare nested or symbolic values.
            if any(not isinstance(v, _SCALARS) for v in (*items, *args, *keywords.values())):
                return _UNKNOWN
        if method == "extend" and len(args) == 1:
            parts = _sequence(args[0], limit=_MAX_EXPANSION)
            if parts is None:
                bindings.replace_aliases(items, _UNKNOWN)
                return _UNKNOWN
            args = [parts]
        updated = items.copy()
        try:
            result = getattr(updated, method)(*args, **keywords)
        except (TypeError, ValueError, IndexError, OverflowError) as error:
            raise _EvaluationError(type(error)) from error
        if method != "copy":
            bounded = len(updated) <= max(_MAX_EXPANSION, len(items))
            bindings.replace_aliases(items, updated if bounded else _UNKNOWN)
        return result

    def _iterable(self, expr: ast.expr, bindings: _Bindings) -> _Iterable | None:
        """Model built-in iterators only where they are consumed immediately."""
        if (
            isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id in _ITERATORS and expr.func.id not in bindings
        ):
            value = self._call(expr, bindings, iterating=True)
            return value if isinstance(value, Iterator) else None
        value = self._value(expr, bindings)
        if isinstance(value, _Symbol) and bindings.truth(value) is True:
            return (_UNKNOWN,)  # A known nonempty iterable with unknown elements.
        return _sequence(value)

    def _range_points(self, tail: range, node: ast.AST, bindings: _Bindings) -> list[int]:
        """Represent each side of a tested boundary with actual members of the range."""
        points = {tail[0], tail[-1]}
        operands = (
            operand for test in ast.walk(node) if isinstance(test, ast.Compare)
            for operand in (test.left, *test.comparators)
        )
        for operand in operands:
            # Inspect only side-effect-free comparisons. A probe must not run
            # a call, assign a name or consume the nested iteration budget.
            impure = (ast.Call, ast.NamedExpr, ast.comprehension)
            if any(isinstance(n, impure) for n in ast.walk(operand)):
                continue
            try:
                value = self._evaluate(operand, bindings)
            except (_EvaluationError, RecursionError):
                continue
            choices = value if isinstance(value, (tuple, list, set, dict)) else (value,)
            for bound in choices:
                if isinstance(bound, float) and math.isfinite(bound):
                    bound = math.floor(bound)
                if not isinstance(bound, int):
                    continue
                index = (bound - tail.start) // tail.step
                for neighbor in (index - 1, index, index + 1):
                    point = tail.start + neighbor * tail.step
                    if point in tail:
                        points.add(point)
                if len(points) >= _LOOP_PROBES:
                    return sorted(points, reverse=tail.step < 0)
        return sorted(points, reverse=tail.step < 0)

    def _iterations(
        self, items: _Iterable, node: ast.AST, bindings: _Bindings,
    ) -> Iterator[object]:
        """Bound unrolling, retaining tested range values and the final item."""
        large_range = isinstance(items, range) and bool(items[_MAX_EXPANSION:])
        for index, item in enumerate(items):
            if self._loop_steps and not (large_range and index >= _LOOP_PROBES):
                self._loop_steps -= 1
                yield item
                continue
            if not index or isinstance(items, Iterator):
                # The remaining items cannot be sampled by index.
                yield _UNKNOWN
            elif isinstance(items, range):
                # Slicing avoids taking the length of a range larger than sys.maxsize.
                yield from self._range_points(items[index:], node, bindings)
            else:
                if index + 1 < len(items):
                    yield _UNKNOWN
                yield items[-1]
            return

    def _comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp, bindings: _Bindings,
    ) -> object:
        # Iteration targets are local. A walrus in an eager comprehension
        # binds in the enclosing scope if its expression runs.
        local = bindings.copy()
        local.enclosing = bindings
        targets = {
            expr.target.id for expr in ast.walk(node)
            if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name)
        }
        result: list[object] | None = [] if isinstance(node, ast.ListComp) else None
        if not targets and result is None:
            return _UNKNOWN

        def visit(index: int) -> None:
            nonlocal result
            if index < len(node.generators):
                gen = node.generators[index]
                values = self._iterable(gen.iter, local)
                if values is None:
                    result = None
                    return
                steps = self._loop_steps
                if not isinstance(values, Iterator) and values[steps:steps + 1]:
                    result = None  # A sampled tail cannot give the exact list.
                    if not targets:
                        return
                for item in self._iterations(values, node, local):
                    if item is _UNKNOWN and not self._loop_steps:
                        result = None
                    self._bind_target(gen.target, item, local)
                    for test in gen.ifs:
                        truth = local.truth(self._evaluate(test, local))
                        if truth is None:
                            result = None
                        if not truth:
                            break
                    else:
                        visit(index + 1)
                return
            if isinstance(node, ast.DictComp):
                self._evaluate(node.key, local)
                self._evaluate(node.value, local)
            else:
                value = self._evaluate(node.elt, local)
                if result is not None:
                    result.append(value)

        try:
            with self._iteration_budget():
                visit(0)
        except ValueError as error:
            raise _EvaluationError(ValueError) from error
        finally:
            for name in targets:
                if name in local:
                    bindings[name] = local[name]
        return result if result is not None else _UNKNOWN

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
        if module.exports is None and module.name.partition(".")[0] not in sys.stdlib_module_names:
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
            if base.name == "typing":
                return list(typing.__all__)
            return ["TYPE_CHECKING"] if base.name == "typing_extensions" else []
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
                        # A dotted import with an alias reads the attribute after
                        # loading. The package may have replaced a cached child.
                        parent, _, child = alias.name.rpartition(".")
                        package = self.graph.local.get(parent)
                        if package and package.exports is not None:
                            bindings[alias.asname] = package.exports.get(child, module)
                        else:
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
            if bindings is not None:
                if base.exports is None:
                    bindings.unknown_exports |= base.name != "typing"
                else:
                    bindings.unknown_exports |= base.exports.unknown_exports
            aliases = [ast.alias(name=name) for name in self._star_names(base)]
            if not aliases:
                self._record(base)
        for alias in aliases:
            name = alias.name
            value = self._member(base, name, bindings, importing=True)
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

    def _choices(
        self, expr: ast.expr | None, paths: list[_Bindings],
    ) -> Iterator[tuple[_Bindings, object]]:
        """Yield the selected operand and its bindings, respecting short circuits."""
        pending = [(expr, paths)]
        while pending:
            part, scopes = pending.pop()
            if isinstance(part, ast.IfExp):
                yes, no = self._split(part.test, scopes)
                if no:
                    pending.append((part.orelse, no))
                if yes:
                    pending.append((part.body, yes))
                continue
            if isinstance(part, ast.BoolOp):
                for operand in part.values[:-1]:
                    remaining = []
                    for scope, value in self._choices(operand, scopes):
                        yes_path, no_path = scope.fork(value)
                        if isinstance(part.op, ast.And):
                            stopped, continuing = no_path, yes_path
                        else:
                            stopped, continuing = yes_path, no_path
                        if stopped is not None:
                            yield stopped, value
                        if continuing is not None:
                            remaining.append(continuing)
                    scopes = self._bounded(remaining)
                    if not scopes:
                        break
                if scopes:
                    pending.append((part.values[-1], scopes))
                continue
            for scope in scopes:
                try:
                    value = self._value(part, scope) if part is not None else None
                except _EvaluationError as error:
                    self._exit(error.reason, scope)
                    continue
                yield scope, _Symbol(object()) if value is _UNKNOWN else value

    def _split(
        self, test: ast.expr, paths: list[_Bindings],
    ) -> tuple[list[_Bindings], list[_Bindings]]:
        """Keep the facts justifying each outcome for later statements."""
        negate = False
        while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            negate = not negate
            test = test.operand
        yes, no = [], []
        for scope, value in self._choices(test, paths):
            positive, negative = scope.fork(value)
            if positive is not None:
                yes.append(positive)
                yes = self._bounded(yes)
            if negative is not None:
                no.append(negative)
                no = self._bounded(no)
        return (no, yes) if negate else (yes, no)

    def _conditional(self, node: ast.If, paths: list[_Bindings]) -> _Paths:
        # The AST represents elif as a nested If. Walk the chain iteratively.
        completed = []
        while paths:
            selected, paths = self._split(node.test, paths)
            completed.extend((yield from self.scan(node.body, selected)))
            if len(node.orelse) != 1 or not isinstance(node.orelse[0], ast.If):
                completed.extend((yield from self.scan(node.orelse, paths)))
                break
            completed = self._bounded(completed)
            node = node.orelse[0]
        return self._bounded(completed)

    def _assign(
        self, node: ast.Assign | ast.AnnAssign, paths: list[_Bindings],
    ) -> list[_Bindings]:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        completed = []
        for scope, value in self._choices(node.value, paths):
            try:
                if node.value is not None:
                    for target in targets:
                        self._bind_target(target, value, scope)
                if isinstance(node, ast.AnnAssign) and not self.deferred_annotations:
                    self._value(node.annotation, scope)
                completed.append(scope)
            except _EvaluationError as error:
                self._exit(error.reason, scope)
            completed = self._bounded(completed)
        return completed

    def _exit(self, reason: _Exit, bindings: _Bindings | None) -> None:
        """Keep abrupt exits separate until the enclosing loop or try handles them."""
        if bindings is not None:
            paths = self._exits.setdefault(reason, [])
            paths.append(bindings.copy())
            self._exits[reason] = self._bounded(paths)

    def failure(self) -> _Exit:
        if len(self._exits) == 1:
            return next(iter(self._exits))
        return ast.Raise  # Unknown exception type.

    def _block(
        self, body: list[ast.stmt], paths: list[_Bindings],
    ) -> Generator[_ModuleRef, None, tuple[list[_Bindings], dict[_Exit, list[_Bindings]]]]:
        outer, self._exits = self._exits, {}
        result = yield from self.scan(body, paths)
        exits, self._exits = self._exits, outer
        return result, exits

    def _catches(self, handler: ast.ExceptHandler, reason: _Exit, scope: _Bindings) -> bool | None:
        if handler.type is None:
            return True
        value = self._evaluate(handler.type, scope)
        classes = value if isinstance(value, tuple) else (value,)
        unknown = False
        for cls in classes:
            if not _is_exception(cls):
                unknown = True
            elif reason is ast.Raise:
                if cls is BaseException:
                    return True
                unknown = True
            elif isinstance(reason, _LocalException):
                if reason is cls or cls in reason.parents:
                    return True
            elif isinstance(cls, type) and issubclass(reason, cls):
                return True
        return None if unknown else False

    def _try(self, node: ast.Try | ast.TryStar, paths: list[_Bindings]) -> _Paths:
        successes, pending = yield from self._block(node.body, paths)
        outer, self._exits = self._exits, {}
        paths = yield from self.scan(node.orelse, successes)
        for reason, scopes in pending.items():
            handlers = [] if reason in (ast.Break, ast.Continue) else node.handlers
            for scope in scopes:
                for handler in handlers:
                    try:
                        matches = self._catches(handler, reason, scope)
                    except _EvaluationError as error:
                        self._exit(error.reason, scope)
                        break
                    if matches is False:
                        continue
                    fallback = scope.copy()
                    if handler.name:
                        fallback[handler.name] = _ExceptionValue(reason)
                    previous, self._exception = self._exception, reason
                    results, exits = yield from self._block(handler.body, [fallback])
                    self._exception = previous
                    for result in results:
                        if handler.name:
                            result.pop(handler.name, None)
                        paths.append(result)
                    for raised, failures in exits.items():
                        for failure in failures:
                            if handler.name:
                                failure.pop(handler.name, None)
                            self._exit(raised, failure)
                    if matches is True:
                        break  # Only the first matching handler runs.
                else:
                    self._exit(reason, scope)
        exits, self._exits = self._exits, outer
        for reason, scopes in exits.items():
            remaining = yield from self.scan(node.finalbody, scopes)
            for scope in remaining:
                self._exit(reason, scope)
        return (yield from self.scan(node.finalbody, self._bounded(paths)))

    def _match(self, node: ast.Match, bindings: _Bindings) -> _Paths:
        subject = self._value(node.subject, bindings)
        paths = []
        for case in node.cases:
            pattern = case.pattern
            while isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
                pattern = pattern.pattern
            test: object = _UNKNOWN
            if isinstance(pattern, ast.MatchSingleton):
                test = self._comparison(subject, ast.Is(), pattern.value)
            elif isinstance(pattern, ast.MatchValue):
                test = self._comparison(subject, ast.Eq(), self._value(pattern.value, bindings))
            elif isinstance(pattern, ast.MatchAs) and pattern.pattern is None:
                test = True
            matches = bindings.truth(test)
            if matches is False:
                continue
            branch = bindings.copy()
            if isinstance(test, _Symbol):
                branch.assume(test.key, not test.negated)
            for part in ast.walk(case.pattern):
                if isinstance(part, (ast.MatchAs, ast.MatchStar)) and part.name:
                    branch[part.name] = subject if part is case.pattern else _UNKNOWN
                elif isinstance(part, ast.MatchMapping) and part.rest:
                    branch[part.rest] = _UNKNOWN
            guard = branch.truth(self._value(case.guard, branch)) if case.guard else True
            if guard is not False:
                paths.extend((yield from self.scan(case.body, [branch.copy()])))
            if matches is True and guard is True:
                break
            if guard is True and isinstance(test, _Symbol):
                bindings.assume(test.key, test.negated)
            if guard is not True:
                # Captures happen before the guard. A failed guard does not
                # undo them, but an unsuccessful pattern never made them.
                if matches is True:
                    bindings = branch
                else:
                    bindings = _merge_bindings([bindings, branch])
        else:
            paths.append(bindings)
        return paths

    def _loop(
        self, node: ast.For | ast.AsyncFor | ast.While, bindings: _Bindings,
    ) -> _Paths:
        """Only exhausted paths run the else suite. A continue retests the guard."""
        loop = [bindings]
        broken: list[_Bindings] = []
        exhausted: list[_Bindings] = []
        items: Iterator[object] = iter(())
        position = 0
        uncertain_steps = 0
        live_list = False
        if not isinstance(node, ast.While):
            values = self._iterable(node.iter, bindings)
            if values is None:
                exhausted.append(bindings.copy())  # An unknown iterable may be empty.
                items = iter([_UNKNOWN])
            elif isinstance(values, list):
                # An iterator follows mutations via any alias, even if the
                # variable in the for statement is subsequently rebound.
                bindings.retained[node] = values
                live_list = True
            else:
                items = self._iterations(values, node, bindings)
        while loop:
            if isinstance(node, ast.While):
                loop, stopped = self._split(node.test, loop)
                exhausted = self._bounded(exhausted + stopped)
                if not loop:
                    break
                if stopped:
                    uncertain_steps += 1
                if not self._loop_steps or uncertain_steps > _LOOP_PROBES:
                    if not isinstance(node.test, ast.Constant):
                        exhausted.extend(loop)
                    break
                self._loop_steps -= 1
            else:
                try:
                    item = _UNKNOWN if live_list else next(items, _MISSING)
                except ValueError:
                    # Strict zip fails on exhaustion, after earlier iterations.
                    for path in loop:
                        self._exit(ValueError, path)
                    break
                if item is _MISSING:
                    exhausted.extend(loop)
                    break
                ready = []
                for path in loop:
                    if live_list:
                        active = path.retained.get(node)
                        if isinstance(active, list):
                            if position >= len(active):
                                exhausted.append(path)
                                continue
                            item = active[position if self._loop_steps else -1]
                        else:
                            item = _UNKNOWN
                            path.retained[node] = []
                    try:
                        self._bind_target(node.target, item, path)
                    except _EvaluationError as error:
                        path.retained.pop(node, None)
                        self._exit(error.reason, path)
                    else:
                        ready.append(path)
                loop = ready
                if live_list and loop:
                    position += 1
                    if self._loop_steps:
                        self._loop_steps -= 1
                    else:
                        live_list = False
            normal, exits = yield from self._block(node.body, loop)
            broken = self._bounded(broken + exits.pop(ast.Break, []))
            loop = self._bounded(normal + exits.pop(ast.Continue, []))
            for reason, scopes in exits.items():
                for scope in scopes:
                    scope.retained.pop(node, None)
                    self._exit(reason, scope)
        for path in exhausted + broken:
            path.retained.pop(node, None)
        exhausted = yield from self.scan(node.orelse, self._bounded(exhausted))
        return self._bounded(broken + exhausted)

    def scan(self, body: list[ast.stmt], paths: list[_Bindings]) -> _Paths:
        """Keep alternatives separate while later statements can test their guards."""
        for node in body:
            if not paths:
                break
            if isinstance(node, ast.If):
                paths = yield from self._conditional(node, paths)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                paths = self._assign(node, paths)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                paths = yield from self._try(node, paths)
            else:
                following = []
                for path in paths:
                    following.extend((yield from self._advance(node, path)))
                paths = self._bounded(following)
        return paths

    def _class_value(
        self, node: ast.ClassDef, bindings: _Bindings, annotations: _Bindings,
    ) -> _LocalException | _Symbol:
        parents: set[_Exit] = set()
        for base in node.bases:
            cls = self._value(base, annotations)
            if _is_exception(cls):
                if isinstance(cls, _LocalException):
                    parents.add(cls)
                    parents.update(cls.parents)
                else:
                    parents.update(cls.__mro__)
        for keyword in node.keywords:
            self._value(keyword.value, annotations)
        if parents:
            return _LocalException(parents)
        definition = _Symbol(object(), truth=None if node.decorator_list or node.keywords else True)
        # Literal class attributes can shadow a module alias.
        for stmt in node.body:
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                continue
            if isinstance(stmt.value, ast.Constant):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        bindings.attributes[definition, target.id] = stmt.value.value
        return definition

    def _advance(self, node: ast.stmt, bindings: _Bindings) -> _Paths:
        try:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not (yield from self.import_statement(node, bindings)):
                    return []
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for decorator in node.decorator_list:
                    self._value(decorator, bindings)
                # Generic parameters are visible in annotations and class bases
                # without creating or replacing any names in the package.
                annotations = bindings
                if node.type_params:
                    annotations = bindings.copy()
                    for param in node.type_params:
                        annotations[param.name] = _Symbol(object(), truth=True)
                if isinstance(node, ast.ClassDef):
                    definition = self._class_value(node, bindings, annotations)
                else:
                    definition = _Symbol(object(), truth=None if node.decorator_list else True)
                    self._defaults(node.args, bindings)
                    if not self.deferred_annotations:
                        args = node.args
                        for arg in [
                            *args.posonlyargs, *args.args, args.vararg,
                            *args.kwonlyargs, args.kwarg,
                        ]:
                            if arg and arg.annotation:
                                self._value(arg.annotation, annotations)
                        if node.returns:
                            self._value(node.returns, annotations)
                bindings[node.name] = definition
                # Nested imports contribute dependencies, but not package attributes.
                for nested in ast.walk(node):
                    if isinstance(nested, (ast.Import, ast.ImportFrom)):
                        self.graph.deferred.append((self, nested))
            elif isinstance(node, ast.AugAssign):
                self._augment(node, bindings)
            elif isinstance(node, ast.TypeAlias):
                self._bind_target(node.name, _UNKNOWN, bindings)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    self._bind_target(target, _UNKNOWN, bindings)
            elif isinstance(node, ast.Expr):
                self._value(node.value, bindings)
            elif isinstance(node, ast.Assert):
                value = self._value(node.test, bindings)
                truth = bindings.truth(value)
                if truth is not True:
                    self._exit(AssertionError, bindings)
                    if truth is False:
                        return []
            elif isinstance(node, ast.Match):
                return (yield from self._match(node, bindings))
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    self._value(item.context_expr, bindings)
                    if item.optional_vars:
                        self._bind_target(item.optional_vars, _UNKNOWN, bindings)
                return (yield from self.scan(node.body, [bindings]))
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                with self._iteration_budget():
                    return (yield from self._loop(node, bindings))
            elif isinstance(node, (ast.Break, ast.Continue)):
                self._exit(type(node), bindings)
                return []
            elif isinstance(node, ast.Raise):
                reason = self._exception
                if node.exc is not None:
                    exc = self._value(node.exc, bindings)
                    if isinstance(exc, _ExceptionValue):
                        reason = exc.cls
                    elif _is_exception(exc):
                        reason = exc
                    else:
                        reason = ast.Raise
                self._exit(reason, bindings)
                return []
        except _EvaluationError as error:
            self._exit(error.reason, bindings)
            return []
        return [bindings]


def _build_import_graph(
    root: Path,
    modules: list[Path],
    metrics: dict[str, ModuleMetrics],
    read_source: Callable[[Path], str] = _read_source,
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
            stack.append(graph.visit(module, read_source))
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
    read_source: Callable[[Path], str] = _read_source,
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
            tree = ast.parse(read_source(mod_path))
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

    # Share successful reads across passes, never across assessments.
    read_source = cache(_read_source)
    metrics: dict[str, ModuleMetrics] = {}
    for mod_path in modules:
        m = _parse_module(mod_path, root, read_source)
        metrics[m.path] = m

    # Build import graph and compute fan metrics
    graph = _build_import_graph(root, modules + small_inits, metrics, read_source)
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
    findings.extend(_check_scattered_logic(
        root, modules, known_top_packages, counter, effective_thresholds, read_source,
    ))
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
