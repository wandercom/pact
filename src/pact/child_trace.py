"""Record child calls made during one parent test."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from functools import partial, wraps
from pathlib import PosixPath, PurePosixPath, PureWindowsPath, WindowsPath
from types import CoroutineType, MemberDescriptorType
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

from pact.schemas import IOTrace


_SCALARS = (
    str, bytes, bytearray, int, bool, float, complex, type(None), CoroutineType,
    type(Ellipsis), type(NotImplemented), memoryview,
    date, timedelta, Decimal, range, PosixPath, WindowsPath, PurePosixPath, PureWindowsPath,
)
_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


class _Display:
    """Preformatted text with identity-based hashing, even for identical displays."""

    def __init__(self, representation: str, text: str | None = None) -> None:
        self.representation = representation
        self.text = representation if text is None else text

    def __repr__(self) -> str:
        return self.representation

    def __str__(self) -> str:
        return self.text


def _exception_name(exc: BaseException) -> str:
    # Bypass metaclass properties and formatting hooks on str subclasses.
    return str.__str__(vars(type)["__name__"].__get__(type(exc)))


def _snapshot(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """Keep standard values printable without running user __str__ or __repr__ hooks."""
    kind = type(value)
    if kind is _Display or any(kind is scalar for scalar in _SCALARS):
        return value
    # Extract the native value of a scalar subclass without invoking its overrides.
    for base, extract in (
        (str, str.__str__), (bytes, bytes.__bytes__), (int, int.__int__),
        (float, float.__float__), (complex, complex.__complex__),
    ):
        if issubclass(kind, base):
            return extract(value)
    if kind is UUID and type(value.int) is int:
        return value
    if kind is Fraction and type(value.numerator) is int and type(value.denominator) is int:
        return value
    if kind is datetime or kind is time or kind is timezone:
        # Even an exact datetime can call user hooks through its zone or zone name.
        zone = value if kind is timezone else value.tzinfo
        if zone is None or (type(zone) is ZoneInfo and type(zone.key) is str):
            return value
        if (
            type(zone) is timezone and type(zone.utcoffset(None)) is timedelta
            and type(zone.tzname(None)) is str
        ):
            return value
        if kind is not timezone:
            return f"{value.replace(tzinfo=None)} [custom timezone]"

    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]
    if kind is slice:
        parts = (value.start, value.stop, value.step)
        return slice(*(_snapshot(part, memo) for part in parts))
    if kind is list or kind is dict:
        # Register mutable containers before descending into recursive references.
        result = kind()
        memo[id(value)] = result
        if kind is list:
            result.extend(_snapshot(item, memo) for item in value)
        else:
            # Reinserting keys can compare them, e.g. setting Decimal's FloatOperation.
            for key, item in value.items():
                result[_Display(repr(_snapshot(key, memo)))] = _snapshot(item, memo)
        return result
    if kind is set or kind is frozenset:
        if not value:
            return value
        # Retain iteration order without hashing or comparing the members again.
        body = "{" + ", ".join(repr(_snapshot(item, memo)) for item in value) + "}"
        return _Display(body if kind is set else f"frozenset({body})")
    if kind is tuple:
        items = [_snapshot(item, memo) for item in value]
        if all(old is new for old, new in zip(value, items, strict=True)):
            return value
        return memo.setdefault(id(value), tuple(items))
    if issubclass(kind, BaseException):
        # A lone exception argument uses str, whereas tuples and KeyError use repr.
        memo[id(value)] = _Display("...")
        args = _snapshot(BaseException.args.__get__(value), memo)
        representation = f"{_exception_name(value)}({', '.join(map(repr, args))})"
        result = _Display(representation, _error_message(value, memo))
        memo[id(value)] = result
        return result
    return _Display(object.__repr__(value))


def _stringify(value: object) -> str:
    try:
        return str(_snapshot(value))
    except BaseException:
        return "<unprintable>"


def _error_message(exc: BaseException, memo: dict[int, Any] | None = None) -> str:
    """Use built-in formatting on snapshots, bypassing the child's overrides."""
    if issubclass(type(exc), BaseExceptionGroup):
        message = BaseExceptionGroup.message.__get__(exc)
        children = BaseExceptionGroup.exceptions.__get__(exc)
        return str(BaseExceptionGroup(str.__str__(message), children))
    original = BaseException.args.__get__(exc)
    args = _snapshot(original, memo)
    # The built-in formatters read fields such as filename and reason that can
    # differ from args. Use them directly only when all their values are safe.
    for formatter in (
        KeyError, OSError, ImportError, SyntaxError,
        UnicodeDecodeError, UnicodeEncodeError, UnicodeTranslateError,
    ):
        if not issubclass(type(exc), formatter):
            continue
        fields = (
            slot.__get__(exc) for slot in vars(formatter).values()
            if isinstance(slot, MemberDescriptorType)
        )
        if args is original and all(_snapshot(field, memo) is field for field in fields):
            return formatter.__str__(exc)
        if formatter is OSError:
            # The constructor tuple also contains filenames omitted from args.
            args = _snapshot(OSError.__reduce__(exc)[1], memo)
        return str(formatter(*args))
    return str(BaseException(*args))


def _record_error(trace: IOTrace, exc: BaseException) -> None:
    prefix = ""
    try:
        prefix = f"{_exception_name(exc)}: "
        message = _error_message(exc)
    except BaseException:
        message = "<unprintable>"
    trace.error = prefix + message


class _AsyncCall:
    """Own the child's already-bound coroutine until the caller awaits or closes it."""

    def __init__(self, pending: CoroutineType) -> None:
        self.pending = pending

    def __del__(self) -> None:
        # Closing run() before its first send skips even a finally block in its body.
        if inspect.getcoroutinestate(self.pending) == inspect.CORO_CREATED:
            self.pending.close()

    async def run(self, trace: IOTrace) -> Any:
        try:
            result = await self.pending
        except BaseException as exc:
            _record_error(trace, exc)
            raise
        trace.output = _stringify(result)
        return result


@dataclass
class _Parameters:
    positional: list[str]
    keywords: set[str]
    varargs: str | None
    varkw: str | None


def _parameters(func: Callable[..., Any], *, bound: bool = False) -> _Parameters:
    """Read declared arguments before considering copied signature metadata."""
    function = func.__func__ if inspect.ismethod(func) else func
    if inspect.isfunction(function):
        code = function.__code__
        names, varargs, varkw = inspect.getargs(code)
        if names or "__signature__" not in vars(function):
            start = 1 if code.co_argcount and (bound or inspect.ismethod(func)) else 0
            return _Parameters(
                names[start:code.co_argcount],
                set(names[max(start, code.co_posonlyargcount):]),
                varargs,
                varkw,
            )

    # Pure forwarding functions and native callables can advertise public names.
    values = inspect.signature(func, follow_wrapped=False).parameters.values()
    # Signature uses insertion order. On 3.12, iterating its OrderedDict view
    # rehashes names. Use the base dict iterator before extracting plain strings.
    dict_values = type({}.values())
    entries = (
        dict_values.__iter__(values) if isinstance(values, dict_values) else iter(values)
    )
    params = [(str.__str__(p.name), p) for p in entries]
    return _Parameters(
        [key for key, p in params if p.kind in _POSITIONAL],
        {key for key, p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)},
        next((key for key, p in params if p.kind == p.VAR_POSITIONAL), None),
        next((key for key, p in params if p.kind == p.VAR_KEYWORD), None),
    )


def _bind(
    child: _Parameters,
    layers: list[partial[Any] | _Parameters],
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> dict[str, object]:
    """Bind fixed and supplied values once, working from the child outwards."""
    positions = child.positional.copy()
    keywords = child.keywords.copy()
    names = {name: name for name in (*positions, *keywords)}
    inputs: dict[str, object] = {}
    rest: list[object] = []
    options: dict[object, object] = {}

    def collect(values: tuple[object, ...], named: dict[str, object]) -> None:
        inputs.update(zip(positions, values))
        rest.extend(values[len(positions):])
        del positions[:len(values)]
        seen: set[str] = set()
        # Freeze a mutable keyword table without reinserting its keys.
        for key, value in tuple(named.items()):
            # Leave malformed partials for the callable to reject.
            if not issubclass(type(key), str):
                continue
            key = str.__str__(key)
            if key in keywords:
                inputs[names[key]] = value
            elif child.varkw:
                # Equal spellings in one mapping are distinct. In a later
                # mapping a caller can override a partial's keyword.
                options[_Display(repr(key)) if key in seen else key] = value
                seen.add(key)
            else:
                # A decorator can consume keywords it doesn't advertise.
                inputs[key] = value

    for layer in reversed(layers):
        if isinstance(layer, partial):
            # Read the slots partial itself uses, including keyword edits since wrap().
            collect(partial.args.__get__(layer), partial.keywords.__get__(layer))
            continue

        declared = {names.get(key, key) for key in (*layer.positional, *layer.keywords)}
        available = [name for name in positions if name not in inputs]
        outer = []
        for i, key in enumerate(layer.positional):
            # Infer a renamed position only if this wrapper doesn't already
            # declare that name elsewhere or forward it through *args.
            if (
                not layer.varargs and key not in names
                and i < len(available) and available[i] not in declared
            ):
                names[key] = available[i]
            outer.append(names.setdefault(key, key))
        if layer.varargs:
            outer.extend(name for name in positions if name not in declared)
        positions = outer
        keywords.difference_update(layer.positional)
        keywords.update(layer.keywords)
        for key in layer.keywords:
            names.setdefault(key, key)

    collect(args, kwargs)
    if child.varargs and rest:
        inputs[child.varargs] = tuple(rest)
    if child.varkw and options:
        inputs[child.varkw] = options
    return inputs


class ChildTraceRecorder:
    """Keep one IOTrace per call, in entry order, for a single parent test."""

    def __init__(self) -> None:
        self.traces: list[IOTrace] = []

    def wrap(self, component_id: str, func: Callable[..., Any]) -> Callable[..., Any]:
        """Inspect the underlying parameters but always invoke the supplied callable."""
        # update_wrapper can give a partial its own __wrapped__, hiding fixed inputs.
        target = func
        layers: list[partial[Any] | _Parameters] = []

        def stop_at_partial(wrapper: Any) -> bool:
            if isinstance(wrapper, partial):
                return True
            # A bound method may wrap a native decorator such as functools.cache.
            function = wrapper.__func__ if inspect.ismethod(wrapper) else wrapper
            if inspect.isfunction(function):
                layers.append(_parameters(wrapper, bound=inspect.ismethod(target)))
            return False

        try:
            while True:
                inner = inspect.unwrap(target, stop=stop_at_partial)
                if not callable(inner):
                    raise ValueError("non-callable wrapper metadata")
                if not isinstance(inner, partial):
                    break
                if any(inner is layer for layer in layers):
                    raise ValueError("wrapper loop through partial")
                layers.append(inner)
                target = partial.func.__get__(inner)
            signature = _parameters(inner, bound=inspect.ismethod(target))
        except (TypeError, ValueError):
            # Use the last real wrapper when metadata is cyclic or incomplete.
            last = layers[-1] if layers else None
            signature = last if isinstance(last, _Parameters) else _parameters(target)
        name = getattr(target, "__name__", type(target).__name__)
        entry = func
        while isinstance(entry, partial):
            entry = partial.func.__get__(entry)
        is_async = inspect.iscoroutinefunction(entry)

        def start(args: tuple[object, ...], kwargs: dict[str, object]) -> IOTrace:
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            inputs = _bind(signature, layers, args, kwargs)
            trace.inputs = {key: _stringify(value) for key, value in inputs.items()}
            return trace

        @wraps(func)
        def run(*args, **kwargs) -> Any:
            trace = start(args, kwargs)
            try:
                # Bind partial keywords and defaults now, even for a pending async call.
                result = func(*args, **kwargs)
            except BaseException as exc:
                _record_error(trace, exc)
                raise
            # A marked synchronous factory still owns its return value.
            if (
                is_async and type(result) is CoroutineType
                and result.cr_code is getattr(entry, "__code__", None)
            ):
                return _AsyncCall(result).run(trace)
            trace.output = _stringify(result)
            return result

        if is_async:
            return inspect.markcoroutinefunction(run)
        return run
