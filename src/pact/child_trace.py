"""Record child calls made during one parent test."""

from __future__ import annotations

import inspect
from collections.abc import Callable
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


def _snapshot(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """Keep standard values printable without running user __str__ or __repr__ hooks."""
    kind = type(value)
    if any(kind is scalar for scalar in _SCALARS):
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
            for key, item in value.items():
                result[_snapshot(key, memo)] = _snapshot(item, memo)
        return result
    if kind is tuple or kind is set or kind is frozenset:
        items = [_snapshot(item, memo) for item in value]
        # Rebuilding a set can change the order of its printed members.
        if all(old is new for old, new in zip(value, items, strict=True)):
            return value
        return memo.setdefault(id(value), kind(items))
    return object.__repr__(value)


def _stringify(value: object) -> str:
    try:
        return str(_snapshot(value))
    except BaseException:
        return "<unprintable>"


def _error_message(exc: BaseException) -> str:
    """Use built-in formatting on snapshots, bypassing the child's overrides."""
    if issubclass(type(exc), BaseExceptionGroup):
        message = BaseExceptionGroup.message.__get__(exc)
        children = BaseExceptionGroup.exceptions.__get__(exc)
        return str(BaseExceptionGroup(str.__str__(message), children))
    original = BaseException.args.__get__(exc)
    args = _snapshot(original)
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
        if args is original and all(_snapshot(field) is field for field in fields):
            return formatter.__str__(exc)
        if formatter is OSError:
            # The constructor tuple also contains filenames omitted from args.
            args = _snapshot(OSError.__reduce__(exc)[1])
        return str(formatter(*args))
    return str(BaseException(*args))


def _record_error(trace: IOTrace, exc: BaseException) -> None:
    prefix = ""
    try:
        prefix = f"{type(exc).__name__}: "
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


def _bind(
    signature: inspect.Signature,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> dict[str, Any]:
    # Python 3.12's bind can fill an omitted positional-only parameter by keyword
    # after an earlier default. Leave those keywords for **kwargs or a TypeError.
    if kwargs:
        parameters = signature.parameters.values()
        omitted = {
            p.name for i, p in enumerate(parameters)
            if i >= len(args) and p.kind == p.POSITIONAL_ONLY and p.name in kwargs
        }
        if omitted:
            signature = signature.replace(parameters=[
                p for p in parameters if p.name not in omitted
            ])
    try:
        return signature.bind_partial(*args, **kwargs).arguments
    except TypeError:
        # A decorator can consume an unadvertised keyword. Even on invalid calls,
        # keep the inputs we can name and let Python raise the actual call error.
        parameters = signature.parameters.values()
        if not any(p.kind == p.VAR_POSITIONAL for p in parameters):
            args = args[:sum(p.kind in _POSITIONAL for p in parameters)]
        named = {key: value for key, value in kwargs.items() if isinstance(key, str)}
        return signature.bind_partial(*args).arguments | named


def _input_layers(
    signature: inspect.Signature, layers: list[partial[Any] | inspect.Signature],
) -> list[partial[Any] | tuple[int, inspect.Parameter]]:
    """Find parameters added by decorators as we work outwards from the child."""
    positions = [p.name for p in signature.parameters.values() if p.kind in _POSITIONAL]
    result: list[partial[Any] | tuple[int, inspect.Parameter]] = []
    for layer in reversed(layers):
        if isinstance(layer, partial):
            positions = positions[len(layer.args):]
            result.append(layer)
            continue
        parameters = layer.parameters
        # Without *args, a wrapper may rename forwarded positions. Reserve the
        # child positions that aren't already fixed or declared by name.
        aliases = sum(name not in parameters for name in positions)
        if any(p.kind == p.VAR_POSITIONAL for p in parameters.values()):
            aliases = 0
        for i, p in enumerate(parameters.values()):
            if p.name in signature.parameters or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            if aliases and p.kind in _POSITIONAL:
                aliases -= 1
                continue
            result.append((i, p))
    # Visit outer decorators first, removing their positions from right to left.
    result.reverse()
    return result


class ChildTraceRecorder:
    """Keep one IOTrace per call, in entry order, for a single parent test."""

    def __init__(self) -> None:
        self.traces: list[IOTrace] = []

    def wrap(self, component_id: str, func: Callable[..., Any]) -> Callable[..., Any]:
        """Inspect the underlying parameters but always invoke the supplied callable."""
        # update_wrapper can give a partial its own __wrapped__, hiding fixed inputs.
        target = func
        layers: list[partial[Any] | inspect.Signature] = []

        def stop_at_partial(wrapper: Any) -> bool:
            if isinstance(wrapper, partial):
                return True
            if inspect.isfunction(wrapper) or inspect.ismethod(wrapper):
                layers.append(inspect.signature(wrapper, follow_wrapped=False))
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
                target = inner.func
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            # Use the last real wrapper when metadata is cyclic or incomplete.
            last = layers[-1] if layers else None
            if isinstance(last, inspect.Signature):
                signature = last
            else:
                signature = inspect.signature(target, follow_wrapped=False)
        name = getattr(target, "__name__", type(target).__name__)
        is_async = inspect.iscoroutinefunction(func)
        entry = func
        while isinstance(entry, partial):
            entry = entry.func

        input_layers = _input_layers(signature, layers)

        def start(args: tuple[object, ...], kwargs: dict[str, object]) -> IOTrace:
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            inputs = {}
            for layer in input_layers:
                if isinstance(layer, partial):
                    args = layer.args + args
                    kwargs = layer.keywords | kwargs
                    continue
                i, p = layer
                if i < len(args) and p.kind in _POSITIONAL:
                    inputs[p.name] = args[i]
                    args = args[:i] + args[i + 1:]
                elif p.kind != p.POSITIONAL_ONLY and p.name in kwargs:
                    inputs[p.name] = kwargs.pop(p.name)
            inputs.update(_bind(signature, args, kwargs))
            trace.inputs = {key: _stringify(value) for key, value in inputs.items()}
            return trace

        @wraps(func)
        def run(*args, **kwargs) -> Any:
            trace = start(args, kwargs.copy())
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
