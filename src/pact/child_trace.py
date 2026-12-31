"""Record child function calls made during one parent test."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from functools import partial, wraps
from reprlib import recursive_repr
from types import CoroutineType
from typing import Any, TypeVar, cast

from pact.schemas import IOTrace

F = TypeVar("F", bound=Callable[..., Any])
_SCALARS = (str, bytes, bytearray, bool, int, float, complex, range, type(None))


def _type_name(value: object) -> str:
    """Bypass metaclass hooks and formatting on str subclasses."""
    name = type.__dict__["__name__"].__get__(type(value))
    return str.__str__(name)


@recursive_repr()
def _safe_repr(value: object) -> str:
    """Render exact built-ins only, including inside containers."""
    if any(type(value) is scalar for scalar in _SCALARS):
        return repr(value)
    if type(value) is list:
        return "[" + ", ".join(map(_safe_repr, value)) + "]"
    if type(value) is tuple:
        items = ", ".join(map(_safe_repr, value))
        return "(" + items + (",)" if len(value) == 1 else ")")
    if type(value) is dict:
        pairs = (f"{_safe_repr(k)}: {_safe_repr(v)}" for k, v in value.items())
        return "{" + ", ".join(pairs) + "}"
    if type(value) is set or type(value) is frozenset:
        items = "{" + ", ".join(map(_safe_repr, value)) + "}" if value else ""
        if type(value) is frozenset:
            return f"frozenset({items})"
        return items or "set()"
    return f"<{_type_name(value)}>"


def _text(value: object) -> str:
    """Keep plain strings unquoted and never call a child's formatting hooks."""
    if type(value) is str:
        return value
    try:
        return _safe_repr(value)
    except (RuntimeError, ValueError):
        # A container can change during iteration, or an int exceed the digit limit.
        return f"<{_type_name(value)}>"


def _finish(
    trace: IOTrace,
    started: float,
    result: object = None,
    *,
    error: BaseException | None = None,
) -> None:
    trace.duration_ms = (time.perf_counter() - started) * 1000
    if error is None:
        trace.output = _text(result)
    else:
        # Read the original arguments without calling an exception's __str__.
        args = BaseException.args.__get__(error)
        message = ""
        if args:
            message = _text(args[0] if len(args) == 1 else args)
        kind = _type_name(error)
        trace.error = f"{kind}: {message}" if message else kind


async def _await_result(trace: IOTrace, started: float, pending: Awaitable[Any]) -> Any:
    try:
        result = await pending
    except BaseException as exc:
        _finish(trace, started, error=exc)
        raise
    _finish(trace, started, result)
    return result


class ChildTraceRecorder:
    """Collect one parent test's child calls in entry order.

    Use ``add = recorder.wrap("tiles", tiles.add)`` and read ``recorder.traces``
    after the test. Async calls reserve their position at invocation and
    record the outcome when awaited.
    """

    def __init__(self) -> None:
        self.traces: list[IOTrace] = []

    def wrap(self, component_id: str, func: F) -> F:
        """Return a traced version of func without changing the child module."""
        target: Callable[..., Any] = func
        partials = []
        while isinstance(target, partial):
            partials.append(target)
            target = target.func
        name = getattr(target, "__name__", _type_name(target))

        def inputs(*args: Any, **kwargs: Any) -> dict[str, str]:
            for frozen in partials:
                args = frozen.args + args
                kwargs = frozen.keywords | kwargs
            try:
                bound = inspect.signature(target).bind_partial(*args, **kwargs)
            except (TypeError, ValueError):
                # A missing signature or a bad call must not mask the child's own error.
                return {"args": _text(args), "kwargs": _text(kwargs)}
            bound.apply_defaults()
            return {key: _text(value) for key, value in bound.arguments.items()}

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Signature lookup itself can run Python and let another call finish.
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            trace.inputs = inputs(*args, **kwargs)
            started = time.perf_counter()
            try:
                # Even async functions validate their arguments at invocation.
                result = func(*args, **kwargs)
            except BaseException as exc:
                _finish(trace, started, error=exc)
                raise
            # A synchronous decorator can forward an async child's coroutine.
            if type(result) is CoroutineType:
                return _await_result(trace, started, result)
            _finish(trace, started, result)
            return result

        if inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(
            type(target).__call__
        ):
            inspect.markcoroutinefunction(wrapper)
        return cast(F, wrapper)
