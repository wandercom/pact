"""Record child function calls made during one parent test."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from functools import partial, wraps
from itertools import chain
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


def _wraps_async(func: object) -> bool:
    """Follow Python forwarding decorators, including interleaved partials."""
    seen: set[int] = set()
    while callable(func) and id(func) not in seen:
        seen.add(id(func))
        if isinstance(func, partial):
            func = func.func
        elif inspect.isfunction(func) or inspect.ismethod(func):
            if inspect.iscoroutinefunction(func):
                return True
            func = getattr(func, "__wrapped__", None)
        else:
            call = type(func).__call__
            # Opaque callables such as functools.cache can return a stored object.
            if not (inspect.isfunction(call) or inspect.ismethod(call)):
                return False
            func = inspect.getattr_static(func, "__wrapped__", call)
    return False


class ChildTraceRecorder:
    """Collect one parent test's child calls in entry order.

    Use ``add = recorder.wrap("tiles", tiles.add)`` and read ``recorder.traces``
    after the test. Async calls reserve their position at invocation and
    record the outcome when awaited. A coroutine returned as data by a
    synchronous child is recorded at return and passed through unchanged.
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
        is_async = inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(
            type(target).__call__
        )
        trace_async = is_async or _wraps_async(target)

        def inputs(
            *args: Any, **kwargs: Any,
        ) -> tuple[dict[str, str], set[CoroutineType]]:
            for frozen in partials:
                args = frozen.args + args
                kwargs = frozen.keywords | kwargs
            try:
                bound = inspect.signature(target).bind_partial(*args, **kwargs)
            except Exception:
                # Dynamic signature metadata can fail independently of the child.
                values = {"args": args, "kwargs": kwargs}
            else:
                bound.apply_defaults()
                values = bound.arguments
            snapshot = {key: _text(value) for key, value in values.items()}
            # Include defaults, frozen arguments and individual variadic arguments.
            jobs = {
                value for value in chain(args, kwargs.values(), values.values())
                if type(value) is CoroutineType
            }
            return snapshot, jobs

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Signature lookup itself can run Python and let another call finish.
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            trace.inputs, jobs = inputs(*args, **kwargs)
            started = time.perf_counter()
            try:
                # Even async functions validate their arguments at invocation.
                result = func(*args, **kwargs)
            except BaseException as exc:
                _finish(trace, started, error=exc)
                raise
            # Even an async forwarder can pass a caller's own coroutine back.
            if trace_async and type(result) is CoroutineType and result not in jobs:
                return _await_result(trace, started, result)
            _finish(trace, started, result)
            return result

        if is_async:
            inspect.markcoroutinefunction(wrapper)
        return cast(F, wrapper)
