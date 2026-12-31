"""Record child function calls made during one parent test."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from functools import partial, wraps
from typing import Any, TypeVar, cast

from pact.schemas import IOTrace

F = TypeVar("F", bound=Callable[..., Any])


def _text(value: object) -> str:
    """A broken string conversion must not change the child's behavior."""
    try:
        return str(value)
    except Exception:
        return f"<{type(value).__name__}>"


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
        message = _text(error)
        kind = type(error).__name__
        trace.error = f"{kind}: {message}" if message else kind


class ChildTraceRecorder:
    """Collect one parent test's child calls in entry order.

    Use ``add = recorder.wrap("tiles", tiles.add)`` and read ``recorder.traces``
    after the test. Async calls enter the trace when they start running.
    """

    def __init__(self) -> None:
        self.traces: list[IOTrace] = []

    def wrap(self, component_id: str, func: F) -> F:
        """Return a traced version of func without changing the child module."""
        target = func.func if isinstance(func, partial) else func
        name = getattr(target, "__name__", type(target).__name__)

        def begin(*args: Any, **kwargs: Any) -> tuple[IOTrace, float]:
            try:
                bound = inspect.signature(func).bind_partial(*args, **kwargs)
            except (TypeError, ValueError):
                # A missing signature or a bad call must not mask the child's own error.
                inputs = {"args": _text(args), "kwargs": _text(kwargs)}
            else:
                bound.apply_defaults()
                inputs = {key: _text(value) for key, value in bound.arguments.items()}

            trace = IOTrace(component_id=component_id, function=name, inputs=inputs)
            # Reserve call order before a nested or concurrent call can finish.
            self.traces.append(trace)
            return trace, time.perf_counter()

        if inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(
            type(target).__call__
        ):

            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                trace, started = begin(*args, **kwargs)
                try:
                    result = await func(*args, **kwargs)
                except BaseException as exc:
                    _finish(trace, started, error=exc)
                    raise
                _finish(trace, started, result)
                return result

            return cast(F, async_wrapper)

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            trace, started = begin(*args, **kwargs)
            try:
                result = func(*args, **kwargs)
            except BaseException as exc:
                _finish(trace, started, error=exc)
                raise
            _finish(trace, started, result)
            return result

        return cast(F, wrapper)
