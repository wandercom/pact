"""Record child calls made during one parent test."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import partial, wraps
from typing import Any

from pact.schemas import IOTrace


def _stringify(value: object) -> str:
    """A broken __str__ must not mask a child's result or exception."""
    try:
        return str(value)
    except Exception:
        return f"<unprintable {type(value).__name__}>"


@contextmanager
def _record_errors(trace: IOTrace) -> Iterator[None]:
    try:
        yield
    except BaseException as exc:
        trace.error = f"{type(exc).__name__}: {_stringify(exc)}"
        raise


async def _await_result(trace: IOTrace, pending: Awaitable[Any]) -> Any:
    with _record_errors(trace):
        result = await pending
        trace.output = _stringify(result)
        return result


class ChildTraceRecorder:
    """Keep one IOTrace per call, in entry order, for a single parent test."""

    def __init__(self) -> None:
        self.traces: list[IOTrace] = []

    def wrap(self, component_id: str, func: Callable[..., Any]) -> Callable[..., Any]:
        """Inspect the underlying parameters but always invoke the supplied callable."""
        # update_wrapper can give a partial its own __wrapped__, hiding fixed inputs.
        target = func
        partials: list[partial[Any]] = []
        try:
            while True:
                inner = inspect.unwrap(target, stop=lambda f: isinstance(f, partial))
                if not isinstance(inner, partial):
                    break
                if any(inner is layer for layer in partials):
                    raise ValueError("wrapper loop through partial")
                partials.append(inner)
                target = inner.func
            signature = inspect.signature(target)
        except ValueError:
            # Cyclic wrapper metadata can still belong to a callable Python function.
            signature = inspect.signature(target, follow_wrapped=False)
        name = getattr(target, "__name__", type(target).__name__)

        def start(args: tuple[object, ...], kwargs: dict[str, object]) -> IOTrace:
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            for layer in partials:
                args = layer.args + args
                kwargs = layer.keywords | kwargs
            try:
                inputs = signature.bind_partial(*args, **kwargs).arguments
            except TypeError:
                # Let the callable handle arguments that don't fit its advertised signature.
                inputs = kwargs
            trace.inputs = {key: _stringify(value) for key, value in inputs.items()}
            return trace

        if inspect.iscoroutinefunction(func):
            @wraps(func)
            async def run_async(*args, **kwargs) -> Any:
                trace = start(args, kwargs)
                with _record_errors(trace):
                    result = await func(*args, **kwargs)
                    trace.output = _stringify(result)
                    return result

            return run_async

        @wraps(func)
        def run(*args, **kwargs) -> Any:
            trace = start(args, kwargs)
            with _record_errors(trace):
                result = func(*args, **kwargs)
                # A synchronous decorator can return its child's coroutine.
                if inspect.iscoroutine(result):
                    return _await_result(trace, result)
                trace.output = _stringify(result)
                return result

        return run
