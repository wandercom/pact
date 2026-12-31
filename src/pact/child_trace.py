"""Record child calls made during one parent test."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from functools import partial, wraps
from typing import Any

from pact.schemas import IOTrace


def _call_layers(
    func: Callable[..., Any],
) -> tuple[str, list[partial | inspect.Signature]]:
    """Find the public name and the argument bindings from outside in."""
    name = None
    layers: list[partial | inspect.Signature] = []
    seen: set[int] = set()
    while True:
        identity = id(func.__func__) if inspect.ismethod(func) else id(func)
        if identity in seen:
            break
        seen.add(identity)
        if not isinstance(name, str):
            name = getattr(func, "__name__", None)
        if isinstance(func, partial):
            # update_wrapper can give a partial its own misleading __wrapped__.
            layers.append(func)
            func = func.func
            continue

        wrapped = getattr(func, "__wrapped__", None)
        try:
            layers.append(inspect.signature(func, follow_wrapped=False))
        except (TypeError, ValueError):
            # Native wrappers such as functools.cache have no signature of their own.
            if inspect.ismethod(func) and hasattr(wrapped, "__get__"):
                wrapped = wrapped.__get__(func.__self__)
        if not callable(wrapped):
            break
        func = wrapped
    return name if isinstance(name, str) else type(func).__name__, layers


def _text(value: object) -> str:
    """A broken string conversion must not replace the child's result or error."""
    try:
        return str(value)
    except Exception:
        return f"<{type(value).__name__}>"


def _plain_keys(kwargs: dict[str, Any]) -> dict[str, Any]:
    # Signature binding must not invoke a caller's str subclass equality method.
    return {
        str.__str__(key): value
        for key, value in kwargs.items()
        if isinstance(key, str)
    }


def _inputs(
    layers: list[partial | inspect.Signature],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, str]:
    kwargs = _plain_keys(kwargs)
    supplied: dict[str, Any] = {}
    for layer in layers:
        if isinstance(layer, partial):
            args = layer.args + args
            kwargs = _plain_keys(layer.keywords) | kwargs
        elif args or kwargs:
            try:
                bound = layer.bind_partial(*args, **kwargs)
            except TypeError:
                # Let the actual call raise its own argument error.
                break
            supplied = bound.arguments | supplied
            # A decorator consumes its own arguments. Only fixed inputs can
            # still be learned from partials further down the wrapper chain.
            args, kwargs = (), {}
    if args:
        supplied["args"] = args
    if kwargs:
        supplied["kwargs"] = kwargs
    return {key: _text(value) for key, value in supplied.items()}


async def _await_result(trace: IOTrace, result: Awaitable[Any]) -> Any:
    """Record completion even when a synchronous decorator returns the coroutine."""
    try:
        value = await result
    except BaseException as exc:
        trace.error = f"{type(exc).__name__}: {_text(exc)}"
        raise
    trace.output = _text(value)
    return value


class ChildTraceRecorder:
    """Keep a flat, entry-ordered list of traces for one parent test."""

    def __init__(self) -> None:
        self.traces: list[IOTrace] = []

    def wrap(self, component_id: str, func: Callable[..., Any]) -> Callable[..., Any]:
        """Trace each call through the supplied child and its decorators."""
        name, layers = _call_layers(func)
        is_async = inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(
            type(func).__call__
        )

        def invoke(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            trace.inputs = _inputs(layers, args, kwargs)
            try:
                result = func(*args, **kwargs)
            except BaseException as exc:
                trace.error = f"{type(exc).__name__}: {_text(exc)}"
                raise
            if is_async or inspect.iscoroutine(result):
                return _await_result(trace, result)
            trace.output = _text(result)
            return result

        if is_async:
            @wraps(func)
            async def run_async(*args, **kwargs) -> Any:
                return await invoke(args, kwargs)

            return run_async

        @wraps(func)
        def run(*args, **kwargs) -> Any:
            return invoke(args, kwargs)

        return run
