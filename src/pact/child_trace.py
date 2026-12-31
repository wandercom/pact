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
        # __str__ can return a subclass with its own failing __format__.
        return str.__str__(str(value))
    except BaseException:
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
    extras: dict[str, dict[str, Any]] = {}
    for layer in layers:
        if isinstance(layer, partial):
            args = layer.args + args
            fixed = _plain_keys(layer.keywords)
            # A forwarding decorator can pass through an override. Leave all
            # other extras under the decorator's own **parameter.
            for values in extras.values():
                for key in fixed.keys() & values.keys():
                    fixed[key] = values.pop(key)
            kwargs = fixed | kwargs
        elif args or kwargs:
            try:
                bound = layer.bind_partial(*args)
            except TypeError:
                # Let the actual call raise its own argument error.
                break
            # A keyword matching an omitted positional-only parameter still
            # belongs to **kwargs. Some versions of bind_partial consume it.
            for param in layer.parameters.values():
                if param.kind == param.VAR_KEYWORD and kwargs:
                    extras[param.name] = kwargs | extras.get(param.name, {})
                    kwargs = {}
                elif param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                    if param.name in kwargs:
                        bound.arguments[param.name] = kwargs.pop(param.name)
            supplied = bound.arguments | supplied
            args = ()
            if kwargs:
                break
    for name, values in extras.items():
        if values:
            supplied[name] = values
    if args:
        supplied["args"] = args
    if kwargs:
        supplied["kwargs"] = kwargs
    return {key: _text(value) for key, value in supplied.items()}


class _AsyncCall:
    """Own the child coroutine until the caller starts awaiting it."""

    def __init__(self, result: Awaitable[Any]) -> None:
        self.result = result
        self.close = result.close if inspect.iscoroutine(result) else None

    def __del__(self) -> None:
        # Closing the native wrapper before its first send bypasses finish().
        if self.close is not None:
            self.close()

    async def finish(self, trace: IOTrace) -> Any:
        self.close = None
        try:
            value = await self.result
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

        @wraps(func)
        def run(*args, **kwargs) -> Any:
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            trace.inputs = _inputs(layers, args, kwargs)
            try:
                result = func(*args, **kwargs)
            except BaseException as exc:
                trace.error = f"{type(exc).__name__}: {_text(exc)}"
                raise
            if is_async:
                return _AsyncCall(result).finish(trace)
            trace.output = _text(result)
            return result

        # Call the child immediately so Python validates async arguments at
        # call time. A synchronous child owns its return value, even a coroutine.
        return inspect.markcoroutinefunction(run) if is_async else run
