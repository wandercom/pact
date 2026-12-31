"""Record child calls made during one parent test."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial, wraps
from types import CoroutineType
from typing import Any

from pact.schemas import IOTrace


def _snapshot(value: Any) -> Any:
    """Keep built-in values printable without running user __str__ or __repr__ hooks."""
    kind = type(value)
    if kind is dict:
        return {_snapshot(k): _snapshot(v) for k, v in value.items()}
    for container in (list, tuple, set, frozenset):
        if kind is container:
            return container(_snapshot(item) for item in value)
    scalars = (str, bytes, bytearray, int, bool, float, complex, type(None), CoroutineType)
    if any(kind is scalar for scalar in scalars):
        return value
    return object.__repr__(value)


def _stringify(value: object) -> str:
    try:
        return str(_snapshot(value))
    except BaseException:
        return "<unprintable>"


def _error_message(exc: BaseException) -> str:
    """Use built-in formatting on snapshots, bypassing the child's overrides."""
    if issubclass(type(exc), OSError):
        # OSError keeps filenames outside args but includes them in its constructor tuple.
        args = OSError.__reduce__(exc)[1]
        return str(OSError(*_snapshot(args)))
    args = BaseException.args.__get__(exc)
    formatter = KeyError if issubclass(type(exc), KeyError) else BaseException
    return str(formatter(*_snapshot(args)))


@contextmanager
def _record_errors(trace: IOTrace) -> Iterator[None]:
    try:
        yield
    except BaseException as exc:
        prefix = ""
        try:
            prefix = f"{type(exc).__name__}: "
            message = _error_message(exc)
        except BaseException:
            message = "<unprintable>"
        trace.error = prefix + message
        raise


def _bind(
    signature: inspect.Signature,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    *,
    allow_missing: bool = False,
) -> dict[str, Any]:
    # Python 3.12's bind can fill an omitted positional-only parameter by keyword
    # after an earlier default. Leave those keywords for **kwargs or a TypeError.
    if kwargs:
        parameters = signature.parameters.values()
        omitted = {
            p.name for i, p in enumerate(parameters)
            if i >= len(args) and p.kind == p.POSITIONAL_ONLY and p.name in kwargs
            and (allow_missing or p.default is not p.empty)
        }
        if omitted:
            signature = signature.replace(parameters=[
                p for p in parameters if p.name not in omitted
            ])
    bind = signature.bind_partial if allow_missing else signature.bind
    return bind(*args, **kwargs).arguments


def _can_defer(
    func: Callable[..., Any], args: tuple[object, ...], kwargs: dict[str, object],
) -> bool:
    """Check the actual async entry point without creating an unstarted coroutine."""
    # Only expand direct partials here. A decorator may accept different arguments.
    while isinstance(func, partial):
        args = func.args + args
        kwargs = func.keywords | kwargs
        func = func.func
    # A synchronous factory can also be marked as a coroutine function.
    code = getattr(func, "__code__", None)
    if code is None or not code.co_flags & inspect.CO_COROUTINE:
        return False
    try:
        _bind(inspect.signature(func, follow_wrapped=False), args, kwargs)
    except TypeError:
        # Invoke it immediately so Python raises its own argument error.
        return False
    return True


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
        is_async = inspect.iscoroutinefunction(func)

        def start(args: tuple[object, ...], kwargs: dict[str, object]) -> IOTrace:
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            for layer in partials:
                args = layer.args + args
                kwargs = layer.keywords | kwargs
            try:
                inputs = _bind(signature, args, kwargs, allow_missing=True)
            except TypeError:
                # Let the callable handle arguments that don't fit its advertised signature.
                inputs = kwargs
            trace.inputs = {key: _stringify(value) for key, value in inputs.items()}
            return trace

        async def run_async(
            trace: IOTrace, args: tuple[object, ...], kwargs: dict[str, object],
        ) -> Any:
            with _record_errors(trace):
                result = await func(*args, **kwargs)
                trace.output = _stringify(result)
                return result

        @wraps(func)
        def run(*args, **kwargs) -> Any:
            trace = start(args, kwargs)
            if is_async and _can_defer(func, args, kwargs):
                return run_async(trace, args, kwargs)

            with _record_errors(trace):
                result = func(*args, **kwargs)
                trace.output = _stringify(result)
                return result

        if is_async:
            return inspect.markcoroutinefunction(run)
        return run
