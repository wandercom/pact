"""Record child function calls made during one parent test."""

from __future__ import annotations

import inspect
import sys
import time
from collections.abc import Callable, Coroutine, Generator
from functools import partial, wraps
from itertools import islice
from reprlib import recursive_repr
from types import CoroutineType, FunctionType, MethodType
from typing import Any, TypeVar, cast
from weakref import getweakrefcount

from pact.schemas import IOTrace

F = TypeVar("F", bound=Callable[..., Any])
_SCALARS = (str, bytes, bytearray, bool, int, float, complex, range, type(None))


def _type_name(value: object) -> str:
    """Bypass metaclass hooks and formatting on str subclasses."""
    if type(value) is _TracedCoroutine:
        return "coroutine"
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


class _AwaitIterator(Generator[Any, Any, Any]):
    """Expose iteration only through the coroutine's __await__ method."""

    def __init__(self, job: _TracedCoroutine) -> None:
        self._job = job

    def send(self, value: Any, /) -> Any:
        return self._job.send(value)

    def throw(self, *args: Any) -> Any:
        return self._job.throw(*args)

    def close(self) -> None:
        self._job.close()


class _TracedCoroutine(Coroutine[Any, Any, Any]):
    """Forward even a throw or close that arrives before the first send."""

    def __init__(
        self, trace: IOTrace, started: float, pending: CoroutineType | _TracedCoroutine,
    ) -> None:
        self._trace: IOTrace | None = trace
        self._started = started
        self._pending = pending

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pending, name)

    @property
    def __class__(self) -> type:
        # Preserve inspect.iscoroutine for parents that dispatch on the result.
        return self._pending.__class__

    def __await__(self) -> Generator[Any, Any, Any]:
        if self._pending.cr_await is not None:
            raise RuntimeError("coroutine is being awaited already")
        return _AwaitIterator(self)

    def _complete(self, result: Any = None, *, error: BaseException | None = None) -> None:
        if self._trace is not None:
            _finish(self._trace, self._started, result, error=error)
            self._trace = None

    def _step(self, operation: Callable[..., Any], *args: Any) -> Any:
        try:
            return operation(*args)
        except StopIteration as done:
            self._complete(done.value)
            raise
        except BaseException as exc:
            # A rejected send can leave the coroutine available for a retry.
            if self._pending.cr_frame is None:
                self._complete(error=exc)
            raise

    def send(self, value: Any, /) -> Any:
        return self._step(self._pending.send, value)

    def throw(self, *args: Any) -> Any:
        return self._step(self._pending.throw, *args)

    def close(self) -> None:
        self._step(self._pending.close)
        self._complete(error=GeneratorExit())


def _native_async(func: object) -> bool:
    """Only an async def guarantees a fresh coroutine on every invocation."""
    if type(func) is MethodType:
        func = func.__func__
    return type(func) is FunctionType and bool(func.__code__.co_flags & inspect.CO_COROUTINE)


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
    record the outcome when awaited. Shared coroutines and coroutines returned
    as data are recorded at return and passed through unchanged. On interpreters
    without reference counts, assume synchronous forwarders may share their jobs.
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
        call = type(target).__call__
        is_async = inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(call)
        trace_async = is_async or _wraps_async(target)
        # A partial subclass can override __call__ and cache the target's result.
        native_async = all(type(p) is partial for p in partials) and (
            _native_async(target) or _native_async(call)
        )

        def inputs(*args: Any, **kwargs: Any) -> dict[str, str]:
            for frozen in partials:
                args = frozen.args + args
                kwargs = frozen.keywords | kwargs
            try:
                signature = inspect.signature(target)
                # Bind omitted positional-only defaults positionally. Otherwise
                # inspect can consume a later same-named keyword meant for **kwargs.
                defaults = []
                if kwargs:
                    for param in islice(signature.parameters.values(), len(args), None):
                        if param.kind != param.POSITIONAL_ONLY or param.default is param.empty:
                            break
                        defaults.append(param.default)
                bound = signature.bind_partial(*args, *defaults, **kwargs)
                bound.apply_defaults()
                values = bound.arguments
            except Exception:
                # Dynamic signature metadata can fail independently of the child.
                values = {"args": args, "kwargs": kwargs}
            return {key: _text(value) for key, value in values.items()}

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Signature lookup itself can run Python and let another call finish.
            trace = IOTrace(component_id=component_id, function=name)
            self.traces.append(trace)
            trace.inputs = inputs(*args, **kwargs)
            started = time.perf_counter()
            try:
                # Even async functions validate their arguments at invocation.
                if trace_async and not native_async and hasattr(sys, "getrefcount"):
                    # Forwarders can borrow from any container or cache. CPython
                    # counts the new local and getrefcount's argument. Check at
                    # return, before a debugger can copy the local.
                    owned = sys.getrefcount(result := func(*args, **kwargs)) == 2
                else:
                    result = func(*args, **kwargs)
                    owned = native_async
            except BaseException as exc:
                _finish(trace, started, error=exc)
                raise
            # Preserve shared jobs (including weak caches) so gather deduplicates them.
            if (
                owned and (type(result) is CoroutineType or type(result) is _TracedCoroutine)
                and not getweakrefcount(result)
            ):
                return _TracedCoroutine(trace, started, result)
            _finish(trace, started, result)
            return result

        if is_async:
            inspect.markcoroutinefunction(wrapper)
        return cast(F, wrapper)
