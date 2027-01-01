"""Record child calls made during one parent test.

Walk the callable's signatures once at wrap time. Each call gets its own
input snapshot. When a decorator or a keyword subclass makes a binding
ambiguous, read the actual arguments on entry without changing the child.
"""

from __future__ import annotations

import dis
import inspect
import sys
from collections.abc import Awaitable, Callable
from functools import partial, update_wrapper
from types import CodeType, FrameType, FunctionType, MethodType
from typing import Any, NamedTuple
from unittest.mock import Mock

from pact.schemas import IOTrace


class _Function(NamedTuple):
    signature: inspect.Signature
    code: CodeType | None
    forwards: bool

    @property
    def extra_name(self) -> str | None:
        params = self.signature.parameters.values()
        return next((p.name for p in params if p.kind == p.VAR_KEYWORD), None)


_Layer = partial | _Function
_Entries = dict[int, Callable[[FrameType], bool]]


class _CallInfo(NamedTuple):
    name: str
    layers: list[_Layer]
    is_async: bool
    cached: bool


def _code(func: Callable[..., Any]) -> CodeType | None:
    if type(func) is MethodType:
        func = func.__func__
    elif type(func) is not FunctionType:
        func = type(func).__call__
    return func.__code__ if type(func) is FunctionType else None


def _keyword_slot(code: CodeType) -> str:
    index = code.co_argcount + code.co_kwonlyargcount
    if code.co_flags & inspect.CO_VARARGS:
        index += 1
    return code.co_varnames[index]


def _unpacks_keywords(
    code: CodeType,
    offset: int | None = None,
    targets: set[str] | None = None,
) -> bool:
    """Look for **options at a particular call or a straight-line forwarding call."""
    if not code.co_flags & inspect.CO_VARKEYWORDS:
        return False
    options = _keyword_slot(code)
    target = targets is None
    unpacked = False
    previous = None
    for op in dis.get_instructions(code):
        if targets is not None:
            if "JUMP" in op.opname or op.opname.startswith("STORE"):
                return False
            if op.opname in ("LOAD_DEREF", "LOAD_GLOBAL"):
                target = op.argval in targets
        if op.opname == "DICT_MERGE":
            unpacked = previous == options
        if op.opname.startswith("CALL"):
            if offset is None or offset == op.offset:
                return target and unpacked and op.opname == "CALL_FUNCTION_EX"
            unpacked = False
        previous = op.argval
    return False


def _direct_forwarder(func: Callable[..., Any], wrapped: object) -> bool:
    """Recognize a direct `return wrapped(**options)` even on a warm cache hit."""
    if type(func) is not FunctionType or not callable(wrapped):
        return False
    if not func.__code__.co_flags & inspect.CO_VARKEYWORDS:
        return False
    try:
        scope = inspect.getclosurevars(func)
    except (TypeError, ValueError):
        return False
    names = scope.globals | scope.nonlocals
    targets = {key for key, obj in names.items() if obj is wrapped}
    return bool(targets) and _unpacks_keywords(func.__code__, targets=targets)


def _is_async(func: Callable[..., Any]) -> bool:
    if isinstance(func, Mock):
        return inspect.iscoroutinefunction(type(func)._execute_mock_call)
    return inspect.iscoroutinefunction(type(func).__call__) or (
        not isinstance(func, partial) and inspect.iscoroutinefunction(func)
    )


def _call_info(func: Callable[..., Any]) -> _CallInfo:
    """Find the public name and the argument bindings from outside in."""
    name = None
    is_async = None
    cached = False
    layers: list[_Layer] = []
    seen: set[int] = set()
    while True:
        identity = id(func.__func__) if type(func) is MethodType else id(func)
        if identity in seen:
            break
        seen.add(identity)
        # Only native partials defer the calling convention to their target.
        # A synchronous decorator may own its result, even a cached coroutine.
        native = isinstance(func, partial) and type(func).__call__ is partial.__call__
        if is_async is None and not native:
            is_async = _is_async(func)
        cached = cached or inspect.getattr_static(func, "cache_info", None) is not None
        # A wrapping Mock can synthesize its spec's function attributes,
        # including __name__ and __code__. Read the real target for metadata.
        if isinstance(func, Mock):
            if callable(func._mock_wraps):
                func = func._mock_wraps
                continue
            if isinstance(func._spec_signature, inspect.Signature):
                layers.append(_Function(func._spec_signature, None, False))
                break
        if not isinstance(name, str):
            name = getattr(func, "__name__", None)
        if isinstance(func, partial):
            # update_wrapper can give a partial its own misleading __wrapped__.
            if not native:
                signature = inspect.signature(func.__call__, follow_wrapped=False)
                layers.append(_Function(signature, _code(func), False))
            layers.append(func)
            func = func.func
            continue

        wrapped = getattr(func, "__wrapped__", None)
        # A recorder is transparent when another recorder wraps it. A user's
        # @wraps decorator can copy its attributes but has its own code.
        target = func.__func__ if type(func) is MethodType else func
        if isinstance(target, _Wrapper) and callable(wrapped):
            if type(func) is MethodType and hasattr(wrapped, "__get__"):
                wrapped = wrapped.__get__(func.__self__)
            func = wrapped
            continue
        try:
            signature = inspect.signature(func, follow_wrapped=False)
            layers.append(
                _Function(signature, _code(func), _direct_forwarder(func, wrapped)),
            )
        except (TypeError, ValueError):
            # Native wrappers such as functools.cache have no signature of their own.
            if inspect.ismethod(func) and hasattr(wrapped, "__get__"):
                wrapped = wrapped.__get__(func.__self__)
        if not callable(wrapped):
            break
        func = wrapped
    if not isinstance(name, str):
        name = type(func).__name__
    return _CallInfo(name, layers, bool(is_async), cached)


def _text(value: object) -> str:
    """A broken string conversion must not replace the child's result or error."""
    try:
        # __str__ can return a subclass with its own failing __format__.
        return str.__str__(str(value))
    except BaseException:
        return f"<{type(value).__name__}>"


class _ExtraKey:
    """Keep a distinct keyword's representation without comparing it again."""

    def __init__(self, key: str) -> None:
        self.key = key

    def __repr__(self) -> str:
        return repr(self.key)


_Key = str | _ExtraKey
_Keywords = dict[_Key, Any]
_Frozen = dict[str, dict[_Key, str]]


def _keyword(key: str) -> _Key:
    if type(key) is str:
        return key
    if (
        type(key).__eq__ is str.__eq__
        and type(key).__hash__ is str.__hash__
        and type(key).__repr__ is str.__repr__
    ):
        return str.__str__(key)
    return _ExtraKey(key)


def _keywords(kwargs: dict[str, Any]) -> _Keywords:
    # A str subclass can compare unequal to a plain string of the same spelling.
    # Keep the key's repr and position, but never hash or compare the key again.
    return {_keyword(k): v for k, v in kwargs.items() if isinstance(k, str)}


def _spelling(key: _Key) -> str:
    return str.__str__(key.key) if isinstance(key, _ExtraKey) else key


class _Override(NamedTuple):
    """A decorator's extra keyword that might replace a partial's fixed one."""

    source: str
    item: _Key
    fixed: _Key
    same_value: bool
    value: Any
    text: str


def _merge_partial(
    fixed: _Keywords,
    extras: dict[str, _Keywords],
    forwards: bool,
    pending: list[_Override],
) -> None:
    # Identical spellings alone don't establish that a decorator forwarded
    # its own **options. Preserve both possibilities until the actual call.
    names = {_spelling(k): k for k in fixed}
    for source, values in extras.items():
        for item, value in list(values.items()):
            key = names.get(_spelling(item))
            if key is None:
                continue
            if forwards and type(item) is str and type(key) is str:
                fixed[key] = values.pop(item)
            else:
                pending.append(
                    _Override(source, item, key, value is fixed[key], value, _text(value)),
                )


def _read_keywords(
    local: dict[str, Any],
    named: dict[str, Any],
    slot: str | None,
    unusual: list[tuple[str, Any]],
    inputs: dict[str, str],
) -> None:
    """Use the child's actual binding when keyword equality is user-defined."""
    extra = local.get(slot, {}) if slot else {}
    if slot and extra:
        inputs[slot] = _text(extra)
    elif slot:
        inputs.pop(slot, None)
    elif "kwargs" not in local:
        inputs.pop("kwargs", None)

    # A partial may retain the fixed key object but replace its value.
    # Identify those extras without looking up any user-defined key.
    remaining = {(id(type(k)), str.__str__(k), id(v)) for k, v in extra.items()}
    supplied = {n for n in named if n in local and local[n] is not named[n]}
    for key, value in unusual:
        spelling = str.__str__(key)
        if (id(type(key)), spelling, id(value)) in remaining:
            continue
        if spelling in named:
            if spelling in local and local[spelling] is value:
                supplied.add(spelling)
        else:
            # A keyword alias can explicitly supply a default, too.
            matches = [n for n in named if n in local and local[n] is value]
            if len(matches) == 1:
                supplied.add(matches[0])
    for name in named:
        if name in supplied:
            inputs[name] = _text(local[name])


def _resolve_overrides(
    frame: FrameType,
    pending: list[_Override],
    slot: str | None,
    frozen: _Frozen,
    inputs: dict[str, str],
) -> None:
    local = frame.f_locals
    for candidate in pending:
        source, item, fixed, same_value, value, text = candidate
        if same_value:
            caller = frame.f_back
            if caller is None or not _unpacks_keywords(caller.f_code, caller.f_lasti):
                continue
        key = _spelling(fixed)
        if key in local and local[key] is value:
            inputs[key] = text
        elif slot and slot != source and slot in frozen and item in frozen.get(source, {}):
            if not any(
                str.__str__(k) == key and v is value for k, v in local.get(slot, {}).items()
            ):
                continue
            frozen[slot][fixed] = frozen[source][item]
            inputs[slot] = "{" + ", ".join(frozen[slot].values()) + "}"
        else:
            continue
        if source in frozen:
            frozen[source].pop(item, None)
            if frozen[source]:
                inputs[source] = "{" + ", ".join(frozen[source].values()) + "}"
            else:
                inputs.pop(source, None)


def _observe_binding(
    layer: _Function,
    positional: dict[str, Any],
    keywords: _Keywords,
    has_fixed: bool,
    pending: list[_Override],
    frozen: _Frozen,
    inputs: dict[str, str],
    entries: _Entries,
) -> None:
    unusual = [(k.key, v) for k, v in keywords.items() if isinstance(k, _ExtraKey)]
    if layer.code is None or not (unusual or pending):
        return
    params = layer.signature.parameters
    named = {
        p.name: p.default for p in params.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and p.name not in positional
    }
    if not named and not has_fixed:
        return
    slot = layer.extra_name
    fixed = {
        k: v for k, v in positional.items()
        if params[k].kind != inspect.Parameter.VAR_POSITIONAL
    }

    def read(frame: FrameType) -> bool:
        # A decorator may also call the same function without the partial.
        local = frame.f_locals
        if any(k not in local or local[k] is not v for k, v in fixed.items()):
            return False
        if unusual:
            _read_keywords(local, named, slot, unusual, inputs)
        if pending:
            _resolve_overrides(frame, pending, slot, frozen, inputs)
        return True

    entries[id(layer.code)] = read


def _inputs(
    layers: list[_Layer],
    args: tuple[Any, ...],
    keywords: dict[str, Any],
    entries: _Entries,
) -> dict[str, str]:
    kwargs = _keywords(keywords)
    inputs: dict[str, str] = {}
    supplied: dict[str, Any] = {}
    varargs: dict[str, tuple[Any, ...]] = {}
    extras: dict[str, _Keywords] = {}
    frozen: _Frozen = {}
    pending: list[_Override] = []
    forwards = True
    has_fixed = False
    for layer in layers:
        if isinstance(layer, partial):
            args = layer.args + args
            fixed = _keywords(layer.keywords)
            if fixed:
                has_fixed = True
                _merge_partial(fixed, extras, forwards, pending)
                kwargs = fixed | kwargs
            continue

        forwards = forwards and layer.forwards
        if not args and not kwargs:
            continue
        try:
            bound = layer.signature.bind_partial(*args)
        except TypeError:
            # Let the actual call raise its own argument error.
            break
        _observe_binding(
            layer, bound.arguments, kwargs, has_fixed, pending, frozen, inputs, entries,
        )
        has_fixed = False
        pending = []
        if layer.extra_name is None:
            kwargs = {_spelling(key): value for key, value in kwargs.items()}
        # bind_partial can misclassify a keyword matching an omitted positional-
        # only parameter. It still belongs to **kwargs.
        for param in layer.signature.parameters.values():
            name = param.name
            if param.kind == param.VAR_POSITIONAL and name in bound.arguments:
                prefix = bound.arguments.pop(name)
                varargs[name] = prefix + varargs.get(name, ())
            elif param.kind == param.VAR_KEYWORD and kwargs:
                extras[name] = kwargs | extras.get(name, {})
                kwargs = {}
            elif param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                if name in kwargs:
                    bound.arguments[name] = kwargs.pop(name)
        supplied = bound.arguments | supplied
        args = ()
        if kwargs:
            break

    supplied = varargs | supplied
    if args:
        supplied["args"] = args
    if kwargs:
        supplied.setdefault("kwargs", kwargs)
    inputs.update({k: _text(v) for k, v in supplied.items()})
    for name, values in extras.items():
        if not values:
            continue
        if not entries:
            inputs[name] = _text(values)
            continue
        # A conditional override may move just one item. Freeze every item
        # before the decorator can mutate any of them.
        try:
            frozen[name] = {k: f"{k!r}: {v!r}" for k, v in values.items()}
            inputs[name] = "{" + ", ".join(frozen[name].values()) + "}"
        except BaseException:
            inputs[name] = "<dict>"
    return inputs


class _NativeCalls(NamedTuple):
    bind: Callable
    call: Callable


def _native_calls() -> _NativeCalls | None:
    """Pass through the original keyword dictionary on CPython.

    Binding a Python **kwargs parameter builds a second dict before the wrapper
    runs. Inserting distinct, colliding str subclasses invokes their __eq__
    even on a cache hit. Expanding the dict again can do the same. Use the
    stable ABI's tuple/dict calling convention in both directions.
    """
    if sys.implementation.name != "cpython":
        return None
    try:
        import ctypes
    except ImportError:
        return None

    class MethodDef(ctypes.Structure):
        _fields_ = [
            ("name", ctypes.c_char_p),
            ("method", ctypes.c_void_p),
            ("flags", ctypes.c_int),
            ("doc", ctypes.c_char_p),
        ]

    class Receiver:
        def __init__(self, invoke: Callable) -> None:
            self.invoke = invoke
            # PyCFunction_NewEx borrows its method definition. The builtin
            # owns this receiver, so keep the definition alive here.
            self.method = method

        def __get__(self, args: tuple, kwargs: dict | None) -> Any:
            return self.invoke(args, kwargs if kwargs is not None else {})

    obj = ctypes.py_object
    get_slot = ctypes.PYFUNCTYPE(ctypes.c_void_p, obj, ctypes.c_int)(
        ("PyType_GetSlot", ctypes.pythonapi),
    )
    new_function = ctypes.PYFUNCTYPE(obj, ctypes.POINTER(MethodDef), obj, obj)(
        ("PyCFunction_NewEx", ctypes.pythonapi),
    )
    call = ctypes.PYFUNCTYPE(obj, obj, obj, obj)(("PyObject_Call", ctypes.pythonapi))

    # Py_tp_descr_get (54) takes the same (self, object, optional object)
    # as METH_VARARGS | METH_KEYWORDS (0x03). Let the interpreter dispatch
    # __get__ so child exceptions propagate without crossing a ctypes callback.
    dispatch = get_slot(Receiver, 54)
    if not dispatch:
        return None
    method = MethodDef(b"record", dispatch, 0x03, None)

    def bind(invoke: Callable) -> Callable:
        return new_function(method, Receiver(invoke), None)

    return _NativeCalls(bind, call)


_native = _native_calls()


def _call(func: Callable, args: tuple, kwargs: dict) -> Any:
    if _native and any(type(key) is not str for key in kwargs):
        return _native.call(func, args, kwargs)
    return func(*args, **kwargs)


class _Wrapper:
    """Expose a bound entry point with the descriptor behavior of a function."""

    __slots__ = ("_entry", "__dict__", "__weakref__")

    def __init__(self, entry: Callable[..., Any]) -> None:
        self._entry = entry

    @property
    def __call__(self) -> Callable[..., Any]:
        return self._entry

    def __get__(self, obj, owner=None):
        if obj is None or hasattr(self, "__self__"):
            return self
        # MethodType would repack the keywords before calling our entry
        # point. Bind just the receiver and expose the normal bound signature.
        bound = update_wrapper(_Wrapper(partial(self._entry, obj)), self)
        bound.__self__ = obj
        bound.__func__ = self
        bound.__wrapped__ = MethodType(self.__wrapped__, obj)
        return bound


def _observed_call(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    entries: _Entries,
) -> Any:
    if not entries:
        return _call(func, args, kwargs)

    # A trace call event precedes a profile call event. Restore any installed
    # tracer and pass it the same arguments the child is about to receive.
    previous = sys.gettrace()

    def observe(frame: FrameType) -> None:
        key = id(frame.f_code)
        handle = entries.get(key)
        if handle is not None and handle(frame):
            del entries[key]
            if not entries:
                sys.settrace(previous)

    def watch(frame, event, arg):
        if event == "call":
            observe(frame)
        return previous(frame, event, arg) if previous is not None else None

    try:
        sys.settrace(watch)
        result = _call(func, args, kwargs)
        if entries:
            if inspect.iscoroutine(result):
                frame = result.cr_frame
            elif inspect.isgenerator(result):
                frame = result.gi_frame
            elif inspect.isasyncgen(result):
                frame = result.ag_frame
            else:
                frame = None
            if frame is not None:
                observe(frame)
        return result
    finally:
        if sys.gettrace() is watch:
            sys.settrace(previous)


class _AsyncCall:
    """Own the child coroutine until the caller starts awaiting it."""

    def __init__(self, result: Awaitable[Any], entries: _Entries) -> None:
        self.result = result
        self.close = result.close if inspect.iscoroutine(result) else None
        self.entries = entries

    def __del__(self) -> None:
        # Closing the native wrapper before its first send bypasses finish().
        if self.close is not None:
            self.close()

    def __await__(self):
        # A decorator may decide whether to forward only after suspending.
        # Never keep a thread's observer installed while another task runs.
        iterator = self.result.__await__()
        advance = iterator.send
        value = None
        while True:
            try:
                pending = _observed_call(advance, (value,), {}, self.entries)
            except StopIteration as done:
                return done.value
            try:
                value = yield pending
                advance = iterator.send
            except GeneratorExit:
                iterator.close()
                raise
            except BaseException as exc:
                advance, value = iterator.throw, exc

    async def finish(self, trace: IOTrace) -> Any:
        self.close = None
        try:
            value = await self if self.entries else await self.result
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
        info = _call_info(func)
        bindings: dict[tuple[Any, ...], dict[str, str]] = {}

        def invoke(args, kwargs) -> Any:
            trace = IOTrace(component_id=component_id, function=info.name)
            self.traces.append(trace)
            entries: _Entries = {}
            trace.inputs = _inputs(info.layers, args, kwargs, entries)
            snapshot = ()
            if info.cached and entries:
                snapshot = (
                    tuple(trace.inputs.items()),
                    tuple(id(type(key)) for key in kwargs),
                )
            try:
                result = _observed_call(func, args, kwargs, entries)
            except BaseException as exc:
                trace.error = f"{type(exc).__name__}: {_text(exc)}"
                raise
            # A cache hit has no inner frame. Reuse the observed binding for
            # these inputs without comparing the caller's keys or values.
            if snapshot:
                snapshot = (id(result), *snapshot)
                if entries:
                    trace.inputs = bindings.get(snapshot, trace.inputs).copy()
                else:
                    bindings[snapshot] = trace.inputs.copy()
            if info.is_async and inspect.isawaitable(result):
                return _AsyncCall(result, entries).finish(trace)
            trace.output = _text(result)
            return result

        if _native:
            run = _Wrapper(_native.bind(invoke))
        else:
            run = _Wrapper(lambda *args, **kwargs: invoke(args, kwargs))
        if not isinstance(func, Mock) and inspect.isroutine(func):
            update_wrapper(run, func)
        else:
            update_wrapper(run, func, assigned=(), updated=())
            run.__name__ = info.name

        # Call the child immediately so Python validates async arguments at
        # call time. A synchronous child owns its return value, even a coroutine.
        return inspect.markcoroutinefunction(run) if info.is_async else run
