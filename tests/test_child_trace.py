"""Child calls preserve their behavior and record I/O for one parent test."""

from __future__ import annotations

import asyncio
import inspect
import warnings
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal, FloatOperation, getcontext, localcontext
from fractions import Fraction
from functools import cache, partial, update_wrapper, wraps
from pathlib import Path
from types import coroutine
from uuid import UUID
from zoneinfo import ZoneInfo

import pytest

from pact.schemas import IOTrace


def _recorder():
    from pact.child_trace import ChildTraceRecorder

    return ChildTraceRecorder()


def _assert_trace(trace, component_id, function, inputs, output, error=None):
    assert isinstance(trace, IOTrace)
    assert trace.component_id == component_id
    assert trace.function == function
    assert trace.inputs == inputs
    assert trace.output == output
    if error is None:
        assert trace.error == ""
    else:
        assert type(error).__name__ in trace.error
        assert str(error) in trace.error


def test_positional_and_keyword_inputs():
    def add(width, margin):
        return width + margin

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", add)
    assert wrapped(2, margin=3) == 5

    trace, = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


def test_cached_partial_records_fixed_inputs_on_every_call():
    calls = []

    def add(width, margin):
        calls.append((width, margin))
        return width + margin

    fixed = partial(add, 2)
    update_wrapper(fixed, add)
    cached = cache(fixed)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", cached)

    assert wrapped(3) == 5
    assert len(recorder.traces) == 1
    assert wrapped(3) == 5
    assert calls == [(2, 3)]
    assert cached.cache_info().hits == 1

    first, second = recorder.traces
    assert first is not second
    for trace in (first, second):
        _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


def test_child_error_is_recorded_and_reraised():
    error = ValueError("empty blue")

    def take(bin):
        assert bin == "blue"
        raise error

    recorder = _recorder()
    wrapped = recorder.wrap("bins", take)
    with pytest.raises(ValueError, match="^empty blue$") as exc:
        wrapped("blue")

    assert exc.value is error
    trace, = recorder.traces
    _assert_trace(trace, "bins", "take", {"bin": "blue"}, "", error)


def test_async_child_error_is_recorded_and_reraised():
    error = ValueError("empty blue")

    async def take(bin):
        assert bin == "blue"
        raise error

    recorder = _recorder()
    wrapped = recorder.wrap("bins", take)
    call = wrapped("blue")
    with pytest.raises(ValueError, match="^empty blue$") as exc:
        asyncio.run(call)

    assert exc.value is error
    trace, = recorder.traces
    _assert_trace(trace, "bins", "take", {"bin": "blue"}, "", error)


@pytest.mark.parametrize("delegate", [False, True], ids=["direct", "yield-from"])
def test_await_records_completed_result(delegate):
    async def name(shade):
        assert shade == 7
        return "indigo"

    recorder = _recorder()
    wrapped = recorder.wrap("tint", name)

    @coroutine
    def delegated():
        return (yield from wrapped(7))

    async def run():
        if delegate:
            return await delegated()
        return await wrapped(7)

    assert asyncio.run(run()) == "indigo"
    trace, = recorder.traces
    _assert_trace(trace, "tint", "name", {"shade": "7"}, "indigo")


def test_coroutine_started_with_send_resumes_through_await_iterator():
    async def name(shade):
        assert shade == 7
        await asyncio.sleep(0)
        return "indigo"

    recorder = _recorder()
    wrapped = recorder.wrap("tint", name)
    call = wrapped(7)
    assert call.send(None) is None
    with pytest.raises(StopIteration) as completed:
        next(call.__await__())

    assert completed.value.value == "indigo"
    trace, = recorder.traces
    _assert_trace(trace, "tint", "name", {"shade": "7"}, "indigo")


def test_only_called_children_are_recorded_in_order():
    def double(value):
        return 2 * value

    def label(value):
        return str(value)

    recorder = _recorder()
    wrapped = recorder.wrap("scale", double)
    recorder.wrap("scale", label)
    assert not recorder.traces
    assert wrapped(3) == 6
    assert wrapped(5) == 10

    first, second = recorder.traces
    _assert_trace(first, "scale", "double", {"value": "3"}, "6")
    _assert_trace(second, "scale", "double", {"value": "5"}, "10")


def test_nested_calls_are_recorded_in_entry_order():
    def double(value):
        return 2 * value

    recorder = _recorder()
    wrapped_double = recorder.wrap("scale", double)

    def label(value):
        return f"{wrapped_double(value)} tiles"

    wrapped_label = recorder.wrap("scale", label)
    assert wrapped_label(3) == "6 tiles"

    outer, inner = recorder.traces
    _assert_trace(outer, "scale", "label", {"value": "3"}, "6 tiles")
    _assert_trace(inner, "scale", "double", {"value": "3"}, "6")


def test_suspended_call_keeps_its_place_when_another_finishes_first():
    async def double(value):
        if value == 3:
            await asyncio.sleep(0)
        return 2 * value

    recorder = _recorder()
    wrapped = recorder.wrap("scale", double)

    async def run():
        pending = wrapped(3)
        assert pending.send(None) is None
        assert await wrapped(5) == 10
        with pytest.raises(StopIteration) as completed:
            next(pending.__await__())
        assert completed.value.value == 6

    asyncio.run(run())
    first, second = recorder.traces
    _assert_trace(first, "scale", "double", {"value": "3"}, "6")
    _assert_trace(second, "scale", "double", {"value": "5"}, "10")


def test_mutable_input_is_captured_before_the_child_changes_it():
    def append_blue(colors):
        colors.append("blue")
        return colors

    recorder = _recorder()
    wrapped = recorder.wrap("paint", append_blue)
    colors = []
    assert wrapped(colors) is colors
    assert colors == ["blue"]

    trace, = recorder.traces
    _assert_trace(trace, "paint", "append_blue", {"colors": "[]"}, str(colors))


def test_recorders_keep_parent_tests_separate():
    def mix(color):
        return color

    first = _recorder()
    assert first.wrap("glaze", mix)("amber") == "amber"
    amber, = first.traces
    _assert_trace(amber, "glaze", "mix", {"color": "amber"}, "amber")

    second = _recorder()
    assert not second.traces
    assert second.wrap("glaze", mix)("green") == "green"

    original, = first.traces
    green, = second.traces
    _assert_trace(original, "glaze", "mix", {"color": "amber"}, "amber")
    _assert_trace(green, "glaze", "mix", {"color": "green"}, "green")


@pytest.mark.parametrize("marked", [False, True])
def test_sync_child_returns_its_original_coroutine_for_immediate_close(marked):
    async def name(shade):
        return "indigo"

    pending = name(7)

    def lookup():
        return pending

    if marked:
        inspect.markcoroutinefunction(lookup)

    recorder = _recorder()
    try:
        call = recorder.wrap("tint", lookup)()
        call.close()
        assert inspect.getcoroutinestate(pending) == inspect.CORO_CLOSED
        assert call is pending
    finally:
        pending.close()

    trace, = recorder.traces
    _assert_trace(trace, "tint", "lookup", {}, str(pending))


def test_async_missing_argument_raises_at_call_time():
    async def name(shade):
        return "indigo"

    recorder = _recorder()
    wrapped = recorder.wrap("tint", name)
    assert inspect.iscoroutinefunction(wrapped)
    with pytest.raises(TypeError, match="missing .* positional argument: 'shade'") as exc:
        wrapped().close()

    trace, = recorder.traces
    _assert_trace(trace, "tint", "name", {}, "", exc.value)


def test_tracing_does_not_mutate_values_through_string_or_container_formatting():
    class Swatch:
        def __init__(self):
            self.color = "blue"

        def __str__(self):
            self.color = "red"
            return self.color

        __repr__ = __str__

    def paint(swatch, palette):
        assert swatch.color == "blue"
        assert palette[0].color == "blue"
        return swatch

    recorder = _recorder()
    swatch = Swatch()
    palette = [Swatch()]
    assert recorder.wrap("paint", paint)(swatch, palette) is swatch
    assert swatch.color == "blue"
    assert palette[0].color == "blue"
    trace, = recorder.traces
    assert trace.inputs["swatch"]
    assert trace.inputs["palette"]
    assert trace.output
    assert trace.error == ""


def test_exception_formatter_cannot_replace_the_child_error():
    class EmptyBin(ValueError):
        def __str__(self):
            raise asyncio.CancelledError()

    error = EmptyBin("empty blue")

    def take(bin):
        raise error

    recorder = _recorder()
    with pytest.raises(EmptyBin) as exc:
        recorder.wrap("bins", take)("blue")

    assert exc.value is error
    trace, = recorder.traces
    assert trace.inputs == {"bin": "blue"}
    assert trace.output == ""
    assert "EmptyBin" in trace.error
    assert "empty blue" in trace.error


@pytest.mark.parametrize("error", [
    KeyError("blue"),
    KeyError(LookupError("blue")),
    ValueError(KeyError("blue")),
    ValueError("empty", LookupError("blue")),
    ValueError([LookupError("blue")]),
    FileNotFoundError(2, "missing swatch", "blue"),
    BlockingIOError(11, "try again", 3),
    OSError(None, "oops"),
    OSError(2, None),
    OSError(0, "", "blue", None, "green"),
    SyntaxError("invalid color", ("paint.py", 3, 1, "blue")),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid color"),
    UnicodeEncodeError("ascii", "é", 0, 1, "invalid color"),
    UnicodeTranslateError("é", 0, 1, "invalid color"),
    ExceptionGroup("empty bins", [ValueError("blue"), ValueError("green")]),
])
def test_builtin_error_keeps_its_formatted_message(error):
    def take(bin):
        raise error

    recorder = _recorder()
    with pytest.raises(type(error)) as exc:
        recorder.wrap("bins", take)("blue")

    assert exc.value is error
    trace, = recorder.traces
    _assert_trace(trace, "bins", "take", {"bin": "blue"}, "", error)
    assert trace.error == f"{type(error).__name__}: {error}"


@pytest.mark.parametrize("error, field, value", [
    (SyntaxError("unexpected color"), "lineno", 8),
    (OSError(2, "missing"), "strerror", "missing swatch"),
    (ImportError("missing"), "msg", "missing palette"),
    (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), "reason", "invalid color"),
])
def test_builtin_error_reports_details_set_after_construction(error, field, value):
    def take(bin):
        setattr(error, field, value)
        raise error

    recorder = _recorder()
    with pytest.raises(type(error)) as exc:
        recorder.wrap("bins", take)("blue")

    assert exc.value is error
    trace, = recorder.traces
    _assert_trace(trace, "bins", "take", {"bin": "blue"}, "", error)


def test_group_message_does_not_run_user_string_hooks():
    calls = []

    class Message(str):
        def __str__(self):
            calls.append(self)
            return "changed"

    error = ExceptionGroup(Message("empty bins"), [ValueError("blue")])

    def take():
        raise error

    recorder = _recorder()
    with pytest.raises(ExceptionGroup) as exc:
        recorder.wrap("bins", take)()

    assert exc.value is error
    assert not calls
    trace, = recorder.traces
    assert trace.error == "ExceptionGroup: empty bins (1 sub-exception)"


def test_error_formatting_does_not_call_user_repr_on_a_filename():
    calls = []

    class Filename:
        def __repr__(self):
            calls.append("repr")
            return "changed"

    error = FileNotFoundError(2, "missing swatch", Filename())

    def take():
        raise error

    recorder = _recorder()
    with pytest.raises(FileNotFoundError) as exc:
        recorder.wrap("bins", take)()

    assert exc.value is error
    assert not calls
    trace, = recorder.traces
    assert "FileNotFoundError: [Errno 2] missing swatch" in trace.error


def test_keyword_matching_omitted_positional_only_parameter_belongs_to_kwargs():
    def add(width=2, margin=3, /, **options):
        assert options == {"color": "blue", "margin": 9}
        return width + margin

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", add)
    assert wrapped(color="blue", margin=9) == 5

    trace, = recorder.traces
    inputs = {"options": "{'color': 'blue', 'margin': 9}"}
    _assert_trace(trace, "tiles", "add", inputs, "5")


def test_async_partial_can_fix_a_keyword_matching_a_positional_only_name():
    async def mix(color, /, **options):
        return color + " and " + options["color"]

    recorder = _recorder()
    wrapped = recorder.wrap("glaze", partial(mix, color="green"))
    assert asyncio.run(wrapped("amber")) == "amber and green"

    trace, = recorder.traces
    inputs = {"color": "amber", "options": "{'color': 'green'}"}
    _assert_trace(trace, "glaze", "mix", inputs, "amber and green")


@pytest.mark.parametrize("second_width", [2, 4], ids=["unchanged", "changed"])
def test_async_partial_binds_keywords_when_called(second_width):
    async def add(width, margin):
        return width + margin

    fixed = partial(add, width=2)
    update_wrapper(fixed, add)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", fixed)
    first = wrapped(margin=3)
    fixed.keywords["width"] = second_width
    second = wrapped(margin=3)

    async def run():
        return [await first, await second]

    assert asyncio.run(run()) == [5, second_width + 3]
    before, after = recorder.traces
    _assert_trace(before, "tiles", "add", {"width": "2", "margin": "3"}, "5")
    inputs = {"width": str(second_width), "margin": "3"}
    _assert_trace(after, "tiles", "add", inputs, str(second_width + 3))


def test_async_call_binds_defaults_and_partial_overrides_before_await():
    async def add(width, margin=3, *, scale=1):
        return (width + margin) * scale

    fixed = partial(add, width=2)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", fixed)
    first = wrapped(width=0)
    del fixed.keywords["width"]
    fixed.keywords["scale"] = 2
    add.__defaults__ = (5,)
    second = wrapped(-1)

    assert asyncio.run(second) == 8
    assert asyncio.run(first) == 3
    before, after = recorder.traces
    _assert_trace(before, "tiles", "add", {"width": "0"}, "3")
    _assert_trace(after, "tiles", "add", {"width": "-1", "scale": "2"}, "8")


def test_closing_unstarted_async_child_does_not_leave_an_unawaited_coroutine():
    async def name(shade):
        return "indigo"

    recorder = _recorder()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        call = recorder.wrap("tint", name)(7)
        call.close()
        assert inspect.getcoroutinestate(call) == inspect.CORO_CLOSED
        del call

    assert not any("was never awaited" in str(w.message) for w in caught)
    trace, = recorder.traces
    _assert_trace(trace, "tint", "name", {"shade": "7"}, "")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_frozen_child_error_is_reraised_unchanged(asynchronous):
    @dataclass(frozen=True)
    class EmptyBin(Exception):
        message: str

    error = EmptyBin("empty blue")

    def take(bin):
        raise error

    async def take_async(bin):
        raise error

    recorder = _recorder()
    child = take_async if asynchronous else take
    wrapped = recorder.wrap("bins", child)
    with pytest.raises(EmptyBin) as exc:
        if asynchronous:
            asyncio.run(wrapped("blue"))
        else:
            wrapped("blue")

    assert exc.value is error
    trace, = recorder.traces
    _assert_trace(trace, "bins", child.__name__, {"bin": "blue"}, "", error)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_child_error_keeps_the_message_of_an_exception_argument(asynchronous, nested):
    error = ValueError(LookupError("empty blue") if nested else "empty blue")

    def take(bin):
        raise error

    async def take_async(bin):
        raise error

    recorder = _recorder()
    child = take_async if asynchronous else take
    wrapped = recorder.wrap("bins", child)
    with pytest.raises(ValueError, match="^empty blue$") as exc:
        if asynchronous:
            asyncio.run(wrapped("blue"))
        else:
            wrapped("blue")

    assert exc.value is error
    trace, = recorder.traces
    _assert_trace(trace, "bins", child.__name__, {"bin": "blue"}, "", error)
    assert trace.error == "ValueError: empty blue"


def test_nested_error_does_not_run_user_formatting_hooks():
    calls = []

    class EmptyBin(LookupError):
        def __str__(self):
            calls.append("str")
            return "changed"

        __repr__ = __str__

    error = ValueError(EmptyBin("empty blue"))

    def take():
        raise error

    recorder = _recorder()
    with pytest.raises(ValueError) as exc:
        recorder.wrap("bins", take)()
    assert exc.value is error
    assert not calls
    trace, = recorder.traces
    assert trace.error == "ValueError: empty blue"


def test_recording_exception_names_does_not_call_descriptors_or_format_hooks():
    calls = []

    class Meta(type):
        @property
        def __name__(cls):
            calls.append("name")
            return "changed"

    class Detail(LookupError, metaclass=Meta):
        pass

    class Name(str):
        def __format__(self, spec):
            calls.append("format")
            return "changed"

    class EmptyBin(ValueError):
        pass

    EmptyBin.__name__ = Name("EmptyBin")
    detail = Detail("empty blue")
    error = EmptyBin(detail)

    def take(reason):
        assert not calls
        raise error

    recorder = _recorder()
    with pytest.raises(EmptyBin) as exc:
        recorder.wrap("bins", take)(detail)
    assert exc.value is error
    assert not calls
    trace, = recorder.traces
    assert trace.inputs == {"reason": "empty blue"}
    assert trace.error == "EmptyBin: empty blue"


def test_decorator_keyword_keeps_fixed_and_positional_inputs():
    def add(width, margin):
        return width + margin

    fixed = partial(add, 2)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def decorated(*args, double=False, **kwargs):
        return fixed(*args, **kwargs) * (2 if double else 1)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", decorated)
    assert wrapped(3, double=True) == 10
    trace, = recorder.traces
    inputs = {"width": "2", "margin": "3", "double": "True"}
    _assert_trace(trace, "tiles", "add", inputs, "10")


@pytest.mark.parametrize("metadata", [None, 42])
def test_non_callable_wrapper_metadata_keeps_the_function_signature(metadata):
    @wraps(metadata)
    def add(width, margin):
        return width + margin

    recorder = _recorder()
    assert recorder.wrap("tiles", add)(2, 3) == 5
    trace, = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


def test_forwarded_position_keeps_child_name_through_decorators():
    def add(width, margin):
        return width + margin

    fixed = partial(add, 2)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def forwarded(amount, *, scale=1):
        return fixed(amount) * scale

    @wraps(forwarded)
    def decorated(*args, **kwargs):
        bonus = kwargs.pop("bonus", 0)
        return forwarded(*args, **kwargs) + bonus

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", cache(decorated))
    assert wrapped(3) == 5
    assert wrapped(3, scale=2, bonus=-1) == 9
    first, second = recorder.traces
    inputs = {"width": "2", "margin": "3"}
    _assert_trace(first, "tiles", "add", inputs, "5")
    _assert_trace(second, "tiles", "add", {**inputs, "scale": "2", "bonus": "-1"}, "9")


def test_decorator_arguments_are_separate_from_forwarded_child_options():
    def add(width, margin, **options):
        assert options == {"color": "blue"}
        return width + margin

    fixed = partial(add, 2)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def decorated(double, *args, **kwargs):
        return fixed(*args, **kwargs) * (2 if double else 1)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", decorated)
    assert wrapped(True, 3, color="blue") == 10
    assert wrapped(double=True, margin=3, color="blue") == 10
    inputs = {"width": "2", "margin": "3", "double": "True", "options": "{'color': 'blue'}"}
    first, second = recorder.traces
    for trace in (first, second):
        _assert_trace(trace, "tiles", "add", inputs, "10")


def test_decorator_flag_does_not_fill_an_omitted_child_parameter():
    def add(width, margin):
        return width + margin

    fixed = partial(add, 2)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def decorated(double, margin=3):
        return fixed(margin) * (2 if double else 1)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", decorated)
    assert wrapped(True) == 10
    assert wrapped(True, margin=4) == 12
    first, second = recorder.traces
    inputs = {"width": "2", "double": "True"}
    _assert_trace(first, "tiles", "add", inputs, "10")
    _assert_trace(second, "tiles", "add", {**inputs, "margin": "4"}, "12")


@pytest.mark.parametrize("by_keyword", [False, True])
def test_decorator_before_a_cached_partial_with_a_fixed_keyword(by_keyword):
    def add(width, margin):
        return width + margin

    fixed = partial(add, margin=3)
    update_wrapper(fixed, add)
    cached = cache(fixed)

    @wraps(cached)
    def scale(double, width):
        return cached(width) * (2 if double else 1)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", scale)
    if by_keyword:
        assert wrapped(double=True, width=2) == 10
    else:
        assert wrapped(True, 2) == 10
    trace, = recorder.traces
    inputs = {"double": "True", "width": "2", "margin": "3"}
    _assert_trace(trace, "tiles", "add", inputs, "10")


@pytest.mark.parametrize("stacked", [False, True])
def test_decorators_with_the_same_parameters_count_each_position_once(stacked):
    def add(width, margin):
        return width + margin

    fixed = partial(add, 2)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def scale(double, margin):
        return fixed(margin) * (2 if double else 1)

    @wraps(scale)
    def decorated(double, margin):
        return scale(double, margin)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", decorated if stacked else scale)
    assert wrapped(True, 3) == 10
    trace, = recorder.traces
    inputs = {"double": "True", "width": "2", "margin": "3"}
    _assert_trace(trace, "tiles", "add", inputs, "10")


def test_decorator_can_override_a_fixed_keyword_with_a_positional_input():
    def add(width, margin):
        return width + margin

    fixed = partial(add, width=2)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def scale(double, margin, width=None):
        options = {} if width is None else {"width": width}
        return fixed(margin=margin, **options) * (2 if double else 1)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", scale)
    assert wrapped(True, 3) == 10
    assert wrapped(False, 3, 0) == 3
    first, second = recorder.traces
    inputs = {"double": "True", "width": "2", "margin": "3"}
    _assert_trace(first, "tiles", "add", inputs, "10")
    overridden = {"double": "False", "width": "0", "margin": "3"}
    _assert_trace(second, "tiles", "add", overridden, "3")


def test_removing_a_fixed_keyword_does_not_turn_a_flag_into_the_child_default():
    def add(width, margin=3):
        return width + margin

    fixed = partial(add, margin=0)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def scale(double, width):
        return fixed(width) * (2 if double else 1)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", scale)
    assert wrapped(True, 2) == 4
    del fixed.keywords["margin"]
    assert wrapped(True, 2) == 10
    first, second = recorder.traces
    inputs = {"double": "True", "width": "2"}
    _assert_trace(first, "tiles", "add", {**inputs, "margin": "0"}, "4")
    _assert_trace(second, "tiles", "add", inputs, "10")


def test_stacked_decorators_can_reorder_and_extend_the_same_parameters():
    def add(width, margin):
        return width + margin

    fixed = partial(add, margin=3)
    update_wrapper(fixed, add)

    @wraps(fixed)
    def scale(double, width):
        return fixed(width) * (2 if double else 1)

    @wraps(scale)
    def adjust(offset, width, double):
        return scale(double, width) + offset

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", adjust)
    assert wrapped(-1, 2, True) == 9
    trace, = recorder.traces
    inputs = {"double": "True", "offset": "-1", "width": "2", "margin": "3"}
    _assert_trace(trace, "tiles", "add", inputs, "9")


def test_variadic_decorator_names_do_not_hide_positional_child_parameters():
    def label(args, kwargs, /, *values, **options):
        return args, kwargs, values, options

    @wraps(label)
    def decorated(*args, **kwargs):
        return label(*args, **kwargs)

    recorder = _recorder()
    wrapped = recorder.wrap("paint", decorated)
    result = wrapped("blue", 0, -1, args=None, kwargs=False)
    assert result == ("blue", 0, (-1,), {"args": None, "kwargs": False})
    trace, = recorder.traces
    inputs = {"args": "blue", "kwargs": "0", "values": "(-1,)", "options": str(result[3])}
    _assert_trace(trace, "paint", "label", inputs, str(result))


def test_stacked_method_decorators_do_not_record_the_bound_receiver():
    def decorate(method):
        @wraps(method)
        def forward(self, *args, **kwargs):
            return method(self, *args, **kwargs)

        return forward

    class Tiles:
        @decorate
        @decorate
        def add(self, width, margin):
            return width + margin

    recorder = _recorder()
    assert recorder.wrap("tiles", Tiles().add)(2, 3) == 5
    trace, = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


def test_partial_of_a_cached_bound_method_keeps_the_cache_and_child_names():
    class Tiles:
        @cache
        def add(self, width, margin):
            return width + margin

    tiles = Tiles()
    fixed = partial(tiles.add, 2)
    update_wrapper(fixed, tiles.add)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", fixed)
    assert wrapped(3) == 5
    assert wrapped(3) == 5
    assert tiles.add.cache_info().hits == 1
    first, second = recorder.traces
    for trace in (first, second):
        _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


def test_recording_sparse_partial_keywords_does_not_add_key_comparisons():
    comparisons = []

    class Name(str):
        def __hash__(self):
            return 1234

        def __eq__(self, other):
            comparisons.append(other)
            return super().__eq__(other)

    def count(**options):
        return len(comparisons)

    fixed = partial(count)
    # A sparse dictionary may reinsert and compare keys when copied.
    fixed.keywords.update({str(i): i for i in range(20)})
    fixed.keywords[Name("A")] = 1
    fixed.keywords[Name("a")] = 2
    for i in range(20):
        del fixed.keywords[str(i)]
    comparisons.clear()
    direct = fixed()
    comparisons.clear()
    recorder = _recorder()
    assert recorder.wrap("paint", fixed)() == direct
    trace, = recorder.traces
    inputs = {"options": "{'A': 1, 'a': 2}"}
    _assert_trace(trace, "paint", "count", inputs, str(direct))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_recording_a_partial_does_not_invoke_attribute_overrides(asynchronous):
    reads = []

    class Fixed(partial):
        def __getattribute__(self, name):
            if name in ("func", "args", "keywords"):
                reads.append(name)
            return super().__getattribute__(name)

    def add(width, margin):
        return width + margin, len(reads)

    async def add_async(width, margin):
        return add(width, margin)

    child = add_async if asynchronous else add
    fixed = Fixed(child, 2, margin=3)
    direct = asyncio.run(fixed()) if asynchronous else fixed()
    assert direct == (5, 0)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", fixed)
    assert inspect.iscoroutinefunction(wrapped) is asynchronous
    result = asyncio.run(wrapped()) if asynchronous else wrapped()
    assert result == direct
    assert not reads
    trace, = recorder.traces
    inputs = {"width": "2", "margin": "3"}
    _assert_trace(trace, "tiles", child.__name__, inputs, str(direct))


def test_binding_signature_names_does_not_invoke_string_subclass_hooks():
    calls = []

    class Name(str):
        def __hash__(self):
            calls.append("hash")
            return super().__hash__()

        def __eq__(self, other):
            calls.append("eq")
            return super().__eq__(other)

    def add(width, margin):
        return width + margin, len(calls)

    signature = inspect.signature(add)
    add.__signature__ = signature.replace(parameters=[
        p.replace(name=Name(p.name)) for p in signature.parameters.values()
    ])
    fixed = partial(add, width=2)
    calls.clear()
    assert fixed(margin=3) == (5, 0)
    recorder = _recorder()
    assert recorder.wrap("tiles", fixed)(margin=3) == (5, 0)
    assert not calls
    trace, = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "(5, 0)")

    def calculate(*args, **kwargs):
        return add(*args, **kwargs)

    calculate.__signature__ = add.__signature__
    assert recorder.wrap("tiles", calculate)(2, 3) == (5, 0)
    assert not calls
    inputs = {"width": "2", "margin": "3"}
    _assert_trace(recorder.traces[1], "tiles", "calculate", inputs, "(5, 0)")


def test_variadic_child_with_a_public_signature_keeps_its_input_names():
    def add(width, *, margin):
        return width + margin

    def calculate(*args, **kwargs):
        return add(*args, **kwargs)

    calculate.__signature__ = inspect.signature(add)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", partial(calculate, 2))
    assert wrapped(margin=3) == 5
    trace, = recorder.traces
    _assert_trace(trace, "tiles", "calculate", {"width": "2", "margin": "3"}, "5")


def test_rejected_partial_calls_keep_named_inputs_and_the_original_error():
    async def add(width, margin):
        return width + margin

    fixed = partial(add, 2)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", fixed)
    with pytest.raises(TypeError, match="positional arguments") as extra:
        wrapped(3, 4).close()
    fixed.keywords[None] = "invalid"
    with pytest.raises(TypeError, match="keywords must be strings") as invalid:
        wrapped(3).close()

    first, second = recorder.traces
    inputs = {"width": "2", "margin": "3"}
    _assert_trace(first, "tiles", "add", inputs, "", extra.value)
    _assert_trace(second, "tiles", "add", inputs, "", invalid.value)


@pytest.mark.parametrize("value", [
    datetime(2025, 1, 2, 3, 4, 5, 6),
    datetime(2025, 1, 2, tzinfo=timezone.utc),
    date(2025, 1, 2),
    time(3, 4, tzinfo=timezone(timedelta(hours=-5))),
    timedelta(days=-1),
    Path("tiles") / "blue",
    set([-3, 5]),
    range(2, 8, 2),
    slice(None, 4, -1),
    [slice([1]), slice([2])],
    Ellipsis,
    NotImplemented,
    memoryview(b"blue"),
    Decimal("0.50"),
    Fraction(7, 3),
    UUID(int=0),
    [object()],
    {object(): "blue"},
    {object()},
])
def test_standard_values_are_recorded_as_text(value):
    def echo(value):
        return value

    recorder = _recorder()
    assert recorder.wrap("tiles", echo)(value) is value
    trace, = recorder.traces
    _assert_trace(trace, "tiles", "echo", {"value": str(value)}, str(value))


@pytest.mark.parametrize("base, value", [
    (str, "BLUE"),
    (int, 0),
    (float, -1.5),
    (complex, 2j),
    (bytes, b"blue"),
])
def test_scalar_subclasses_are_read_without_running_formatting_hooks(base, value):
    calls = []

    class Scalar(base):
        def __str__(self):
            calls.append("str")
            return "changed"

        __repr__ = __str__

    def echo(item):
        return item

    item = Scalar(value)
    recorder = _recorder()
    assert recorder.wrap("tiles", echo)(item) is item
    assert not calls
    trace, = recorder.traces
    _assert_trace(trace, "tiles", "echo", {"item": str(value)}, str(value))


def test_recursive_containers_are_recorded_before_and_after_mutation():
    def paint(colors):
        colors.append("blue")
        return colors

    colors = []
    colors.append({"self": colors})
    before = str(colors)
    recorder = _recorder()
    assert recorder.wrap("tiles", paint)(colors) is colors
    trace, = recorder.traces
    _assert_trace(trace, "tiles", "paint", {"colors": before}, str(colors))


@pytest.mark.parametrize("green", [-2.0, -3.0], ids=["colliding", "distinct"])
def test_recording_dict_keys_preserves_the_childs_decimal_flags(green):
    def flagged(levels: dict[Decimal | float, str]):
        return getcontext().flags[FloatOperation]

    recorder = _recorder()
    wrapped = recorder.wrap("paint", flagged)
    with localcontext() as context:
        levels = {Decimal("-1"): "amber", green: "green"}
        context.clear_flags()
        assert flagged(levels) is False
        assert wrapped(levels) is False
        assert context.flags[FloatOperation] is False

    trace, = recorder.traces
    _assert_trace(trace, "paint", "flagged", {"levels": str(levels)}, "False")


@pytest.mark.parametrize("container", [dict, set, frozenset])
def test_recording_returned_containers_does_not_compare_members(container):
    class Label(str):
        pass

    def palette():
        return levels

    recorder = _recorder()
    with localcontext() as context:
        levels = container({Decimal("-1"): "amber", -2.0: "green", Label("blue"): "sky"})
        context.clear_flags()
        assert recorder.wrap("paint", palette)() is levels
        assert context.flags[FloatOperation] is False

    trace, = recorder.traces
    _assert_trace(trace, "paint", "palette", {}, str(levels))


def test_distinct_keys_with_identical_text_keep_both_entries():
    class Label(str):
        __hash__ = object.__hash__

        def __eq__(self, other):
            return self is other

    def echo(levels):
        return levels

    levels = {Label("blue"): "sky", Label("blue"): "sea"}
    recorder = _recorder()
    assert recorder.wrap("paint", echo)(levels) is levels
    trace, = recorder.traces
    _assert_trace(trace, "paint", "echo", {"levels": str(levels)}, str(levels))

    def palette(**options):
        return options

    assert recorder.wrap("paint", palette)(**levels) == levels
    assert recorder.wrap("paint", partial(palette, **levels))() == levels
    direct, fixed = recorder.traces[1:]
    for trace in (direct, fixed):
        _assert_trace(trace, "paint", "palette", {"options": str(levels)}, str(levels))


def test_datetime_snapshot_does_not_invoke_custom_timezone_hooks():
    calls = []

    class Zone(tzinfo):
        def utcoffset(self, dt):
            calls.append(dt)
            return timedelta(0)

        def __repr__(self):
            calls.append(self)
            return "zone"

    class ZoneName(str):
        def __repr__(self):
            calls.append(self)
            return "zone"

    def echo(value):
        return value

    recorder = _recorder()
    stamp = datetime(2025, 1, 2, tzinfo=Zone())
    wrapped = recorder.wrap("tiles", echo)
    assert wrapped(stamp) is stamp
    assert "2025-01-02 00:00:00" in recorder.traces[0].inputs["value"]
    nested = [stamp.replace(tzinfo=timezone(timedelta(0), ZoneName("blue")))]
    assert wrapped(nested) is nested
    keyed = [stamp.replace(tzinfo=ZoneInfo.no_cache(ZoneName("UTC")))]
    assert wrapped(keyed) is keyed
    assert not calls
