"""Child calls preserve their behavior and record I/O for one parent test."""

from __future__ import annotations

import asyncio
import inspect
from functools import cache, partial, update_wrapper
from types import coroutine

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
    FileNotFoundError(2, "missing swatch", "blue"),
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
