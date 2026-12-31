"""Child calls recorded at a parent test's component boundaries."""

from __future__ import annotations

import asyncio
import functools
import inspect
import re
import types

import pytest
from pydantic import BaseModel, ValidationError

from pact.schemas import IOTrace
from tests.test_validation_retry import _make_validation_error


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
        assert re.search(rf"\b{type(error).__name__}\b", trace.error)
        assert str(error) in trace.error


def test_only_the_called_child_produces_a_trace():
    def add(width, margin):
        return width + margin

    def label():
        return "tile"

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", add)
    wrapped_label = recorder.wrap("tiles", label)
    assert callable(wrapped_label)
    assert not recorder.traces

    assert wrapped(2, margin=3) == 5
    (trace,) = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


@pytest.fixture
def fixed_add():
    calls = []

    def add(width, margin=3):
        calls.append((width, margin))
        return width + margin

    fixed = functools.partial(add, 2)
    functools.update_wrapper(fixed, add)
    return fixed, calls


def test_partial_omits_the_unsupplied_default(fixed_add):
    fixed, calls = fixed_add
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", fixed)

    assert wrapped() == 5
    assert calls == [(2, 3)]
    (trace,) = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2"}, "5")


def test_cached_partial_records_fixed_and_remaining_arguments_on_each_call(fixed_add):
    fixed, calls = fixed_add
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", functools.cache(fixed))

    assert wrapped(4) == 6
    assert len(recorder.traces) == 1
    assert wrapped(4) == 6
    assert calls == [(2, 4)]
    first, second = recorder.traces
    assert first is not second
    for trace in (first, second):
        _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "4"}, "6")


@pytest.mark.parametrize("args, kwargs", [
    ((True,), {}),
    ((), {"double": True}),
], ids=["positional", "keyword"])
def test_cached_decorator_keeps_its_own_parameter(fixed_add, args, kwargs):
    fixed, calls = fixed_add

    @functools.cache
    @functools.wraps(fixed)
    def scale(double=False):
        result = fixed()
        return result * 2 if double else result

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", scale)

    assert wrapped(*args, **kwargs) == 10
    assert len(recorder.traces) == 1
    assert wrapped(*args, **kwargs) == 10
    assert calls == [(2, 3)]
    first, second = recorder.traces
    assert first is not second
    # wraps exposes the public name "add", but scale accepts double.
    for trace in (first, second):
        _assert_trace(trace, "tiles", "add", {"width": "2", "double": "True"}, "10")


def test_extra_arguments_use_the_declared_parameter_names():
    def total(*sizes, **fees):
        return sum(sizes) + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("beads", total)

    assert wrapped(2, 3, rim=4) == 9
    (trace,) = recorder.traces
    inputs = {"sizes": "(2, 3)", "fees": "{'rim': 4}"}
    _assert_trace(trace, "beads", "total", inputs, "9")


def test_recording_does_not_compare_keyword_names_again():
    class Keyword(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__eq__(other)

    def count(count):
        assert count == 6
        return comparisons

    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    kwargs = {Keyword("count"): 6}

    comparisons = 0
    direct = count(**kwargs)
    direct_comparisons = comparisons
    comparisons = 0
    result = wrapped(**kwargs)
    assert result == direct
    assert comparisons == direct_comparisons
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"count": "6"}, str(direct))


@pytest.fixture(params=[ValueError, ValidationError])
def saved_error(request):
    if request.param is ValueError:
        return ValueError("empty blue")

    class Stock(BaseModel):
        quantity: int

    return _make_validation_error(Stock, {"quantity": "blue"})


def test_take_records_and_reraises_the_original_exception(saved_error):
    def take(bin):
        assert bin == "blue"
        raise saved_error

    message = str(saved_error)
    recorder = _recorder()
    wrapped = recorder.wrap("bins", take)
    with pytest.raises(type(saved_error)) as raised:
        wrapped("blue")

    assert raised.value is saved_error
    assert str(raised.value) == message
    (trace,) = recorder.traces
    _assert_trace(trace, "bins", "take", {"bin": "blue"}, "", saved_error)


def test_async_take_records_and_reraises_the_original_exception(saved_error):
    async def take(bin):
        assert bin == "blue"
        raise saved_error

    message = str(saved_error)
    recorder = _recorder()
    wrapped = recorder.wrap("bins", take)
    pending = wrapped("blue")
    with pytest.raises(type(saved_error)) as raised:
        asyncio.run(pending)

    assert raised.value is saved_error
    assert str(raised.value) == message
    (trace,) = recorder.traces
    _assert_trace(trace, "bins", "take", {"bin": "blue"}, "", saved_error)


def _tint():
    async def name(shade):
        await asyncio.sleep(0)
        return {7: "indigo"}[shade]

    recorder = _recorder()
    return recorder, recorder.wrap("tint", name)


def test_direct_await_records_the_completed_result():
    recorder, name = _tint()

    async def run():
        return await name(7)

    assert asyncio.run(run()) == "indigo"
    (trace,) = recorder.traces
    _assert_trace(trace, "tint", "name", {"shade": "7"}, "indigo")


def test_generator_coroutine_can_delegate_to_the_wrapped_call():
    recorder, name = _tint()

    @types.coroutine
    def delegate():
        return (yield from name(7))

    async def run():
        return await delegate()

    assert asyncio.run(run()) == "indigo"
    (trace,) = recorder.traces
    _assert_trace(trace, "tint", "name", {"shade": "7"}, "indigo")


def test_await_iterator_continues_after_send():
    recorder, name = _tint()
    pending = name(7)

    assert pending.send(None) is None
    with pytest.raises(StopIteration) as finished:
        next(pending.__await__())

    assert finished.value.value == "indigo"
    (trace,) = recorder.traces
    _assert_trace(trace, "tint", "name", {"shade": "7"}, "indigo")


def test_nested_calls_preserve_entry_order_inputs_and_recorder_isolation():
    def pick(color):
        return color

    recorder = _recorder()
    wrapped_pick = recorder.wrap("paint", pick)

    def append(colors):
        colors.append(wrapped_pick("blue"))
        return colors

    wrapped_append = recorder.wrap("paint", append)
    colors = []
    assert wrapped_append(colors) is colors
    assert colors == ["blue"]

    def check_original_traces():
        outer, inner = recorder.traces
        _assert_trace(outer, "paint", "append", {"colors": "[]"}, "['blue']")
        _assert_trace(inner, "paint", "pick", {"color": "blue"}, "blue")

    check_original_traces()
    other = _recorder()
    assert not other.traces
    assert other.wrap("paint", pick)("green") == "green"
    (trace,) = other.traces
    _assert_trace(trace, "paint", "pick", {"color": "green"}, "green")
    check_original_traces()


def test_sync_child_returns_the_original_cached_coroutine():
    async def name(shade):
        return {7: "indigo"}[shade]

    @functools.cache
    def lookup(shade):
        return name(shade)

    recorder = _recorder()
    wrapped = recorder.wrap("tint", lookup)
    original = lookup(7)
    first = wrapped(7)
    second = wrapped(7)
    try:
        assert first is second is original
        first.close()
        assert inspect.getcoroutinestate(original) == inspect.CORO_CLOSED
    finally:
        first.close()
        second.close()
        original.close()

    first_trace, second_trace = recorder.traces
    for trace in (first_trace, second_trace):
        _assert_trace(trace, "tint", "lookup", {"shade": "7"}, str(original))


def test_async_argument_errors_are_raised_at_call_time():
    recorder, name = _tint()
    assert inspect.iscoroutinefunction(name)
    with pytest.raises(TypeError, match="shade") as raised:
        name().close()

    (failed,) = recorder.traces
    _assert_trace(failed, "tint", "name", {}, "", raised.value)
    pending = name(7)
    assert isinstance(pending, types.CoroutineType)
    assert asyncio.run(pending) == "indigo"
    _, completed = recorder.traces
    _assert_trace(completed, "tint", "name", {"shade": "7"}, "indigo")


def test_closing_an_unstarted_async_call_leaves_no_unawaited_child(recwarn):
    _, name = _tint()
    name(7).close()
    assert not recwarn


def test_forwarded_keyword_overrides_a_partial_keyword(fixed_add):
    fixed, calls = fixed_add
    fixed_margin = functools.partial(fixed, margin=1)
    functools.update_wrapper(fixed_margin, fixed)

    @functools.wraps(fixed_margin)
    def forward(**kwargs):
        return fixed_margin(**kwargs)

    @functools.wraps(forward)
    def scale(double=False, **options):
        result = forward(**options)
        return result * 2 if double else result

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", scale)
    assert wrapped(double=True, margin=5) == 14
    assert wrapped() == 3
    assert calls == [(2, 5), (2, 1)]
    first, second = recorder.traces
    inputs = {"width": "2", "margin": "5", "double": "True"}
    _assert_trace(first, "tiles", "add", inputs, "14")
    _assert_trace(second, "tiles", "add", {"width": "2", "margin": "1"}, "3")


def test_decorator_keeps_extra_keywords_that_do_not_override_a_partial(fixed_add):
    fixed, calls = fixed_add

    @functools.wraps(fixed)
    def total(**fees):
        return fixed() + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", total)
    assert wrapped(margin=4) == 9
    assert calls == [(2, 3)]
    (trace,) = recorder.traces
    inputs = {"width": "2", "fees": "{'margin': 4}"}
    _assert_trace(trace, "tiles", "add", inputs, "9")


@pytest.mark.parametrize("key", ["count", "size"])
def test_omitted_positional_only_name_can_be_an_extra_keyword(key):
    def total(count=1, size=2, /, **fees):
        return count * size + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("beads", total)
    fees = {key: 4, "rim": 3}
    assert wrapped(**fees) == 9
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "total", {"fees": str(fees)}, "9")


def test_base_exception_during_formatting_preserves_the_child_error():
    class UnreadableError(ValueError):
        def __str__(self):
            raise BaseException("cannot format")

    saved = UnreadableError()

    def take(bin):
        raise saved

    recorder = _recorder()
    wrapped = recorder.wrap("bins", take)
    with pytest.raises(UnreadableError) as raised:
        wrapped("blue")

    assert raised.value is saved
    (trace,) = recorder.traces
    assert trace.inputs == {"bin": "blue"}
    assert trace.output == ""
    assert trace.error == "UnreadableError: <UnreadableError>"


def test_async_error_message_is_recorded_without_formatting_it_again():
    class Message(str):
        def __format__(self, spec):
            raise BaseException("cannot format")

    class EmptyBin(ValueError):
        def __str__(self):
            return Message("empty blue")

    saved = EmptyBin()

    async def take(bin):
        raise saved

    recorder = _recorder()
    wrapped = recorder.wrap("bins", take)
    with pytest.raises(EmptyBin) as raised:
        asyncio.run(wrapped("blue"))

    assert raised.value is saved
    (trace,) = recorder.traces
    _assert_trace(trace, "bins", "take", {"bin": "blue"}, "", saved)
