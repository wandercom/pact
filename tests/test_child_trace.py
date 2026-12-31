"""Child calls recorded at a parent test's component boundaries."""

from __future__ import annotations

import asyncio
import functools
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
