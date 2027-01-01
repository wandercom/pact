"""Child calls recorded at a parent test's component boundaries."""

from __future__ import annotations

import asyncio
import functools
import inspect
import re
import sys
import types
from unittest.mock import AsyncMock, Mock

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


@pytest.fixture
def key_type():
    class Key(str):
        __hash__ = str.__hash__
        comparisons = 0

        def __eq__(self, other):
            Key.comparisons += 1
            return type(self) is type(other) and super().__eq__(other)

    return Key


@pytest.fixture(params=[False, True], ids=["subclass-first", "plain-first"])
def mixed_keys(request, key_type, second):
    if request.param:
        return {second: 6, key_type("rim"): 7}
    return {key_type("rim"): 6, second: 7}


@pytest.mark.parametrize("second", ["rim", "edge"])
def test_distinct_keyword_keys_keep_their_values_and_comparison_count(second, key_type):
    def count(**fees):
        return len(fees), tuple(fees.values()), key_type.comparisons

    kwargs = {key_type("rim"): 6, second: 7}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    key_type.comparisons = 0
    direct = count(**kwargs)
    direct_comparisons = key_type.comparisons
    assert direct[:2] == (2, (6, 7))

    key_type.comparisons = 0
    assert wrapped(**kwargs) == direct
    assert key_type.comparisons == direct_comparisons
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, str(direct))


@pytest.mark.parametrize("second", ["rim", "edge"])
def test_distinct_keywords_on_an_already_cached_call(second, key_type):
    @functools.cache
    def count(**fees):
        return len(fees), tuple(fees.values()), key_type.comparisons

    kwargs = {key_type("rim"): 6, second: 7}
    key_type.comparisons = 0
    original = count(**kwargs)
    assert original[:2] == (2, (6, 7))
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    key_type.comparisons = 0
    assert count(**kwargs) is original
    comparisons = key_type.comparisons
    key_type.comparisons = 0
    assert wrapped(**kwargs) is original
    assert key_type.comparisons == comparisons
    assert count.cache_info().hits == 2
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, str(original))


@pytest.mark.parametrize("second", ["rim", "edge"])
def test_cached_keyword_comparisons_match_on_miss_and_hit(mixed_keys, key_type):
    def count(**fees):
        return len(fees), tuple(fees.values()), key_type.comparisons

    kwargs = mixed_keys
    direct = functools.cache(count)
    cached = functools.cache(count)
    recorder = _recorder()
    wrapped = recorder.wrap("beads", cached)
    for _ in range(2):
        key_type.comparisons = 0
        expected = direct(**kwargs)
        comparisons = key_type.comparisons
        assert expected[:2] == (2, (6, 7))
        key_type.comparisons = 0
        assert wrapped(**kwargs) == expected
        assert key_type.comparisons == comparisons
    assert cached.cache_info() == direct.cache_info()
    first, second_trace = recorder.traces
    for trace in (first, second_trace):
        _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, str(expected))


@pytest.mark.parametrize("second", ["rim", "edge"])
def test_partial_keeps_distinct_extra_keywords_without_rebinding(mixed_keys, key_type):
    def count(**fees):
        return len(fees), tuple(fees.values()), key_type.comparisons

    kwargs = mixed_keys
    reference = functools.partial(count, base=2)
    fixed = functools.partial(count, base=2)
    recorder = _recorder()
    wrapped = recorder.wrap("beads", fixed)
    key_type.comparisons = 0
    direct = reference(**kwargs)
    assert direct[:2] == (3, (2, 6, 7))
    key_type.comparisons = 0
    assert wrapped(**kwargs) == direct
    (trace,) = recorder.traces
    fees = {"base": 2, **kwargs}
    _assert_trace(trace, "beads", "count", {"fees": str(fees)}, str(direct))


@pytest.mark.parametrize("second", ["rim", "edge"])
def test_generator_keyword_comparisons_happen_at_call_time(mixed_keys, key_type):
    def count(**fees):
        yield tuple(fees.values()), key_type.comparisons

    kwargs = mixed_keys
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    key_type.comparisons = 0
    direct = count(**kwargs)
    comparisons = key_type.comparisons
    expected = list(direct)
    key_type.comparisons = 0
    result = wrapped(**kwargs)
    assert key_type.comparisons == comparisons
    assert inspect.isgenerator(result)
    assert list(result) == expected
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, str(result))


def test_reversed_keyword_collision_preserves_keys_and_snapshots_before_mutation(key_type):
    def count(*sizes, **fees):
        assert inspect.currentframe().f_code is count.__code__
        assert tuple(fees)[1] is key
        before = key_type.comparisons
        fees.clear()
        return sizes, before

    key = key_type("rim")
    kwargs = {"rim": 7, key: 6}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    key_type.comparisons = 0
    direct = count(0, -1, **kwargs)
    key_type.comparisons = 0
    assert wrapped(0, -1, **kwargs) == direct
    (trace,) = recorder.traces
    inputs = {"sizes": "(0, -1)", "fees": "{'rim': 7, 'rim': 6}"}
    _assert_trace(trace, "beads", "count", inputs, str(direct))


@pytest.mark.parametrize("plain", [True, False])
def test_only_matching_keys_bind_to_a_named_parameter(plain, key_type):
    def count(rim=0, **fees):
        return rim, tuple(fees.values()), key_type.comparisons

    kwargs = {key_type("rim"): 6}
    if plain:
        kwargs["rim"] = 7
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    key_type.comparisons = 0
    direct = count(**kwargs)
    key_type.comparisons = 0
    assert wrapped(**kwargs) == direct
    (trace,) = recorder.traces
    inputs = {"fees": "{'rim': 6}"}
    if plain:
        inputs["rim"] = "7"
    _assert_trace(trace, "beads", "count", inputs, str(direct))


def test_fixed_keyword_and_distinct_extra_of_the_same_spelling(key_type):
    def count(rim=0, **fees):
        return rim, tuple(fees.values()), key_type.comparisons

    fixed = functools.partial(count, rim=7)
    kwargs = {key_type("rim"): 6}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", fixed)
    key_type.comparisons = 0
    direct = fixed(**kwargs)
    key_type.comparisons = 0
    assert wrapped(**kwargs) == direct
    (trace,) = recorder.traces
    inputs = {"rim": "7", "fees": "{'rim': 6}"}
    _assert_trace(trace, "beads", "count", inputs, str(direct))


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("fixed", ["omitted", "positional", "keyword", "extra"])
@pytest.mark.parametrize("value", [6, 0])
def test_keyword_binding_with_a_same_spelling_extra(cached, fixed, key_type, value):
    def count(rim=0, **fees):
        return rim, tuple(fees.values())

    child = count
    inputs = {"fees": str({"rim": value})}
    if fixed == "positional":
        child = functools.partial(count, 7)
        inputs["rim"] = "7"
    elif fixed == "keyword":
        child = functools.partial(count, rim=7)
        inputs["rim"] = "7"
    elif fixed == "extra":
        child = functools.partial(count, **{key_type("rim"): 7})
    if cached:
        child = functools.cache(child)

    recorder = _recorder()
    wrapped = recorder.wrap("beads", child)
    kwargs = {key_type("rim"): value}
    expected = (7 if "rim" in inputs else 0, (value,))
    assert wrapped(**kwargs) == expected
    assert wrapped(**kwargs) == expected
    first, second = recorder.traces
    for trace in (first, second):
        _assert_trace(trace, "beads", "count", inputs, str(expected))


def test_extra_key_representation_and_order_are_preserved(key_type):
    class Label(key_type):
        def __repr__(self):
            return f"Label({super().__repr__()})"

    def count(**fees):
        return tuple(fees.values())

    kwargs = {Label("rim"): None, key_type("rim"): -2, "": 0}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    assert wrapped(**kwargs) == (None, -2, 0)
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, "(None, -2, 0)")


@pytest.mark.parametrize("name", ["RIM", "rim"])
def test_keyword_can_match_a_parameter_of_another_spelling(name):
    class Keyword(str):
        comparisons = 0

        def __hash__(self):
            return hash(self.casefold())

        def __eq__(self, other):
            Keyword.comparisons += 1
            return self.casefold() == other.casefold()

    def count(*, rim=0, **fees):
        return rim, len(fees), Keyword.comparisons

    kwargs = {Keyword(name): 6}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    Keyword.comparisons = 0
    direct = count(**kwargs)
    comparisons = Keyword.comparisons
    assert direct[:2] == (6, 0)
    Keyword.comparisons = 0
    assert wrapped(**kwargs) == direct
    assert Keyword.comparisons == comparisons
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"rim": "6"}, str(direct))


def test_explicit_kwargs_parameter_and_case_sensitive_defaults():
    class Keyword(str):
        pass

    def count(kwargs, *, rim=0, RIM=0):
        return kwargs + rim + RIM

    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    assert wrapped(**{Keyword("kwargs"): 6, Keyword("rim"): 0}) == 6
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"kwargs": "6", "rim": "0"}, "6")
    assert wrapped(6, **{Keyword("RIM"): 0}) == 6
    _, positional = recorder.traces
    _assert_trace(positional, "beads", "count", {"kwargs": "6", "RIM": "0"}, "6")


def test_keyword_alias_can_supply_the_default_explicitly():
    class Alias(str):
        def __hash__(self):
            return hash("rim")

        def __eq__(self, other):
            return other == "rim"

    def count(*, rim=0, **fees):
        return rim, tuple(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    assert wrapped(**{Alias("edge"): 0}) == (0, ())
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"rim": "0"}, "(0, ())")


def test_cached_calls_with_identical_keyword_text_keep_separate_bindings(key_type):
    class Keyword(str):
        pass

    @functools.cache
    def count(rim=0, **fees):
        return rim, tuple(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    for _ in range(2):
        assert wrapped(**{key_type("rim"): 6}) == (0, (6,))
        assert wrapped(**{Keyword("rim"): 6}) == (6, ())
    assert count.cache_info().hits == 2
    assert len(recorder.traces) == 4
    for extra, named in zip(recorder.traces[::2], recorder.traces[1::2], strict=True):
        _assert_trace(extra, "beads", "count", {"fees": "{'rim': 6}"}, "(0, (6,))")
        _assert_trace(named, "beads", "count", {"rim": "6"}, "(6, ())")


def test_existing_profiler_sees_the_same_values_as_the_child(key_type):
    def count(**fees):
        return tuple(fees.values())

    seen = []

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is count.__code__:
            seen.append(tuple(frame.f_locals["fees"].values()))

    kwargs = {key_type("rim"): 6, "rim": 7}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        assert count(**kwargs) == wrapped(**kwargs) == (6, 7)
        assert sys.getprofile() is profile
    finally:
        sys.setprofile(previous)

    assert seen == [(6, 7), (6, 7)]
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, "(6, 7)")


def test_existing_tracer_sees_the_original_keywords_on_entry(key_type):
    def count(**fees):
        return tuple(fees.values())

    seen = []

    def trace_call(frame, event, arg):
        if event == "call" and frame.f_code is count.__code__:
            seen.append(tuple(frame.f_locals["fees"].values()))

    kwargs = {key_type("rim"): 6, "rim": 7}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    previous = sys.gettrace()
    try:
        sys.settrace(trace_call)
        assert count(**kwargs) == wrapped(**kwargs) == (6, 7)
        assert sys.gettrace() is trace_call
    finally:
        sys.settrace(previous)

    assert seen == [(6, 7), (6, 7)]
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, "(6, 7)")


def test_async_keyword_collisions_are_bound_before_suspension(key_type):
    async def count(*, tax=0, **fees):
        await asyncio.sleep(0)
        return tax, tuple(fees.values()), key_type.comparisons

    kwargs = {key_type("rim"): 6, "rim": 7}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    key_type.comparisons = 0
    direct = asyncio.run(count(tax=-1, **kwargs))
    key_type.comparisons = 0
    pending = wrapped(tax=-1, **kwargs)
    (trace,) = recorder.traces
    inputs = {"tax": "-1", "fees": str(kwargs)}
    _assert_trace(trace, "beads", "count", inputs, "")
    assert asyncio.run(pending) == direct
    _assert_trace(trace, "beads", "count", inputs, str(direct))


def test_generator_keeps_its_initial_keyword_arguments(key_type):
    def count(**fees):
        yield tuple(fees.values())

    kwargs = {key_type("rim"): 6}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", count)
    result = wrapped(**kwargs)
    assert inspect.isgenerator(result)
    assert list(result) == [(6,)]
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "count", {"fees": str(kwargs)}, str(result))


@pytest.fixture
def fixed_margin_add(fixed_add):
    fixed, calls = fixed_add
    fixed_margin = functools.partial(fixed, margin=1)
    functools.update_wrapper(fixed_margin, fixed)
    return fixed_margin, calls


@pytest.mark.parametrize("fee", ["margin", "rim"])
def test_decorator_fee_does_not_replace_a_fixed_keyword(fixed_margin_add, fee):
    fixed_margin, calls = fixed_margin_add

    @functools.wraps(fixed_margin)
    def total(**fees):
        return fixed_margin() + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", total)
    fees = {fee: 4}
    assert wrapped(**fees) == 7
    assert calls == [(2, 1)]
    (trace,) = recorder.traces
    inputs = {"width": "2", "margin": "1", "fees": str(fees)}
    _assert_trace(trace, "tiles", "add", inputs, "7")


@pytest.mark.parametrize("override", [True, False])
def test_local_fee_equal_to_the_fixed_value_still_belongs_to_the_decorator(
    fixed_margin_add, override,
):
    fixed_margin, calls = fixed_margin_add

    @functools.wraps(fixed_margin)
    def total(**fees):
        if override:
            return fixed_margin(**fees)
        return fixed_margin(**{}) + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", total)
    expected = 3 if override else 4
    assert wrapped(margin=1) == expected
    assert calls == [(2, 1)]
    (trace,) = recorder.traces
    inputs = {"width": "2", "margin": "1"}
    if not override:
        inputs["fees"] = "{'margin': 1}"
    _assert_trace(trace, "tiles", "add", inputs, str(expected))


def test_forwarded_string_subclass_can_override_a_fixed_keyword(fixed_margin_add):
    fixed_margin, calls = fixed_margin_add

    class Keyword(str):
        pass

    @functools.wraps(fixed_margin)
    def forward(**options):
        return fixed_margin(**options)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", forward)
    assert wrapped(**{Keyword("margin"): 4}) == 6
    assert calls == [(2, 4)]
    (trace,) = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "4"}, "6")

    cached = functools.cache(forward)
    options = {Keyword("margin"): 4}
    assert cached(**options) == 6
    assert recorder.wrap("tiles", cached)(**options) == 6
    assert calls == [(2, 4), (2, 4)]
    _, warm = recorder.traces
    _assert_trace(warm, "tiles", "add", {"width": "2", "margin": "4"}, "6")


def test_forwarded_keyword_can_override_a_partial_extra_keyword():
    def total(**fees):
        return sum(fees.values())

    fixed = functools.partial(total, rim=2, base=3)
    functools.update_wrapper(fixed, total)

    @functools.wraps(fixed)
    def forward(**options):
        return fixed(**options)

    recorder = _recorder()
    wrapped = recorder.wrap("beads", forward)
    assert wrapped(rim=5) == 8
    (trace,) = recorder.traces
    inputs = {"fees": "{'rim': 5, 'base': 3}"}
    _assert_trace(trace, "beads", "total", inputs, "8")


@pytest.mark.parametrize("extra", [(3, 4), ()])
def test_forwarded_sizes_include_the_partial_prefix(extra):
    def total(*sizes):
        return sum(sizes)

    fixed = functools.partial(total, 2)
    functools.update_wrapper(fixed, total)

    @functools.wraps(fixed)
    def forward(*sizes):
        return fixed(*sizes)

    recorder = _recorder()
    wrapped = recorder.wrap("beads", forward)
    sizes = (2,) + extra
    assert wrapped(*extra) == sum(sizes)
    (trace,) = recorder.traces
    _assert_trace(trace, "beads", "total", {"sizes": str(sizes)}, str(sum(sizes)))


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("fail", [False, True])
def test_async_callable_instance_records_completion(fixed, fail):
    saved = ValueError("empty blue")

    class Tint:
        async def __call__(self, shade):
            await asyncio.sleep(0)
            if fail:
                raise saved
            return {7: "indigo"}[shade]

    recorder = _recorder()
    tint = functools.partial(Tint(), 7) if fixed else Tint()
    wrapped = recorder.wrap("tint", tint)
    pending = wrapped() if fixed else wrapped(7)
    if fail:
        with pytest.raises(ValueError) as raised:
            asyncio.run(pending)
        assert raised.value is saved
    else:
        assert asyncio.run(pending) == "indigo"
    (trace,) = recorder.traces
    _assert_trace(
        trace, "tint", "Tint", {"shade": "7"},
        "" if fail else "indigo", saved if fail else None,
    )
    assert inspect.iscoroutinefunction(wrapped)


def test_mock_with_a_function_spec_calls_through_and_records_the_wrapped_name():
    def add(width, margin):
        return width + margin

    child = Mock(spec=add, wraps=add)
    assert child(2, margin=3) == 5
    child.reset_mock()
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", child)
    assert wrapped(2, margin=3) == 5
    child.assert_called_once_with(2, margin=3)
    (trace,) = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


@pytest.mark.parametrize("wraps", [True, False])
def test_mock_spec_preserves_both_extra_keywords(wraps, key_type):
    def count(**fees):
        return tuple(fees.values()), key_type.comparisons

    options = {"wraps": count} if wraps else {"side_effect": count}
    child = Mock(spec=count, **options)
    kwargs = {key_type("rim"): 6, "rim": 7}
    recorder = _recorder()
    wrapped = recorder.wrap("beads", child)
    key_type.comparisons = 0
    expected = child(**kwargs)
    comparisons = key_type.comparisons
    assert expected[0] == (6, 7)
    child.reset_mock()
    key_type.comparisons = 0
    assert wrapped(**kwargs) == expected
    assert key_type.comparisons == comparisons
    assert child.call_count == 1
    (trace,) = recorder.traces
    name = "count" if wraps else "Mock"
    _assert_trace(trace, "beads", name, {"fees": str(kwargs)}, str(expected))


def test_async_mock_with_a_spec_records_the_awaited_result():
    async def add(width, margin):
        return width + margin

    child = AsyncMock(spec=add, wraps=add)
    recorder = _recorder()
    wrapped = recorder.wrap("tiles", child)
    assert asyncio.run(wrapped(2, margin=3)) == 5
    child.assert_awaited_once_with(2, margin=3)
    (trace,) = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


@pytest.mark.parametrize("annotations", [None, 42])
def test_non_function_metadata_does_not_prevent_calling_an_instance(annotations):
    class Add:
        __name__ = "add"
        __annotations__ = annotations

        def _mock_wraps(self):
            return None

        def __call__(self, width, margin):
            return width + margin

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", Add())
    assert wrapped(2, margin=3) == 5
    (trace,) = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")


def test_partial_subclass_with_its_own_sync_call_returns_directly():
    async def name(shade):
        return {7: "indigo"}[shade]

    class Preview(functools.partial):
        def __call__(self):
            return "preview"

    child = Preview(name, 7)
    recorder = _recorder()
    wrapped = recorder.wrap("tint", child)
    assert wrapped() == child() == "preview"
    (trace,) = recorder.traces
    _assert_trace(trace, "tint", "name", {"shade": "7"}, "preview")


@pytest.mark.parametrize("args", [(True,), ()])
def test_partial_subclass_keeps_its_own_declared_parameters(args):
    def add(width, margin=3):
        return width + margin

    class Scale(functools.partial):
        def __call__(self, double=False):
            result = super().__call__()
            return 2 * result if double else result

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", Scale(add, 2))
    expected = 10 if args else 5
    assert wrapped(*args) == expected
    (trace,) = recorder.traces
    inputs = {"width": "2"}
    if args:
        inputs["double"] = "True"
    _assert_trace(trace, "tiles", "add", inputs, str(expected))


def test_decorator_can_forward_fees_to_a_different_helper(fixed_margin_add):
    fixed_margin, calls = fixed_margin_add

    def surcharge(**charges):
        return sum(charges.values())

    @functools.wraps(fixed_margin)
    def total(**fees):
        return fixed_margin() + surcharge(**fees)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", total)
    assert wrapped(margin=4) == 7
    assert calls == [(2, 1)]
    (trace,) = recorder.traces
    inputs = {"width": "2", "margin": "1", "fees": "{'margin': 4}"}
    _assert_trace(trace, "tiles", "add", inputs, "7")


@pytest.mark.parametrize("override", [False, True])
def test_fee_calculation_can_use_the_same_function_with_a_different_width(
    fixed_margin_add, override,
):
    fixed_margin, calls = fixed_margin_add
    add = fixed_margin.__wrapped__.__wrapped__

    @functools.wraps(fixed_margin)
    def total(**fees):
        charge = add(0, **fees)
        if override:
            return fixed_margin(**fees)
        return fixed_margin() + charge

    recorder = _recorder()
    expected = 6 if override else 7
    assert recorder.wrap("tiles", total)(margin=4) == expected
    assert calls == [(0, 4), (2, 4 if override else 1)]
    (trace,) = recorder.traces
    inputs = {"width": "2", "margin": "4" if override else "1"}
    if not override:
        inputs["fees"] = "{'margin': 4}"
    _assert_trace(trace, "tiles", "add", inputs, str(expected))


def test_partial_keyword_subclass_is_overridden_by_a_forwarded_plain_keyword(fixed_add):
    fixed, calls = fixed_add

    class Keyword(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            return super().__eq__(other)

    target = functools.partial(fixed, **{Keyword("margin"): 1})
    functools.update_wrapper(target, fixed)

    @functools.wraps(target)
    def forward(**options):
        return target(**options)

    recorder = _recorder()
    assert recorder.wrap("tiles", forward)(margin=4) == 6
    assert calls == [(2, 4)]
    (trace,) = recorder.traces
    _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "4"}, "6")


def test_conditional_forwarding_to_a_cached_partial_target(fixed_add):
    fixed, calls = fixed_add
    target = functools.partial(functools.cache(fixed), margin=1)
    functools.update_wrapper(target, fixed)

    @functools.wraps(target)
    def total(**fees):
        if fees["margin"] > 1:
            return target(**fees)
        return target() + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", total)
    assert wrapped(margin=4) == 6
    assert wrapped(margin=0) == 3
    assert wrapped(margin=4) == 6
    assert calls == [(2, 4), (2, 1)]
    first, local, repeated = recorder.traces
    for trace in (first, repeated):
        _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "4"}, "6")
    inputs = {"width": "2", "margin": "1", "fees": "{'margin': 0}"}
    _assert_trace(local, "tiles", "add", inputs, "3")


def test_decorator_can_choose_whether_to_forward_each_call(fixed_margin_add):
    fixed_margin, calls = fixed_margin_add

    @functools.wraps(fixed_margin)
    def total(override=False, **fees):
        if override:
            return fixed_margin(**fees)
        return fixed_margin() + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", total)
    assert wrapped(override=True, margin=4) == 6
    assert wrapped(margin=4) == 7
    assert calls == [(2, 4), (2, 1)]
    first, second = recorder.traces
    forwarded = {"width": "2", "margin": "4", "override": "True"}
    local = {"width": "2", "margin": "1", "fees": "{'margin': 4}"}
    _assert_trace(first, "tiles", "add", forwarded, "6")
    _assert_trace(second, "tiles", "add", local, "7")


def test_cached_forwarding_keeps_the_override_on_cache_hits(fixed_margin_add):
    fixed_margin, calls = fixed_margin_add

    @functools.cache
    @functools.wraps(fixed_margin)
    def forward(**options):
        return fixed_margin(**options)

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", forward)
    assert wrapped(margin=4) == 6
    assert wrapped(margin=4) == 6
    assert calls == [(2, 4)]
    first, second = recorder.traces
    for trace in (first, second):
        _assert_trace(trace, "tiles", "add", {"width": "2", "margin": "4"}, "6")


@pytest.mark.parametrize("inner_cache", [True, False])
@pytest.mark.parametrize("forward", [True, False])
def test_warm_cache_on_either_side_of_a_partial(fixed_add, inner_cache, forward):
    fixed, calls = fixed_add
    target = functools.cache(fixed) if inner_cache else fixed
    fixed_margin = functools.partial(target, margin=1)
    functools.update_wrapper(fixed_margin, fixed)

    @functools.wraps(fixed_margin)
    def override(**options):
        return fixed_margin(**options)

    @functools.wraps(fixed_margin)
    def surcharge(**fees):
        return fixed_margin() + sum(fees.values())

    child = override if forward else surcharge
    if not inner_cache:
        child = functools.cache(child)
    expected = 6 if forward else 7
    assert child(margin=4) == expected
    recorder = _recorder()
    assert recorder.wrap("tiles", child)(margin=4) == expected
    assert calls == [(2, 4 if forward else 1)]
    (trace,) = recorder.traces
    inputs = {"width": "2", "margin": "4" if forward else "1"}
    if not forward:
        inputs["fees"] = "{'margin': 4}"
    _assert_trace(trace, "tiles", "add", inputs, str(expected))


def test_async_decorator_forwarding_is_local_to_the_awaiting_call(fixed_margin_add):
    fixed_margin, calls = fixed_margin_add

    @functools.wraps(fixed_margin)
    async def total(override=False, **fees):
        await asyncio.sleep(0)
        if override:
            return fixed_margin(**fees)
        return fixed_margin() + sum(fees.values())

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", total)

    async def run():
        return await asyncio.gather(wrapped(margin=4), wrapped(True, margin=4))

    assert asyncio.run(run()) == [7, 6]
    assert calls == [(2, 1), (2, 4)]
    first, second = recorder.traces
    local = {"width": "2", "margin": "1", "fees": "{'margin': 4}"}
    forwarded = {"width": "2", "margin": "4", "override": "True"}
    _assert_trace(first, "tiles", "add", local, "7")
    _assert_trace(second, "tiles", "add", forwarded, "6")


@pytest.mark.parametrize("second", ["rim", "edge"])
def test_binding_a_recorded_method_keeps_the_original_keyword_dictionary(
    mixed_keys, key_type,
):
    class Beads:
        def __str__(self):
            return "beads"

        def count(self, **fees):
            return tuple(fees.values()), key_type.comparisons

    recorder = _recorder()

    class Traced(Beads):
        count = recorder.wrap("beads", Beads.count)

    direct = Beads().count
    wrapped = Traced().count
    assert inspect.signature(wrapped) == inspect.signature(direct)
    key_type.comparisons = 0
    expected = direct(**mixed_keys)
    comparisons = key_type.comparisons
    assert expected[0] == (6, 7)
    key_type.comparisons = 0
    assert wrapped(**mixed_keys) == expected
    assert key_type.comparisons == comparisons
    (trace,) = recorder.traces
    inputs = {"self": "beads", "fees": str(mixed_keys)}
    _assert_trace(trace, "beads", "count", inputs, str(expected))


def test_variadic_wrapper_can_bind_as_a_method_and_be_recorded_again():
    def total(self, width, **fees):
        return width + sum(fees.values())

    first = _recorder()
    second = _recorder()

    class Tiles:
        add = first.wrap("inner", total)

        def __str__(self):
            return "tiles"

    wrapped = second.wrap("outer", Tiles().add)
    assert wrapped(2, rim=3) == 5
    (inner,) = first.traces
    (outer,) = second.traces
    inputs = {"width": "2", "fees": "{'rim': 3}"}
    _assert_trace(inner, "inner", "total", {"self": "tiles", **inputs}, "5")
    _assert_trace(outer, "outer", "total", inputs, "5")


def test_decorator_of_a_recorded_function_keeps_its_own_signature():
    def add(width, margin=3):
        return width + margin

    recorder = _recorder()
    recorded = recorder.wrap("tiles", add)

    @functools.wraps(recorded)
    def scale(double=False):
        value = recorded(2)
        return value * 2 if double else value

    assert recorder.wrap("tiles", scale)(True) == 10
    outer, inner = recorder.traces
    _assert_trace(outer, "tiles", "add", {"double": "True"}, "10")
    _assert_trace(inner, "tiles", "add", {"width": "2"}, "5")


def test_existing_profiler_survives_a_decorator_failure_and_retry(fixed_margin_add):
    fixed_margin, calls = fixed_margin_add
    saved = ValueError("empty blue")

    @functools.wraps(fixed_margin)
    def forward(**options):
        if options["margin"] < 0:
            raise saved
        return fixed_margin(**options)

    seen = []

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is forward.__code__:
            seen.append(frame.f_locals["options"]["margin"])

    recorder = _recorder()
    wrapped = recorder.wrap("tiles", forward)
    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        with pytest.raises(ValueError) as raised:
            wrapped(margin=-1)
        assert raised.value is saved
        assert sys.getprofile() is profile
        assert wrapped(margin=0) == 2
        assert sys.getprofile() is profile
    finally:
        sys.setprofile(previous)

    assert seen == [-1, 0]
    assert calls == [(2, 0)]
    failed, retried = recorder.traces
    local = {"width": "2", "margin": "1", "options": "{'margin': -1}"}
    _assert_trace(failed, "tiles", "add", local, "", saved)
    _assert_trace(retried, "tiles", "add", {"width": "2", "margin": "0"}, "2")
