"""Tests for child calls observed during a single parent test."""

from __future__ import annotations

import asyncio
import inspect
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial, update_wrapper, wraps
from unittest.mock import MagicMock

import pytest

from pact.child_trace import ChildTraceRecorder
from pact.schemas import IOTrace


def _check_trace(trace, component_id, function, inputs, output, error=None):
    assert isinstance(trace, IOTrace)
    assert trace.component_id == component_id
    assert trace.function == function
    assert trace.inputs == inputs
    assert trace.output == output
    if error is None:
        assert trace.error == ""
    else:
        assert str(error) in trace.error


class TestChildTrace:
    def test_records_positional_and_keyword_inputs_by_name(self):
        calls = []

        def add(width, margin):
            calls.append((width, margin))
            return width + margin

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tiles", add)
        assert wrapped(2, margin=3) == 5
        assert calls == [(2, 3)]

        (trace,) = recorder.traces
        _check_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")

    def test_records_error_and_reraises_same_exception(self):
        error = ValueError("empty blue")

        def take(bin):
            assert bin == "blue"
            raise error

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("bins", take)
        with pytest.raises(ValueError, match="^empty blue$") as caught:
            wrapped(bin="blue")
        assert caught.value is error

        (trace,) = recorder.traces
        _check_trace(trace, "bins", "take", {"bin": "blue"}, "", error)

    def test_records_completed_async_result(self):
        async def name(shade):
            await asyncio.sleep(0)
            return {7: "indigo"}[shade]

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tint", name)
        assert asyncio.run(wrapped(7)) == "indigo"

        (trace,) = recorder.traces
        _check_trace(trace, "tint", "name", {"shade": "7"}, "indigo")

    def test_records_error_raised_during_await(self):
        error = ValueError("empty blue")

        async def take(bin):
            await asyncio.sleep(0)
            assert bin == "blue"
            raise error

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("bins", take)
        pending = wrapped("blue")
        with pytest.raises(ValueError, match="^empty blue$") as caught:
            asyncio.run(pending)
        assert caught.value is error

        (trace,) = recorder.traces
        _check_trace(trace, "bins", "take", {"bin": "blue"}, "", error)

    def test_records_only_called_functions_in_call_order(self):
        def double(value):
            return value * 2

        def label(value):
            return str(value)

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("scale", double)
        assert callable(recorder.wrap("scale", label))
        assert not recorder.traces

        assert wrapped(3) == 6
        assert wrapped(5) == 10
        first, second = recorder.traces
        _check_trace(first, "scale", "double", {"value": "3"}, "6")
        _check_trace(second, "scale", "double", {"value": "5"}, "10")

    def test_snapshots_inputs_before_mutation(self):
        def glaze(colors):
            colors.append("blue")
            return colors

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tiles", glaze)
        colors = []
        assert wrapped(colors) is colors
        assert colors == ["blue"]

        (trace,) = recorder.traces
        assert isinstance(trace, IOTrace)
        assert trace.component_id == "tiles"
        assert trace.function == "glaze"
        assert trace.inputs == {"colors": "[]"}
        assert "blue" in trace.output
        assert trace.error == ""

    def test_snapshots_async_inputs_before_mutation(self):
        async def glaze(colors):
            await asyncio.sleep(0)
            colors.append("blue")
            return len(colors)

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tiles", glaze)
        colors = []
        assert asyncio.run(wrapped(colors)) == 1
        assert colors == ["blue"]

        (trace,) = recorder.traces
        _check_trace(trace, "tiles", "glaze", {"colors": "[]"}, "1")

    def test_parent_tests_have_independent_recorders(self):
        def glaze(coats):
            return coats + 1

        first = ChildTraceRecorder()
        assert first.wrap("tiles", glaze)(1) == 2
        (original,) = first.traces
        _check_trace(original, "tiles", "glaze", {"coats": "1"}, "2")

        second = ChildTraceRecorder()
        assert not second.traces
        assert second.wrap("tiles", glaze)(4) == 5
        (other,) = second.traces
        _check_trace(other, "tiles", "glaze", {"coats": "4"}, "5")

        (stored,) = first.traces
        _check_trace(stored, "tiles", "glaze", {"coats": "1"}, "2")


class TestChildTraceBoundaries:
    def test_mock_input_and_result_keep_their_call_history(self):
        def echo(color):
            return color

        recorder = ChildTraceRecorder()
        color = MagicMock()
        assert recorder.wrap("tiles", echo)(color) is color
        assert color.mock_calls == []
        (trace,) = recorder.traces
        assert trace.inputs["color"] == trace.output
        assert trace.output

    def test_snapshots_never_invoke_custom_formatting(self):
        class ColorName(str):
            def __format__(self, spec):
                raise ValueError("unexpected name formatting")

        class Color:
            def __str__(self):
                raise asyncio.CancelledError("unexpected formatting")

            __repr__ = __str__

        Color.__name__ = ColorName("Color")

        def first(colors):
            return colors[0]

        recorder = ChildTraceRecorder()
        color = Color()
        assert recorder.wrap("tiles", first)([color]) is color
        (trace,) = recorder.traces
        assert "Color" in trace.inputs["colors"]
        assert "Color" in trace.output
        assert trace.error == ""

    def test_error_formatting_cannot_replace_the_child_exception(self):
        class Empty(ValueError):
            def __str__(self):
                raise asyncio.CancelledError("unexpected formatting")

        error = Empty("empty blue")

        def take():
            raise error

        recorder = ChildTraceRecorder()
        with pytest.raises(Empty) as caught:
            recorder.wrap("bins", take)()
        assert caught.value is error
        (trace,) = recorder.traces
        assert "empty blue" in trace.error
        assert trace.output == ""

    @pytest.mark.parametrize("marked", [False, True])
    def test_sync_echo_preserves_shared_coroutine(self, marked):
        def echo(job):
            return job

        if marked:
            inspect.markcoroutinefunction(echo)
        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tint", echo)
        assert inspect.iscoroutinefunction(wrapped) is marked

        async def collect():
            job = asyncio.sleep(0, result="indigo")
            first = wrapped(job)
            second = wrapped(job)
            results = await asyncio.gather(first, second, return_exceptions=True)
            assert results == ["indigo", "indigo"]
            assert first is second is job

        asyncio.run(collect())
        first, second = recorder.traces
        for trace in (first, second):
            _check_trace(trace, "tint", "echo", {"job": "<coroutine>"}, "<coroutine>")

    def test_async_child_records_completed_job(self):
        async def resolve(job):
            return await job

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tint", resolve)
        job = asyncio.sleep(0, result="indigo")
        assert asyncio.run(wrapped(job)) == "indigo"
        (trace,) = recorder.traces
        _check_trace(trace, "tint", "resolve", {"job": "<coroutine>"}, "indigo")

    def test_cached_coroutine_keeps_its_identity(self):
        @cache
        async def name(shade):
            return {7: "indigo"}[shade]

        recorder = ChildTraceRecorder()
        job = name(7)
        result = recorder.wrap("tint", name)(7)
        assert asyncio.run(result) == "indigo"
        assert result is job
        (trace,) = recorder.traces
        _check_trace(trace, "tint", "name", {"shade": "7"}, "<coroutine>")

    def test_sync_return_does_not_reread_consumed_callable(self):
        error = ValueError("empty queue")

        def echo(job):
            return job

        class Queue:
            def __init__(self):
                self.pending = [echo]

            @property
            def __wrapped__(self):
                return self.pending[0]

            def __call__(self, job):
                if not self.pending:
                    raise error
                return self.pending.pop()(job)

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tint", Queue())
        job = asyncio.sleep(0, result="indigo")
        try:
            assert wrapped(job) is job
        finally:
            job.close()
        (trace,) = recorder.traces
        _check_trace(trace, "tint", "Queue", {"job": "<coroutine>"}, "<coroutine>")

        with pytest.raises(ValueError) as caught:
            wrapped(job)
        assert caught.value is error
        assert recorder.traces[1].output == ""
        assert "empty queue" in recorder.traces[1].error

    def test_forwarder_can_return_an_existing_job_or_start_a_new_one(self):
        async def name(job=None):
            return "indigo"

        @wraps(name)
        def forward(job=None):
            return name() if job is None else job

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tint", forward)
        job = asyncio.sleep(0, result="blue")
        result = wrapped(job=job)
        assert asyncio.run(result) == "blue"
        assert result is job
        assert asyncio.run(wrapped()) == "indigo"
        first, second = recorder.traces
        _check_trace(first, "tint", "name", {"job": "<coroutine>"}, "<coroutine>")
        _check_trace(second, "tint", "name", {"job": "None"}, "indigo")

    def test_class_method_forwarder_records_completed_output(self):
        async def name(cls, shade):
            return {7: "indigo"}[shade]

        class Tint:
            @classmethod
            @wraps(name)
            def __call__(cls, shade):
                return name(cls, shade)

        recorder = ChildTraceRecorder()
        assert asyncio.run(recorder.wrap("tint", Tint())(7)) == "indigo"
        (trace,) = recorder.traces
        _check_trace(trace, "tint", "Tint", {"shade": "7"}, "indigo")

    def test_decorator_forwards_async_child_through_partial(self):
        async def name(shade):
            return {7: "indigo"}[shade]

        @wraps(name)
        def forward(shade):
            return name(shade)

        fixed = partial(forward, shade=7)

        @wraps(fixed)
        def lookup():
            return fixed()

        recorder = ChildTraceRecorder()
        assert asyncio.run(recorder.wrap("tint", lookup)()) == "indigo"
        (trace,) = recorder.traces
        _check_trace(trace, "tint", "lookup", {"shade": "7"}, "indigo")

    def test_sync_decorator_forwards_async_result_and_error(self):
        error = ValueError("unknown shade")

        async def name(shade):
            await asyncio.sleep(0)
            if shade != 7:
                raise error
            return "indigo"

        @wraps(name)
        def forward(*args, **kwargs):
            return name(*args, **kwargs)

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tint", forward)
        assert asyncio.run(wrapped(7)) == "indigo"
        with pytest.raises(ValueError) as caught:
            asyncio.run(wrapped(shade=8))
        assert caught.value is error
        first, second = recorder.traces
        _check_trace(first, "tint", "name", {"shade": "7"}, "indigo")
        _check_trace(second, "tint", "name", {"shade": "8"}, "", error)

    def test_invalid_async_call_raises_before_await(self):
        async def name(shade):
            return shade

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tint", name)
        with pytest.raises(TypeError) as original:
            name()
        with pytest.raises(TypeError) as caught:
            wrapped()
        assert str(caught.value) == str(original.value)
        (trace,) = recorder.traces
        _check_trace(trace, "tint", "name", {}, "", caught.value)

    def test_reserves_call_order_before_signature_lookup(self):
        def double(value):
            return value * 2

        recorder = ChildTraceRecorder()
        wrapped_double = recorder.wrap("scale", double)

        class Add:
            @property
            def __signature__(self):
                # Complete a second call while the first is still binding inputs.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(wrapped_double, 3).result()
                return inspect.signature(self.__call__)

            def __call__(self, width, margin):
                return width + margin

        assert recorder.wrap("tiles", Add())(2, 3) == 5
        first, second = recorder.traces
        _check_trace(first, "tiles", "Add", {"width": "2", "margin": "3"}, "5")
        _check_trace(second, "scale", "double", {"value": "3"}, "6")

    def test_partial_records_frozen_and_overridden_arguments(self):
        def add(width, margin, *, border):
            return width + margin + border

        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tiles", partial(add, 2, border=1))
        assert wrapped(3) == 6
        assert wrapped(3, border=4) == 9
        first, second = recorder.traces
        _check_trace(
            first, "tiles", "add", {"width": "2", "margin": "3", "border": "1"}, "6",
        )
        _check_trace(
            second, "tiles", "add", {"width": "2", "margin": "3", "border": "4"}, "9",
        )

    def test_nested_async_partial_records_in_call_order_when_awaited_in_reverse(self):
        async def add(width, margin, border):
            return width + margin + border

        # Preserving the first partial's metadata can prevent automatic flattening.
        narrow = update_wrapper(partial(add, 2), add)
        recorder = ChildTraceRecorder()
        wrapped = recorder.wrap("tiles", partial(narrow, 3))
        assert inspect.iscoroutinefunction(wrapped)
        earlier = wrapped(1)
        later = wrapped(4)
        assert asyncio.run(later) == 9
        assert asyncio.run(earlier) == 6
        first, second = recorder.traces
        _check_trace(
            first, "tiles", "add", {"width": "2", "margin": "3", "border": "1"}, "6",
        )
        _check_trace(
            second, "tiles", "add", {"width": "2", "margin": "3", "border": "4"}, "9",
        )
