"""Tests for child calls observed during a single parent test."""

from __future__ import annotations

import asyncio
import importlib
import inspect

import pytest

from pact.schemas import IOTrace


def _make_recorder():
    # The module and IOTrace are specified, but the recorder's public names aren't.
    module = importlib.import_module("pact.child_trace")
    (recorder,) = [
        cls for name, cls in inspect.getmembers(module, inspect.isclass)
        if not name.startswith("_") and cls.__module__ == module.__name__
    ]
    return recorder()


def _wrap(recorder, component_id, child):
    (wrap,) = [
        method for name, method in inspect.getmembers(recorder, inspect.ismethod)
        if not name.startswith("_") and len(inspect.signature(method).parameters) >= 2
    ]
    params = inspect.signature(wrap).parameters.values()
    if sum(p.default is p.empty for p in params) == 3:
        return wrap(component_id, child.__name__, child)
    return wrap(component_id, child)


def _traces(recorder):
    public = [value for name, value in inspect.getmembers(recorder) if not name.startswith("_")]
    sequences = [value for value in public if isinstance(value, (list, tuple))]
    if sequences:
        (traces,) = sequences
        return traces
    (read,) = [
        method for method in public
        if inspect.ismethod(method) and not inspect.signature(method).parameters
    ]
    return read()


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

        recorder = _make_recorder()
        wrapped = _wrap(recorder, "tiles", add)
        assert wrapped(2, margin=3) == 5
        assert calls == [(2, 3)]

        (trace,) = _traces(recorder)
        _check_trace(trace, "tiles", "add", {"width": "2", "margin": "3"}, "5")

    def test_records_error_and_reraises_same_exception(self):
        error = ValueError("empty blue")

        def take(bin):
            assert bin == "blue"
            raise error

        recorder = _make_recorder()
        wrapped = _wrap(recorder, "bins", take)
        with pytest.raises(ValueError, match="^empty blue$") as caught:
            wrapped(bin="blue")
        assert caught.value is error

        (trace,) = _traces(recorder)
        _check_trace(trace, "bins", "take", {"bin": "blue"}, "", error)

    def test_records_completed_async_result(self):
        async def name(shade):
            await asyncio.sleep(0)
            return {7: "indigo"}[shade]

        recorder = _make_recorder()
        wrapped = _wrap(recorder, "tint", name)
        assert asyncio.run(wrapped(7)) == "indigo"

        (trace,) = _traces(recorder)
        _check_trace(trace, "tint", "name", {"shade": "7"}, "indigo")

    def test_records_error_raised_during_await(self):
        error = ValueError("empty blue")

        async def take(bin):
            await asyncio.sleep(0)
            assert bin == "blue"
            raise error

        recorder = _make_recorder()
        wrapped = _wrap(recorder, "bins", take)
        pending = wrapped("blue")
        with pytest.raises(ValueError, match="^empty blue$") as caught:
            asyncio.run(pending)
        assert caught.value is error

        (trace,) = _traces(recorder)
        _check_trace(trace, "bins", "take", {"bin": "blue"}, "", error)

    def test_records_only_called_functions_in_call_order(self):
        def double(value):
            return value * 2

        def label(value):
            return str(value)

        recorder = _make_recorder()
        wrapped = _wrap(recorder, "scale", double)
        assert callable(_wrap(recorder, "scale", label))
        assert not _traces(recorder)

        assert wrapped(3) == 6
        assert wrapped(5) == 10
        first, second = _traces(recorder)
        _check_trace(first, "scale", "double", {"value": "3"}, "6")
        _check_trace(second, "scale", "double", {"value": "5"}, "10")

    def test_snapshots_inputs_before_mutation(self):
        def glaze(colors):
            colors.append("blue")
            return colors

        recorder = _make_recorder()
        wrapped = _wrap(recorder, "tiles", glaze)
        colors = []
        assert wrapped(colors) is colors
        assert colors == ["blue"]

        (trace,) = _traces(recorder)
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

        recorder = _make_recorder()
        wrapped = _wrap(recorder, "tiles", glaze)
        colors = []
        assert asyncio.run(wrapped(colors)) == 1
        assert colors == ["blue"]

        (trace,) = _traces(recorder)
        _check_trace(trace, "tiles", "glaze", {"colors": "[]"}, "1")

    def test_parent_tests_have_independent_recorders(self):
        def glaze(coats):
            return coats + 1

        first = _make_recorder()
        assert _wrap(first, "tiles", glaze)(1) == 2
        (original,) = _traces(first)
        _check_trace(original, "tiles", "glaze", {"coats": "1"}, "2")

        second = _make_recorder()
        assert not _traces(second)
        assert _wrap(second, "tiles", glaze)(4) == 5
        (other,) = _traces(second)
        _check_trace(other, "tiles", "glaze", {"coats": "4"}, "5")

        (stored,) = _traces(first)
        _check_trace(stored, "tiles", "glaze", {"coats": "1"}, "2")
