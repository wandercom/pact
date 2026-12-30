"""Offline boundary tests for structured responses."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field

from pact.backends.openai import (
    OpenAIBackend,
    _is_strict_compatible,
    _make_nullable,
    _prepare_strict_schema,
    _strip_nulls,
)
from pact.budget import BudgetExceeded


class Item(BaseModel):
    value: int
    label: str = "untitled"


class Attributes(BaseModel):
    fields: dict[str, str]


class Variant(BaseModel):
    fields: str | dict[str, str]


class Choice(BaseModel):
    x: str = Field("a", json_schema_extra={"oneOf": [{"const": "a"}, {"const": "b"}]})


class RecordingBudget:
    def __init__(self, allowed=True):
        self.allowed = allowed
        self.records = []

    def record_tokens(self, in_tok, out_tok):
        self.records.append((in_tok, out_tok))
        return self.allowed


def _response(content, in_tok=31, out_tok=7):
    response = MagicMock()
    response.usage.prompt_tokens = in_tok
    response.usage.completion_tokens = out_tok
    message = MagicMock()
    message.content = content
    message.tool_calls = []
    response.choices = [MagicMock(message=message)]
    return response


def _backend(budget, *responses):
    # Bypass client construction so the optional SDK is never imported.
    backend = OpenAIBackend.__new__(OpenAIBackend)
    backend._model = "local"
    backend._MAX_OUTPUT_TOKENS = {"local": 4096}
    backend._budget = budget
    backend._client = MagicMock()
    backend._client.chat.completions.create = AsyncMock(side_effect=responses)
    return backend


class TestStructuredRequests:
    def _assess_choice(self, arguments, model=Choice):
        response = _response(None)
        call = MagicMock()
        call.function.arguments = arguments
        response.choices[0].message.tool_calls = [call]
        backend = _backend(RecordingBudget(), response)

        result = asyncio.run(backend.assess(model, "Extract", "System"))

        request = backend._client.chat.completions.create.await_args.kwargs
        schema = request["tools"][0]["function"]["parameters"]
        assert schema["required"] == ["x"]
        return result, schema["properties"]["x"]

    @pytest.mark.parametrize(
        "branch, needs_null",
        [
            ({}, True),
            ({"minimum": 0}, True),
            ({"type": "integer"}, False),
            ({"title": "Other"}, True),
            ({"title": "Other", "type": "integer"}, False),
            ({"description": "Other"}, True),
            ({"examples": [7]}, True),
            (True, True),
            (False, False),
        ],
    )
    def test_defaulted_nested_one_of_accepts_null_once(self, branch, needs_null):
        class NestedChoice(BaseModel):
            x: str | int = Field(
                "a",
                json_schema_extra={
                    "anyOf": [
                        {"type": "string"},
                        {"type": ["integer", "null"], "oneOf": [branch, {"type": "null"}]},
                    ],
                },
            )

        result, prop = self._assess_choice('{"x":null}', NestedChoice)

        assert result == (NestedChoice(x="a"), 31, 7)
        Draft202012Validator(prop).validate(None)
        expected = NestedChoice.model_json_schema()["properties"]["x"]
        expected.pop("default")
        # If both oneOf branches match null, the outer union needs its own null.
        if needs_null:
            expected["anyOf"].append({"type": "null"})
        assert prop == expected

    def test_strict_array_restores_only_defaulted_null_fields(self):
        class Entry(BaseModel):
            label: str = "untitled"
            note: str | None

        class Collection(BaseModel):
            x: list[Entry | None]

        result, _ = self._assess_choice(
            '{"x":[null,{"label":null,"note":null},{"label":"given","note":null}]}',
            Collection,
        )

        assert result == (
            Collection(x=[None, Entry(note=None), Entry(label="given", note=None)]),
            31,
            7,
        )

    def test_defaulted_choice_accepts_null(self):
        result, prop = self._assess_choice('{"x":null}')
        assert result == (Choice(x="a"), 31, 7)
        original = Choice.model_json_schema()["properties"]["x"]
        original.pop("default")
        assert prop == {"anyOf": [original, {"type": "null"}]}

    def test_defaulted_choice_preserves_explicit_value(self):
        result, _ = self._assess_choice('{"x":"b"}')
        assert result == (Choice(x="b"), 31, 7)

    @pytest.mark.parametrize("requested, expected", [(512, 512), (32768, 4096)])
    def test_strict_token_limit(self, requested, expected):
        response = _response(None)
        call = MagicMock()
        call.function.arguments = '{"value": 4, "label": null}'
        response.choices[0].message.tool_calls = [call]
        backend = _backend(RecordingBudget(), response)

        result = asyncio.run(backend.assess(Item, "Extract", "System", requested))

        assert result == (Item(value=4), 31, 7)
        request = backend._client.chat.completions.create.await_args.kwargs
        assert request["max_tokens"] == expected
        function = request["tools"][0]["function"]
        assert function["strict"] is True
        assert function["parameters"]["additionalProperties"] is False
        assert set(function["parameters"]["required"]) == {"value", "label"}

    @pytest.mark.parametrize("schema", [Attributes, Variant])
    @pytest.mark.parametrize("requested, expected", [(512, 512), (32768, 4096)])
    def test_free_form_fields_use_json_mode(self, schema, requested, expected):
        budget = RecordingBudget()
        backend = _backend(budget, _response('{"fields": {"color": "red"}}'))

        result = asyncio.run(backend.assess(schema, "Extract", "System", requested))

        assert result == (schema(fields={"color": "red"}), 31, 7)
        assert budget.records == [(31, 7)]
        request = backend._client.chat.completions.create.await_args.kwargs
        assert request["max_tokens"] == expected
        assert request["response_format"] == {"type": "json_object"}
        assert "tools" not in request
        assert "tool_choice" not in request

    def test_json_missing_usage_records_zero_tokens(self):
        budget = RecordingBudget()
        response = _response('{"fields": {}}')
        response.usage = None
        backend = _backend(budget, response)

        result = asyncio.run(backend.assess(Attributes, "Extract", "System"))

        assert result == (Attributes(fields={}), 0, 0)
        assert budget.records == [(0, 0)]

    @pytest.mark.parametrize("content", ["invalid JSON", '{"fields": 42}'])
    def test_json_retry_records_each_response(self, content):
        budget = RecordingBudget()
        backend = _backend(budget, _response(content), _response('{"fields": {}}', 19, 3))

        result = asyncio.run(backend.assess(Attributes, "Extract", "System"))

        assert result == (Attributes(fields={}), 19, 3)
        assert budget.records == [(31, 7), (19, 3)]

    @pytest.mark.parametrize("content", ['{"fields": {}}', "invalid JSON"])
    def test_json_budget_rejection_stops_immediately(self, content):
        budget = RecordingBudget(allowed=False)
        backend = _backend(budget, _response(content))

        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.assess(Attributes, "Extract", "System"))

        assert budget.records == [(31, 7)]
        create = backend._client.chat.completions.create
        create.assert_awaited_once()
        assert create.await_args.kwargs["response_format"] == {"type": "json_object"}


class TestStrictSchemaBoundaries:
    def test_free_form_object_is_incompatible(self):
        assert not _is_strict_compatible({"type": "object", "additionalProperties": True})
        assert not _is_strict_compatible({
            "type": "object",
            "additionalProperties": {"type": "string"},
        })

    @pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
    def test_free_form_variant_is_incompatible(self, keyword):
        variants = [{"type": "string"}, {"type": "object", "additionalProperties": False}]
        assert _is_strict_compatible({keyword: variants})
        variants.append({"type": "object", "additionalProperties": {"type": "integer"}})
        assert not _is_strict_compatible({keyword: variants})

    @pytest.mark.parametrize("location", ["$defs", "items", "anyOf", "oneOf"])
    def test_nested_objects_are_strict(self, location):
        child = Item.model_json_schema()
        schema = {"type": "object", "properties": {}}
        if location == "$defs":
            schema["$defs"] = {"Item": child}
            field = {"$ref": "#/$defs/Item"}
        elif location == "items":
            field = {"type": "array", "items": child}
        else:
            field = {location: [{"type": "string"}, child]}
        schema["properties"]["entry"] = field

        _prepare_strict_schema(schema)

        assert child["additionalProperties"] is False
        assert set(child["required"]) == {"value", "label"}
        assert child["properties"]["value"]["type"] == "integer"
        variants = child["properties"]["label"]["anyOf"]
        assert sorted(v["type"] for v in variants) == ["null", "string"]

    @pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
    def test_array_items_inside_union_are_strict(self, keyword):
        child = Item.model_json_schema()
        field = {keyword: [{"type": "string"}, {"type": "array", "items": child}]}
        schema = {"type": "object", "properties": {"entry": field}}

        _prepare_strict_schema(schema)

        assert child["additionalProperties"] is False
        assert set(child["required"]) == {"value", "label"}

    def test_defaulted_union_accepts_null_once(self):
        variants = [{"type": "string"}, {"type": "integer"}]
        prop = {"anyOf": variants.copy(), "default": 0}
        schema = {"type": "object", "properties": {"value": prop}}

        _prepare_strict_schema(schema)
        _prepare_strict_schema(schema)

        assert prop["anyOf"] == variants + [{"type": "null"}]
        _make_nullable(prop)
        assert prop["anyOf"] == variants + [{"type": "null"}]

    @pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
    def test_constrained_null_variant_does_not_make_union_nullable(self, keyword):
        variant = {"type": ["string", "null"], "enum": ["a", "b"]}
        prop = {keyword: [variant], "default": "a"}

        _make_nullable(prop)
        _make_nullable(prop)

        if keyword == "anyOf":
            assert prop == {"anyOf": [variant, {"type": "null"}]}
        else:
            assert prop == {"anyOf": [{"oneOf": [variant]}, {"type": "null"}]}

    def test_type_list_accepts_null_once(self):
        prop = {"type": ["string", "integer"]}
        _make_nullable(prop)
        _make_nullable(prop)
        assert prop["type"] == ["string", "integer", "null"]

    def test_strip_nulls_preserves_list_contents(self):
        data = {
            "missing": None,
            "nested": {"label": None, "inner": {"missing": None, "value": 0}},
            "items": [None, {"label": None}, False],
        }

        _strip_nulls(data)

        assert data == {
            "nested": {"inner": {"value": 0}},
            "items": [None, {"label": None}, False],
        }
