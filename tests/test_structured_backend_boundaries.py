"""Structured request, schema and response boundaries for OpenAI and Codex."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from enum import Enum
from typing import Annotated, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model

from pact.backends.codex_code import prepare_codex_output_schema
from pact.backends.openai import OpenAIBackend, _prepare_strict_schema, _strip_nulls
from pact.budget import BudgetExceeded, BudgetTracker


class Entry(BaseModel):
    label: str = "untitled"
    note: str | None


class MappingResponse(BaseModel):
    fields: dict


class A(BaseModel):
    kind: Literal["a"]
    note: str = "untitled"


class B(BaseModel):
    kind: Literal["b"]
    note: str | None


class RecordingBudget(BudgetTracker):
    def __init__(self, reject=None):
        super().__init__()
        self.records = []
        self.reject = reject

    def record_tokens(self, input_tokens, output_tokens):
        self.records.append((input_tokens, output_tokens))
        return len(self.records) != self.reject


def _client(payloads, reject=None):
    budget = RecordingBudget(reject)
    client = MagicMock()
    responses = []
    for payload, (prompt, completion) in payloads:
        response = MagicMock()
        response.usage.prompt_tokens = prompt
        response.usage.completion_tokens = completion
        message = response.choices[0].message
        message.content = payload
        call = MagicMock()
        call.function.arguments = payload
        message.tool_calls = [call]
        responses.append(response)
    create = AsyncMock(side_effect=responses)
    client.chat.completions.create = create
    module = MagicMock()
    module.AsyncOpenAI.return_value = client
    with patch.dict("sys.modules", {"openai": module}):
        backend = OpenAIBackend(budget=budget, model="gpt-4-turbo", api_key="fake")
    return backend, create, budget


def _request(model, data, tokens=32768):
    backend, create, budget = _client([(json.dumps(data), (31, 7))])
    result, prompt, completion = asyncio.run(backend.assess(model, "Extract", "System", tokens))
    create.assert_awaited_once()
    assert (prompt, completion) == (31, 7)
    assert budget.records == [(31, 7)]
    request = create.await_args.kwargs
    assert request["max_tokens"] == min(tokens, 4096)
    return result, request


def _json_mode(request):
    assert request["response_format"] == {"type": "json_object"}
    assert "tools" not in request
    assert "tool_choice" not in request


def _strict(model, data, tokens=32768):
    result, request = _request(model, data, tokens)
    (tool,) = request["tools"]
    assert tool["type"] == "function"
    assert tool["function"]["strict"] is True
    assert tool["function"]["name"] == model.__name__
    assert request["tool_choice"] == {"type": "function", "function": {"name": model.__name__}}
    schema = tool["function"]["parameters"]
    assert _accepts(schema, data)
    return result, schema


def _accepts(schema, value, root=None):
    """Evaluate the JSON Schema constraints used here, including siblings of unions."""
    if root is None:
        root = schema
    if isinstance(schema, bool):
        return schema
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        if not _accepts(target, value, root):
            return False
    if "type" in schema:
        types = schema["type"]
        if isinstance(types, str):
            types = [types]
        matches = {
            "null": value is None,
            "string": isinstance(value, str),
            "number": type(value) in (int, float),
            "integer": type(value) is int or (type(value) is float and value.is_integer()),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
        }
        if not any(matches[t] for t in types):
            return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if "const" in schema and value != schema["const"]:
        return False
    if type(value) in (int, float) and "minimum" in schema and value < schema["minimum"]:
        return False
    if "not" in schema and _accepts(schema["not"], value, root):
        return False
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            count = sum(_accepts(branch, value, root) for branch in schema[key])
            if not count or (key == "oneOf" and count != 1):
                return False
            if key == "allOf" and count != len(schema[key]):
                return False
    if isinstance(value, dict):
        if not set(schema.get("required", [])) <= value.keys():
            return False
        properties = schema.get("properties", {})
        for key, item in value.items():
            sub = properties.get(key, schema.get("additionalProperties", True))
            if not _accepts(sub, item, root):
                return False
    if isinstance(value, list) and "items" in schema:
        return all(_accepts(schema["items"], item, root) for item in value)
    return True


def _twice(schema):
    prepared = deepcopy(schema)
    _prepare_strict_schema(prepared)
    assert prepared == schema
    assert _accepts(prepared, {"x": None})
    field = prepared["properties"]["x"]
    for key in ("anyOf", "oneOf"):
        if key in field:
            assert sum(_accepts(branch, None, prepared) for branch in field[key]) == 1


@pytest.mark.parametrize("tokens", [512, 32768])
def test_strict_nested_defaults_and_cap(tokens):
    class Envelope(BaseModel):
        entry: Entry

    result, _ = _strict(Envelope, {"entry": {"label": None, "note": None}}, tokens)
    assert result.model_dump() == {"entry": {"label": "untitled", "note": None}}


@pytest.mark.parametrize("tokens", [512, 32768])
@pytest.mark.parametrize("mapping", [dict, dict[str, str]])
@pytest.mark.parametrize("union, third", [
    (None, False), ("anyOf", False), ("oneOf", False), ("anyOf", True), ("oneOf", True),
])
def test_open_mapping(tokens, mapping, union, third):
    annotation = mapping
    if union:
        annotation = str | int | mapping if third else str | mapping
    model = create_model("Envelope", fields=(annotation, ...))
    schema = model.model_json_schema()
    field = schema["properties"]["fields"]
    if union == "oneOf":
        field["oneOf"] = field.pop("anyOf")
    data = {"fields": {"color": "blue"}}
    with patch.object(model, "model_json_schema", return_value=schema):
        result, request = _request(model, data, tokens)
    _json_mode(request)
    assert result.model_dump() == data


def test_closed_mapping_stays_strict():
    class Closed(BaseModel):
        model_config = ConfigDict(extra="forbid")
        color: str

    model = create_model("Envelope", fields=(Closed, ...))
    data = {"fields": {"color": "blue"}}
    result, schema = _strict(model, data)
    assert result.model_dump() == data
    assert not _accepts(schema, {"fields": {"color": "blue", "extra": 1}})


@pytest.mark.parametrize("payload", ['{"fields":{}}', "{"])
def test_first_response_over_budget(payload):
    backend, create, budget = _client([(payload, (31, 7))], reject=1)
    with pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(MappingResponse, "Extract", "System"))
    create.assert_awaited_once()
    assert budget.records == [(31, 7)]
    _json_mode(create.await_args.kwargs)


def test_retry_over_budget():
    backend, create, budget = _client([("{", (31, 7)), ('{"fields":{}}', (19, 3))], reject=2)
    with pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(MappingResponse, "Extract", "System"))
    assert budget.records == [(31, 7), (19, 3)]
    assert create.await_count == 2
    for call in create.await_args_list:
        _json_mode(call.kwargs)


class Item(BaseModel):
    value: int
    label: str = "untitled"


@pytest.mark.parametrize("caller", ["openai", "codex"])
@pytest.mark.parametrize("path", [
    ("$defs",), ("anyOf", "items"), ("oneOf", "items"),
    ("items", "anyOf"), ("items", "oneOf"), ("items", "items"),
])
def test_nested_strict_objects(caller, path):
    schema = {"type": "object", "required": ["x"]}
    field = Item.model_json_schema()
    annotation = Item

    def wrap(item):
        for step in reversed(path):
            if step == "items":
                item = [item]
        return {"x": item}

    for step in reversed(path):
        if step == "$defs":
            schema["$defs"] = {"Item": field}
            field = {"$ref": "#/$defs/Item"}
        elif step == "items":
            field = {"type": "array", "items": field}
            annotation = list[annotation]
        else:
            field = {step: [{"type": "string"}, field]}
            annotation = str | annotation
    schema["properties"] = {"x": field}
    model = create_model("Envelope", x=(annotation, ...))
    with patch.object(model, "model_json_schema", return_value=schema):
        if caller == "openai":
            _, output = _strict(model, wrap({"value": 1, "label": "given"}))
        else:
            output = prepare_codex_output_schema(model)
            assert output is not None

    assert _accepts(output, wrap({"value": 1, "label": None}))
    assert _accepts(output, wrap({"value": 0, "label": ""}))
    assert not _accepts(output, wrap({"value": None, "label": "given"}))
    assert not _accepts(output, wrap({"value": 1}))
    assert not _accepts(output, wrap({"label": "given"}))
    assert not _accepts(output, wrap({"value": 1, "label": "given", "extra": 2}))


@pytest.mark.parametrize("union, sibling", [("oneOf", True), ("anyOf", True), ("oneOf", False)])
@pytest.mark.parametrize("value", [None, "b"])
def test_default_with_restricted_alternatives(union, sibling, value):
    field = {union: [{"const": "a"}, {"const": "b"}], "default": "a"}
    if sibling:
        field["type"] = "string"
    model = create_model("Envelope", x=(Literal["a", "b"], "a"))
    schema = model.model_json_schema()
    schema["properties"]["x"] = field
    with patch.object(model, "model_json_schema", return_value=schema):
        result, output = _strict(model, {"x": value})
    assert result.x == ("a" if value is None else "b")
    for allowed in (None, "a", "b"):
        assert _accepts(output, {"x": allowed})
    assert not _accepts(output, {"x": "c"})
    assert not _accepts(output, {})
    _twice(output)


@pytest.mark.parametrize("constraint", [{"minimum": 0}, {"type": "integer"}])
def test_nested_one_of_null_matches(constraint):
    class Envelope(BaseModel):
        x: str | int | None = "a"

    schema = Envelope.model_json_schema()
    schema["properties"]["x"]["anyOf"] = [
        {"type": "string"},
        {"type": ["integer", "null"], "oneOf": [constraint, {"type": "null"}]},
    ]
    with patch.object(Envelope, "model_json_schema", return_value=schema):
        _, output = _strict(Envelope, {"x": "a"})
    _twice(output)
    assert _accepts(output, {"x": 0})
    assert _accepts(output, {"x": -1}) == ("minimum" not in constraint)
    assert not _accepts(output, {"x": 1.5})


class NullableColor(Enum):
    BLUE = "blue"
    EMPTY = None


class Color(Enum):
    BLUE = "blue"
    GREEN = "green"


@pytest.mark.parametrize("color", [NullableColor, Color])
@pytest.mark.parametrize("with_integer", [False, True])
def test_referenced_enum(color, with_integer):
    annotation = color | int if with_integer else color
    model = create_model("Envelope", x=(annotation, color.BLUE))
    _, output = _strict(model, {"x": "blue"})
    _twice(output)
    for member in color:
        assert _accepts(output, {"x": member.value})
    assert not _accepts(output, {"x": "orange"})
    assert _accepts(output, {"x": 1}) == with_integer


def test_negated_integer_in_outgoing_schema():
    class Envelope(BaseModel):
        x: str | float = Field(default="a", json_schema_extra={"not": {"type": "integer"}})

    _, output = _strict(Envelope, {"x": 1.5})
    _twice(output)
    assert not _accepts(output, {"x": 1.0})
    assert _accepts(output, {"x": 1.5})


def test_nullable_entries():
    class Envelope(BaseModel):
        x: list[Entry | None]

    data = {"x": [None, {"label": None, "note": None}, {"label": "given", "note": None}]}
    result, _ = _strict(Envelope, data)
    assert result.x == [None, Entry(note=None), Entry(label="given", note=None)]


def test_schema_free_cleanup_preserves_lists():
    data = {"empty": None, "obj": {"remove": None, "keep": 0}, "x": [None, {"note": None}]}
    _strip_nulls(data)
    assert data == {"obj": {"keep": 0}, "x": [None, {"note": None}]}


@pytest.mark.parametrize("union", [A | B, B | A])
@pytest.mark.parametrize("discriminated", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_variant_specific_defaults(union, discriminated, mixed):
    if discriminated:
        union = Annotated[union, Field(discriminator="kind")]
    model = create_model("Envelope", x=(list[union], ...))
    items = [{"kind": "b", "note": None}]
    expected = [B(kind="b", note=None)]
    if mixed:
        items.append({"kind": "a", "note": None})
        expected.append(A(kind="a"))
    result, _ = _strict(model, {"x": items})
    assert result.x == expected


def test_nullable_default_does_not_switch_variant():
    class Wrong(BaseModel):
        name: str
        detail: str = "borrowed"

    class Correct(BaseModel):
        name: str
        note: str | None = "untitled"

    class Envelope(BaseModel):
        x: list[Wrong | Correct]

    item = {"name": "k", "note": None}
    result, output = _strict(Envelope, {"x": [item]})
    alternatives = output["properties"]["x"]["items"]["anyOf"]
    assert [_accepts(branch, item, output) for branch in alternatives] == [False, True]
    assert result.x == [Correct(name="k", note=None)]


def test_disagreeing_defaults_preserve_explicit_null():
    class First(BaseModel):
        note: str | None = "first"

    class Second(BaseModel):
        note: str | None = "second"

    class Envelope(BaseModel):
        x: list[First | Second]

    data = {"x": [{"note": None}]}
    result, _ = _strict(Envelope, data)
    assert result.model_dump() == data
