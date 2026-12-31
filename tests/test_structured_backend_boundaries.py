"""Request and response boundaries for structured completions."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from enum import Enum
from typing import Annotated, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, ConfigDict, Field

from pact.backends.codex_code import prepare_codex_output_schema
from pact.backends.openai import OpenAIBackend, _prepare_strict_schema, _strip_nulls
from pact.budget import BudgetExceeded


class Entry(BaseModel):
    label: str = "untitled"
    note: str | None


class OpenFields(BaseModel):
    fields: dict


class RecordingBudget:
    def __init__(self, reject=None):
        self.records = []
        self.reject = reject

    def record_tokens(self, in_tok, out_tok):
        self.records.append((in_tok, out_tok))
        return len(self.records) != self.reject


def _backend(responses, reject=None):
    backend = OpenAIBackend.__new__(OpenAIBackend)
    backend.set_model("gpt-4-turbo")
    budget = RecordingBudget(reject)
    backend._budget = budget
    backend._client = MagicMock()
    replies = []
    for content, prompt, completion in responses:
        response = MagicMock()
        response.usage.prompt_tokens = prompt
        response.usage.completion_tokens = completion
        message = MagicMock()
        message.content = content
        call = MagicMock()
        call.function.arguments = content
        message.tool_calls = [call]
        response.choices = [MagicMock(message=message)]
        replies.append(response)
    create = AsyncMock(side_effect=replies if reject else None, return_value=replies[0])
    backend._client.chat.completions.create = create
    return backend, create, budget


def _request(model, data, tokens=32768):
    backend, create, budget = _backend([(json.dumps(data), 31, 7)])
    result, prompt, completion = asyncio.run(
        backend.assess(model, "Extract", "System", max_tokens=tokens)
    )
    create.assert_awaited_once()
    assert budget.records == [(31, 7)]
    assert (prompt, completion) == (31, 7)
    return result, create.await_args.kwargs


def _strict(request):
    function = request["tools"][0]["function"]
    assert function["strict"] is True
    assert request["tool_choice"]["function"]["name"] == function["name"]
    return function["parameters"]


def _json_mode(request):
    assert "response_format" in request
    assert request["response_format"] == {"type": "json_object"}
    assert "tools" not in request
    assert "tool_choice" not in request


def _accepts(schema, value, root=None):
    """Evaluate the JSON Schema subset used below, including sibling constraints."""
    if root is None:
        root = schema
    if "$ref" in schema:
        target = root
        for key in schema["$ref"].split("/")[1:]:
            key = key.replace("~1", "/").replace("~0", "~")
            target = target[int(key)] if isinstance(target, list) else target[key]
        if not _accepts(target, value, root):
            return False
    if "not" in schema and _accepts(schema["not"], value, root):
        return False
    if "type" in schema:
        types = schema["type"]
        kinds = types if isinstance(types, list) else [types]
        kind = {
            float: "number", bool: "boolean",
            str: "string", int: "integer", type(None): "null",
            dict: "object", list: "array",
        }[type(value)]
        if type(value) in (int, float):
            if "number" in kinds:
                kind = "number"
            elif value == int(value):
                kind = "integer"
        if kind not in kinds:
            return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if "const" in schema and value != schema["const"]:
        return False
    if type(value) in (int, float) and "minimum" in schema and value < schema["minimum"]:
        return False
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if not set(schema.get("required", ())).issubset(value):
            return False
        if schema.get("additionalProperties") is False and value.keys() - props.keys():
            return False
        if not all(_accepts(props[k], value[k], root) for k in value.keys() & props.keys()):
            return False
    if isinstance(value, list) and "items" in schema:
        if not all(_accepts(schema["items"], item, root) for item in value):
            return False
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            matches = sum(_accepts(branch, value, root) for branch in schema[key])
            if matches == 0 or (key == "oneOf" and matches != 1):
                return False
            if key == "allOf" and matches != len(schema[key]):
                return False
    return True


@pytest.mark.parametrize("tokens, sent", [(512, 512), (32768, 4096)])
def test_strict_token_cap_and_required_null(tokens, sent):
    class Response(BaseModel):
        entry: Entry

    data = {"entry": {"label": None, "note": None}}
    result, request = _request(Response, data, tokens)
    assert request["max_tokens"] == sent
    assert _accepts(_strict(request), data)
    assert result.model_dump() == {"entry": {"label": "untitled", "note": None}}


@pytest.mark.parametrize("tokens, sent", [(512, 512), (32768, 4096)])
@pytest.mark.parametrize("mapping", [dict, dict[str, str]])
@pytest.mark.parametrize("union, position", [
    (None, 0), ("anyOf", 1), ("oneOf", 1), ("anyOf", 2), ("oneOf", 2),
])
def test_open_fields_use_json_mode(tokens, sent, mapping, union, position):
    field_type = [mapping, str | mapping, str | int | mapping][position]

    class Response(BaseModel):
        fields: field_type

    schema = Response.model_json_schema()
    props = schema["properties"]
    if union == "oneOf":
        props["fields"]["oneOf"] = props["fields"].pop("anyOf")
    data = {"fields": {"color": "blue"}}
    with patch.object(Response, "model_json_schema", side_effect=lambda: deepcopy(schema)):
        result, request = _request(Response, data, tokens)
        _json_mode(request)
        assert prepare_codex_output_schema(Response) is None
    assert request["max_tokens"] == sent
    assert result.model_dump() == data


def test_closed_fields_remain_strict():
    class Colors(BaseModel):
        model_config = ConfigDict(extra="forbid")
        color: str

    class Response(BaseModel):
        fields: Colors

    data = {"fields": {"color": "blue"}}
    result, request = _request(Response, data)
    assert _accepts(_strict(request), data)
    assert result.model_dump() == data


@pytest.mark.parametrize("content", ['{"fields":{}}', "{"])
def test_json_budget_rejects_before_parse(content):
    backend, create, budget = _backend([(content, 31, 7)], reject=1)
    with patch("pact.backends.openai.json", wraps=json) as parser:
        with pytest.raises(BudgetExceeded):
            asyncio.run(backend.assess(OpenFields, "Extract", "System"))
        parser.loads.assert_not_called()
    create.assert_awaited_once()
    _json_mode(create.await_args.kwargs)
    assert budget.records == [(31, 7)]


def test_json_budget_rejects_retry():
    backend, create, budget = _backend([("{", 31, 7), ('{"fields":{}}', 19, 3)], reject=2)
    with pytest.raises(BudgetExceeded):
        asyncio.run(backend.assess(OpenFields, "Extract", "System"))
    assert create.await_count == 2
    for call in create.await_args_list:
        _json_mode(call.kwargs)
    assert budget.records == [(31, 7), (19, 3)]


def _array(items):
    return {"type": "array", "items": items}


@pytest.mark.parametrize("builder", ["openai", "codex"])
@pytest.mark.parametrize("location", [
    "$defs", "array-array", "array-anyOf", "array-oneOf", "anyOf-array", "oneOf-array",
])
def test_nested_strict_objects(builder, location):
    class Item(BaseModel):
        value: int
        label: str = "untitled"

    field_type = Item
    item = Item.model_json_schema()
    schema = {"type": "object", "properties": {}}
    field = item
    record = {"value": 1, "label": "given"}
    value = record
    if location == "$defs":
        schema["$defs"] = {"Item": item}
        field = {"$ref": "#/$defs/Item"}
    else:
        for layer in reversed(location.split("-")):
            if layer == "array":
                field_type = list[field_type]
                field = _array(field)
                value = [value]
            else:
                field_type = str | field_type
                field = {layer: [{"type": "string"}, field]}

    class Response(BaseModel):
        x: field_type

    schema["properties"]["x"] = field
    data = {"x": value}
    with patch.object(Response, "model_json_schema", side_effect=lambda: deepcopy(schema)):
        if builder == "codex":
            prepared = prepare_codex_output_schema(Response)
        else:
            result, request = _request(Response, data)
            assert result.model_dump() == data
            prepared = _strict(request)
    assert prepared is not None
    assert _accepts(prepared, data)
    record["label"] = None
    assert _accepts(prepared, data)
    record["value"] = None
    assert not _accepts(prepared, data)
    record["value"] = 1
    record["extra"] = 2
    assert not _accepts(prepared, data)
    del record["extra"]
    del record["label"]
    assert not _accepts(prepared, data)
    record["label"] = "given"
    assert _accepts(prepared, data)
    del record["value"]
    assert not _accepts(prepared, data)


def _field_request(field, value, definitions=None):
    class Response(BaseModel):
        x: str | int = field["default"]

    schema = {"type": "object", "properties": {"x": field}}
    if definitions:
        schema["$defs"] = definitions
    with patch.object(Response, "model_json_schema", side_effect=lambda: deepcopy(schema)):
        result, request = _request(Response, {"x": value})
    assert result.x == (field["default"] if value is None else value)
    prepared = _strict(request)
    again = deepcopy(prepared)
    _prepare_strict_schema(again)
    assert again == prepared
    return prepared


@pytest.mark.parametrize("union, sibling", [("anyOf", True), ("oneOf", True), ("oneOf", False)])
@pytest.mark.parametrize("value", [None, "b"])
def test_default_with_restricted_alternatives(union, sibling, value):
    field = {"default": "a", union: [{"const": "a"}, {"const": "b"}]}
    if sibling:
        field["type"] = "string"
    schema = _field_request(field, value)
    for x in (None, "a", "b"):
        assert _accepts(schema, {"x": x})
    assert not _accepts(schema, {"x": "c"})
    assert not _accepts(schema, {})


def _assert_single_null(schema):
    assert _accepts(schema, {"x": None})
    field = schema["properties"]["x"]
    branches = field.get("anyOf", field.get("oneOf", [field]))
    assert sum(_accepts(branch, None, schema) for branch in branches) == 1


@pytest.mark.parametrize("constraint", [{"minimum": 0}, {"type": "integer"}])
def test_null_matching_in_nested_one_of(constraint):
    field = {
        "default": "a",
        "anyOf": [
            {"type": "string"},
            {"type": ["integer", "null"], "oneOf": [constraint, {"type": "null"}]},
        ],
    }
    schema = _field_request(field, None)
    _assert_single_null(schema)
    assert _accepts(schema, {"x": "a"})
    assert _accepts(schema, {"x": 0})
    assert _accepts(schema, {"x": -1}) == ("minimum" not in constraint)


@pytest.mark.parametrize("colors", [["blue", None], ["blue", "green"]])
@pytest.mark.parametrize("union", [False, True])
def test_referenced_enum_null_paths(colors, union):
    ref = {"$ref": "#/$defs/Color"}
    field = {"anyOf": [ref, {"type": "integer"}]} if union else ref
    field["default"] = "blue"
    schema = _field_request(field, None, {"Color": {"enum": colors}})
    _assert_single_null(schema)
    for color in colors:
        assert _accepts(schema, {"x": color})
    assert not _accepts(schema, {"x": "orange"})
    assert _accepts(schema, {"x": 1}) == union


def test_nullable_list_entries():
    class Response(BaseModel):
        x: list[Entry | None]

    data = {"x": [None, {"label": None, "note": None}, {"label": "given", "note": None}]}
    result, request = _request(Response, data)
    assert _accepts(_strict(request), data)
    assert result.model_dump() == {
        "x": [None, {"label": "untitled", "note": None}, {"label": "given", "note": None}],
    }


def test_schema_free_cleanup_leaves_lists_intact():
    data = {"a": None, "b": {"c": None, "d": 1}, "x": [None, {"note": None}]}
    _strip_nulls(data)
    assert data == {"b": {"d": 1}, "x": [None, {"note": None}]}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("discriminated", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_list_defaults_belong_to_selected_variant(reverse, discriminated, mixed):
    class A(BaseModel):
        kind: Literal["a"]
        note: str = "untitled"

    class B(BaseModel):
        kind: Literal["b"]
        note: str | None

    variant = B | A if reverse else A | B
    if discriminated:
        variant = Annotated[variant, Field(discriminator="kind")]

    class Response(BaseModel):
        x: list[variant]

    data = {"x": [{"kind": "b", "note": None}]}
    expected = deepcopy(data)
    if mixed:
        data["x"].append({"kind": "a", "note": None})
        expected["x"].append({"kind": "a", "note": "untitled"})
    result, request = _request(Response, data)
    assert _accepts(_strict(request), data)
    assert result.model_dump() == expected


def test_strict_keys_exclude_shorter_variant():
    class Short(BaseModel):
        note: str | None

    class Full(BaseModel):
        note: str = "untitled"
        detail: str

    class Response(BaseModel):
        x: Short | Full

    data = {"x": {"note": None, "detail": "keep"}}
    result, request = _request(Response, data)
    assert _accepts(_strict(request), data)
    assert isinstance(result.x, Full)
    assert result.x.model_dump() == {"note": "untitled", "detail": "keep"}


@pytest.mark.parametrize("reverse", [False, True])
def test_nullable_default_preserves_variant_key(reverse):
    class Wrong(BaseModel):
        name: str
        detail: str = "borrowed"

    class Correct(BaseModel):
        name: str
        note: str | None = None

    variant = Correct | Wrong if reverse else Wrong | Correct

    class Envelope(BaseModel):
        x: list[variant]

    data = {"x": [{"name": "k", "note": None}]}
    result, request = _request(Envelope, data)
    schema = _strict(request)
    assert _accepts(schema, data)
    assert not _accepts(schema["$defs"]["Wrong"], data["x"][0], schema)
    assert _accepts(schema["$defs"]["Correct"], data["x"][0], schema)
    assert isinstance(result.x[0], Correct)
    assert result.model_dump() == data


def test_conflicting_defaults_preserve_valid_null():
    class First(BaseModel):
        note: str = "first"

    class Second(BaseModel):
        note: str | None = "second"

    class Response(BaseModel):
        x: First | Second

    data = {"x": {"note": None}}
    result, request = _request(Response, data)
    assert _accepts(_strict(request), data)
    assert isinstance(result.x, Second)
    assert result.model_dump() == data


def test_nullable_enum_union_uses_supported_keywords():
    class Color(Enum):
        BLUE = "blue"
        EMPTY = None

    class Response(BaseModel):
        x: Color | None = Color.BLUE

    result, request = _request(Response, {"x": None})
    assert result.x is Color.BLUE
    schema = _strict(request)
    _assert_single_null(schema)
    assert _accepts(schema, {"x": "blue"})
    assert not _accepts(schema, {"x": "orange"})
    assert '"allOf"' not in json.dumps(schema)
    assert '"not"' not in json.dumps(schema)


def test_integer_wire_value_with_default():
    class Response(BaseModel):
        count: int
        label: str = "untitled"

    data = {"count": 1.0, "label": None}
    result, request = _request(Response, data)
    schema = _strict(request)
    assert _accepts(schema, data)
    assert not _accepts(schema, dict(data, count=1.5))
    assert result.model_dump() == {"count": 1, "label": "untitled"}


def test_validator_checks_negated_integer():
    schema = {"not": {"type": "integer"}}
    assert not _accepts(schema, 1.0)
    assert _accepts(schema, 1.5)


def test_all_default_factory():
    class Response(BaseModel):
        label: str | None = Field(default_factory=lambda: "generated")
        count: int = Field(default_factory=lambda: 4)

    data = {"label": None, "count": None}
    result, request = _request(Response, data)
    assert _accepts(_strict(request), data)
    assert result.model_dump() == {"label": "generated", "count": 4}


def test_reference_into_union_array():
    class Response(BaseModel):
        x: str | int
        y: str = "a"

    schema = Response.model_json_schema()
    schema["properties"]["y"] = {"$ref": "#/properties/x/anyOf/0", "default": "a"}
    data = {"x": 2, "y": None}
    with patch.object(Response, "model_json_schema", return_value=schema):
        result, request = _request(Response, data)
    prepared = _strict(request)
    assert _accepts(prepared, data)
    assert _accepts(prepared, dict(data, y="b"))
    assert not _accepts(prepared, dict(data, y=2))
    assert result.y == "a"


@pytest.mark.parametrize("required", [["y"], ["x", "y"]])
@pytest.mark.parametrize("builder", ["openai", "codex"])
def test_reference_into_defaulted_one_of(required, builder):
    class Response(BaseModel):
        x: Literal["a", "b"] = "a"
        y: Literal["a"]

    schema = {
        "type": "object",
        "required": required,
        "properties": {
            "x": {"default": "a", "oneOf": [{"const": "a"}, {"const": "b"}]},
            "y": {"$ref": "#/properties/x/oneOf/0"},
        },
    }
    if "x" in required:
        del schema["properties"]["x"]["default"]
    data = {"x": "b", "y": "a"}
    with patch.object(Response, "model_json_schema", side_effect=lambda: deepcopy(schema)):
        if builder == "codex":
            prepared = prepare_codex_output_schema(Response)
        else:
            result, request = _request(Response, data)
            assert result.model_dump() == data
            prepared = _strict(request)
    assert prepared is not None
    assert _accepts(prepared, data)
    assert not _accepts(prepared, dict(data, y="b"))
    assert _accepts(prepared, dict(data, x=None)) == ("x" not in required)
    again = deepcopy(prepared)
    _prepare_strict_schema(again)
    assert again == prepared
