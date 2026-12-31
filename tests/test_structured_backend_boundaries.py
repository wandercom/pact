"""Structured request, schema and response boundaries for OpenAI and Codex."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import unquote

import pytest
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    create_model,
    field_validator,
    model_validator,
)

from pact.backends.codex_code import CodexCodeBackend, prepare_codex_output_schema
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
        pointer = unquote(schema["$ref"].removeprefix("#"))
        for part in pointer.split("/")[1:]:
            key = part.replace("~1", "/").replace("~0", "~")
            target = target[int(key)] if isinstance(target, list) else target[key]
        if not _accepts(target, value, root):
            return False
    if "type" in schema:
        types = schema["type"]
        if isinstance(types, str):
            types = [types]
        matches = {
            "null": value is None,
            "string": isinstance(value, str),
            "boolean": type(value) is bool,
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
    if type(value) in (int, float):
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            return False
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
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


@pytest.mark.parametrize("note", [None, "given"])
def test_placeholder_does_not_switch_to_required_variant(note):
    class Required(BaseModel):
        note: str

    class Defaulted(BaseModel):
        note: str = "untitled"

    class Envelope(BaseModel):
        x: list[Required | Defaulted]

    item = {"note": note}
    result, schema = _strict(Envelope, {"x": [item]})
    branches = schema["properties"]["x"]["items"]["anyOf"]
    assert [_accepts(branch, item, schema) for branch in branches] == [note is not None, True]
    if note is None:
        assert result.x == [Defaulted()]
        assert not result.x[0].model_fields_set
    else:
        assert result.x == [Required(note=note)]


@pytest.mark.parametrize("alias", [
    "x", "", "Name/~X", AliasChoices("X", "x"), AliasChoices(AliasPath("X"), "x"),
])
@pytest.mark.parametrize("reverse_schema", [False, True])
def test_defaulted_variant_keeps_its_distinguishing_key(alias, reverse_schema):
    class Wrong(BaseModel):
        model_config = ConfigDict(title="Correct")
        name: str
        detail: str = "borrowed"

    class Correct(BaseModel):
        model_config = ConfigDict(title="Wrong")
        name: str
        note: str = "untitled"

    class Envelope(BaseModel):
        x: list[Wrong | Correct] = Field(validation_alias=alias)

    item = {"name": "k", "note": None}
    key = alias if isinstance(alias, str) else "X"
    original = Envelope.model_json_schema()
    if reverse_schema:
        original["properties"][key]["items"]["anyOf"].reverse()
    with patch.object(Envelope, "model_json_schema", return_value=original):
        result, schema = _strict(Envelope, {key: [item]})
    branches = schema["properties"][key]["items"]["anyOf"]
    matches = [_accepts(branch, item, schema) for branch in branches]
    assert matches == [reverse_schema, not reverse_schema]
    assert result.x == [Correct(name="k")]
    assert result.x[0].model_fields_set == {"name"}


def test_strict_date_default_is_applied_by_the_selected_model():
    class Dated(BaseModel):
        when: date = Field(default=date(2020, 1, 1), strict=True)

    class Envelope(BaseModel):
        x: list[Entry | Dated]

    result, _ = _strict(Envelope, {"x": [{"when": None}, {"label": "given", "note": None}]})
    assert result.x == [Dated(), Entry(label="given", note=None)]
    assert result.x[0].when == date(2020, 1, 1)


@pytest.mark.parametrize("value", [None, [], ["given"]])
def test_nullable_defaults_in_lists_are_explicit(value):
    class Nullable(BaseModel):
        note: str | None = Field(default_factory=lambda: "created")
        tags: list[str] | None = Field(default_factory=list)
        label: str | None = "untitled"

    class Envelope(BaseModel):
        x: list[Nullable]

    data = {"x": [{"note": None, "tags": value, "label": None}]}
    result, _ = _strict(Envelope, data)
    assert result.model_dump() == data
    assert result.x[0].model_fields_set == {"note", "tags", "label"}


@pytest.mark.parametrize("number, note", [
    (-1, None), (0, None), (1, "given"), (-10**80, None), (10**80, None),
])
@pytest.mark.parametrize("inclusive", [False, True])
def test_union_selection_respects_numeric_bounds(number, note, inclusive):
    class Negative(BaseModel):
        value: int = Field(le=-1) if inclusive else Field(lt=0)
        note: str = "negative"

    class Nonnegative(BaseModel):
        value: int = Field(gt=-1) if inclusive else Field(ge=0)
        note: str = "nonnegative"

    class Envelope(BaseModel):
        x: list[Nonnegative | Negative]

    item = {"value": number, "note": note}
    result, schema = _strict(Envelope, {"x": [item]})
    branches = schema["properties"]["x"]["items"]["anyOf"]
    assert [_accepts(branch, item, schema) for branch in branches] == [number >= 0, number < 0]
    variant = Negative if number < 0 else Nonnegative
    assert result.x == [variant(value=number) if note is None else variant(**item)]


@pytest.mark.parametrize("label", [None, "given"])
def test_codex_parses_inline_nested_items(label):
    class Envelope(BaseModel):
        x: list[list[Item]]

    schema = Envelope.model_json_schema()
    schema["properties"]["x"]["items"]["items"] = schema.pop("$defs")["Item"]
    data = {"x": [[{"value": 1, "label": label}]]}
    budget = RecordingBudget()

    async def fake_exec(*cmd, **kwargs):
        output = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
        assert _accepts(output, data)
        assert not _accepts(output, {"x": [[{"value": None, "label": label}]]})
        proc = MagicMock(returncode=0)
        proc.communicate = AsyncMock(return_value=(json.dumps(data).encode(), b""))
        return proc

    with (
        patch.object(Envelope, "model_json_schema", return_value=schema),
        patch("pact.backends.codex_code.require_agent_cli"),
        patch("pact.backends.codex_code.AgentRuntimeSpec.env", return_value={}),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec) as execute,
    ):
        result, _, _ = asyncio.run(CodexCodeBackend(budget).assess(Envelope, "Extract", "System"))
    execute.assert_awaited_once()
    assert len(budget.records) == 1
    assert result.x == [[Item(value=1, label="untitled" if label is None else label)]]


def test_overlapping_nullable_references_use_supported_keywords():
    class Shade(Enum):
        GREEN = "green"
        EMPTY = None

    class Envelope(BaseModel):
        x: NullableColor | Shade = NullableColor.BLUE

    result, schema = _strict(Envelope, {"x": "green"})
    assert result.x is Shade.GREEN
    _twice(schema)
    assert _accepts(schema, {"x": "blue"})
    assert not _accepts(schema, {"x": "orange"})
    assert '"allOf"' not in json.dumps(schema)
    assert '"not"' not in json.dumps(schema)


@pytest.mark.parametrize("with_integer", [True, False])
def test_overlapping_enums_behind_a_reference_keep_one_null_path(with_integer):
    class Shade(Enum):
        GREEN = "green"
        EMPTY = None

    class Palette(RootModel[NullableColor | Shade]):
        pass

    annotation = Palette | int if with_integer else Palette
    model = create_model("Envelope", x=(annotation, Palette(NullableColor.BLUE)))
    result, schema = _strict(model, {"x": None})
    assert result.x == Palette(NullableColor.EMPTY)
    _twice(schema)
    choices = schema["$defs"]["Palette"]["anyOf"]
    assert sum(_accepts(child, None, schema) for child in choices) == 1
    for color in ("blue", "green"):
        assert _accepts(schema, {"x": color})
    assert not _accepts(schema, {"x": "orange"})
    assert _accepts(schema, {"x": 1}) == with_integer
    assert '"allOf"' not in json.dumps(schema)
    assert '"not"' not in json.dumps(schema)


@pytest.mark.parametrize("additional", [True, {"type": "string"}])
def test_open_mapping_under_dependent_schemas_uses_json_mode(additional):
    mapping = {"type": "object", "additionalProperties": additional}

    class Envelope(BaseModel):
        fields: object
        model_config = ConfigDict(json_schema_extra={
            "dependentSchemas": {"fields": {"properties": {"fields": mapping}}},
        })

    data = {"fields": {"color": "blue"}}
    result, request = _request(Envelope, data)
    _json_mode(request)
    assert result.model_dump() == data
    assert prepare_codex_output_schema(Envelope) is None


def test_json_fallback_preserves_nullable_mapping_values_and_required_keys():
    class Envelope(BaseModel):
        fields: dict[str, str | None]
        note: str | None

    data = {"fields": {"name": None, "title": "given"}, "note": None}
    result, request = _request(Envelope, data)
    _json_mode(request)
    assert result.model_dump() == data


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("explicit_null", [False, True])
def test_reference_to_another_default_is_order_independent(reverse, explicit_null):
    class Envelope(BaseModel):
        x: str | None = "a"
        y: str = "b"

    original = Envelope.model_json_schema()
    props = original["properties"]
    ref = {"$ref": "#/properties/y"}
    if explicit_null:
        props["x"]["anyOf"][0] = ref
    else:
        props["x"] = {**ref, "default": "a"}
    if reverse:
        original["properties"] = dict(reversed(props.items()))
    with patch.object(Envelope, "model_json_schema", return_value=original):
        result, schema = _strict(Envelope, {"x": None, "y": None})
    assert result.x == (None if explicit_null else "a")
    assert result.y == "b"
    assert _accepts(schema, {"x": "given", "y": "given"})
    assert not _accepts(schema, {"x": 1, "y": "given"})
    field = schema["properties"]["x"]
    branches = field.get("anyOf", [field])
    assert sum(_accepts(branch, None, schema) for branch in branches) == 1
    again = deepcopy(schema)
    _prepare_strict_schema(again)
    assert again == schema


def test_required_reference_does_not_inherit_a_placeholder():
    class Envelope(BaseModel):
        x: str
        y: str = "b"

    original = Envelope.model_json_schema()
    original["properties"]["x"] = {"$ref": "#/properties/y"}
    with patch.object(Envelope, "model_json_schema", return_value=original):
        result, schema = _strict(Envelope, {"x": "given", "y": None})
    assert result == Envelope(x="given")
    assert not _accepts(schema, {"x": None, "y": None})


@pytest.mark.parametrize("label", [None, "given"])
def test_non_nullable_factory_supplies_only_placeholders(label):
    calls = []

    def factory():
        calls.append("called")
        return "generated"

    class FromFactory(BaseModel):
        value: int
        label: str = Field(default_factory=factory)

    class Required(BaseModel):
        value: int
        label: str

    class Envelope(BaseModel):
        x: Required | FromFactory

    item = {"value": 2, "label": label}
    result, schema = _strict(Envelope, {"x": item})
    assert _accepts(schema, {"x": {"value": 2, "label": None}})
    assert result.x.label == ("generated" if label is None else label)
    assert isinstance(result.x, FromFactory if label is None else Required)
    assert calls == (["called"] if label is None else [])


@pytest.mark.parametrize("label", ["given", None])
def test_union_respects_model_pattern_syntax(label):
    class Letters(BaseModel):
        key: str = Field(pattern=r"^\p{L}+$")
        label: str = "letters"

    class Numbers(BaseModel):
        key: str = Field(pattern=r"^\d+$")
        label: str = "numbers"

    class Envelope(BaseModel):
        x: list[Letters | Numbers]

    data = {"x": [{"key": "東京", "label": label}, {"key": "12", "label": label}]}
    result, _ = _strict(Envelope, data)
    assert result.x == [
        Letters(key="東京", label="letters" if label is None else label),
        Numbers(key="12", label="numbers" if label is None else label),
    ]


def test_reference_with_encoded_and_escaped_names():
    class Envelope(BaseModel):
        x: str = "x"
        y: str = Field(default="y", alias="A/B~ C")

    original = Envelope.model_json_schema()
    ref = "#/%70roperties/A~1B~0%20C"
    original["properties"]["x"] = {"$ref": ref, "default": "x"}
    with patch.object(Envelope, "model_json_schema", return_value=original):
        result, schema = _strict(Envelope, {"x": None, "A/B~ C": None})
    assert (result.x, result.y) == ("x", "y")
    branches = schema["properties"]["x"]["anyOf"]
    assert sum(_accepts(branch, None, schema) for branch in branches) == 1
    assert not _accepts(schema, {"x": 0, "A/B~ C": None})


@pytest.mark.parametrize("use_definition", [False, True])
def test_reference_into_a_normalized_union_keeps_its_target(use_definition):
    class Envelope(BaseModel):
        x: str
        y: str | None = "b"

    original = Envelope.model_json_schema()
    variants = [{"type": "null"}, {"type": "null"}, {"type": "string"}]
    if use_definition:
        original["$defs"] = {"Choices": {"anyOf": variants}}
        original["properties"]["y"] = {"$ref": "#/$defs/Choices", "default": "b"}
        original["properties"]["x"] = {"$ref": "#/$defs/Choices/anyOf/2"}
    else:
        original["properties"]["y"]["anyOf"] = variants
        original["properties"]["x"] = {"$ref": "#/properties/y/anyOf/2"}
    with patch.object(Envelope, "model_json_schema", return_value=original):
        result, schema = _strict(Envelope, {"x": "given", "y": None})
    assert result == Envelope(x="given", y=None)
    assert not _accepts(schema, {"x": None, "y": None})
    target = schema["$defs"]["Choices"] if use_definition else schema["properties"]["y"]
    branches = target["anyOf"]
    assert sum(_accepts(branch, None, schema) for branch in branches) == 1


def test_named_anchor_does_not_gain_a_second_null_match():
    class Envelope(BaseModel):
        x: NullableColor | int = NullableColor.BLUE

        @classmethod
        def model_json_schema(cls, **kwargs):
            schema = super().model_json_schema(**kwargs)
            schema["$defs"]["NullableColor"]["$anchor"] = "palette"
            schema["properties"]["x"]["anyOf"][0] = {"$ref": "#palette"}
            return schema

    result, request = _request(Envelope, {"x": None})
    _json_mode(request)
    assert result.x is NullableColor.EMPTY
    assert prepare_codex_output_schema(Envelope) is None


def test_disagreeing_factories_are_not_run_to_choose_a_variant():
    calls = []

    class First(BaseModel):
        note: str = Field(default_factory=lambda: calls.append(1) or "first")

    class Second(BaseModel):
        note: str = Field(default_factory=lambda: calls.append(2) or "second")

    class Envelope(BaseModel):
        x: list[First | Second]

    ambiguous = {"x": [{"note": None}]}
    explicit = {"x": [{"note": "given"}]}
    backend, create, budget = _client([
        (json.dumps(ambiguous), (31, 7)), (json.dumps(explicit), (19, 3)),
    ])
    result, _, _ = asyncio.run(backend.assess(Envelope, "Extract", "System"))
    schema = create.await_args.kwargs["tools"][0]["function"]["parameters"]
    assert _accepts(schema, ambiguous)
    assert _accepts(schema, explicit)
    assert budget.records == [(31, 7), (19, 3)]
    assert create.await_count == 2
    assert result.model_dump() == explicit
    assert calls == []


@pytest.mark.parametrize("other", [Item, str, A])
@pytest.mark.parametrize("label", ["given", None])
def test_union_validation_keeps_raw_input_and_runs_once(label, other):
    seen = []

    class Named(BaseModel):
        name: str
        label: str = "untitled"

        @model_validator(mode="after")
        def record(self):
            seen.append(self.label)
            return self

    class Envelope(BaseModel):
        x: Named | other

        @field_validator("x", mode="before")
        @classmethod
        def raw_object(cls, item):
            assert isinstance(item, dict)
            return item

    result, _ = _strict(Envelope, {"x": {"name": "k", "label": label}})
    assert isinstance(result.x, Named)
    assert result.x.label == ("untitled" if label is None else label)
    assert seen == [result.x.label]


@pytest.mark.parametrize("discriminated", [False, True])
def test_distinct_tags_do_not_run_a_model_validator_twice(discriminated):
    class Tagged(BaseModel):
        kind: Literal["tag"]
        note: str = "untitled"

        @model_validator(mode="after")
        def suffix(self):
            self.note += "!"
            return self

    union = Tagged | A
    if discriminated:
        union = Annotated[union, Field(discriminator="kind")]
    model = create_model("Envelope", x=(list[union], ...))
    items = [{"kind": "tag", "note": "given"}, {"kind": "tag", "note": None}]
    result, _ = _strict(model, {"x": items})
    assert [item.note for item in result.x] == ["given!", "untitled!"]


@pytest.mark.parametrize("note", [None, "given"])
def test_explicit_variant_values_reach_the_model_once(note):
    class Other(BaseModel):
        name: str
        detail: str = "other"

    class Selected(BaseModel):
        name: str
        note: str | None = "untitled"

        @model_validator(mode="after")
        def normalize(self):
            self.name += "!"
            return self

    class Envelope(BaseModel):
        x: list[Other | Selected]

    result, _ = _strict(Envelope, {"x": [{"name": "k", "note": note}]})
    assert isinstance(result.x[0], Selected)
    assert result.x[0].name == "k!"
    assert result.x[0].note == note


@pytest.mark.parametrize("list_first", [True, False])
@pytest.mark.parametrize("note", [None, "given"])
def test_parent_receives_raw_items_when_a_subset_cannot_win(list_first, note):
    class Subset(BaseModel):
        name: str

    class Extended(BaseModel):
        name: str
        note: str | None = "untitled"

    annotation = list[Subset] | list[Extended] if list_first else list[Subset | Extended]

    class Envelope(BaseModel):
        x: annotation

        @field_validator("x", mode="before")
        @classmethod
        def check_items(cls, items):
            assert all(isinstance(item, dict) for item in items)
            return items

    item = {"name": "k", "note": note}
    result, schema = _strict(Envelope, {"x": [item]})
    field = schema["properties"]["x"]
    variants = field["anyOf"] if list_first else field["items"]["anyOf"]
    value = [item] if list_first else item
    assert [_accepts(child, value, schema) for child in variants] == [False, True]
    assert result.x == [Extended(name="k", note=note)]


@pytest.mark.parametrize("note", [None, "given"])
def test_explicit_nullable_match_runs_its_validators_once(note):
    seen = []

    class Nullable(BaseModel):
        name: str
        note: str | None = "untitled"

        @field_validator("name")
        @classmethod
        def check_name(cls, name):
            seen.append(name)
            return name

        @model_validator(mode="after")
        def check_note(self):
            seen.append(self.note)
            return self

    class Defaulted(BaseModel):
        name: str
        note: str = "fallback"

    class Envelope(BaseModel):
        x: list[Nullable | Defaulted]

    item = {"name": "k", "note": note}
    result, _ = _strict(Envelope, {"x": [item]})
    assert isinstance(result.x[0], Nullable)
    assert result.x[0].note == note
    assert seen == ["k", note]


@pytest.mark.parametrize("number", [-1, 1])
def test_field_validator_can_settle_an_apparent_nullable_match(number):
    class Positive(BaseModel):
        value: int
        note: str | None = "positive"

        @field_validator("value")
        @classmethod
        def check_sign(cls, value):
            if value < 0:
                raise ValueError("negative value")
            return value

    class Negative(BaseModel):
        value: int
        note: str = "negative"

        @field_validator("value")
        @classmethod
        def check_sign(cls, value):
            if value >= 0:
                raise ValueError("nonnegative value")
            return value

    class Envelope(BaseModel):
        x: Positive | Negative

    result, _ = _strict(Envelope, {"x": {"value": number, "note": None}})
    assert result.x == (Positive(value=1, note=None) if number > 0 else Negative(value=-1))


@pytest.mark.parametrize("first", [True, False])
def test_ordered_union_does_not_probe_later_variants(first):
    seen = []

    class Selected(BaseModel):
        name: str
        note: str | None = "untitled"

    class Subset(BaseModel):
        name: str

        @model_validator(mode="before")
        @classmethod
        def check_input(cls, value):
            seen.append(value)
            return value

    union = Selected | Subset if first else Subset | Selected
    model = create_model("Envelope", x=(Annotated[union, Field(union_mode="left_to_right")], ...))
    item = {"name": "k", "note": "given"}
    result, schema = _strict(model, {"x": item})
    branches = schema["properties"]["x"]["anyOf"]
    assert [_accepts(branch, item, schema) for branch in branches] == [first, not first]
    assert result.x == Selected(**item)
    if first:
        assert seen == []


def test_selected_variant_validates_its_default_once_and_rejects_bad_input():
    seen = []

    class Other(BaseModel):
        name: str
        detail: str = "other"

    class Selected(BaseModel):
        name: str
        note: str = "untitled"

        @model_validator(mode="after")
        def normalize(self):
            seen.append((self.name, self.note))
            if self.name == "blocked":
                raise ValueError("rejected")
            self.note += "!"
            return self

    class Envelope(BaseModel):
        x: list[Other | Selected]

    backend, create, budget = _client([
        ('{"x":[{"name":"blocked","note":null}]}', (31, 7)),
        ('{"x":[{"name":"k","note":null}]}', (19, 3)),
    ])
    result, _, _ = asyncio.run(backend.assess(Envelope, "Extract", "System"))
    assert create.await_count == 2
    assert budget.records == [(31, 7), (19, 3)]
    assert isinstance(result.x[0], Selected)
    assert result.x[0].note == "untitled!"
    assert seen == [("blocked", "untitled"), ("k", "untitled")]


def test_ambiguous_variants_can_agree_on_one_default():
    class OptionalNote(BaseModel):
        label: str = "shared"
        note: str = "other"

    class RequiredNote(BaseModel):
        label: str = "shared"
        note: str | None

    class Envelope(BaseModel):
        x: list[OptionalNote | RequiredNote]

    result, _ = _strict(Envelope, {"x": [{"label": None, "note": None}]})
    assert result.x == [RequiredNote(note=None)]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("note", [None, "given"])
def test_boolean_and_integer_tags_are_distinct_on_the_wire(reverse, note):
    class Flag(BaseModel):
        tag: Literal[True]
        note: str = "flag"

    class Number(BaseModel):
        tag: Literal[1]
        note: str = "number"

    union = Number | Flag if reverse else Flag | Number
    model = create_model("Envelope", x=(list[union], ...))
    items = [{"tag": True, "note": note}, {"tag": 1, "note": note}]
    result, schema = _strict(model, {"x": items})
    branches = schema["properties"]["x"]["items"]["anyOf"]
    for item in items:
        assert sum(_accepts(branch, item, schema) for branch in branches) == 1
    assert result.x == [
        Flag(tag=True, note="flag" if note is None else note),
        Number(tag=1, note="number" if note is None else note),
    ]


@pytest.mark.parametrize("other", [{}, {"title": "given", "extra": "ignored"}])
def test_provider_omissions_and_extras_still_use_model_defaults(other):
    class Required(BaseModel):
        value: int
        label: str

    class Defaulted(Item):
        title: str = "default"

    class Envelope(BaseModel):
        x: Required | Defaulted

    data = {"x": {"value": 1, "label": None, **other}}
    result, request = _request(Envelope, data)
    # A compatible provider can ignore strict mode. Keep the request closed
    # while accepting the same absent defaults and ignored extras as the model.
    schema = request["tools"][0]["function"]["parameters"]
    assert not _accepts(schema, data)
    assert result.x == Defaulted(value=1, **other)


@pytest.mark.parametrize("number", ["1e309", "-0.5"])
def test_large_json_exponent_defers_to_model_validation(number):
    class Measurement(BaseModel):
        value: float = Field(multiple_of=0.5, allow_inf_nan=True)

    class Envelope(BaseModel):
        x: Measurement | Entry

    payload = '{"x":{"value":' + number + '}}'
    backend, create, budget = _client([(payload, (31, 7))])
    result, _, _ = asyncio.run(backend.assess(Envelope, "Extract", "System"))
    create.assert_awaited_once()
    assert budget.records == [(31, 7)]
    assert result.x == Measurement(value=float(number))


@pytest.mark.parametrize("kind, note", [(None, None), ("a", None), ("a", "given")])
def test_discriminator_can_itself_be_defaulted(kind, note):
    calls = []

    class DefaultTag(BaseModel):
        kind: Literal["a"] = "a"
        note: str = "untitled"

    class OtherTag(BaseModel):
        kind: Literal["b"]
        note: str | None

        @model_validator(mode="before")
        @classmethod
        def record(cls, item):
            calls.append(item)
            return item

    class Envelope(BaseModel):
        x: list[Annotated[DefaultTag | OtherTag, Field(discriminator="kind")]]

    result, _ = _strict(Envelope, {"x": [{"kind": kind, "note": note}]})
    assert result.x == [DefaultTag() if note is None else DefaultTag(note=note)]
    assert calls == []
