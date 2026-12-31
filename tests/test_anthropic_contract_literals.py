"""Anthropic tool replies can contain both encoded containers and literal JSON text."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Literal, NamedTuple, TypeVar
from unittest.mock import patch

import pytest
from pydantic import AliasPath, BaseModel, ConfigDict, Field, create_model, field_validator
from typing_extensions import TypedDict

from pact.schemas import ComponentContract, FieldSpec, TypeSpec, ValidatorSpec
from tests.test_boundary_register import _contract, _equal_entry
from tests.test_validation_retry import _make_backend

T = TypeVar("T", bound=BaseModel)


def _assess_reply(schema: type[T], data: dict, *, cached: bool) -> T:
    backend = _make_backend()
    method = "_call_llm_cached" if cached else "_call_llm"
    reply = (data, "tool_use", 100, 50)
    with patch.object(backend, method, return_value=reply) as call:
        if cached:
            request = backend.assess_with_cache(
                schema, "prompt", "system", cache_prefix="x" * 400,
            )
        else:
            request = backend.assess(schema, "prompt", "system")
        result, _, _ = asyncio.run(request)

    call.assert_called_once()
    return result


def _assess(data: dict, *, cached: bool) -> ComponentContract:
    result = _assess_reply(ComponentContract, data, cached=cached)
    assert isinstance(result, ComponentContract)
    return result


def _stripe_reply(expression: str) -> dict:
    validator = ValidatorSpec(kind="regex", expression=expression)
    field = FieldSpec(name="stripe", type_ref="str", validators=[validator])
    pattern = TypeSpec(name="Pattern", kind="struct", fields=[field])
    return _contract("stripe", types=[pattern]).model_dump(mode="json")


@pytest.mark.parametrize("cached", [False, True], ids=["ordinary", "cached"])
class TestContractLiterals:
    def test_preserves_regex_expression(self, cached):
        result = _assess(_stripe_reply("[135]"), cached=cached)

        assert result.types[0].fields[0].validators[0].expression == "[135]"

    def test_preserves_both_boundary_values(self, cached, tmp_path):
        entry = _equal_entry(tmp_path, producer_value="[17]", reader_value="[17]")
        entry["id"] = "shade"
        entry["sides"][1]["party"] = "shade"
        data = _contract("shade", boundary_identifiers=[entry]).model_dump(mode="json")

        result = _assess(data, cached=cached)

        sides = result.boundary_identifiers[0].sides
        assert [side.value for side in sides] == ["[17]", "[17]"]

    def test_preserves_exact_field_default(self, cached):
        field = FieldSpec(
            name="measure", type_ref="str", required=False, default='{"unit":"reed"}',
        )
        spaced = FieldSpec(
            name="spaced", type_ref="str", required=False, default=' {  "unit" :  "reed" } ',
        )
        scale = TypeSpec(name="Scale", kind="struct", fields=[field, spaced])
        data = _contract("scale", types=[scale]).model_dump(mode="json")

        result = _assess(data, cached=cached)

        assert result.types[0].fields[0].default == '{"unit":"reed"}'
        assert result.types[0].fields[1].default == ' {  "unit" :  "reed" } '

    @pytest.mark.parametrize("variants", [
        pytest.param(["[]", "{}"], id="list"),
        pytest.param('["[]","{}"]', id="encoded"),
        pytest.param('["[]","{}",]', id="trailing-comma"),
    ])
    def test_preserves_ordered_enum_variants(self, cached, variants):
        data = _contract("mark").model_dump(mode="json")
        data["types"] = [{"name": "Mark", "kind": "enum", "variants": variants}]

        result = _assess(data, cached=cached)

        assert result.types[0].name == "Mark"
        assert result.types[0].kind == "enum"
        assert result.types[0].variants == ["[]", "{}"]

    def test_repairs_encoded_types_and_preserves_nested_regex(self, cached):
        data = _stripe_reply("[246]")
        data["types"] = json.dumps(data["types"])

        result = _assess(data, cached=cached)

        assert isinstance(result.types, list)
        assert isinstance(result.types[0], TypeSpec)
        assert result.types[0].fields[0].validators[0].expression == "[246]"

    def test_repairs_encoded_validator_inside_field(self, cached):
        data = _stripe_reply("[357]")
        validators = data["types"][0]["fields"][0]["validators"]
        validators[0] = json.dumps(validators[0])

        result = _assess(data, cached=cached)

        assert result.types[0].fields[0].validators == [
            ValidatorSpec(kind="regex", expression="[357]"),
        ]


@dataclass
class Palette:
    shades: list[str]


class PaletteDict(TypedDict):
    shades: list[str]


type Shades = list[str]


@pytest.mark.parametrize("cached", [False, True], ids=["ordinary", "cached"])
class TestStructuredReplies:
    @pytest.mark.parametrize("record", [Palette, PaletteDict])
    def test_repairs_encoded_record_and_its_nested_list(self, cached, record):
        schema = create_model("Reply", palette=(record, ...))
        data = {"palette": json.dumps({"shades": '["[17]", "{}"]'})}

        result = _assess_reply(schema, data, cached=cached)

        assert result.palette == record(shades=["[17]", "{}"])

    @pytest.mark.parametrize("annotation", [Shades, Iterable[str]], ids=["alias", "iterable"])
    def test_repairs_encoded_array_without_splitting_text(self, cached, annotation):
        schema = create_model("Reply", shades=(annotation, ...))

        result = _assess_reply(schema, {"shades": '["[17]", "{}"]'}, cached=cached)

        assert list(result.shades) == ["[17]", "{}"]

    def test_repairs_typed_extra_fields_and_tuple_items(self, cached):
        class Swatch(NamedTuple):
            label: str
            shades: Shades

        class Reply(BaseModel):
            model_config = ConfigDict(extra="allow")
            __pydantic_extra__: dict[str, Swatch]

        data = {"swatch": json.dumps(["[17]", '["[]", "{}"]'])}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.swatch == Swatch("[17]", ["[]", "{}"])

    @pytest.mark.parametrize("alias_first", [False, True])
    def test_alias_path_and_parent_share_repairs_in_either_order(self, cached, alias_first):
        alias = Field(validation_alias=AliasPath("palette", "shades"))
        fields = {"palette": (dict, ...), "shades": (list[str], alias)}
        if alias_first:
            fields = dict(reversed(fields.items()))
        schema = create_model("Reply", **fields)
        data = {"palette": {"shades": '["[17]"]'}}

        result = _assess_reply(schema, data, cached=cached)

        assert result.shades == ["[17]"]
        assert result.palette == {"shades": ["[17]"]}
        assert data == {"palette": {"shades": '["[17]"]'}}

    def test_union_preserves_text_only_where_the_shape_allows_it(self, cached):
        class Reply(BaseModel):
            nested: list[list[int]] | list[str]
            short: Annotated[str, Field(max_length=2)] | list[int]
            word: Annotated[str, Field(pattern="^[a-z]+$")] | list[int]

        data = {"nested": '["[17]"]', "short": "[17]", "word": "[17]"}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.nested == ["[17]"]
        assert result.short == [17]
        assert result.word == [17]

    @pytest.mark.parametrize("kind", ["text", "array"])
    def test_union_repairs_only_the_selected_shape_and_validates_once(self, cached, kind):
        seen = []

        class Text(BaseModel):
            kind: Literal["text"]
            value: str

        class Array(BaseModel):
            kind: Literal["array"]
            value: list[str]

            @field_validator("value")
            @classmethod
            def record(cls, value):
                seen.append(value)
                return [*value, str(len(seen))]

        class Reply(BaseModel):
            item: Text | Array

        data = {"item": {"kind": kind, "value": '["[17]"]'}}
        result = _assess_reply(Reply, data, cached=cached)

        if kind == "text":
            assert result.item.value == '["[17]"]'
            assert seen == []
        else:
            assert result.item.value == ["[17]", "1"]
            assert seen == [["[17]"]]
