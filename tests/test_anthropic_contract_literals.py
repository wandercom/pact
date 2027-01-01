"""Anthropic tool replies can contain both encoded containers and literal JSON text."""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum, IntEnum
from fractions import Fraction
from typing import Annotated, Literal, NamedTuple, TypeVar
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest
from pydantic import (
    AliasPath, AnyUrl, BaseModel, ConfigDict, Field, Json, PostgresDsn, create_model,
    field_validator,
)
from typing_extensions import TypedDict

from pact.decomposer import run_decomposition
from pact.schemas import ComponentContract, ContractTestSuite, FieldSpec, TypeSpec, ValidatorSpec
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

    @pytest.mark.parametrize("space", [" ", "\t", "\n", "\r\n"])
    def test_repairs_nested_enum_variants_after_trailing_comma(self, cached, space):
        data = _contract("mark").model_dump(mode="json")
        data["types"] = (
            '[{"name":"Mark","kind":"enum","variants":"[\\"reed\\",\\"shade\\",'
            + space + ']"}]'
        )

        result = _assess(data, cached=cached)

        assert result.types[0].variants == ["reed", "shade"]

    def test_keeps_trailing_comma_and_line_break_inside_a_literal(self, cached):
        data = {"name": "Mark", "kind": "enum", "variants": '["[1,\n]", "{},\t}",]'}

        result = _assess_reply(TypeSpec, data, cached=cached)

        assert result.variants == ["[1,\n]", "{},\t}"]

    @pytest.mark.parametrize(("variants", "expected"), [
        pytest.param(r"""[\"reed\', \'shade\",]""", ["reed", "shade"], id="mixed-delimiters"),
        pytest.param(r"""[\"reed', 'shade\",]""", ["reed', 'shade"], id="quoted-comma"),
        pytest.param(r"""[\"reed\': \'shade\"]""", ["reed': 'shade"], id="quoted-colon"),
        pytest.param(r"""[\"can\'t\", \"shade\"]""", ["can't", "shade"], id="apostrophe"),
    ])
    def test_repairs_escaped_nested_enum_delimiters(self, cached, variants, expected):
        data = _contract("mark").model_dump(mode="json")
        data["types"] = """[{'name':'Mark','kind':'enum','variants':""" + f'"{variants}"}}]'

        result = _assess(data, cached=cached)

        assert result.types[0].variants == expected

    @pytest.mark.parametrize("control", ["\x00", "\n", "\t"])
    def test_invalid_control_inside_a_word_still_retries(self, cached, control):
        mark = {"name": "Mark", "kind": "enum"}
        variants = ["reed", f"light{control}shade"]
        malformed = f'["reed", "light{control}shade"]'
        replies = [
            ({**mark, "variants": malformed}, "tool_use", 10, 3),
            ({**mark, "variants": json.dumps(variants)}, "tool_use", 11, 4),
        ]
        backend = _make_backend()
        method = "_call_llm_cached" if cached else "_call_llm"
        assess = backend.assess_with_cache if cached else backend.assess
        with patch.object(backend, method, side_effect=replies) as call:
            result, in_tok, out_tok = asyncio.run(assess(TypeSpec, "prompt", "system"))

        assert call.call_count == 2
        assert "variants" in call.call_args_list[1].args[1]
        assert result.variants == variants
        assert (in_tok, out_tok) == (21, 7)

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
    @pytest.mark.parametrize(("children", "child_id"), [
        pytest.param('["reed"]', "reed", id="encoded"),
        pytest.param(["reed"], "reed", id="native"),
        pytest.param(' [ "[17]", ] ', "[17]", id="literal-id"),
    ])
    def test_decomposition_builds_tree_from_component_children(self, cached, children, child_id):
        data = {"components": [
            {"id": "shade", "name": "Shade", "description": "Blend colors", "children": children},
            {"id": child_id, "name": "Reed", "description": "Read colors", "children": []},
        ]}
        backend = _make_backend()
        agent = MagicMock(assess=backend.assess_with_cache if cached else backend.assess)
        method = "_call_llm_cached" if cached else "_call_llm"
        with patch.object(backend, method, return_value=(data, "tool_use", 100, 50)) as call:
            tree = asyncio.run(run_decomposition(agent, "Blend colors")).tree

        call.assert_called_once()
        assert tree.root_id == "shade"
        assert tree.nodes["shade"].children == [child_id]
        assert tree.nodes[child_id].parent_id == "shade"
        assert tree.nodes[child_id].depth == 1
        assert data["components"][0]["children"] == children

    def test_unrelated_component_dictionaries_keep_literal_text(self, cached):
        class Reply(BaseModel):
            components: list[dict]

        data = {"components": [{"children": '["reed"]', "dependencies": "[17]"}]}

        result = _assess_reply(Reply, data, cached=cached)

        assert result.components == [{"children": '["reed"]', "dependencies": "[17]"}]

    @pytest.mark.parametrize("fields", [
        pytest.param(""" "id": "reed', "description": "read" """, id="mismatched-quotes"),
        pytest.param(""" 'id': 'reed", "description": "read' """, id="adjacent-mismatches"),
        pytest.param('"id": "reed", "description": "read"', id="valid-json"),
    ])
    def test_repairs_quoted_test_cases_without_dropping_them(self, cached, fields):
        cases = f'[{{{fields}, "function": "blend", "category": "happy_path"}}]'
        data = {"component_id": "shade", "contract_version": 1, "test_cases": cases}

        result = _assess_reply(ContractTestSuite, data, cached=cached)

        assert [case.id for case in result.test_cases] == ["reed"]
        assert result.test_cases[0].description == "read"

    @pytest.mark.parametrize("assertions", [
        pytest.param(r'"[\"ok\"]"', id="encoded"),
        pytest.param('"[\\"ok\\",\n]"', id="trailing-comma-newline"),
    ])
    def test_repairs_nested_assertions_without_losing_cases(self, cached, assertions):
        cases = (
            "[{'id': 'reed', 'description': 'read', 'function': 'blend', "
            "'category': 'happy_path', "
            f'"assertions":{assertions}}}]'
        )
        data = {"component_id": "shade", "contract_version": 1, "test_cases": cases}

        result = _assess_reply(ContractTestSuite, data, cached=cached)

        assert [(case.id, case.assertions) for case in result.test_cases] == [("reed", ["ok"])]

    @pytest.mark.parametrize(("values", "expected"), [
        pytest.param(
            r"""{\"unit\":\"reed\', \'color\':\'shade\"}""",
            {"unit": "reed", "color": "shade"}, id="two-fields",
        ),
        pytest.param(
            r"""{\"unit\":\"reed\', \'shade\"}""", {"unit": "reed', 'shade"}, id="one-field",
        ),
    ])
    def test_nested_object_only_splits_valid_fields(self, cached, values, expected):
        cases = (
            "[{'id': 'reed', 'description': 'read', 'function': 'blend', "
            "'category': 'happy_path', "
            f'"input_values":"{values}"}}]'
        )
        data = {"component_id": "shade", "contract_version": 1, "test_cases": cases}

        result = _assess_reply(ContractTestSuite, data, cached=cached)

        assert result.test_cases[0].input_values == expected

    def test_wrong_container_retries_instead_of_returning_an_empty_suite(self, cached):
        case = {"id": "reed", "description": "read", "function": "blend", "category": "happy_path"}
        suite = {"component_id": "shade", "contract_version": 1}
        replies = [
            ({**suite, "test_cases": json.dumps(case)}, "tool_use", 10, 3),
            ({**suite, "test_cases": [case]}, "tool_use", 11, 4),
        ]
        backend = _make_backend()
        method = "_call_llm_cached" if cached else "_call_llm"
        assess = backend.assess_with_cache if cached else backend.assess
        with patch.object(backend, method, side_effect=replies) as call:
            result, in_tok, out_tok = asyncio.run(assess(ContractTestSuite, "prompt", "system"))

        assert call.call_count == 2
        assert "test_cases" in call.call_args_list[1].args[1]
        assert [test.id for test in result.test_cases] == ["reed"]
        assert (in_tok, out_tok) == (21, 7)

    def test_encoded_empty_suite_needs_no_correction(self, cached):
        data = {"component_id": "shade", "contract_version": 1, "test_cases": "[]"}

        result = _assess_reply(ContractTestSuite, data, cached=cached)

        assert result.test_cases == []

    @pytest.mark.parametrize(("variants", "expected"), [
        pytest.param("""['reed", "shade']""", ["reed", "shade"], id="separate-items"),
        pytest.param("""['reed", "[1,]",]""", ["reed", "[1,]"], id="literal-comma"),
        pytest.param("""["reed', 'shade",]""", ["reed', 'shade"], id="quoted-comma"),
        pytest.param(r"['can\'t']", ["can't"], id="escaped-apostrophe"),
        pytest.param(
            r"""['can\'t', '{"unit": "reed"}', "[1,]",]""",
            ["can't", '{"unit": "reed"}', "[1,]"], id="embedded-quotes",
        ),
    ])
    def test_repairs_mixed_quotes_without_rewriting_literals(self, cached, variants, expected):
        data = {"name": "Mark", "kind": "enum", "variants": variants}

        result = _assess_reply(TypeSpec, data, cached=cached)

        assert result.variants == expected

    @pytest.mark.parametrize("record", [Palette, PaletteDict])
    def test_repairs_encoded_record_and_its_nested_list(self, cached, record):
        schema = create_model("Reply", palette=(record, ...))
        data = {"palette": json.dumps({"shades": '["[17]", "{}"]'})}

        result = _assess_reply(schema, data, cached=cached)

        assert result.palette == record(shades=["[17]", "{}"])

    @pytest.mark.parametrize("mapping", [dict, OrderedDict])
    def test_repairs_container_enum_members_but_prefers_exact_text(self, cached, mapping):
        class Mark(Enum):
            REED = ["reed"]
            PALETTE = mapping(shades=["reed"])
            ARRAY = ["shade"]
            TEXT = '["shade"]'

        class Reply(BaseModel):
            marks: list[Mark]

        data = {"marks": ['["reed"]', '{"shades":["reed"]}', {"shades": '["reed"]'}, '["shade"]']}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.marks == [Mark.REED, Mark.PALETTE, Mark.PALETTE, Mark.TEXT]
        assert data["marks"][2] == {"shades": '["reed"]'}

    def test_union_checks_enum_strictness_and_numeric_spellings(self, cached):
        class Label(Enum):
            REED = "[17]"

        class Level(IntEnum):
            LOW = -1
            ZERO = 0
            HIGH = 1

        class Reply(BaseModel):
            strict: Annotated[Label, Field(strict=True)] | list[int]
            literal: Label | list[int]
            levels: list[Level] | dict[str, str]
            mapping: Annotated[dict[Level, str], Field(min_length=2)] | dict[str, list[int]]

        data = {
            "strict": "[17]", "literal": "[17]", "levels": '["-1","0","01","1.0"]',
            "mapping": {"1": "[1]", "01": "[2]"},
        }
        result = _assess_reply(Reply, data, cached=cached)

        assert result.strict == [17]
        assert result.literal == Label.REED
        assert result.levels == [Level.LOW, Level.ZERO, Level.HIGH, Level.HIGH]
        assert result.mapping == {"1": [1], "01": [2]}

    def test_union_does_not_probe_custom_enum_lookup(self, cached):
        seen = []

        class Label(Enum):
            REED = "reed"

            @classmethod
            def _missing_(cls, value):
                seen.append(value)
                return None

        class Reply(BaseModel):
            value: Label | list[int]

        result = _assess_reply(Reply, {"value": "[17]"}, cached=cached)

        assert result.value == [17]
        assert seen == [[17]]

    @pytest.mark.parametrize("annotation", [Shades, Iterable[str]], ids=["alias", "iterable"])
    def test_repairs_encoded_array_without_splitting_text(self, cached, annotation):
        schema = create_model("Reply", shades=(annotation, ...))

        result = _assess_reply(schema, {"shades": '["[17]", "{}"]'}, cached=cached)

        assert list(result.shades) == ["[17]", "{}"]

    @pytest.mark.parametrize("annotation", [Iterable[str], Iterable[str] | int])
    def test_iterable_reads_keys_of_an_encoded_mapping(self, cached, annotation):
        schema = create_model("Reply", shades=(annotation, ...))

        result = _assess_reply(schema, {"shades": '{"reed": 1, "shade": 2}'}, cached=cached)

        assert list(result.shades) == ["reed", "shade"]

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

        named = {"label": "reed", "shades": '["shade"]'}
        data = {"named": named, "encoded": json.dumps(named)}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.named == Swatch("reed", ["shade"])
        assert result.encoded == Swatch("reed", ["shade"])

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

    def test_union_respects_model_constraints_and_pydantic_patterns(self, cached):
        class Reply(BaseModel):
            model_config = ConfigDict(strict=True, str_max_length=2)
            binary: bytes | list[int]
            short: str | list[int]
            word: Annotated[str, Field(pattern=r"^\p{L}+$")] | list[int]
            literal: str | list[int]

        data = {"binary": "[17]", "short": "[3]", "word": "[]", "literal": "[]"}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.binary == [17]
        assert result.short == [3]
        assert result.word == []
        assert result.literal == "[]"

    def test_union_preserves_only_matching_json_text(self, cached):
        class Reply(BaseModel):
            words: Json[list[int]] | list[str]
            numbers: Json[list[int]] | list[str]

        data = {"words": '["reed"]', "numbers": '["17"]'}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.words == ["reed"]
        assert result.numbers == [17]

    def test_union_checks_container_limits_before_preserving_items(self, cached):
        class Reply(BaseModel):
            short: Annotated[list[str], Field(max_length=1)] | list[list[int]]
            long: Annotated[list[str], Field(min_length=2)] | list[list[int]]
            pair: tuple[str, str] | list[list[int]]
            mapping: dict[int, str] | dict[str, list[int]]

        data = {
            "short": '["[1]", "[2]"]', "long": '["[1]"]', "pair": '["[1]"]',
            "mapping": '{"reed":"[1]"}',
        }
        result = _assess_reply(Reply, data, cached=cached)

        assert result.short == [[1], [2]]
        assert result.long == [[1]]
        assert result.pair == [[1]]
        assert result.mapping == {"reed": [1]}

        control = {
            "short": '["[1]"]', "long": '["[1]", "[2]"]', "pair": '["[1]", "[2]"]',
            "mapping": '{"0":"[1]"}',
        }
        result = _assess_reply(Reply, control, cached=cached)

        assert result.short == ["[1]"]
        assert result.long == ["[1]", "[2]"]
        assert result.pair == ("[1]", "[2]")
        assert result.mapping == {0: "[1]"}

    @pytest.mark.parametrize("key_type", [
        date, datetime, time, timedelta, Decimal, Fraction, complex, UUID, AnyUrl, PostgresDsn,
    ])
    def test_union_rejects_invalid_keys_before_preserving_text(self, cached, key_type):
        schema = create_model("Reply", mapping=(dict[key_type, str] | dict[str, list[int]], ...))

        result = _assess_reply(schema, {"mapping": '{"reed":"[17]"}'}, cached=cached)

        assert result.mapping == {"reed": [17]}

    def test_union_preserves_text_for_valid_date_keys_only(self, cached):
        class Reply(BaseModel):
            valid: dict[date, str] | dict[str, list[int]]
            invalid: dict[date, str] | dict[str, list[int]]

        data = {"valid": {"2024-02-29": "[17]"}, "invalid": {"2023-02-29": "[17]"}}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.valid == {date(2024, 2, 29): "[17]"}
        assert result.invalid == {"2023-02-29": [17]}

    def test_union_counts_distinct_values_after_conversion(self, cached):
        class Reply(BaseModel):
            labels: Annotated[set[str], Field(min_length=2)] | list[list[int]]
            keys: Annotated[dict[int, str], Field(min_length=2)] | dict[str, list[int]]

        data = {"labels": '["[1]", "[1]"]', "keys": '{"1":"[1]", "01":"[2]"}'}
        result = _assess_reply(Reply, data, cached=cached)

        assert result.labels == [[1], [1]]
        assert result.keys == {"1": [1], "01": [2]}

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
