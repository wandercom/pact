"""Anthropic tool replies must preserve contract text while repairing containers."""

from __future__ import annotations

import asyncio
import json
from collections import Counter, OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum, IntEnum
from typing import Literal
from uuid import UUID

import pytest
from pydantic import AliasChoices, AliasPath, BaseModel, Field, field_validator

from pact.agents.test_author import _render_focused_contract
from pact.contracts import validate_all_contracts
from pact.schemas import ComponentContract, FieldSpec, TypeSpec, ValidatorSpec
from tests.test_boundary_register import _contract, _suite, _tree
from tests.test_validation_retry import _make_backend


def _assess(method, reply, *, schema=ComponentContract, corrected=None):
    backend = _make_backend()
    prompts = []

    async def tool_reply(schema, prompt, *args):
        data = corrected if prompts and corrected is not None else reply
        prompts.append(prompt)
        return deepcopy(data), "tool_use", 100, 50

    if method == "assess_with_cache":
        backend._call_llm_cached = tool_reply
        result, _, _ = asyncio.run(
            backend.assess_with_cache(schema, "Extract", "System", cache_prefix="prefix")
        )
    else:
        backend._call_llm = tool_reply
        result, _, _ = asyncio.run(backend.assess(schema, "Extract", "System"))

    assert len(prompts) == (2 if corrected is not None else 1)
    return result, prompts


def _contract_reply(cid: str, **fields) -> dict:
    data = _contract(cid).model_dump(mode="json", exclude_unset=True)
    data.update(fields)
    return data


def _leaf_reply(expression: str) -> dict:
    field = {
        "name": "tip",
        "type_ref": "str",
        "required": False,
        "validators": [{"kind": "regex", "expression": expression}],
    }
    fields = json.dumps([json.dumps(field)])
    # Change just the two escaped delimiters on either side of the boolean.
    fields = fields.replace(r'required\"', r"required\'", 1)
    fields = fields.replace(r'\"validators', r"\'validators", 1)
    return _contract_reply("leaf", types=[{
        "name": "Leaf", "kind": "struct", "description": "[31]", "fields": fields,
    }])


def _assert_leaf(contract: ComponentContract, expression: str) -> None:
    assert contract.component_id == "leaf"
    leaf, = contract.types
    assert (leaf.name, leaf.kind, leaf.description) == ("Leaf", "struct", "[31]")
    tip, = leaf.fields
    assert (tip.name, tip.type_ref) == ("tip", "str")
    assert tip.required is False
    assert tip.validators == [ValidatorSpec(kind="regex", expression=expression)]
    assert expression in _render_focused_contract(contract)


@pytest.mark.parametrize("method", ["assess", "assess_with_cache"])
class TestAnthropicContractLiterals:
    @pytest.mark.parametrize("name, expression, encoded", [
        ("Fern", "[135]", False),
        ("Bud", "[246]", True),
    ])
    def test_regex_in_native_and_encoded_types(self, method, name, expression, encoded):
        types = [{
            "name": name,
            "kind": "struct",
            "fields": [{
                "name": "vein",
                "type_ref": "str",
                "validators": [{"kind": "regex", "expression": expression}],
            }],
        }]
        reply = _contract_reply(name.lower(), types=json.dumps(types) if encoded else types)

        contract, _ = _assess(method, reply)

        struct, = contract.types
        assert isinstance(struct, TypeSpec)
        assert (struct.name, struct.kind) == (name, "struct")
        field, = struct.fields
        assert isinstance(field, FieldSpec)
        assert (field.name, field.type_ref) == ("vein", "str")
        validator, = field.validators
        assert isinstance(validator, ValidatorSpec)
        assert (validator.kind, validator.expression) == ("regex", expression)

    def test_string_default_keeps_spacing_and_quotes(self, method):
        default = '  {"unit":"reed"}  '
        reply = _contract_reply("reed", types=[{
            "name": "Reed", "kind": "struct",
            "fields": [{"name": "seed", "type_ref": "str", "default": default}],
        }])

        contract, _ = _assess(method, reply)

        seed, = contract.types[0].fields
        assert seed.name == "seed"
        assert seed.default == default

    def test_boundary_values_on_both_sides_remain_text(self, method):
        reply = _contract_reply("moss", boundary_identifiers=[{
            "id": "frond", "kind": "field", "relation": "equal",
            "sides": [
                {"party": "external:fern", "role": "defines", "value": "[17]"},
                {"party": "moss", "role": "consumes", "value": "[17]"},
            ],
        }])

        contract, _ = _assess(method, reply)

        frond, = contract.boundary_identifiers
        assert frond.id == "frond"
        assert [(side.role, side.value) for side in frond.sides] == [
            ("defines", "[17]"), ("consumes", "[17]"),
        ]

    def test_trailing_comma_repair_preserves_enum_literals(self, method):
        reply = _contract_reply("petal", types=[{
            "name": "Petal", "kind": "enum",
            "variants": """["[]","{}","bud's","end,]",]""",
        }])

        contract, _ = _assess(method, reply)

        petal, = contract.types
        assert (petal.name, petal.kind) == ("Petal", "enum")
        assert petal.variants == ["[]", "{}", "bud's", "end,]"]

    @pytest.mark.parametrize("encoded, expected", [
        ("""["tip', 'bud's", 'leaf']""", ["tip", "bud's", "leaf"]),
        ("""["tip", "bud's", "leaf"]""", ["tip", "bud's", "leaf"]),
        ("""["tip', 'bud's", "leaf",]""", ["tip', 'bud's", "leaf"]),
        ("""["rocks', buds", 'leaf']""", ["rocks', buds", "leaf"]),
        ("""["tip', 'bud's", "rocks', buds", 'leaf']""",
         ["tip", "bud's", "rocks', buds", "leaf"]),
        ("""["tip', 'bud's", "trees', or reeds' stems", 'leaf']""",
         ["tip", "bud's", "trees', or reeds' stems", "leaf"]),
        ("""["tip', 'bud's", "trees', 12 inches", "end',]", 'leaf']""",
         ["tip", "bud's", "trees', 12 inches", "end',]", "leaf"]),
        (r"""['[reed\'s]']""", ["[reed's]"]),
        ("""["[reed's]"]""", ["[reed's]"]),
        (r"""['[reed\\\'s]']""", [r"[reed\'s]"]),
    ])
    def test_variant_delimiters_and_literal_apostrophes(self, method, encoded, expected):
        reply = _contract_reply("petal", types=[{
            "name": "Petal", "kind": "enum", "variants": encoded,
        }])

        contract, _ = _assess(method, reply)

        assert contract.types[0].variants == expected

    def test_escaped_delimiters_only_repaired_for_nested_containers(self, method):
        class Envelope(BaseModel):
            labels: list[str]
            rows: list[list[str]]

        encoded = r"""["[\"tip\', \'bud\"]"]"""
        result, _ = _assess(method, {"labels": encoded, "rows": encoded}, schema=Envelope)

        assert result.labels == ["""["tip', 'bud"]"""]
        assert result.rows == [["tip", "bud"]]

    def test_escaped_apostrophe_next_to_escaped_delimiters(self, method):
        class Envelope(BaseModel):
            rows: list[dict[str, str]]

        rows = r"""["{\"label\":\"[reed\'s]\",\"notes\': \'one\"}"]"""
        result, _ = _assess(method, {"rows": rows}, schema=Envelope)

        assert result.rows == [{"label": "[reed's]", "notes": "one"}]

    def test_escaped_apostrophe_does_not_split_other_literal_text(self, method):
        class Envelope(BaseModel):
            rows: list[list[str]]

        rows = r"""["[\"tip', 'bud\", \"[reed\'s]\"]"]"""
        result, _ = _assess(method, {"rows": rows}, schema=Envelope)

        assert result.rows == [["tip', 'bud", "[reed's]"]]

    def test_mixed_delimiters_at_two_levels(self, method):
        class Envelope(BaseModel):
            rows: list[list[str]]
            dependencies: dict[str, list[str]]

        reply = {
            "rows": r"""["[\"tip\', \'bud\"]', '[\"stem\"]"]""",
            "dependencies": r"""{"root":"[\"tip\']','external:bud':'[\"twig\"]"}""",
        }
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.rows == [["tip", "bud"], ["stem"]]
        assert result.dependencies == {"root": ["tip"], "external:bud": ["twig"]}

    @pytest.mark.parametrize("rows, expected", [
        (r"""["[\"tip\', \'bud\", \"tip', 'bud\", \"[reed\'s]\",]"]""",
         ["tip", "bud", "tip', 'bud", "[reed's]"]),
        (r"""["[\"tip\', \'bud\", \"end\',]\"]"]""", ["tip", "bud", "end',]"]),
        (r"""["[\"tip\'\u0020,\u0020\'bud\"]"]""", ["tip", "bud"]),
    ])
    def test_only_escaped_inner_delimiters_split_a_valid_literal(self, method, rows, expected):
        class Envelope(BaseModel):
            rows: list[list[str]]

        result, _ = _assess(method, {"rows": rows}, schema=Envelope)

        assert result.rows == [expected]

    @pytest.mark.parametrize("payload", [
        '[{"rows": ["tip"]}]',
        [{"rows": ["tip"]}],
    ])
    def test_alias_path_through_list_and_object(self, method, payload):
        class Envelope(BaseModel):
            rows: list[str] = Field(validation_alias=AliasPath("payload", 0, "rows"))

        result, _ = _assess(method, {"payload": payload}, schema=Envelope)

        assert result.rows == ["tip"]

    def test_alias_path_without_pydantic_lookup_helper(self, method, monkeypatch):
        class Envelope(BaseModel):
            rows: list[str] = Field(validation_alias=AliasPath("payload", "rows"))

        # Pydantic 2.6 has AliasPath.path but no search_dict_for_path.
        monkeypatch.delattr(AliasPath, "search_dict_for_path", raising=False)
        reply = {"payload": {"rows": '["[8]"]'}}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.rows == ["[8]"]

    @pytest.mark.parametrize("payload, expected", [
        (json.dumps([json.dumps({"Rows": '["[8]"]'})]), ["[8]"]),
        (json.dumps([{"Rows": None}]), None),
        (json.dumps([{"rows": "[]"}]), ["fallback"]),
        ("[]", ["fallback"]),
        (None, ["fallback"]),
    ])
    def test_alias_choice_uses_first_present_path(self, method, payload, expected):
        class Envelope(BaseModel):
            rows: list[str] | None = Field(
                validation_alias=AliasChoices(AliasPath("payload", -1, "Rows"), "backup"),
            )

        reply = {"payload": payload, "backup": '["fallback"]'}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.rows == expected

    @pytest.mark.parametrize("payload", [
        r"""["{\"tag\':false, \'Rows\":[\"tip\"]}"]""",
        r"""["{\"tag\":false, \"Rows\":[\"tip\"]}"]""",
        [{"tag": False, "Rows": ["tip"]}],
    ])
    def test_alias_choice_through_stringified_object(self, method, payload):
        type Rows[T] = list[T]

        class Envelope(BaseModel):
            rows: Rows[str] = Field(
                validation_alias=AliasChoices(AliasPath("payload", 0, "Rows"), "backup"),
            )

        reply = {"payload": payload, "backup": '["fallback"]'}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.rows == ["tip"]

    def test_alias_choice_cannot_traverse_a_text_field(self, method):
        class Envelope(BaseModel):
            rows: list[str] = Field(
                validation_alias=AliasChoices(AliasPath("payload", "rows"), "backup"),
            )
            payload: str

        text = '{"rows":["tip"]}'
        reply = {"payload": text, "backup": '["fallback"]'}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.payload == text
        assert result.rows == ["fallback"]

    def test_alias_path_in_a_shared_native_container(self, method):
        class Envelope(BaseModel):
            payload: object
            rows: list[str] = Field(validation_alias=AliasPath("payload", "rows"))

        reply = {"payload": {"label": "[8]", "rows": '["tip"]'}}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.rows == ["tip"]
        assert result.payload == {"label": "[8]", "rows": ["tip"]}

    @pytest.mark.parametrize("nested", [False, True])
    def test_literal_tag_selects_the_alias_value_type(self, method, nested):
        tag = AliasPath("payload", "kind") if nested else "kind"
        value = AliasPath("payload", "value") if nested else "value"
        seen = []

        class Label(BaseModel):
            kind: Literal["text"] = Field(validation_alias=tag)
            data: str = Field(validation_alias=value)

            @field_validator("kind")
            @classmethod
            def record(cls, kind):
                seen.append(kind)
                return kind

        class Rows(BaseModel):
            kind: Literal["rows"] = Field(validation_alias=tag)
            data: list[str] = Field(validation_alias=value)

        class Envelope(BaseModel):
            items: list[Label | Rows]

        text = '["tip"]'
        items = [{"kind": kind, "value": text} for kind in ("text", "rows")]
        if nested:
            items = [{"payload": json.dumps(item)} for item in items]
        result, _ = _assess(method, {"items": items}, schema=Envelope)

        assert [item.data for item in result.items] == [text, ["tip"]]
        assert seen == ["text"]

    @pytest.mark.parametrize("rows", ['["tip"]', ["tip"]])
    def test_parameterized_list_alias(self, method, rows):
        type Rows[T] = list[T]

        class Envelope(BaseModel):
            rows: Rows[str]

        result, _ = _assess(method, {"rows": rows}, schema=Envelope)

        assert result.rows == ["tip"]

    def test_alias_arguments_follow_nested_values_and_text_unions(self, method):
        type Rows[T] = list[T]
        type Lookup[V, K] = dict[K, Rows[V]]

        class Envelope(BaseModel):
            lookup: Lookup[Rows[str], str]
            label: Rows[str] | str

        text = '["[8]"]'
        reply = {"lookup": json.dumps({"twig": json.dumps([text])}), "label": text}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.lookup == {"twig": [["[8]"]]}
        assert result.label == text

    def test_quoted_and_bounded_alias_parameters(self, method):
        type Rows[T] = list["T"]
        type Groups[T: list[str]] = list[T]

        class Envelope(BaseModel):
            rows: Rows[list[str]]
            groups: Groups
            labels: Rows[str]

        text = '["tip"]'
        reply = {"rows": [text], "groups": [text], "labels": [text]}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.rows == [["tip"]]
        assert result.groups == [["tip"]]
        assert result.labels == [text]

    def test_alias_parameter_in_a_quoted_reference(self, method):
        type Rows[T] = list[T]
        type Groups[T] = list["Rows[T]"]

        class Envelope(BaseModel):
            groups: Groups[str]

        reply = {"groups": ['["tip"]', ["[8]"]]}
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.groups == [["tip"], ["[8]"]]

    def test_alias_of_structured_collections(self, method):
        @dataclass
        class Row:
            name: str
            tags: list[str]

        type Groups[T] = OrderedDict[str, deque[T]]

        class Envelope(BaseModel):
            groups: Groups[Row]
            counts: Counter[str]

        row = json.dumps({"name": "tip", "tags": '["bud"]'})
        groups = {"A": json.dumps([row]), "a": "[]"}
        reply = {"groups": json.dumps(groups), "counts": '{"A": -1, "a": 0}'}
        result, _ = _assess(method, reply, schema=Envelope)

        assert list(result.groups.items()) == [("A", deque([Row("tip", ["bud"])])), ("a", deque())]
        assert dict(result.counts) == {"A": -1, "a": 0}

    def test_alias_union_requires_a_list_unless_the_text_is_allowed(self, method):
        class Label(str, Enum):
            TIP = "[8]"

        class Code(IntEnum):
            TIP = 1

        type Rows[T] = T | list[str]

        class Envelope(BaseModel):
            label: Rows[Label]
            other: Rows[Label]
            code: Rows[Code]
            quantity: Rows[Decimal]
            identifier: Rows[UUID]
            day: Rows[date]
            when: Rows[datetime]

        reply = dict.fromkeys(Envelope.model_fields, '["tip"]')
        reply["label"] = "[8]"
        result, _ = _assess(method, reply, schema=Envelope)

        assert result.label is Label.TIP
        for key in ("other", "code", "quantity", "identifier", "day", "when"):
            assert getattr(result, key) == ["tip"]

    def test_same_text_in_union_and_required_mapping(self, method):
        class Envelope(BaseModel):
            label: dict[str, str] | str
            lookup: dict[str, str]

        text = '{"twig":"[8]"}'
        result, _ = _assess(method, {"label": text, "lookup": text}, schema=Envelope)

        assert result.label == text
        assert result.lookup == {"twig": "[8]"}

    def test_mixed_escaped_quotes_keep_optional_field_and_validator(self, method):
        contract, _ = _assess(method, _leaf_reply("[a-z]"))

        _assert_leaf(contract, "[a-z]")

    def test_missing_component_id_retries_with_the_same_mixed_quotes(self, method):
        corrected = _leaf_reply("[579]")
        first = corrected.copy()
        del first["component_id"]

        contract, prompts = _assess(method, first, corrected=corrected)

        assert prompts[1].count("- Field ") == 1
        assert "Field 'component_id'" in prompts[1]
        assert "error type: missing" in prompts[1]
        _assert_leaf(contract, "[579]")

    def test_mixed_quotes_keep_external_dependency_visible_to_gate(self, method, tmp_path):
        text = """{"root":['tip"],"external:bud":["twig']}"""
        reply = _contract_reply("leaf", description=text, dependency_contracts=text)

        contract, _ = _assess(method, reply)

        assert contract.description == text
        assert contract.dependency_contracts == {"root": ["tip"], "external:bud": ["twig"]}
        gate = validate_all_contracts(
            _tree("leaf"), {"leaf": contract}, {"leaf": _suite("leaf")}, tmp_path,
        )
        assert not gate.passed
        error, = gate.details
        assert "UNREGISTERED boundary" in error
        assert "dependency_contracts" in error
        assert "external:bud" in error
