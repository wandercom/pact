"""Anthropic tool replies must keep contract text intact while repairing containers."""

from __future__ import annotations

import asyncio
import json
from itertools import chain, repeat
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ValidationError

from pact.agents.test_author import _render_focused_contract
from pact.schemas import ComponentContract, FieldSpec, TypeSpec, ValidatorSpec
from tests.test_boundary_register import _equal_entry
from tests.test_validation_retry import _make_backend


@pytest.fixture
def tool_call():
    return AsyncMock()


@pytest.fixture(params=["assess", "assess_with_cache"])
def assess(request, tool_call):
    backend = _make_backend()

    def run(schema, *replies):
        # Repeat the last reply so an unexpected retry exposes the validation error.
        inputs = chain(replies, repeat(replies[-1]))
        tool_call.side_effect = ((reply, "tool_use", 100, 50) for reply in inputs)
        if request.param == "assess_with_cache":
            backend._call_llm_cached = tool_call
            response = backend.assess_with_cache(schema, "prompt", "system", cache_prefix="prefix")
        else:
            backend._call_llm = tool_call
            response = backend.assess(schema, "prompt", "system")

        result, _, _ = asyncio.run(response)
        assert tool_call.await_count == len(replies)
        return result

    return run


def _contract(name: str, **fields) -> dict:
    return {
        "component_id": name.lower(),
        "name": name,
        "description": "Plant contract",
        **fields,
    }


def test_regex_that_looks_like_a_json_array(assess):
    vein = {
        "name": "vein",
        "type_ref": "str",
        "validators": [{"kind": "regex", "expression": "[135]"}],
    }
    fern = {"name": "Fern", "kind": "struct", "fields": [vein]}

    contract = assess(ComponentContract, _contract("Fern", types=[fern]))

    field, = contract.types[0].fields
    assert field.name == "vein"
    assert [(v.kind, v.expression) for v in field.validators] == [("regex", "[135]")]


def test_boundary_literal_on_both_sides(assess, tmp_path):
    entry = _equal_entry(tmp_path, producer_value="[17]", reader_value="[17]")
    entry["sides"][1]["party"] = "moss"
    reply = _contract("Moss", boundary_identifiers=[entry])

    contract = assess(ComponentContract, reply)

    boundary, = contract.boundary_identifiers
    assert [(side.role, side.value) for side in boundary.sides] == [
        ("defines", "[17]"),
        ("consumes", "[17]"),
    ]


def test_default_preserves_quotes_and_whitespace(assess):
    default = '  {"unit":"reed"}  '
    seed = {"name": "seed", "type_ref": "str", "default": default}
    reed = {"name": "Reed", "kind": "struct", "fields": [seed]}

    contract = assess(ComponentContract, _contract("Reed", types=[reed]))

    field, = contract.types[0].fields
    assert field.name == "seed"
    assert field.default == default


def test_enum_variants_preserve_empty_container_literals_in_order(assess):
    petal = {"name": "Petal", "kind": "enum", "variants": ["[]", "{}"]}

    contract = assess(ComponentContract, _contract("Petal", types=[petal]))

    enum, = contract.types
    assert (enum.name, enum.kind) == ("Petal", "enum")
    assert enum.variants == ["[]", "{}"]


def test_actual_array_as_enum_variant_still_fails_after_three_attempts(assess, tool_call):
    petal = {"name": "Petal", "kind": "enum", "variants": [[]]}

    with pytest.raises(ValidationError) as exc:
        assess(ComponentContract, _contract("Petal", types=[petal]))

    assert tool_call.await_count == 3
    assert exc.value.errors()[0]["loc"] == ("types", 0, "variants", 0)


def test_encoded_types_decode_to_models_with_literal_regex(assess):
    field = {
        "name": "stem",
        "type_ref": "str",
        "validators": [{"kind": "regex", "expression": "[246]"}],
    }
    types = json.dumps([{"name": "Bud", "kind": "struct", "fields": [field]}])

    contract = assess(ComponentContract, _contract("Bud", types=types))

    bud, = contract.types
    assert isinstance(bud, TypeSpec)
    assert (bud.name, bud.kind) == ("Bud", "struct")
    stem, = bud.fields
    assert isinstance(stem, FieldSpec)
    assert (stem.name, stem.type_ref) == ("stem", "str")
    validator, = stem.validators
    assert isinstance(validator, ValidatorSpec)
    assert (validator.kind, validator.expression) == ("regex", "[246]")


def test_same_json_text_as_union_label_and_required_mapping(assess):
    class Labels(BaseModel):
        label: str | dict[str, str]
        lookup: dict[str, str]

    text = '{"twig":"[8]"}'
    result = assess(Labels, {"label": text, "lookup": text})

    assert result.label == text
    assert result.lookup == {"twig": "[8]"}


def test_trailing_comma_in_list_under_dictionary_key(assess):
    reply = _contract("Shoot", dependency_contracts={"stem": '["grow",]'})

    contract = assess(ComponentContract, reply)

    assert contract.dependency_contracts == {"stem": ["grow"]}


def test_trailing_comma_repair_leaves_quoted_punctuation_alone(assess):
    encoded = '{"name":"Bark","kind":"struct","description":"a,] b,}",}'

    contract = assess(ComponentContract, _contract("Bark", types=[encoded]))

    assert contract.types[0].description == "a,] b,}"


def _leaf_reply(expression: str) -> dict:
    field = {
        "name": "tip",
        "type_ref": "str",
        "required": False,
        "validators": [{"kind": "regex", "expression": expression}],
    }
    fields = json.dumps([json.dumps(field)])
    # Corrupt only the two facing delimiters in the outer JSON, keeping both escapes.
    fields = fields.replace(r'required\"', r"required\'", 1)
    fields = fields.replace(r'\"validators', r"\'validators", 1)
    assert r"required\': false, \'validators" in fields
    leaf = {"name": "Leaf", "kind": "struct", "description": "[31]", "fields": fields}
    return _contract("Leaf", types=[leaf])


def _assert_leaf(contract: ComponentContract, expression: str) -> None:
    assert contract.component_id == "leaf"
    leaf, = contract.types
    assert (leaf.name, leaf.kind, leaf.description) == ("Leaf", "struct", "[31]")
    tip, = leaf.fields
    assert (tip.name, tip.type_ref) == ("tip", "str")
    assert tip.required is False
    assert [(v.kind, v.expression) for v in tip.validators] == [("regex", expression)]
    assert f"tip validator (regex): {expression}" in _render_focused_contract(contract)


def test_mixed_quotes_keep_required_and_validators_separate(assess):
    contract = assess(ComponentContract, _leaf_reply("[a-z]"))

    _assert_leaf(contract, "[a-z]")


def test_missing_component_id_then_mixed_quote_reply(assess, tool_call):
    missing_id = {"name": "Leaf", "description": "Plant contract"}

    contract = assess(ComponentContract, missing_id, _leaf_reply("[579]"))

    correction = tool_call.await_args_list[1].args[1]
    assert "component_id" in correction
    _assert_leaf(contract, "[579]")
