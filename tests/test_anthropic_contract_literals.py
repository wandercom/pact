"""Anthropic tool replies must keep contract text intact while repairing containers."""

from __future__ import annotations

import asyncio
import json
from itertools import chain, repeat
from unittest.mock import AsyncMock

import pytest
from pydantic import AliasPath, BaseModel, ConfigDict, Field, ValidationError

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


class _FieldRegistry(BaseModel):
    fields: dict[str, FieldSpec]


@pytest.mark.parametrize("retry", [False, True])
def test_mixed_model_keys_inside_encoded_dictionary(assess, tool_call, retry):
    fields = (
        """{"leaf":{"name":"tip","type_ref":"str","required':false,'validators":"""
        """[{'kind':'regex','expression':'[a-z]'}]}}"""
    )
    replies = [{}, {"fields": fields}] if retry else [{"fields": fields}]

    registry = assess(_FieldRegistry, *replies)

    if retry:
        assert "fields" in tool_call.await_args_list[1].args[1]
    tip = registry.fields["leaf"]
    assert tip.required is False
    assert [(v.kind, v.expression) for v in tip.validators] == [("regex", "[a-z]")]
    leaf = TypeSpec(name="Leaf", kind="struct", fields=[tip])
    contract = ComponentContract(**_contract("Leaf", types=[leaf]))
    assert "tip validator (regex): [a-z]" in _render_focused_contract(contract)


def test_quoted_dictionary_key_can_contain_apparent_field_delimiters(assess):
    fields = """{"leaf':false,'twig":{"name":"tip","type_ref":"str","required":false},}"""

    registry = assess(_FieldRegistry, {"fields": fields})

    assert list(registry.fields) == ["leaf':false,'twig"]
    assert registry.fields["leaf':false,'twig"].required is False


def test_literal_dictionary_key_and_mixed_model_keys_in_same_reply(assess):
    fields = (
        """{"leaf':false,'twig":{"name":"tip","type_ref":"str","required':false,'validators":"""
        """[{'kind':'regex','expression':'[a-z]'}]}}"""
    )

    registry = assess(_FieldRegistry, {"fields": fields})

    assert list(registry.fields) == ["leaf':false,'twig"]
    tip = registry.fields["leaf':false,'twig"]
    assert tip.required is False
    assert [(v.kind, v.expression) for v in tip.validators] == [("regex", "[a-z]")]


@pytest.mark.parametrize("field", [
    """{"name":"tip','type_ref':'str",'required':false,"description":"Plant"}""",
    """{"name":'tip","type_ref":"str',"required':false,"description":"Plant"}""",
    """{"name":"tip","type_ref":"str","required":true,'required':false,"description":"Plant"}""",
])
def test_mixed_delimiters_keep_required_model_fields(assess, field):
    registry = assess(_FieldRegistry, {"fields": '{"leaf":' + field + "}"})

    tip = registry.fields["leaf"]
    assert (tip.name, tip.type_ref, tip.description) == ("tip", "str", "Plant")
    assert tip.required is False


def test_mixed_value_delimiters_do_not_swallow_a_closing_array(assess):
    fields = (
        '{"leaf":{"name":"tip","type_ref":"str","required":false,"validators":'
        """[{"kind":"regex","expression":"[a-z]'}],'description':'Plant"}}"""
    )

    registry = assess(_FieldRegistry, {"fields": fields})

    tip = registry.fields["leaf"]
    assert tip.required is False
    assert tip.description == "Plant"
    assert [(v.kind, v.expression) for v in tip.validators] == [("regex", "[a-z]")]


@pytest.mark.parametrize("description", [
    "bud', 'required': true, 'tail':'reed",
    'bud", "required": true, "tail":"reed',
])
def test_balanced_description_cannot_replace_a_field(assess, description):
    quote = '"' if "'" in description else "'"
    fields = (
        """{"leaf":{"name":"tip","type_ref":"str","required":false,'description':"""
        + quote + description + quote + "}}"
    )

    registry = assess(_FieldRegistry, {"fields": fields})

    tip = registry.fields["leaf"]
    assert tip.description == description
    assert tip.required is False


def test_mixed_values_respect_collection_lengths(assess):
    class Groups(BaseModel):
        fixed: tuple[str, str, str]
        names: list[str] = Field(min_length=3)
        labels: dict[str, str] = Field(min_length=3)
        text: list[str]

    groups = assess(Groups, {
        "fixed": """["one','two",'three']""",
        "names": """['one","two','three"]""",
        "labels": """{'a':"reed','b':'leaf","c':'moss"}""",
        "text": """["one','two",'three']""",
    })

    assert groups.fixed == ("one", "two", "three")
    assert groups.names == ["one", "two", "three"]
    assert groups.labels == {"a": "reed", "b": "leaf", "c": "moss"}
    assert groups.text == ["one','two", "three"]


@pytest.mark.parametrize("index", [0, -1])
def test_mixed_keys_under_an_alias_path_in_an_encoded_model(assess, index):
    class Group(BaseModel):
        leaves: dict[str, FieldSpec] = Field(validation_alias=AliasPath("args", index, "holder"))

    class Envelope(BaseModel):
        group: Group

    group = (
        """{"args":[{"holder":{"leaf':false,'twig":{"name":"tip","type_ref":"str","required':"""
        """false,'validators":[{'kind':'regex','expression':'[a-z]'}]}}}]}"""
    )

    result = assess(Envelope, {"group": group})

    assert list(result.group.leaves) == ["leaf':false,'twig"]
    tip = result.group.leaves["leaf':false,'twig"]
    assert tip.required is False
    assert [(v.kind, v.expression) for v in tip.validators] == [("regex", "[a-z]")]


def test_mixed_quotes_cannot_absorb_a_following_dictionary_entry(assess):
    fields = (
        """{"a":{"name":"one","type_ref":"str","description":'bud"},"b":"""
        """{"type_ref":"int","name":"two'}}"""
    )

    registry = assess(_FieldRegistry, {"fields": fields})

    assert list(registry.fields) == ["a", "b"]
    assert registry.fields["a"] == FieldSpec(name="one", type_ref="str", description="bud")
    assert registry.fields["b"] == FieldSpec(name="two", type_ref="int")


def test_quoted_alias_and_typed_extra_keep_their_own_model_keys(assess):
    class Catalog(BaseModel):
        model_config = ConfigDict(extra="allow")
        __pydantic_extra__: dict[str, FieldSpec]
        leaf: FieldSpec = Field(alias="leaf':false,'twig")

    class Envelope(BaseModel):
        row: Catalog

    field = """{"name":"tip",'type_ref':'str',"required':false,'validators":[]}"""
    row = f"""{{"leaf':false,'twig":{field},"bud':false,'stem":{field}}}"""

    result = assess(Envelope, {"row": row})

    assert result.row.leaf.required is False
    assert result.row.model_extra is not None
    assert list(result.row.model_extra) == ["bud':false,'stem"]
    assert result.row.model_extra["bud':false,'stem"].required is False


def test_recovering_a_required_key_does_not_split_another_value(assess):
    fields = (
        """{"leaf":{"name":"tip','type_ref':'str","required':false,"""
        """'description':"reed', 'default': 'tip"}}"""
    )

    registry = assess(_FieldRegistry, {"fields": fields})

    tip = registry.fields["leaf"]
    assert (tip.name, tip.type_ref, tip.required) == ("tip", "str", False)
    assert tip.description == "reed', 'default': 'tip"
    assert tip.default == ""


def test_trailing_comma_does_not_hide_mixed_model_keys(assess):
    fields = (
        """{"leaf":{"name":"tip","type_ref":"str","required':false,'validators":"""
        '[{"kind":"regex","expression":"[a-z]"}],}}'
    )

    registry = assess(_FieldRegistry, {"fields": fields})

    tip = registry.fields["leaf"]
    assert tip.required is False
    assert [(v.kind, v.expression) for v in tip.validators] == [("regex", "[a-z]")]


def test_repairing_an_encoded_collection_preserves_neighboring_text(assess):
    class Group(BaseModel):
        names: list[str] = Field(min_length=3)
        description: str
        default: str = ""

    class Envelope(BaseModel):
        group: Group

    group = """{"names":["one','two",'three'],"description":"reed', 'default': 'tip"}"""

    result = assess(Envelope, {"group": group})

    assert result.group.names == ["one", "two", "three"]
    assert result.group.description == "reed', 'default': 'tip"
    assert result.group.default == ""


@pytest.mark.parametrize("name_key", ['"name"', "'name'"])
def test_quoted_description_cannot_create_nested_validators(assess, name_key):
    description = "bud', 'validators': [{'kind':'regex','expression':'a'}], 'x':'reed"
    fields = (
        '{"leaf":{' + name_key + ':"tip","type_ref":"str","description":'
        + json.dumps(description) + ",}}"
    )

    registry = assess(_FieldRegistry, {"fields": fields})

    tip = registry.fields["leaf"]
    assert tip.description == description
    assert tip.validators == []


def test_missing_field_cannot_be_recovered_by_overwriting_another(assess, tool_call):
    description = "bud', 'required': true, 'type_ref':'reed"
    fields = (
        """{"leaf":{"name":"tip","required":false,'description':"""
        + json.dumps(description) + "}}"
    )
    corrected = fields.replace('"name":"tip"', '"name":"tip","type_ref":"str"')

    registry = assess(_FieldRegistry, {"fields": fields}, {"fields": corrected})

    assert "type_ref" in tool_call.await_args_list[1].args[1]
    tip = registry.fields["leaf"]
    assert tip.type_ref == "str"
    assert tip.required is False
    assert tip.description == description


@pytest.mark.parametrize("key,value", [
    ("required':true,'unknown", 0),
    ("unknown':0,'required", True),
])
def test_trailing_comma_cannot_make_an_ignored_key_overwrite_a_field(assess, key, value):
    field = {"name": "tip", "type_ref": "str", "required": False, key: value}
    fields = '{"leaf":' + json.dumps(field, separators=(",", ":"))[:-1] + ",}}"

    registry = assess(_FieldRegistry, {"fields": fields})

    assert registry.fields["leaf"].required is False
