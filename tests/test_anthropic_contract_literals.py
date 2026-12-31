"""Anthropic tool replies must keep contract text intact while repairing containers."""

from __future__ import annotations

import asyncio
import json
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from enum import StrEnum
from itertools import chain, repeat
from typing import Annotated, Iterable, Literal, NamedTuple
from unittest.mock import AsyncMock

import pytest
from pydantic import (
    AliasChoices, AliasPath, BaseModel, ConfigDict, Field, Json, ValidationError, create_model,
)

from pact.agents.test_author import _render_focused_contract
from pact.decomposer import run_decomposition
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


@pytest.mark.parametrize("encoded", [
    '{"root":"[]","bud":"[]"}',
    """{"root":'[]","bud":"[]'}""",
])
def test_encoded_dependency_lists_keep_both_entries(assess, encoded):
    reply = _contract("Leaf", description="Plant", dependency_contracts=encoded)

    contract = assess(ComponentContract, reply)

    assert contract.dependency_contracts == {"root": [], "bud": []}


def test_escaped_quotes_are_not_a_second_dependency(assess, tool_call):
    invalid = json.dumps({"root": '[]","bud":"[]'})
    first = _contract("Leaf", dependency_contracts=invalid)
    second = _contract("Leaf", dependency_contracts="""{"root":'[]","bud":"[]'}""")

    contract = assess(ComponentContract, first, second)

    assert "dependency_contracts -> root" in tool_call.await_args_list[1].args[1]
    assert contract.dependency_contracts == {"root": [], "bud": []}


def test_repeated_dependency_does_not_hide_a_different_key(assess):
    encoded = """{"root":'[]","bud":"[]',"root":["tip"]}"""

    contract = assess(ComponentContract, _contract("Leaf", dependency_contracts=encoded))

    assert contract.dependency_contracts == {"root": ["tip"], "bud": []}


def test_same_dependency_twice_keeps_the_last_list(assess):
    encoded = r"""{"root":'[]","root":"[\"tip\"]'}"""

    contract = assess(ComponentContract, _contract("Leaf", dependency_contracts=encoded))

    assert contract.dependency_contracts == {"root": ["tip"]}


@pytest.mark.parametrize("space", ["\n", "\t", "\r\n\t"])
def test_mixed_delimiters_do_not_absorb_line_breaks_between_entries(assess, space):
    class Reply(BaseModel):
        field: FieldSpec
        dependencies: dict[str, list[str]]

    field = """{"name":"tip","type_ref":"str","required':false,'validators":[]}"""
    field = field.replace("false,", "false," + space)
    dependencies = r"""{"root":'[]","root":"[\"tip\"]'}""".replace(",", "," + space, 1)

    result = assess(Reply, {"field": field, "dependencies": dependencies})

    assert result.field.required is False
    assert result.dependencies == {"root": ["tip"]}


@pytest.mark.parametrize("encoded", [
    """{"root":'fern","bud":"sprout'}""",
    """{'root":"fern','bud':'sprout"}""",
])
def test_mixed_mapping_values_preserve_distinct_keys(assess, encoded):
    class Labels(BaseModel):
        lookup: dict[str, str]
        alternatives: dict[str, str] | dict[str, list[str]]

    result = assess(Labels, {
        "lookup": encoded,
        "alternatives": """{"root":'[]","bud":"[]'}""",
    })

    assert result.lookup == {"root": "fern", "bud": "sprout"}
    assert result.alternatives == {"root": "[]", "bud": "[]"}


def test_mixed_reply_keeps_a_balanced_json_mapping_entry(assess):
    class Labels(BaseModel):
        lookup: dict[str, str]

    lookup = """{"note":"reed', 'default':'tip",'name':'bud'}"""

    result = assess(Labels, {"lookup": lookup})

    assert result.lookup == {"note": "reed', 'default':'tip", "name": "bud"}


def test_mixed_type_reference_does_not_swallow_an_optional_description(assess):
    class Envelope(BaseModel):
        field: FieldSpec

    field = (
        """{"name":"tip","type_ref":'str","description":"Leaf',"""
        '"required":false,"validators":[]}'
    )

    result = assess(Envelope, {"field": field})

    assert result.field == FieldSpec(name="tip", type_ref="str", description="Leaf", required=False)


def test_balanced_single_quoted_description_cannot_create_validators(assess):
    class Envelope(BaseModel):
        field: FieldSpec

    description = 'bud", "validators":[{"kind":"regex","expression":"a"}], "x":"reed'
    field = """{"name":"tip","type_ref":"str",'description':'""" + description + "'}"

    result = assess(Envelope, {"field": field})

    assert result.field.description == description
    assert result.field.validators == []


def test_mixed_values_follow_the_declared_item_type(assess):
    class Rows(BaseModel):
        groups: list[list[str]]
        objects: dict[str, dict[str, str]]
        counts: dict[str, int]
        flags: dict[str, bool]
        kinds: list[Literal["sprout", "seed"]]
        text: list[str]

    rows = assess(Rows, {
        "groups": """['[]","[]']""",
        "objects": """{"root":'{}","bud":"{}'}""",
        "counts": """{"root":'0","bud":"-1'}""",
        "flags": """{"root":'off","bud":"1'}""",
        "kinds": """['sprout","seed']""",
        "text": """['[]","[]']""",
    })

    assert rows.groups == [[], []]
    assert rows.objects == {"root": {}, "bud": {}}
    assert rows.counts == {"root": 0, "bud": -1}
    assert rows.flags == {"root": False, "bud": True}
    assert rows.kinds == ["sprout", "seed"]
    assert rows.text == ['[]","[]']


def test_mixed_lists_do_not_split_a_neighboring_literal(assess):
    class Group(BaseModel):
        roots: list[str] = []
        stems: list[str] = []
        description: str
        default: str = ""

    class Envelope(BaseModel):
        group: Group

    group = """{"roots":'[]","stems":"[]',"description":"reed', 'default': 'tip"}"""
    result = assess(Envelope, {"group": group})

    assert {"roots", "stems"} <= result.group.model_fields_set
    assert result.group.roots == []
    assert result.group.stems == []
    assert result.group.description == "reed', 'default': 'tip"
    assert result.group.default == ""


@pytest.mark.parametrize("default, expected", [
    (None, ""), (False, "False"), (0, "0"), (-5, "-5"), ({}, "{}"), (["tip"], "['tip']"),
])
def test_default_coercion_does_not_block_later_list_repairs(assess, default, expected):
    field = {"name": "tip", "type_ref": "str", "default": default}
    leaf = {"name": "Leaf", "kind": "struct", "fields": [field]}
    types = json.dumps([leaf])[:-2] + ""","variants":'[]","inner_types":"[]'}]"""

    contract = assess(ComponentContract, _contract("Leaf", types=types))

    item, = contract.types
    assert item.fields[0].default == expected
    assert {"variants", "inner_types"} <= item.model_fields_set
    assert item.variants == item.inner_types == []


def test_error_data_coercion_does_not_block_later_list_repairs(assess):
    error = {
        "name": "Wilt",
        "condition": "dry",
        "error_type": "WiltError",
        "error_data": {"leaf": {"count": 0}, "dry": True},
    }
    grow = {
        "name": "grow", "description": "Plant", "inputs": [], "output_type": "str",
        "error_cases": [error],
    }
    functions = json.dumps([grow])[:-2] + ""","preconditions":'[]","postconditions":"[]'}]"""

    contract = assess(ComponentContract, _contract("Leaf", functions=functions))

    function, = contract.functions
    assert function.error_cases[0].error_data == {"leaf": '{"count": 0}', "dry": "true"}
    assert {"preconditions", "postconditions"} <= function.model_fields_set
    assert function.preconditions == function.postconditions == []


def test_unrelated_text_branch_cannot_block_nested_repairs(assess):
    class Kind(StrEnum):
        label = "label"

    class Label(BaseModel):
        kind: Kind
        value: str

    class Group(BaseModel):
        kind: Literal["group"]
        value: list[int]

    class Choices(BaseModel):
        item: Label | Group
        rows: list[str] | list[list[int]]
        mapping: dict[str, str] | dict[str, list[int]]
        sizes: tuple[str, str] | list[list[int]]
        payload: Json[dict] | list[int]
        labels: list[str] | list[list[int]]

    result = assess(Choices, {
        "item": {"kind": "group", "value": "[1]"},
        "rows": ["[2]", []],
        "mapping": {"root": "[3]", "bud": []},
        "sizes": ["[4]"],
        "payload": "[5]",
        "labels": ["[6]", "[]"],
    })

    assert result.item == Group(kind="group", value=[1])
    assert result.rows == [[2], []]
    assert result.mapping == {"root": [3], "bud": []}
    assert result.sizes == [[4]]
    assert result.payload == [5]
    assert result.labels == ["[6]", "[]"]


def test_union_selection_checks_nested_tags_and_bounds(assess):
    class LabelTag(BaseModel):
        kind: Literal["label"]

    class GroupTag(BaseModel):
        kind: Literal["group"]

    class Label(BaseModel):
        tag: LabelTag
        count: int = Field(le=0)
        value: str

    class Group(BaseModel):
        tag: GroupTag | LabelTag
        count: int
        value: list[int]

    class Choices(BaseModel):
        items: list[Label | Group]

    result = assess(Choices, {"items": [
        {"tag": {"kind": "group"}, "count": 0, "value": "[1]"},
        {"tag": {"kind": "label"}, "count": 1, "value": "[2]"},
        {"tag": {"kind": "label"}, "count": -1, "value": "[3]"},
    ]})

    assert [item.value for item in result.items] == [[1], [2], "[3]"]


def test_text_permissions_must_come_from_a_single_union_branch(assess):
    class Pairs(BaseModel):
        pair: tuple[str, list[int]] | tuple[list[int], str] | tuple[list[int], list[int]]

    result = assess(Pairs, {"pair": ["[1]", "[2]"]})

    assert result.pair == ("[1]", [2])


def test_strict_union_requires_a_native_container(assess):
    @dataclass
    class Label:
        value: str

    class Choices(BaseModel):
        model_config = ConfigDict(strict=True)
        rows: tuple[str, ...] | set[str] | frozenset[str] | deque[str] | list[list[int]]
        mapping: OrderedDict[str, str] | Label | dict[str, list[int]]
        labels: list[str] | list[list[int]]

    result = assess(Choices, {
        "rows": ["[1]"],
        "mapping": {"value": "[2]"},
        "labels": ["[3]"],
    })

    assert result.rows == [[1]]
    assert result.mapping == {"value": [2]}
    assert result.labels == ["[3]"]


def test_set_union_limits_count_distinct_values(assess):
    class Choices(BaseModel):
        unique: Annotated[set[str], Field(min_length=2)] | list[list[int]]
        repeated: Annotated[frozenset[str], Field(max_length=1)] | list[list[int]]

    values = ["[2]", "[2]"]

    result = assess(Choices, {"unique": values, "repeated": values})

    assert result.unique == [[2], [2]]
    assert result.repeated == frozenset({"[2]"})


@pytest.mark.parametrize("key, spelling", [("1", "01"), ("0", "-0")])
def test_mapping_union_limits_count_distinct_validated_keys(assess, key, spelling):
    class Choices(BaseModel):
        distinct: Annotated[dict[int, str], Field(min_length=2)] | dict[str, list[int]]
        repeated: Annotated[dict[int, str], Field(max_length=1)] | dict[str, list[int]]

    values = {key: "[1]", spelling: "[2]"}

    result = assess(Choices, {"distinct": values, "repeated": values})

    assert result.distinct == {key: [1], spelling: [2]}
    assert result.repeated == {int(key): "[2]"}


@pytest.mark.parametrize("reverse", [False, True])
def test_rejected_union_branch_cannot_split_a_literal(assess, reverse):
    class Group(BaseModel):
        label: str
        rows: list[str]
        kind: Literal["group"]

    class Label(BaseModel):
        label: str
        kind: Literal["label"]

    choice = Label | Group if reverse else Group | Label
    envelope = create_model("Envelope", data=(choice, ...))
    data = """{"label":"green', 'rows': [], 'x':'bud",'kind':'label'}"""

    result = assess(envelope, {"data": data})

    assert result.data == Label(label="green', 'rows': [], 'x':'bud", kind="label")


def test_nested_dataclass_and_typed_mapping_repairs(assess):
    @dataclass
    class Bed:
        names: list[str]
        label: str

    class Garden(BaseModel):
        bed: Bed
        rows: OrderedDict[str, list[str]]
        counts: Counter[str]

    result = assess(Garden, {
        "bed": '{"names":"[]","label":"[1]"}',
        "rows": '{"root":"[]","bud":["[2]"]}',
        "counts": '{"bud":-4}',
    })

    assert result.bed == Bed(names=[], label="[1]")
    assert list(result.rows.items()) == [("root", []), ("bud", ["[2]"])]
    assert result.counts == Counter(bud=-4)


def test_named_tuple_items_follow_their_own_schema(assess):
    class Pair(NamedTuple):
        names: list[str]
        label: str

    class Pairs(BaseModel):
        items: Iterable[Pair]

    result = assess(Pairs, {"items": [
        '["[]","[17]"]',
        {"names": '["bud"]', "label": "{}"},
    ]})

    assert list(result.items) == [Pair([], "[17]"), Pair(["bud"], "{}")]


@pytest.mark.parametrize("rows", [
    '[{"label":"[17]","items":"[]"}]',
    ['{"label":"[17]","items":"[]"}'],
    [{"label": "[17]", "items": "[]"}],
])
def test_encoded_containers_on_alias_paths(assess, rows):
    class Record(BaseModel):
        label: str = Field(validation_alias=AliasPath("rows", 0, "label"))
        items: list[str] = Field(validation_alias=AliasPath("rows", -1, "items"))

    reply = {"rows": rows}
    original = json.dumps(reply)

    result = assess(Record, reply)

    assert result.label == "[17]"
    assert result.items == []
    assert json.dumps(reply) == original


def test_an_optional_alias_does_not_turn_a_declared_string_into_an_array(assess):
    class Record(BaseModel):
        rows: str
        first: str | None = Field(None, validation_alias=AliasPath("rows", 0))

    result = assess(Record, {"rows": '["leaf"]'})

    assert result.rows == '["leaf"]'
    assert result.first is None


def test_aliases_share_a_container_without_reinterpreting_text(assess):
    class Record(BaseModel):
        items: list[str] = Field(validation_alias=AliasPath("rows", 0, "items"))
        rows: list[dict]
        labels: list[str]
        first: int | None = Field(None, validation_alias=AliasPath("labels", 0, 0))

    result = assess(Record, {"rows": '[{"items":"[]"}]', "labels": ["[17]"]})

    assert result.items == []
    assert result.rows == [{"items": []}]
    assert result.labels == ["[17]"]
    assert result.first is None


def test_required_alias_can_select_the_container_branch_of_a_union(assess):
    class Record(BaseModel):
        rows: str | list[dict]
        items: list[str] = Field(validation_alias=AliasPath("rows", 0, "items"))

    result = assess(Record, {"rows": '[{"items":"[]"}]'})

    assert result.rows == [{"items": []}]
    assert result.items == []


def test_alias_choices_use_the_repaired_parent_before_reading_its_keys(assess, tool_call):
    class Record(BaseModel):
        field: FieldSpec
        names: list[str] = Field(
            validation_alias=AliasChoices(AliasPath("field", "validators"), "fallback"),
        )

    description = 'bud", "validators":[], "x":"reed'
    field = """{"name":"tip","type_ref":"str",'description':'""" + description + "'}"

    result = assess(Record, {"field": field}, {"field": field, "fallback": '["leaf"]'})

    assert "validators" in tool_call.await_args_list[1].args[1]
    assert result.field.description == description
    assert result.names == ["leaf"]


@pytest.mark.parametrize("description", ["Plant", "[17]"])
def test_decomposition_repairs_children_before_building_the_tree(tool_call, description):
    backend = _make_backend()
    backend._call_llm = tool_call
    reply = {"components": [
        {"id": "plant", "children": '["leaf",]', "description": description},
        {"id": "leaf", "children": "[]"},
    ]}
    tool_call.return_value = (reply, "tool_use", 100, 50)

    result = asyncio.run(run_decomposition(backend, "Split plant", build_mode="hierarchy"))

    tool_call.assert_awaited_once()
    assert result.tree.root_id == "plant"
    assert result.tree.nodes["plant"].description == description
    assert result.tree.nodes["plant"].children == ["leaf"]
    assert result.tree.nodes["leaf"].children == []
    assert result.tree.nodes["leaf"].parent_id == "plant"
    assert reply["components"][0]["children"] == '["leaf",]'


def test_untyped_dictionary_does_not_assume_children_is_a_list(assess):
    class Notes(BaseModel):
        components: list[dict]

    reply = {"components": [{"children": "[17]"}]}

    assert assess(Notes, reply).components == [{"children": "[17]"}]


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
