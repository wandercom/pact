"""Anthropic tool replies must preserve contract text while repairing containers."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import pytest
from pydantic import BaseModel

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
