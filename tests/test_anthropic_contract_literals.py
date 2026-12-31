"""Anthropic tool replies can contain both encoded containers and literal JSON text."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest

from pact.schemas import ComponentContract, FieldSpec, TypeSpec, ValidatorSpec
from tests.test_boundary_register import _contract, _equal_entry
from tests.test_validation_retry import _make_backend


def _assess(data: dict, *, cached: bool) -> ComponentContract:
    backend = _make_backend()
    method = "_call_llm_cached" if cached else "_call_llm"
    reply = (data, "tool_use", 100, 50)
    with patch.object(backend, method, return_value=reply) as call:
        if cached:
            request = backend.assess_with_cache(
                ComponentContract, "prompt", "system", cache_prefix="x" * 400,
            )
        else:
            request = backend.assess(ComponentContract, "prompt", "system")
        result, _, _ = asyncio.run(request)

    call.assert_called_once()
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
        scale = TypeSpec(name="Scale", kind="struct", fields=[field])
        data = _contract("scale", types=[scale]).model_dump(mode="json")

        result = _assess(data, cached=cached)

        assert result.types[0].fields[0].default == '{"unit":"reed"}'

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
