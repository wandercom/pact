"""Regression tests for standards shared by distinct component contracts."""

from __future__ import annotations

import json
from copy import deepcopy

from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract,
    FieldSpec,
    FunctionContract,
    TypeSpec,
    ValidatorSpec,
)
from pact.standards import GlobalStandards, collect_standards, render_standards_brief
from tests.test_project import tmp_project as tmp_project
from tests.test_standards import _make_contract


def _contract(
    component_id: str,
    *inputs: FieldSpec,
    types: list[TypeSpec] | None = None,
) -> ComponentContract:
    func = FunctionContract(
        name=f"check_{component_id}",
        description=f"Check the {component_id}",
        inputs=list(inputs),
        output_type="bool",
    )
    return _make_contract(component_id, types=types, functions=[func])


def _ripeness() -> TypeSpec:
    return TypeSpec(name="Ripeness", kind="enum", variants=["unripe", "ripe"])


def _range_field(name: str, expression: str) -> FieldSpec:
    validator = ValidatorSpec(kind="range", expression=expression)
    return FieldSpec(name=name, type_ref="int", validators=[validator])


def _label(name: str) -> FieldSpec:
    validator = ValidatorSpec(kind="length", expression="2, 8")
    return FieldSpec(name=name, type_ref="str", validators=[validator])


def _mark(name: str) -> FieldSpec:
    validator = ValidatorSpec(kind="regex", expression="^Q$")
    return FieldSpec(name=name, type_ref="str", validators=[validator])


def test_repeated_enum_in_one_contract_is_not_shared():
    contracts = {
        "orchard": _contract("orchard", types=[_ripeness(), _ripeness()]),
        "basket": _contract("basket"),
    }
    before = deepcopy(contracts)
    standards = collect_standards(contracts)

    assert "Ripeness" not in standards.shared_types
    assert contracts == before


def test_repeated_enum_shared_with_basket_keeps_its_definition():
    contracts = {
        "orchard": _contract("orchard", types=[_ripeness(), _ripeness()]),
        "basket": _contract("basket", types=[_ripeness()]),
    }
    standards = collect_standards(contracts)

    assert standards.shared_types == {"Ripeness": "enum(unripe, ripe)"}
    brief = render_standards_brief(standards)
    assert brief.splitlines().count("- `Ripeness`: enum(unripe, ripe)") == 1


def test_range_on_two_inputs_in_one_contract_is_not_common():
    contracts = {
        "orchard": _contract(
            "orchard", _range_field("rows", "1, 7"), _range_field("trees", "1, 7"),
        ),
        "basket": _contract("basket"),
    }
    assert collect_standards(contracts).validators == []


def test_input_and_field_in_one_contract_do_not_add_length_to_brief():
    fruit = TypeSpec(name="Fruit", kind="struct", fields=[_label("variety")])
    contracts = {
        "orchard": _contract("orchard", _label("name"), types=[fruit]),
        "basket": _contract("basket"),
    }
    before = deepcopy(contracts)
    standards = collect_standards(contracts)

    assert "length(2, 8)" not in render_standards_brief(standards)
    assert standards.validators == []
    assert contracts == before


def test_shared_input_and_field_validators_render_once_in_order():
    fruit = TypeSpec(name="Fruit", kind="struct", fields=[_mark("grade"), _label("variety")])
    crate = TypeSpec(
        name="Crate",
        kind="struct",
        fields=[_range_field("capacity", "2, 9"), _mark("stamp"), _label("code")],
    )
    contracts = {
        "orchard": _contract(
            "orchard", _range_field("trees", "2, 9"), _label("name"), types=[fruit],
        ),
        "basket": _contract("basket", types=[crate]),
    }
    standards = collect_standards(contracts)

    assert standards.validators == ["length(2, 8)", "range(2, 9)", "regex(^Q$)"]
    brief = render_standards_brief(standards)
    assert "### Common Validators\n- length(2, 8)\n- range(2, 9)\n- regex(^Q$)" in brief
    assert brief.count("length(2, 8)") == 1


def test_regex_on_two_fruit_fields_stays_local_after_reload(tmp_project: ProjectManager):
    fruit = TypeSpec(name="Fruit", kind="struct", fields=[_mark("grade"), _mark("stamp")])
    contracts = {
        "orchard": _contract("orchard", types=[fruit]),
        "basket": _contract("basket"),
    }
    standards = collect_standards(contracts)
    tmp_project.standards_path.write_text(json.dumps(standards.to_dict()))
    saved = GlobalStandards.from_dict(json.loads(tmp_project.standards_path.read_text()))

    assert saved.validators == []
    assert saved.validators == standards.validators
    assert "regex(^Q$)" not in render_standards_brief(saved)


def test_only_the_range_used_by_both_contracts_is_common():
    orchard = _contract("orchard", _range_field("rows", "1, 7"), _range_field("fruit", "2, 9"))
    orchard.functions.append(FunctionContract(
        name="pick",
        description="Pick fruit from a tree",
        inputs=[_range_field("tree", "1, 7")],
        output_type="int",
    ))
    contracts = {
        "orchard": orchard,
        "basket": _contract("basket", _range_field("capacity", "2, 9")),
    }
    assert collect_standards(contracts).validators == ["range(2, 9)"]
