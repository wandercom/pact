"""Specificity warnings for function inputs and struct fields."""

from __future__ import annotations

import pytest

from pact.contracts import validate_all_contracts
from pact.quality import audit_contract_specificity
from pact.schemas import (
    ComponentContract,
    DecompositionNode,
    DecompositionTree,
    FieldSpec,
    FunctionContract,
    TypeSpec,
    ValidatorSpec,
)
from tests.test_contracts import _make_contract, _make_test_suite


@pytest.fixture
def crate() -> ComponentContract:
    contract = _make_contract(
        component_id="crate", name="Crate",
        types=[
            TypeSpec(name="Label", kind="struct", fields=[
                FieldSpec(name="code", type_ref="str"),
                FieldSpec(name="text", type_ref="str", required=False, description="Second line"),
            ]),
            TypeSpec(name="Parcel", kind="struct", fields=[
                FieldSpec(name="weight", type_ref="int"),
            ]),
        ],
    )
    contract.functions[0].inputs = [
        FieldSpec(name="label", type_ref="str", description="Text to print on the parcel"),
        FieldSpec(name="mode", type_ref="str", required=False),
    ]
    return contract


class TestFieldSpecificity:
    def test_input_description(self, crate):
        crate.functions[0].inputs[0].description = "properly handle damaged labels"

        warnings = audit_contract_specificity(crate)

        assert len(warnings) == 1
        assert "in crate.functions[0].inputs[0].description: 'properly handle'" in warnings[0]

    def test_input_validator_error_message(self, crate):
        crate.functions[0].inputs[1].validators = [
            ValidatorSpec(
                kind="regex", expression="^(print|preview)$",
                error_message="use appropriate validation",
            ),
        ]

        warnings = audit_contract_specificity(crate)

        assert len(warnings) == 1
        path = "crate.functions[0].inputs[1].validators[0].error_message"
        assert f"in {path}: 'appropriate validation'" in warnings[0]

    def test_struct_field_description(self, crate):
        crate.types[0].fields[1].description = "apply industry standard rules"

        warnings = audit_contract_specificity(crate)

        assert len(warnings) == 1
        assert "in crate.types[0].fields[1].description: 'industry standard'" in warnings[0]

    def test_struct_field_validator_error_message(self, crate):
        crate.types[1].fields[0].validators = [
            ValidatorSpec(
                kind="range", expression="weight > 0", error_message="Weight must be positive",
            ),
            ValidatorSpec(
                kind="range", expression="weight <= 50", error_message="reject as needed",
            ),
        ]

        warnings = audit_contract_specificity(crate)

        assert len(warnings) == 1
        path = "crate.types[1].fields[0].validators[1].error_message"
        assert f"in {path}: 'as needed'" in warnings[0]

    def test_field_description_and_validator_produce_separate_warnings(self, crate):
        field = crate.types[0].fields[0]
        field.description = "Follow best practice for label codes"
        field.validators = [
            ValidatorSpec(
                kind="regex", expression="^[A-Z]+$", error_message="Use letters and more",
            ),
        ]

        warnings = audit_contract_specificity(crate)

        assert len(warnings) == 2
        description = "in crate.types[0].fields[0].description: 'best practice'"
        message = "in crate.types[0].fields[0].validators[0].error_message: 'and more'"
        assert any(description in w and message not in w for w in warnings)
        assert any(message in w and description not in w for w in warnings)

    def test_repeated_validator_message_keeps_both_locations(self, crate):
        letters = ValidatorSpec(
            kind="regex", expression="^[a-z]+$", error_message="use appropriate handling",
        )
        crate.functions[0].inputs[1].validators = [
            ValidatorSpec(kind="length", expression="len(mode) <= 20"),
            letters,
        ]
        crate.types[0].fields[1].validators = [letters.model_copy()]

        warnings = audit_contract_specificity(crate)

        assert len(warnings) == 2
        input_path = "crate.functions[0].inputs[1].validators[1].error_message"
        field_path = "crate.types[0].fields[1].validators[0].error_message"
        assert any(f"in {input_path}: 'appropriate handling'" in w for w in warnings)
        assert any(f"in {field_path}: 'appropriate handling'" in w for w in warnings)

    def test_defaults_are_ignored_and_unchanged(self, crate):
        crate.functions[0].inputs[1].default = "print as needed"
        crate.types[0].fields[1].default = "best practice"
        before = crate.model_dump()

        assert audit_contract_specificity(crate) == []
        assert crate.model_dump() == before

    def test_validator_expressions_are_ignored_and_unchanged(self, crate):
        crate.functions[0].inputs[1].validators = [
            ValidatorSpec(kind="regex", expression="^(always|as needed)$"),
        ]
        crate.types[0].fields[1].validators = [
            ValidatorSpec(kind="regex", expression="^labels and more$"),
        ]
        before = crate.model_dump()

        assert audit_contract_specificity(crate) == []
        assert crate.model_dump() == before

    def test_field_warnings_are_advisory(self, crate, caplog):
        crate.functions.append(FunctionContract(
            name="print_label", description="Print a label", output_type="str",
            inputs=[FieldSpec(name="text", type_ref="str", description="Print As Needed")],
        ))
        crate.types[0].fields[0].validators = [
            ValidatorSpec(
                kind="regex", expression="^[A-Z]+$", error_message="use appropriate validation",
            ),
        ]
        tree = DecompositionTree(
            root_id="crate",
            nodes={
                "crate": DecompositionNode(
                    component_id="crate", name="Crate", description="Label printing",
                ),
            },
        )
        suites = {"crate": _make_test_suite("crate")}

        gate = validate_all_contracts(tree, {"crate": crate}, suites)

        assert gate.passed, gate.details
        assert "in crate.functions[1].inputs[0].description: 'As Needed'" in caplog.text
        path = "crate.types[0].fields[0].validators[0].error_message"
        assert f"in {path}: 'appropriate validation'" in caplog.text
