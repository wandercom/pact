"""A contract that names an external party fails the gate until it is registered.

Source of every expected result: README.md, "Boundary Register: Never Assume an
Identifier". Contracts that declare `external:<system>` dependencies or targets
fail validation until a register entry covers them, and projects with no
cross-boundary usage are unaffected.

Each test runs the real public gate three times on one project, changing one
thing at a time: no external reference (passes), the reference added (fails and
names the party), and a register entry added (passes again). The first and last
runs show that the missing registration is the only cause of the failure.
"""

import hashlib
from pathlib import Path

import yaml

from pact.contracts import validate_all_contracts
from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    FunctionContract,
    GateResult,
    SideEffect,
    SideEffectKind,
    TestCase,
)

COMPONENT = "entry_writer"
EXTERNAL = "external:ledger-system"


def _run_gate(
    project: Path,
    *,
    dependencies: tuple[str, ...] = (),
    dependency_contracts: dict[str, list[str]] | None = None,
    effects: tuple[SideEffect, ...] = (),
) -> GateResult:
    """Run the gate on a one-component project that is valid apart from the arguments."""
    contract = ComponentContract(
        component_id=COMPONENT,
        name="Entry writer",
        description="Records entries",
        dependencies=list(dependencies),
        dependency_contracts=dependency_contracts or {},
        functions=[
            FunctionContract(
                name="record_entry",
                description="Record one entry",
                inputs=[],
                output_type="bool",
                structured_side_effects=list(effects),
            )
        ],
    )
    suite = ContractTestSuite(
        component_id=COMPONENT,
        contract_version=1,
        test_cases=[
            TestCase(
                id="records-entry",
                description="An entry is recorded",
                function="record_entry",
                category="happy_path",
            )
        ],
        generated_code="def test_records_entry():\n    assert record_entry() is True\n",
    )
    tree = DecompositionTree(
        root_id=COMPONENT,
        nodes={
            COMPONENT: DecompositionNode(
                component_id=COMPONENT,
                name="Entry writer",
                description="Records entries",
            )
        },
    )
    return validate_all_contracts(
        tree, {COMPONENT: contract}, {COMPONENT: suite}, project_dir=project
    )


def _register_external_party(project: Path) -> None:
    """Register one identifier shared by the component and the external party."""
    value = "entry-journal"
    content = f"journal: {value}\n".encode()
    (project / "journal.txt").write_bytes(content)
    record = {
        "kind": "file",
        "path": "journal.txt",
        "line": 1,
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    register = {
        "schema": "boundary-register/1",
        "entries": [
            {
                "id": "journal-name",
                "kind": "name",
                "relation": "equal",
                "description": "The journal that receives entries",
                "sides": [
                    {
                        "party": party,
                        "role": role,
                        "value": value,
                        "records": [dict(record)],
                    }
                    for party, role in ((EXTERNAL, "defines"), (COMPONENT, "consumes"))
                ],
            }
        ],
    }
    (project / "boundary_register.yaml").write_text(
        yaml.safe_dump(register), encoding="utf-8"
    )


def _assert_fails_only_while_unregistered(
    project: Path, without_reference: dict, with_reference: dict
) -> None:
    """Show that the missing registration, and nothing else, fails the gate."""
    clean = _run_gate(project, **without_reference)
    assert clean.passed, clean.details

    unregistered = _run_gate(project, **with_reference)
    assert not unregistered.passed
    assert any(EXTERNAL in detail for detail in unregistered.details), (
        unregistered.details
    )

    _register_external_party(project)
    registered = _run_gate(project, **with_reference)
    assert registered.passed, registered.details


def test_unregistered_external_dependency_fails_the_gate(tmp_path: Path) -> None:
    """Promise: an `external:` name in `dependencies` must be registered.

    Red if the gate ignores `dependencies`, fails without naming the party, or
    still fails once a register entry covers the party.
    """
    _assert_fails_only_while_unregistered(
        tmp_path,
        without_reference={},
        with_reference={"dependencies": (EXTERNAL,)},
    )


def test_unregistered_external_dependency_contract_key_fails_the_gate(
    tmp_path: Path,
) -> None:
    """Promise: an `external:` key of `dependency_contracts` must be registered.

    Red if the gate ignores those keys (for example, reads only `dependencies`),
    fails without naming the party, or still fails once an entry covers it.
    """
    _assert_fails_only_while_unregistered(
        tmp_path,
        without_reference={},
        with_reference={"dependency_contracts": {EXTERNAL: ["append_entry"]}},
    )


def test_unregistered_external_side_effect_target_fails_the_gate(
    tmp_path: Path,
) -> None:
    """Promise: an `external:` side-effect target must be registered, whatever its kind.

    The effect mutates state in every run; only its target changes from local to
    external. Red if the gate ignores explicit external targets (for example,
    looks only at `network_call` effects), fails without naming the party, or
    still fails once an entry covers it.
    """

    def effect(target: str) -> dict:
        return {
            "effects": (SideEffect(kind=SideEffectKind.MUTATES_STATE, target=target),)
        }

    _assert_fails_only_while_unregistered(
        tmp_path,
        without_reference=effect("local journal"),
        with_reference=effect(EXTERNAL),
    )
