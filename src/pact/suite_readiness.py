"""Read-only checks for a contract's visible and hidden test artifacts."""

from __future__ import annotations

from pathlib import Path

from pact.project import ProjectManager
from pact.schemas import ComponentContract, ContractTestSuite


def _read_artifact(path: Path, root: Path) -> str:
    """Only read regular files in the project's canonical test tree."""
    if not path.is_relative_to(root) or ".." in path.parts:
        raise ValueError("Test artifact outside the test directory")
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Expected a regular test artifact")
    return path.read_text(encoding="utf-8")


def _version_text(version: int) -> str:
    try:
        return str(version)
    except ValueError:
        # The contract model accepts integers beyond Python's decimal digit limit.
        return "an oversized integer"


def check_suite_readiness(
    project: ProjectManager,
    contract: ComponentContract,
) -> list[str]:
    """Return all blockers for this contract, or an empty list when both suites are ready.

    Check metadata and executable files independently, without running tests.
    Never include test contents or parser diagnostics in findings.
    """
    cid = contract.component_id
    root = project.audit_root / "tests"
    directory = root / cid
    findings: list[str] = []
    for label, metadata, code_path in (
        ("visible", directory / "contract_test_suite.json", project.test_code_path),
        (
            "hidden Goodhart",
            directory / "goodhart" / "goodhart_test_suite.json",
            project.goodhart_test_code_path,
        ),
    ):
        prefix = f"Component {cid!r} {label} test suite"
        # The visible loader returns None for both missing and corrupt suites.
        # Use the same schema directly to distinguish those two failures.
        try:
            suite = ContractTestSuite.model_validate_json(_read_artifact(metadata, root))
        except FileNotFoundError:
            findings.append(f"{prefix} is missing")
        except (OSError, ValueError, TypeError, RuntimeError, OverflowError):
            findings.append(f"{prefix} is unreadable")
        else:
            if suite.component_id != cid:
                findings.append(f"{prefix} has a component ID mismatch")
            if suite.contract_version != contract.version:
                findings.append(
                    f"{prefix} has a contract version mismatch "
                    f"(found {_version_text(suite.contract_version)}, "
                    f"expected {_version_text(contract.version)})"
                )
            if not suite.test_cases:
                findings.append(f"{prefix} is missing test cases")
            if not suite.generated_code.strip():
                findings.append(f"{prefix} has blank generated code")

        try:
            executable = code_path(cid)
        except Exception:
            # Path selection loads pact.yaml. Never guess a language on failure.
            findings.append(f"{prefix} executable path is unreadable (check pact.yaml)")
            continue

        try:
            code = _read_artifact(executable, root)
        except FileNotFoundError:
            findings.append(f"{prefix} is missing its executable file")
        except (OSError, ValueError, RuntimeError):
            findings.append(f"{prefix} has an unreadable executable file")
        else:
            if not code.strip():
                findings.append(f"{prefix} has a blank executable file")

    return findings
