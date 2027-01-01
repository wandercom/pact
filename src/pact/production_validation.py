"""Validation for Pact's file-backed production-readiness artifact pack."""

from __future__ import annotations

import fcntl
import io
import json
import os
import re
import sys
import tokenize
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from pact.certification import verify_certification
from pact.production_static import run_static_checks
from pact.project import ProjectManager
from pact.schemas import CertificationArtifact
from pact.schemas_production import (
    ArchitectureLaws,
    ControlMatrix,
    LiveValidationReport,
    NaRegister,
    ProductionFinding,
    ProductionGate,
    ProductionManifest,
    ProductionPreflight,
    ProductionValidationReport,
    ThreatModel,
    TrustPolicy,
)
from pact.production_templates import (
    DERIVED_SOURCES,
    FALLBACK_PACK,
    REQUIRED_FILES,
    _configured_pack,
    _report_path,
    _source_snapshot,
)


PLACEHOLDER_RE = re.compile(
    r"(^\s*$|^\s*(?:todo|tbd|fixme|n/?a|placeholder)\s*$|<[^>]+>)",
    re.IGNORECASE,
)
MAX_ARTIFACT_BYTES = 512 * 1024


class ArtifactReadError(ValueError):
    """Raised when a production artifact cannot be read safely."""


def _read_artifact_text(path: Path, root: Path) -> str:
    if path.is_symlink():
        raise ArtifactReadError(f"{path.name} must not be a symbolic link")
    try:
        resolved_path = path.resolve(strict=True)
    except OSError as exc:
        raise ArtifactReadError(f"Could not read {path.name}: {exc}") from exc
    if resolved_path != root and root not in resolved_path.parents:
        raise ArtifactReadError(f"{path.name} resolves outside the production artifact directory")
    try:
        with path.open("rb") as source:
            raw = source.read(MAX_ARTIFACT_BYTES + 1)
    except OSError as exc:
        raise ArtifactReadError(f"Could not read {path.name}: {exc}") from exc
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ArtifactReadError(
            f"{path.name} exceeds the {MAX_ARTIFACT_BYTES // 1024} KiB artifact limit"
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArtifactReadError(f"Could not read UTF-8 text from {path.name}: {exc}") from exc


def _load_yaml(path: Path, schema: type[BaseModel], root: Path) -> BaseModel:
    data = yaml.safe_load(_read_artifact_text(path, root)) or {}
    return schema.model_validate(data)


def _is_placeholder(value: str) -> bool:
    return bool(PLACEHOLDER_RE.search(value))


def _has_placeholder(values: list[str]) -> bool:
    return any(_is_placeholder(value) for value in values)


def _add_finding(
    report: ProductionValidationReport,
    severity: str,
    message: str,
    *,
    artifact_id: str = "",
    item_id: str = "",
) -> None:
    report.findings.append(
        ProductionFinding(
            severity=severity,  # type: ignore[arg-type]
            artifact_id=artifact_id,
            item_id=item_id,
            message=message,
        )
    )


def _has_placeholder_text(path: Path, root: Path) -> bool:
    return _is_placeholder(_read_artifact_text(path, root))


def _validate_structured_text(
    report: ProductionValidationReport,
    *,
    artifact_id: str,
    values: list[str],
    message: str,
) -> None:
    if not values:
        _add_finding(report, "error", message, artifact_id=artifact_id)
    elif _has_placeholder(values):
        _add_finding(report, "error", f"{message} Contains a placeholder.", artifact_id=artifact_id)


def _parse_timestamp(value: str) -> datetime | None:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        return None
    return timestamp


def _latest_review_report(project: ProjectManager) -> list[str]:
    reviews_dir = project.project_dir / ".pact" / "reviews"
    if not reviews_dir.exists():
        return []
    candidates = sorted(reviews_dir.glob("*/review.json"))
    return [str(candidates[-1])] if candidates else []


def _decode_test_code(raw: bytes, language: str) -> str:
    encoding = "utf-8"
    # ProjectManager also uses .py for JavaScript and Rust. Unknown project
    # languages can still produce Python tests via the default test author.
    if language not in ("javascript", "typescript", "rust"):
        # detect_encoding expects UTF-8 lines even when a comment beside the
        # encoding cookie uses the declared codec. Only repair the preview.
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors="replace") as header:
            encoding, _ = tokenize.detect_encoding(lambda: header.readline().encode("utf-8"))
    try:
        return raw.decode(encoding)
    except UnicodeDecodeError:
        if language in ("", "python") or encoding != "utf-8":
            raise
        # Pact saves generated tests with Path.write_text's default encoding.
        with io.TextIOWrapper(
            io.BytesIO(raw), encoding=io.text_encoding(None), newline="",
        ) as source:
            return source.read()


def _component_evidence(
    project: ProjectManager, source: str, component_id: str, language: str,
) -> Path | None:
    if source == "contracts":
        path = project.audit_root / "contracts" / component_id / "interface.json"
    elif source == "contract_tests":
        path = project.test_code_path(component_id)
    else:
        path = project.goodhart_test_code_path(component_id)

    try:
        if not path.resolve().is_relative_to(project.audit_root) or not path.is_file():
            return None
        if source == "contracts":
            contract = project.load_contract(component_id)
            if contract is None or contract.component_id != component_id:
                return None
        else:
            raw = path.read_bytes()
            try:
                code = _decode_test_code(raw, language)
            except (LookupError, SyntaxError, UnicodeError):
                # Adoption can set only the suite language. Trust that hint
                # only when the suite still describes this file.
                suite = (
                    project.load_test_suite(component_id)
                    if source == "contract_tests"
                    else project.load_goodhart_suite(component_id)
                )
                if suite is None or suite.component_id != component_id:
                    return None
                suite_language = suite.test_language.strip().lower()
                if suite_language == language:
                    return None
                code = _decode_test_code(raw, suite_language)
                if code != suite.generated_code:
                    return None
            # ECMAScript treats U+FEFF as whitespace even after a newline.
            if re.search(r"[^\s\ufeff]", code) is None:
                return None
    except (LookupError, OSError, RuntimeError, SyntaxError, ValueError):
        return None
    return path


def _certification_evidence(project: ProjectManager) -> tuple[list[str], str]:
    # ProjectManager.certification_dir creates the directory, even on reads.
    path = project.audit_root / "certification" / "certification.json"
    try:
        if not path.resolve().is_relative_to(project.audit_root) or not path.is_file():
            return [], ""
        # Match the encoding used by ProjectManager.save_certification and load_certification.
        cert = CertificationArtifact.model_validate_json(path.read_text())
        valid, _ = verify_certification(cert)
    except (OSError, RuntimeError, ValueError):
        return [], "Invalid or unreadable certification.json."
    if not valid:
        reason = "Self-hash mismatch." if cert.self_hash else "No self_hash present."
        return [], f"Certification verification failed. {reason}"
    if cert.verdict != "pass":
        return [], f"Certification verdict is '{cert.verdict}', expected 'pass'."
    return [str(path)], ""


def _component_label(component_id: str) -> str:
    # The CLI prints findings directly in both text and JSON modes.
    label = repr(component_id)
    encoding = getattr(sys.stdout, "encoding", None)
    if isinstance(encoding, str):
        try:
            label.encode(encoding)
        except (LookupError, UnicodeEncodeError):
            return ascii(component_id)
    return label


def _derived_evidence(
    project: ProjectManager,
    root: Path,
    report: ProductionValidationReport,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    # Collect each source once, but report its failures only to gates requesting it.
    errors: dict[str, str] = {}
    evidence: dict[str, list[str]] = {
        "project_config": [str(project.config_path)] if project.config_path.exists() else [],
        "constrain_bundle": [],
        "contracts": [],
        "contract_tests": [],
        "goodhart_tests": [],
        "analysis": [str(project.analysis_path)] if project.analysis_path.is_file() else [],
        "checklist": [str(project.checklist_path)] if project.checklist_path.is_file() else [],
        "review": _latest_review_report(project),
        "certification": [],
        "stub_scan": [],
        "static_checks": [],
    }

    constrain_files = [
        root / REQUIRED_FILES["prompt"],
        root / REQUIRED_FILES["constraints"],
        root / REQUIRED_FILES["component_map"],
        root / REQUIRED_FILES["trust_policy"],
    ]
    if all(path.exists() for path in constrain_files):
        evidence["constrain_bundle"] = [str(path) for path in constrain_files]

    evidence["certification"], errors["certification"] = _certification_evidence(project)
    component_sources = ("contracts", "contract_tests", "goodhart_tests")
    try:
        tree = project.load_tree()
    except (OSError, RuntimeError, ValueError):
        tree = None
        for source in component_sources:
            errors[source] = f"Cannot verify '{source}' without a readable decomposition tree."
    if tree:
        language = project.language
        test_language = language.strip().lower() if isinstance(language, str) else "python"
        # Contract validation uses the index keys, while certification uses the node IDs.
        node_ids = (node.component_id for node in tree.nodes.values())
        component_ids = dict.fromkeys([*tree.nodes, *node_ids])
        for source in component_sources:
            missing = []
            paths = []
            for component_id in component_ids:
                path = _component_evidence(project, source, component_id, test_language)
                if path is None:
                    missing.append(_component_label(component_id))
                else:
                    paths.append(str(path))
            if missing:
                errors[source] = (
                    f"Missing or invalid '{source}' evidence for components {', '.join(missing)}."
                )
            else:
                evidence[source] = paths

    src_dir = project.project_dir / "src"
    if src_dir.exists():
        from pact.implementer import detect_stubs

        stubs = detect_stubs(src_dir, project.language)
        if stubs:
            for stub in stubs:
                _add_finding(report, "error", f"Stub marker found: {stub}", artifact_id="stub_scan")
        elif any(src_dir.rglob("*.py")):
            evidence["stub_scan"] = [f"{src_dir}: no stub markers found"]

    static_checks = run_static_checks(project.project_dir)
    report.static_checks = static_checks
    static_failures = [check for check in static_checks if check.status == "fail"]
    if static_failures:
        for check in static_failures:
            _add_finding(
                report,
                "error",
                f"{check.title}: {check.reason or 'static check failed'}",
                artifact_id="static_checks",
                item_id=check.check_id,
            )
    else:
        evidence["static_checks"] = [check.check_id for check in static_checks]
    return evidence, errors


def _validate_status(
    report: ProductionValidationReport,
    *,
    artifact_id: str,
    item_id: str,
    status: str,
    evidence_kind: str,
    evidence: list[str],
    justification: str,
    review_ref: str,
    derived_source: str = "",
    derived_error: str = "",
) -> None:
    if evidence_kind == "derived":
        if status == "not_applicable":
            _add_finding(
                report,
                "error",
                "Derived evidence cannot be marked not applicable.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
        if derived_source not in DERIVED_SOURCES:
            _add_finding(
                report,
                "error",
                f"Unknown derived evidence source '{derived_source}'.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
            return
        if not report.derived_evidence.get(derived_source, []):
            _add_finding(
                report,
                "error",
                derived_error or f"Derived evidence source '{derived_source}' produced no evidence.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
        return

    if evidence_kind == "external":
        if status != "satisfied":
            _add_finding(
                report,
                "error",
                "External item is not satisfied.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
        if not evidence:
            _add_finding(
                report,
                "error",
                "External evidence is required.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
        elif _has_placeholder(evidence):
            _add_finding(
                report,
                "error",
                "External evidence contains a placeholder.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
        return

    if evidence_kind == "not_applicable":
        if status != "not_applicable":
            _add_finding(
                report,
                "error",
                "Not-applicable evidence must use not_applicable status.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
        if _is_placeholder(justification):
            _add_finding(
                report,
                "error",
                "Not-applicable item needs a non-placeholder justification.",
                artifact_id=artifact_id,
                item_id=item_id,
            )
        if _is_placeholder(review_ref):
            _add_finding(
                report,
                "error",
                "Not-applicable item needs a review reference.",
                artifact_id=artifact_id,
                item_id=item_id,
            )


def _validate_gate(
    report: ProductionValidationReport,
    gate: ProductionGate,
    na_register: NaRegister,
    derived_errors: dict[str, str],
) -> None:
    na_ids = {item.item_id for item in na_register.items}
    for item in gate.items:
        _validate_status(
            report,
            artifact_id="done_gate",
            item_id=item.id,
            status=item.status,
            evidence_kind=item.evidence_kind,
            evidence=item.evidence,
            justification=item.justification,
            review_ref=item.review_ref,
            derived_source=item.evidence_source,
            derived_error=derived_errors.get(item.evidence_source, ""),
        )
        if item.status == "not_applicable" and item.id not in na_ids:
            _add_finding(
                report,
                "error",
                "Not-applicable gate item is missing a matching N/A register entry.",
                artifact_id="na_register",
                item_id=item.id,
            )
    for record in na_register.items:
        if _is_placeholder(record.justification) or _is_placeholder(record.review_ref):
            _add_finding(
                report,
                "error",
                "N/A register entry needs justification and review reference.",
                artifact_id="na_register",
                item_id=record.item_id,
            )


def _validate_na_reference(
    report: ProductionValidationReport,
    *,
    artifact_id: str,
    item_id: str,
    status: str,
    na_ids: set[str],
) -> None:
    if status == "not_applicable" and item_id not in na_ids:
        _add_finding(
            report,
            "error",
            "Not-applicable item is missing a matching N/A register entry.",
            artifact_id="na_register",
            item_id=item_id,
        )


def _validate_assertion_like_items(
    report: ProductionValidationReport,
    *,
    artifact_id: str,
    items: list[Any],
    na_ids: set[str],
) -> None:
    for item in items:
        _validate_status(
            report,
            artifact_id=artifact_id,
            item_id=item.id,
            status=item.status,
            evidence_kind=item.evidence_kind,
            evidence=item.evidence,
            justification=item.justification,
            review_ref=item.review_ref,
        )
        _validate_na_reference(
            report,
            artifact_id=artifact_id,
            item_id=item.id,
            status=item.status,
            na_ids=na_ids,
        )


def _validate_parsed_artifacts(
    report: ProductionValidationReport,
    parsed: dict[str, BaseModel],
    derived_errors: dict[str, str],
) -> None:
    na_register = parsed.get("na_register")
    na_ids = {item.item_id for item in na_register.items} if isinstance(na_register, NaRegister) else set()

    if "trust_policy" in parsed:
        policy = parsed["trust_policy"]
        assert isinstance(policy, TrustPolicy)
        if not policy.trust_assertions:
            _add_finding(report, "error", "Trust policy has no assertions.", artifact_id="trust_policy")
        for assertion in policy.trust_assertions:
            _validate_structured_text(
                report,
                artifact_id="trust_policy",
                values=[assertion.actor, assertion.capability, assertion.condition],
                message="Trust assertion is incomplete.",
            )
        _validate_assertion_like_items(
            report,
            artifact_id="trust_policy",
            items=policy.trust_assertions,
            na_ids=na_ids,
        )

    if "control_matrix" in parsed:
        matrix = parsed["control_matrix"]
        assert isinstance(matrix, ControlMatrix)
        if not matrix.controls:
            _add_finding(report, "error", "Control matrix has no controls.", artifact_id="control_matrix")
        for control in matrix.controls:
            _validate_structured_text(
                report,
                artifact_id="control_matrix",
                values=[control.control, control.enforcement],
                message="Control entry is incomplete.",
            )
        _validate_assertion_like_items(
            report,
            artifact_id="control_matrix",
            items=matrix.controls,
            na_ids=na_ids,
        )

    if "threat_model" in parsed:
        threat_model = parsed["threat_model"]
        assert isinstance(threat_model, ThreatModel)
        _validate_structured_text(
            report,
            artifact_id="threat_model",
            values=[*threat_model.assets, *threat_model.actors, *threat_model.boundaries],
            message="Threat model is incomplete.",
        )
        if not threat_model.threats:
            _add_finding(report, "error", "Threat model has no threats.", artifact_id="threat_model")
        for threat in threat_model.threats:
            _validate_structured_text(
                report,
                artifact_id="threat_model",
                values=[threat.threat, threat.boundary, threat.mitigation],
                message="Threat entry is incomplete.",
            )
            _validate_na_reference(
                report,
                artifact_id="threat_model",
                item_id=threat.id,
                status=threat.status,
                na_ids=na_ids,
            )

    if "architecture_laws" in parsed:
        laws = parsed["architecture_laws"]
        assert isinstance(laws, ArchitectureLaws)
        if not laws.laws:
            _add_finding(report, "error", "Architecture laws are missing.", artifact_id="architecture_laws")
        for law in laws.laws:
            _validate_structured_text(
                report,
                artifact_id="architecture_laws",
                values=[law.statement, law.rationale],
                message="Architecture law is incomplete.",
            )

    if "preflight" in parsed:
        preflight = parsed["preflight"]
        assert isinstance(preflight, ProductionPreflight)
        if not preflight.red_lines:
            _add_finding(report, "error", "Preflight has no red lines.", artifact_id="preflight")
        if not preflight.contingencies:
            _add_finding(report, "error", "Preflight has no contingencies.", artifact_id="preflight")

    if "live_validation" in parsed:
        live = parsed["live_validation"]
        assert isinstance(live, LiveValidationReport)
        if live.status != "passed":
            _add_finding(report, "error", "Live validation has not passed.", artifact_id="live_validation")
        if _is_placeholder(live.environment) or _is_placeholder(live.command):
            _add_finding(
                report,
                "error",
                "Live validation requires environment and command.",
                artifact_id="live_validation",
            )
        if not live.evidence or _has_placeholder(live.evidence):
            _add_finding(
                report,
                "error",
                "Live validation requires non-placeholder evidence.",
                artifact_id="live_validation",
            )

    if "done_gate" in parsed and "na_register" in parsed:
        gate = parsed["done_gate"]
        na_register = parsed["na_register"]
        assert isinstance(gate, ProductionGate)
        assert isinstance(na_register, NaRegister)
        _validate_gate(report, gate, na_register, derived_errors)


def validate_production_pack(project_dir: str | Path) -> ProductionValidationReport:
    """Validate production artifacts and return a deterministic report."""

    project = ProjectManager(project_dir)
    report = ProductionValidationReport()
    try:
        root = _configured_pack(project)
        report.current_source_fingerprint, unsafe = _source_snapshot(project.project_dir, root)
        if unsafe:
            for message in unsafe:
                _add_finding(report, "error", message, artifact_id="manifest")
            return report
        report.derived_evidence, derived_errors = _derived_evidence(project, root, report)
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        _add_finding(report, "error", str(exc), artifact_id="manifest")
        return report

    for artifact_id, relative_path in REQUIRED_FILES.items():
        path = root / relative_path
        if path.exists():
            report.checked_files.append(str(path))
        else:
            _add_finding(report, "error", f"Missing required file: {relative_path}", artifact_id=artifact_id)

    if not root.exists():
        report.passed = False
        return report

    for artifact_id in ("prompt", "build_charter"):
        path = root / REQUIRED_FILES[artifact_id]
        if path.exists():
            try:
                has_placeholder = _has_placeholder_text(path, root)
            except ArtifactReadError as exc:
                _add_finding(report, "error", str(exc), artifact_id=artifact_id)
                continue
            if has_placeholder:
                _add_finding(
                    report,
                    "error",
                    "Template still contains placeholder text.",
                    artifact_id=artifact_id,
                )

    try:
        manifest = _load_yaml(root / REQUIRED_FILES["manifest"], ProductionManifest, root)
        assert isinstance(manifest, ProductionManifest)
        report.declared_source_fingerprint = manifest.source_fingerprint
        if _is_placeholder(manifest.source_fingerprint):
            _add_finding(
                report,
                "error",
                "Manifest source_fingerprint is required.",
                artifact_id="manifest",
            )
        elif manifest.source_fingerprint != report.current_source_fingerprint:
            _add_finding(
                report,
                "error",
                "Manifest source_fingerprint does not match the current project snapshot.",
                artifact_id="manifest",
            )
        if manifest.readiness != project.load_config().readiness:
            _add_finding(
                report,
                "error",
                "Manifest readiness profile does not match pact.yaml.",
                artifact_id="manifest",
            )
        if _is_placeholder(manifest.validated_at):
            _add_finding(
                report,
                "error",
                "Manifest validated_at is required.",
                artifact_id="manifest",
            )
        else:
            validated_at = _parse_timestamp(manifest.validated_at)
            if validated_at is None:
                _add_finding(
                    report,
                    "error",
                    "Manifest validated_at must be an ISO 8601 timestamp with timezone.",
                    artifact_id="manifest",
                )
            elif manifest.max_age_hours <= 0:
                _add_finding(
                    report,
                    "error",
                    "Manifest max_age_hours must be greater than zero.",
                    artifact_id="manifest",
                )
            else:
                age = datetime.now(timezone.utc) - validated_at.astimezone(timezone.utc)
                if age.total_seconds() < 0:
                    _add_finding(
                        report,
                        "error",
                        "Manifest validated_at must not be in the future.",
                        artifact_id="manifest",
                    )
                elif age.total_seconds() > manifest.max_age_hours * 3600:
                    _add_finding(
                        report,
                        "error",
                        "Manifest validation evidence is older than max_age_hours.",
                        artifact_id="manifest",
                    )
        unknown_sources = set(manifest.derived_sources) - DERIVED_SOURCES
        for source in sorted(unknown_sources):
            _add_finding(report, "warning", f"Unknown derived source: {source}", artifact_id="manifest")
    except (ArtifactReadError, ValidationError, yaml.YAMLError, RecursionError) as exc:
        _add_finding(report, "error", f"Invalid manifest: {exc}", artifact_id="manifest")

    parsed: dict[str, BaseModel] = {}
    schema_map: dict[str, type[BaseModel]] = {
        "trust_policy": TrustPolicy,
        "control_matrix": ControlMatrix,
        "threat_model": ThreatModel,
        "architecture_laws": ArchitectureLaws,
        "preflight": ProductionPreflight,
        "live_validation": LiveValidationReport,
        "done_gate": ProductionGate,
        "na_register": NaRegister,
    }
    for artifact_id, schema in schema_map.items():
        path = root / REQUIRED_FILES[artifact_id]
        if not path.exists():
            continue
        try:
            parsed[artifact_id] = _load_yaml(path, schema, root)
        except (ArtifactReadError, ValidationError, yaml.YAMLError, RecursionError) as exc:
            _add_finding(report, "error", f"Invalid {artifact_id}: {exc}", artifact_id=artifact_id)

    _validate_parsed_artifacts(report, parsed, derived_errors)
    report.passed = report.error_count == 0
    return report


def save_production_report(report: ProductionValidationReport, project_dir: str | Path) -> Path:
    """Persist a machine-readable validation report under production/reports."""

    project = ProjectManager(project_dir)
    # Serialize the final check and write without creating a lock file that
    # could itself be reachable from src. A queued pass may now be stale.
    project.project_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(project.project_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if report.passed and report.current_source_fingerprint:
            current = validate_production_pack(project.project_dir)
            if not current.passed or current.current_source_fingerprint != report.current_source_fingerprint:
                # The CLI prints this same object and uses it for its exit code.
                for field in ProductionValidationReport.model_fields:
                    setattr(report, field, getattr(current, field))
        return _write_production_report(report, project)
    finally:
        os.close(fd)


def _write_production_report(report: ProductionValidationReport, project: ProjectManager) -> Path:
    fallback = project.project_dir / FALLBACK_PACK
    try:
        root = _configured_pack(project)
        # Don't recreate a moved source tree just to save its failed validation.
        path = _report_path(project.project_dir, root if root.parent.is_dir() else fallback)
    except (OSError, RuntimeError, ValueError, yaml.YAMLError):
        path = _report_path(project.project_dir, fallback)
    path.parent.mkdir(parents=True, exist_ok=True)
    # JSON escapes keep the report readable by both UTF-8 and locale-default readers.
    path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
    return path


def render_production_report(report: ProductionValidationReport) -> str:
    """Render a concise human-readable production validation report."""

    lines = [
        f"Production readiness: {'passed' if report.passed else 'blocked'}",
        f"Checked files: {len(report.checked_files)}",
        f"Derived evidence sources: {sum(bool(v) for v in report.derived_evidence.values())}/{len(report.derived_evidence)}",
        f"Static checks: {len(report.static_checks)}",
        f"Findings: {report.error_count} error(s), {report.warning_count} warning(s)",
    ]
    if report.findings:
        lines.append("")
        for finding in report.findings:
            prefix = finding.item_id or finding.artifact_id or "production"
            lines.append(f"[{finding.severity.upper()}] {prefix}: {finding.message}")
    return "\n".join(lines)


def production_status(project_dir: str | Path) -> ProductionValidationReport:
    """Return the current production pack status without changing source files."""

    return validate_production_pack(project_dir)
