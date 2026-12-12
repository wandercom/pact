"""Certify the selected component sources against all three audit-owned suites."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

from pact.languages import component_source_files
from pact.project import ProjectManager, confined_path
from pact.schemas import CertificationArtifact, ComponentContract, ContractTestSuite
from pact.test_harness import run_contract_tests


logger = logging.getLogger(__name__)


def _hash_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hash(project: ProjectManager, cid: str) -> str:
    """Bind both native filenames and their bytes to the certificate."""
    directory = confined_path(project.project_dir, project.project_dir / "src" / cid)
    files = {
        p.relative_to(directory).as_posix(): _hash_file(p)
        for p in component_source_files(directory, project.language)
    }
    if project.language == "rust":
        from pact.native_runner import _cargo_manifest

        manifest = _cargo_manifest(directory, project.project_dir)
        if manifest:
            # The selected Cargo suite also links the package library and resolves
            # its dependencies through the manifest and workspace lockfile.
            import tomllib

            package = manifest.parent
            spec = tomllib.loads(manifest.read_text())
            library = package / spec.get("lib", {}).get("path", "src/lib.rs")
            cargo_inputs = {
                manifest,
                package / "Cargo.lock",
                library,
                project.project_dir / "Cargo.toml",
                project.project_dir / "Cargo.lock",
            }
            if package != directory:
                cargo_inputs.update((package / "src").glob("*.rs"))
            for path in cargo_inputs:
                if path.is_file():
                    path = confined_path(project.project_dir, path)
                    files[
                        "cargo/" + path.relative_to(project.project_dir).as_posix()
                    ] = _hash_file(path)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _component_id(cid: str) -> str:
    if not cid or Path(cid).name != cid or cid in (".", ".."):
        raise ValueError(f"Invalid component ID in evidence: {cid!r}")
    return cid


def compute_self_hash(cert: CertificationArtifact) -> str:
    data = cert.model_dump()
    if cert.version == "1.0":
        # Preserve the serialized shape of already-issued certificates.
        data.pop("language")
        data.pop("source_hashes")
        data.pop("interface_hashes")
    data["self_hash"] = ""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_certification(cert: CertificationArtifact) -> tuple[bool, list[str]]:
    if not cert.self_hash:
        return False, ["No self_hash present — certification was not finalized"]
    expected = compute_self_hash(cert)
    if cert.self_hash != expected:
        return False, [
            f"Self-hash mismatch: recorded {cert.self_hash[:16]}... vs computed {expected[:16]}..."
        ]
    return True, []


def _artifacts(project: ProjectManager, cid: str, *, historical: bool = False) -> dict[str, Path]:
    root = project.audit_root
    cid = _component_id(cid)
    directory = root / "tests" / cid
    paths = {
        "contract": confined_path(root, root / "contracts" / cid / "interface.json"),
        "visible": confined_path(root, directory / "contract_test_suite.json"),
        "goodhart": confined_path(
            root, directory / "goodhart" / "goodhart_test_suite.json"
        ),
    }
    if not historical:
        paths["interface"] = confined_path(root, project.interface_path(cid))
        paths["emission"] = confined_path(root, project.emission_test_path(cid))
    return paths


def _test_file(project: ProjectManager, cid: str, kind: str) -> Path:
    path = (
        project.test_code_path(cid)
        if kind == "visible"
        else project.goodhart_test_code_path(cid)
    )
    return confined_path(project.audit_root, path)


def _suite_matches(
    path: Path, metadata: Path, cid: str, language: str, version: int
) -> None:
    suite = ContractTestSuite.model_validate_json(metadata.read_text())
    if suite.component_id != cid or suite.contract_version != version:
        raise ValueError(f"{metadata}: component or contract version mismatch")
    if suite.test_language != language:
        raise ValueError(
            f"{metadata}: expected {language}, found {suite.test_language}"
        )
    if (
        not suite.generated_code.strip()
        or path.read_text() != suite.generated_code.replace("\r\n", "\n")
    ):
        raise ValueError(f"{path}: executable suite differs from {metadata.name}")


def _check_emission(path: Path, contract: ComponentContract, language: str) -> None:
    if language == "python":
        return
    from pact.native_emission import render_emission_suite

    expected = render_emission_suite(
        contract.component_id, [function.name for function in contract.functions], language
    )
    if path.read_text() != expected:
        raise ValueError(f"{path}: emission suite differs from the contract")


def _suite_passed(result: dict) -> bool:
    """Both issuance and verification require a positive executed check count."""
    passed = result.get("passed")
    total = result.get("total")
    return (
        type(passed) is int and type(total) is int and 0 < passed <= total
        and result.get("failed") == 0
        and not any(result.get(key) for key in (
            "errors", "error", "skipped", "missing_test", "missing_implementation",
        ))
    )


def verify_artifact_hashes(
    cert: CertificationArtifact, project: ProjectManager
) -> list[str]:
    """Compare recorded evidence. v1.0 hashes cover historical audit artifacts only."""
    historical = cert.version == "1.0"
    mismatches = []
    try:
        if not historical and cert.verdict == "pass":
            for suite, outcomes in (
                ("visible", cert.visible_results),
                ("goodhart", cert.goodhart_results),
                ("emission", cert.emission_results),
            ):
                for cid in cert.components:
                    if not _suite_passed(outcomes.get(cid, {})):
                        mismatches.append(
                            f"{cid}: no successful {suite} execution recorded"
                        )
        if cert.tree_hash:
            if cert.tree_hash != _hash_file(confined_path(project.audit_root, project.tree_path)):
                mismatches.append("tree.json: hash mismatch")
        elif not historical:
            mismatches.append("tree.json: missing at certification time")
        hashes = {
            "contract": cert.contract_hashes,
            "visible": cert.test_hashes,
            "goodhart": cert.goodhart_hashes,
            "emission": cert.emission_hashes,
        }
        if not historical:
            hashes["interface"] = cert.interface_hashes
            if not cert.components or any(
                set(values) != set(cert.components) for values in hashes.values()
            ):
                mismatches.append("Incomplete component evidence in certificate")
        for kind, recorded in hashes.items():
            for cid, digest in recorded.items():
                if historical and kind == "emission":
                    # v1.0 recorded the digest but omitted which of its two filenames it used.
                    name = f"tests/{_component_id(cid)}/emission_test"
                    root = project.audit_root
                    candidates = [confined_path(root, root / (name + ext)) for ext in (".py", ".test.ts")]
                else:
                    path = _artifacts(project, cid, historical=historical)[kind]
                    name = str(path.relative_to(project.audit_root))
                    candidates = [path]
                if not digest:
                    if kind == "emission":
                        name = f"tests/{cid}/emission_test"
                    mismatches.append(f"{name}: missing at certification time")
                elif not any(_hash_file(candidate) == digest for candidate in candidates):
                    mismatches.append(f"{name}: hash mismatch")
        if not historical:
            if cert.language != project.language:
                mismatches.append(
                    f"Project language changed from {cert.language} to {project.language}"
                )
            for cid in cert.components:
                paths = _artifacts(project, cid)
                try:
                    if not cert.source_hashes.get(cid):
                        mismatches.append(f"src/{cid}: missing at certification time")
                    elif _source_hash(project, cid) != cert.source_hashes[cid]:
                        mismatches.append(f"src/{cid}: hash mismatch")
                    contract = ComponentContract.model_validate_json(
                        paths["contract"].read_text()
                    )
                    _check_emission(paths["emission"], contract, project.language)
                    for kind in ("visible", "goodhart"):
                        _suite_matches(
                            _test_file(project, cid, kind),
                            paths[kind],
                            cid,
                            project.language,
                            contract.version,
                        )
                except (ValueError, OSError) as exc:
                    mismatches.append(str(exc))
    except (OSError, ValueError) as exc:
        mismatches.append(str(exc))
    return mismatches


async def _certify_component(
    project: ProjectManager, cert: CertificationArtifact, cid: str
) -> list[str]:
    paths = _artifacts(project, cid)
    language = cert.language
    issues = []
    cert.interface_hashes[cid] = _hash_file(paths["interface"])
    if not cert.interface_hashes[cid]:
        issues.append(f"Missing {language} interface stub: {paths['interface']}")
    cert.contract_hashes[cid] = _hash_file(paths["contract"])
    contract_error = ""
    try:
        contract = ComponentContract.model_validate_json(paths["contract"].read_text())
        if contract.component_id != cid:
            raise ValueError("contract component ID mismatch")
    except (ValueError, OSError) as exc:
        contract = None
        contract_error = f"{paths['contract']}: {exc}"

    source = project.project_dir / "src" / cid
    children = project.child_source_dirs(cid)
    missing_source = ""
    try:
        cert.source_hashes[cid] = _source_hash(project, cid)
    except FileNotFoundError as exc:
        cert.source_hashes[cid] = ""
        missing_source = str(exc)
        issues.append(missing_source)

    for kind, hashes, results in (
        ("visible", cert.test_hashes, cert.visible_results),
        ("goodhart", cert.goodhart_hashes, cert.goodhart_results),
        ("emission", cert.emission_hashes, cert.emission_results),
    ):
        metadata = paths[kind]
        path = metadata if kind == "emission" else _test_file(project, cid, kind)
        hashes[cid] = _hash_file(metadata)
        missing_test = not hashes[cid] or not path.is_file()
        if missing_source or missing_test:
            result = {"total": 0, "passed": 0, "failed": 0}
            if missing_test:
                label = "emission compliance" if kind == "emission" else kind
                missing_path = metadata if not hashes[cid] else path
                issues.append(f"Missing {label} test: {missing_path}")
            if kind != "emission":
                result["skipped"] = True
            elif missing_test:
                result.update(failed=1, missing_test=True, error="Missing emission compliance test")
            else:
                error = missing_source if source.is_dir() else "Missing implementation directory"
                result.update(failed=1, missing_implementation=True, error=error)
            results[cid] = result
            continue

        try:
            if contract is None:
                raise ValueError(contract_error)
            if kind == "emission":
                _check_emission(path, contract, language)
            else:
                _suite_matches(path, metadata, cid, language, contract.version)
            run = await run_contract_tests(
                path, source, language=language,
                project_dir=project.project_dir, evidence_root=project.audit_root,
                environment=project.test_environment(), extra_paths=children,
            )
            result = {"total": run.total, "passed": run.passed, "failed": run.failed}
            if run.errors:
                result["errors"] = run.errors
                result["error"] = "; ".join(
                    f"{f.test_id}: {f.error_message}"[:1200] for f in run.failure_details[:3]
                ) or "Test runner error"
            if not (run.passed or run.failed):
                issues.append(f"{cid}: no {kind} tests executed")
            results[cid] = result
        except (ValueError, OSError) as exc:
            message = str(exc)[:4000]
            issues.append(message)
            results[cid] = {"total": 0, "passed": 0, "failed": 1, "error": message}
    return issues


async def certify(project: ProjectManager) -> CertificationArtifact:
    cert = CertificationArtifact(
        version="1.1",
        language=project.language,
        project_id=project.project_dir.name,
        timestamp=datetime.now().isoformat(),
    )
    issues = []
    try:
        cert.tree_hash = _hash_file(confined_path(project.audit_root, project.tree_path))
        tree = project.load_tree()
        if tree is None:
            raise ValueError("No decomposition tree found")
        if tree.root_id not in tree.nodes:
            raise ValueError("Decomposition tree root missing")
        cert.components = list(tree.nodes)
        for cid, node in tree.nodes.items():
            try:
                if node.component_id != cid:
                    raise ValueError(f"{cid}: tree component ID mismatch")
                issues.extend(await _certify_component(project, cert, cid))
            except (ValueError, OSError) as exc:
                issues.append(f"{cid}: {exc}")
    except (ValueError, OSError) as exc:
        issues.append(str(exc))

    visible_failed = any(
        not _suite_passed(r) for r in cert.visible_results.values() if not r.get("skipped")
    )
    emission_failed = any(not _suite_passed(r) for r in cert.emission_results.values())
    issue_summary = "; ".join(dict.fromkeys(issues))[:4000]
    if emission_failed:
        cert.summary = (
            "Emission compliance and visible test failures detected"
            if visible_failed else "Emission compliance test failures detected"
        )
    elif visible_failed:
        cert.summary = "Test failures detected"
    elif issues:
        cert.summary = issue_summary
    elif any(not _suite_passed(r) for r in cert.goodhart_results.values()):
        cert.verdict = "partial"
        cert.summary = "Visible and emission compliance tests pass but Goodhart tests have failures"
    else:
        cert.verdict = "pass"
        cert.summary = "All visible, Goodhart, and emission compliance tests pass"

    if issues and cert.summary != issue_summary:
        logger.warning("%s", issue_summary)
    if cert.verdict == "pass":
        changed = verify_artifact_hashes(cert, project)
        if changed:
            cert.verdict = "fail"
            cert.summary = "; ".join(changed)[:4000]
    cert.self_hash = compute_self_hash(cert)
    return cert
