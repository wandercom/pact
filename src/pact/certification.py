"""Certify the selected component sources against all three audit-owned suites."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from pact.languages import target_for
from pact.project import ProjectManager, confined_path
from pact.schemas import CertificationArtifact, ComponentContract, ContractTestSuite
from pact.test_harness import run_contract_tests


def _hash_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hash(project: ProjectManager, cid: str) -> str:
    """Bind both native filenames and their bytes to the certificate."""
    directory = confined_path(project.project_dir, project.project_dir / "src" / cid)
    extension = target_for(project.language).extension
    files = {
        p.relative_to(directory).as_posix(): _hash_file(confined_path(directory, p))
        for p in sorted(directory.rglob(f"*{extension}"))
        if p.is_file()
    }
    if not files:
        raise ValueError(f"No {project.language} implementation under src/{cid}")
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


def _artifacts(project: ProjectManager, cid: str) -> dict[str, Path]:
    root = project.audit_root
    cid = _component_id(cid)
    directory = root / "tests" / cid
    return {
        "interface": confined_path(root, project.interface_path(cid)),
        "contract": confined_path(root, root / "contracts" / cid / "interface.json"),
        "visible": confined_path(root, directory / "contract_test_suite.json"),
        "goodhart": confined_path(
            root, directory / "goodhart" / "goodhart_test_suite.json"
        ),
        "emission": confined_path(root, project.emission_test_path(cid)),
    }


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


def verify_artifact_hashes(
    cert: CertificationArtifact, project: ProjectManager
) -> list[str]:
    mismatches = []
    try:
        if cert.verdict == "pass":
            for suite, outcomes in (
                ("visible", cert.visible_results),
                ("goodhart", cert.goodhart_results),
                ("emission", cert.emission_results),
            ):
                for cid in cert.components:
                    result = outcomes.get(cid, {})
                    passed = result.get("passed", 0)
                    total = result.get("total", 0)
                    if (
                        not isinstance(passed, int)
                        or not isinstance(total, int)
                        or not 0 < passed <= total
                        or result.get("failed")
                        or result.get("errors")
                        or result.get("error")
                    ):
                        mismatches.append(
                            f"{cid}: no successful {suite} execution recorded"
                        )
        if not cert.tree_hash or cert.tree_hash != _hash_file(
            confined_path(project.audit_root, project.tree_path)
        ):
            mismatches.append("tree.json: hash mismatch")
        hashes = {
            "contract": cert.contract_hashes,
            "visible": cert.test_hashes,
            "goodhart": cert.goodhart_hashes,
            "emission": cert.emission_hashes,
        }
        if cert.version != "1.0":
            hashes["interface"] = cert.interface_hashes
        if not cert.components or any(
            set(values) != set(cert.components) for values in hashes.values()
        ):
            mismatches.append("Incomplete component evidence in certificate")
        for kind, recorded in hashes.items():
            for cid, digest in recorded.items():
                path = _artifacts(project, cid)[kind]
                if not digest or _hash_file(path) != digest:
                    mismatches.append(
                        f"{path.relative_to(project.audit_root)}: missing or hash mismatch"
                    )
        if cert.version != "1.0":
            if cert.language != project.language:
                mismatches.append(
                    f"Project language changed from {cert.language} to {project.language}"
                )
            for cid in cert.components:
                paths = _artifacts(project, cid)
                if _source_hash(project, cid) != cert.source_hashes.get(cid):
                    mismatches.append(f"src/{cid}: hash mismatch")
                contract = ComponentContract.model_validate_json(
                    paths["contract"].read_text()
                )
                for kind in ("visible", "goodhart"):
                    _suite_matches(
                        _test_file(project, cid, kind),
                        paths[kind],
                        cid,
                        project.language,
                        contract.version,
                    )
    except (OSError, ValueError) as exc:
        mismatches.append(str(exc))
    return mismatches


async def certify(project: ProjectManager) -> CertificationArtifact:
    language = project.language
    cert = CertificationArtifact(
        version="1.1",
        language=language,
        project_id=project.project_dir.name,
        timestamp=datetime.now().isoformat(),
    )
    issues = []
    try:
        cert.tree_hash = _hash_file(
            confined_path(project.audit_root, project.tree_path)
        )
        tree = project.load_tree()
        if not tree or tree.root_id not in tree.nodes:
            raise ValueError("No decomposition tree found or tree root missing")
        cert.components = list(tree.nodes)
        for cid, node in tree.nodes.items():
            if node.component_id != cid:
                raise ValueError(f"{cid}: tree component ID mismatch")
            paths = _artifacts(project, cid)
            cert.interface_hashes[cid] = _hash_file(paths["interface"])
            if not cert.interface_hashes[cid]:
                raise ValueError(
                    f"Missing {language} interface stub: {paths['interface']}"
                )
            cert.contract_hashes[cid] = _hash_file(paths["contract"])
            contract = ComponentContract.model_validate_json(
                paths["contract"].read_text()
            )
            if contract.component_id != cid:
                raise ValueError(f"{cid}: contract component ID mismatch")
            cert.source_hashes[cid] = _source_hash(project, cid)
            source = project.project_dir / "src" / cid
            children = project.child_source_dirs(cid)
            for kind, hashes, results in (
                ("visible", cert.test_hashes, cert.visible_results),
                ("goodhart", cert.goodhart_hashes, cert.goodhart_results),
                ("emission", cert.emission_hashes, cert.emission_results),
            ):
                path = paths[kind]
                hashes[cid] = _hash_file(path)
                try:
                    if not hashes[cid]:
                        raise ValueError(f"Missing {kind} test evidence: {path}")
                    if kind == "emission" and language not in (
                        "python",
                        "typescript",
                        "javascript",
                    ):
                        from pact.agents.test_author import (
                            generate_emission_compliance_test,
                        )

                        if path.read_text() != generate_emission_compliance_test(
                            contract, language
                        ):
                            raise ValueError(
                                f"{path}: emission suite differs from the contract"
                            )
                    if kind != "emission":
                        path = _test_file(project, cid, kind)
                        _suite_matches(
                            path, paths[kind], cid, language, contract.version
                        )
                    run = await run_contract_tests(
                        path,
                        source,
                        language=language,
                        project_dir=project.project_dir,
                        evidence_root=project.audit_root,
                        environment=project.test_environment(),
                        extra_paths=children,
                    )
                    result = {
                        "total": run.total,
                        "passed": run.passed,
                        "failed": run.failed,
                        "errors": run.errors,
                    }
                    if not run.all_passed:
                        result["error"] = (
                            "; ".join(f.error_message for f in run.failure_details)
                            or "No passing execution"
                        )
                    results[cid] = result
                except (ValueError, OSError) as exc:
                    issues.append(str(exc))
                    results[cid] = {
                        "total": 0,
                        "passed": 0,
                        "failed": 1,
                        "error": str(exc),
                        "missing_test": not path.is_file(),
                    }
    except (ValueError, OSError) as exc:
        issues.append(str(exc))

    if issues:
        cert.summary = "; ".join(issues)
    elif any(
        "error" in r
        for r in (*cert.visible_results.values(), *cert.emission_results.values())
    ):
        cert.summary = "Visible or emission compliance tests failed"
    elif any("error" in r for r in cert.goodhart_results.values()):
        cert.verdict = "partial"
        cert.summary = "Visible and emission compliance tests pass but Goodhart tests have failures"
    else:
        cert.verdict = "pass"
        cert.summary = "All visible, Goodhart, and emission compliance tests pass"
    if cert.verdict == "pass":
        changed = verify_artifact_hashes(cert, project)
        if changed:
            cert.verdict = "fail"
            cert.summary = "; ".join(changed)
    cert.self_hash = compute_self_hash(cert)
    return cert
