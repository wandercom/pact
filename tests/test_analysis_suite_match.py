"""Cross-artifact analysis of visible suites filed under planned components."""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import pytest
from pydantic import PrivateAttr, field_serializer

from pact.analyzer import analyze_project
from pact.cli import cmd_analyze
from pact.project import ProjectManager
from pact.schemas import ComponentContract, ContractTestSuite, DecompositionTree, FunctionContract
from pact.schemas_tasks import AnalysisFinding, AnalysisReport, FindingCategory, FindingSeverity
from tests.test_analyzer import _contract, _suite
from tests.test_project import tmp_project as tmp_project
from tests.test_wavefront import _make_tree


def _tree(root: str, *children: str) -> DecompositionTree:
    return _make_tree([(root, "", list(children))] + [(cid, root, []) for cid in children])


def _counter(
    cid: str, version: int, *extra: str, deps: list[str] | None = None,
) -> ComponentContract:
    contract = _contract(
        cid, description="Tracks the running count of items added to the current batch.",
        functions=[
            FunctionContract(
                name=name, description=f"Run {name}", inputs=[],
                output_type="int" if name == "count" else "bool",
            )
            for name in ("count", *extra)
        ],
        deps=deps,
    )
    contract.version = version
    return contract


def _cases(cid: str, version: int, *extra: str) -> ContractTestSuite:
    functions = ["count", *extra]
    suite = _suite(cid, functions, ["happy_path"] * len(functions))
    suite.contract_version = version
    return suite


def _coverage(report: AnalysisReport) -> list[AnalysisFinding]:
    return [f for f in report.findings if f.category == FindingCategory.coverage_gap]


def _assert_gap(report: AnalysisReport, cid: str, severity: FindingSeverity, detail: str):
    gap, = _coverage(report)
    assert gap.severity == severity
    assert gap.component_id == cid
    assert detail in gap.description


def _assert_mismatches(
    report: AnalysisReport, cid: str, *,
    contract_id: str | None = None, suite_id: str | None = None,
    versions: tuple[int, int] | None = None,
):
    expected: dict[tuple[str, str], tuple[str | int, str | int]] = {}
    suite_path = f"tests/{cid}/contract_test_suite.json"
    if contract_id is not None:
        expected[(f"contracts/{cid}/interface.json", "component_id")] = (cid, contract_id)
    if suite_id is not None:
        expected[(suite_path, "component_id")] = (cid, suite_id)
    if versions is not None:
        expected[(suite_path, "contract_version")] = versions

    findings = [f for f in report.findings if f.category == FindingCategory.consistency]
    assert len(findings) == len(expected)
    assert len({f.id for f in findings}) == len(expected)
    for (path, field), (wanted, actual) in expected.items():
        matches = [
            f for f in findings if path in f.artifacts and path in f.description
            and re.search(rf"\b{field}\b", f.description)
        ]
        assert len(matches) == 1, findings
        finding = matches[0]
        findings.remove(finding)
        assert finding.severity == FindingSeverity.error
        assert finding.component_id == cid
        # The directory name alone must not supply the expected component ID.
        message = finding.description.replace(path, "")
        match = re.search(rf"\bexpected\b.*?\b({wanted}|{actual})\b", message, re.I)
        assert match and match.group(1) == str(wanted), message
        assert re.search(rf"\b{actual}\b", message)


def test_older_suite_is_an_error_even_with_complete_coverage():
    report = analyze_project(
        _tree("fern"), {"fern": _counter("fern", 4, "fold")},
        {"fern": _cases("fern", 3, "fold")},
    )

    assert len(report.errors) == 1
    _assert_mismatches(report, "fern", versions=(4, 3))
    assert _coverage(report) == []


@pytest.mark.parametrize("field, updated", [("contract_version", 4), ("version", 3)])
def test_version_error_uses_the_values_compared_during_an_update(monkeypatch, field, updated):
    tree = _tree("fern")
    contracts = {"fern": _counter("fern", 4, "fold")}
    suites = {"fern": _cases("fern", 3, "fold")}
    artifact = suites["fern"] if field == "contract_version" else contracts["fern"]
    read = type(artifact).__getattribute__

    def read_then_update(self, name):
        value = read(self, name)
        if self is artifact and name == field and value != updated:
            # Let the writer finish after the first read, before any possible reread.
            worker.submit(setattr, self, name, updated).result()
        return value

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(type(artifact), "__getattribute__", read_then_update)
        report = analyze_project(tree, contracts, suites)

    assert contracts["fern"].version == suites["fern"].contract_version == updated
    _assert_mismatches(report, "fern", versions=(4, 3))
    assert analyze_project(tree, contracts, suites).findings == []


@pytest.mark.parametrize("field, initial, updated", [
    ("contract_version", ("fern", 3), ("moss", 4)),
    ("contract_version", ("moss", 4), ("fern", 3)),
    ("version", ("fern", 4), ("moss", 3)),
    ("version", ("moss", 3), ("fern", 4)),
])
@pytest.mark.parametrize("version_first", [False, True], ids=["id-first", "version-first"])
def test_reassignment_cannot_mix_id_and_version(
    monkeypatch, field, initial, updated, version_first,
):
    tree = _tree("fern")
    contracts = {"fern": _counter("fern", 4, "fold")}
    suites = {"fern": _cases("fern", 3, "fold")}
    artifact = suites["fern"] if field == "contract_version" else contracts["fern"]
    artifact.component_id = initial[0]
    setattr(artifact, field, initial[1])
    read = type(artifact).__getattribute__
    changes = [("component_id", updated[0]), (field, updated[1])]
    if version_first:
        changes.reverse()
    first, replacement = changes[0]

    def reassign():
        for name, value in changes:
            setattr(artifact, name, value)

    def read_then_reassign(self, name):
        value = read(self, name)
        if self is artifact and name == first and value != replacement:
            # Complete both writes before the analyzer can read another field.
            worker.submit(reassign).result()
        return value

    before = analyze_project(tree, contracts, suites)
    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(type(artifact), "__getattribute__", read_then_reassign)
        report = analyze_project(tree, contracts, suites)

    assert (artifact.component_id, getattr(artifact, field)) == updated
    after = analyze_project(tree, contracts, suites)
    assert len(before.errors) == len(after.errors) == 1
    assert report.findings in (before.findings, after.findings)


@pytest.mark.parametrize("field, updated", [("contract_version", 4), ("version", 3)])
@pytest.mark.parametrize("repeat", [False, True], ids=["restore", "move-again"])
def test_temporary_reassignment_never_matches_fern(monkeypatch, field, updated, repeat):
    tree = _tree("fern")
    contracts = {"fern": _counter("fern", 4, "fold")}
    suites = {"fern": _cases("fern", 3, "fold")}
    artifact = suites["fern"] if field == "contract_version" else contracts["fern"]
    original = getattr(artifact, field)
    read = type(artifact).__getattribute__

    def move():
        artifact.component_id = "moss"
        setattr(artifact, field, updated)

    def restore():
        setattr(artifact, field, original)
        artifact.component_id = "fern"

    def advance():
        # Both versions advance while the owner remains moss.
        contracts["fern"].version = updated + 1
        suites["fern"].contract_version = updated + 1

    changes = iter([move, restore, move, advance] if repeat else [move, restore])

    def read_owner(self, name):
        if self is artifact and name == "component_id":
            # Only moss ever has the matching version, even if fern is
            # restored just before the analyzer checks the ID again.
            change = next(changes, None)
            if change is restore:
                worker.submit(change).result()
            elif change is not None:
                value = read(self, name)
                worker.submit(change).result()
                return value
        return read(self, name)

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(type(artifact), "__getattribute__", read_owner)
        report = analyze_project(tree, contracts, suites)

    if not repeat:
        _assert_mismatches(report, "fern", versions=(4, 3))
    elif field == "version":
        _assert_mismatches(report, "fern", contract_id="moss")
    else:
        _assert_mismatches(report, "fern", suite_id="moss")


def test_moving_suite_stays_ahead_of_the_contract(monkeypatch):
    tree = _tree("fern")
    contract = _counter("fern", 3, "fold")
    suite = _cases("fern", 4, "fold")
    read = ContractTestSuite.__getattribute__

    def advance(version):
        suite.contract_version = version + 1
        contract.version = version

    def read_then_advance(self, name):
        value = read(self, name)
        if self is suite and name == "contract_version" and value < 8:
            # Even the intermediate state has a newer suite. Only a stale
            # suite version and the next contract version appear to match.
            worker.submit(advance, value).result()
        return value

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(ContractTestSuite, "__getattribute__", read_then_advance)
        report = analyze_project(tree, {"fern": contract}, {"fern": suite})

    assert suite.contract_version == contract.version + 1
    assert len(report.errors) == 1
    assert report.findings in [
        analyze_project(
            tree, {"fern": _counter("fern", version, "fold")},
            {"fern": _cases("fern", version + 1, "fold")},
        ).findings
        for version in range(3, contract.version + 1)
    ]


@pytest.mark.parametrize("field, updates", [
    ("version", ()),
    ("version", (3,)),
    ("contract_version", (3,)),
    ("version", (3, None, 4)),
    ("contract_version", (3, None, 4)),
], ids=["stable", "contract-once", "suite-once", "contract-first", "suite-first"])
def test_matching_version_updates_keep_the_coverage_gap(monkeypatch, field, updates):
    tree = _tree("fern")
    contract = _counter("fern", 2, "reset")
    suite = _cases("fern", 2)
    artifact = contract if field == "version" else suite
    read = type(artifact).__getattribute__
    read_contract = ComponentContract.__getattribute__
    read_suite = ContractTestSuite.__getattribute__
    pending = iter(updates)
    history = [(contract.version, suite.contract_version)]

    def record():
        history.append((read_contract(contract, "version"), read_suite(suite, "contract_version")))

    def advance(version):
        if field == "version":
            contract.version = version
            record()
            suite.contract_version = version
        else:
            suite.contract_version = version
            record()
            contract.version = version
        record()

    def read_then_advance(self, name):
        value = read(self, name)
        if self is artifact and name == field:
            # Complete both writes before the analyzer can read another field.
            version = next(pending, None)
            if version is not None:
                worker.submit(advance, version).result()
        return value

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(type(artifact), "__getattribute__", read_then_advance)
        report = analyze_project(tree, {"fern": contract}, {"fern": suite})

    if len(updates) == 1:
        intermediate = (3, 2) if field == "version" else (2, 3)
        assert history == [(2, 2), intermediate, (3, 3)]
    elif field == "contract_version":
        assert history == [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]
    elif updates:
        assert history == [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4)]
    _assert_mismatches(report, "fern")
    _assert_gap(
        report, "fern", FindingSeverity.warning, "Function 'reset' in 'fern' has no test cases",
    )


@pytest.mark.parametrize("field", ["version", "contract_version"])
@pytest.mark.parametrize("lag", [0, 1], ids=["together", "suite-behind"])
@pytest.mark.parametrize("updates", [
    range(3, 13), (3, None, 4, None, 5, None, 6), (3, None, None, 4, None, None, 5),
], ids=["every-read", "every-other-read", "every-third-read"])
def test_versions_advancing_across_retries(monkeypatch, field, lag, updates):
    tree = _tree("fern")
    contract = _counter("fern", 2, "reset")
    suite = _cases("fern", 2 - lag)
    artifact = contract if field == "version" else suite
    read = type(artifact).__getattribute__
    pending = iter(updates)

    def advance(version):
        contract.version = version
        suite.contract_version = version - lag

    def read_then_advance(self, name):
        value = read(self, name)
        if self is artifact and name == field:
            version = next(pending, None)
            if version is not None:
                worker.submit(advance, version).result()
        return value

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(type(artifact), "__getattribute__", read_then_advance)
        report = analyze_project(tree, {"fern": contract}, {"fern": suite})

    assert contract.version > 2
    if lag:
        assert len(report.errors) == 1
        assert _coverage(report) == []
    else:
        _assert_mismatches(report, "fern")
        _assert_gap(report, "fern", FindingSeverity.warning, "reset")
    assert report.findings in [
        analyze_project(
            tree, {"fern": _counter("fern", version, "reset")},
            {"fern": _cases("fern", version - lag)},
        ).findings
        for version in range(2, contract.version + 1)
    ]


@pytest.mark.parametrize("restore_before_id", [False, True], ids=["after-version", "before-id"])
def test_suite_swapping_between_id_and_version_reads_never_matches(monkeypatch, restore_before_id):
    tree = _tree("fern")
    contract = _counter("fern", 4, "fold")
    suite = _cases("fern", 3, "fold")
    read = ContractTestSuite.__getattribute__

    def move():
        suite.component_id = "moss"
        suite.contract_version = 4

    def restore():
        suite.contract_version = 3
        suite.component_id = "fern"

    def read_then_swap(self, name):
        value = read(self, name)
        if self is suite:
            # A forward scan can see fern and 4 every time, but never together.
            if name == "component_id" and value == "fern":
                worker.submit(move).result()
            elif name == "component_id" and restore_before_id:
                worker.submit(restore).result()
                return read(self, name)
            elif name == "contract_version" and value == 4 and not restore_before_id:
                worker.submit(restore).result()
        return value

    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(ContractTestSuite, "__getattribute__", read_then_swap)
        report = analyze_project(tree, {"fern": contract}, {"fern": suite})

    assert report.errors
    assert report.findings in [
        analyze_project(tree, {"fern": contract}, {"fern": _cases(owner, version, "fold")}).findings
        for owner, version in [("fern", 3), ("moss", 4), ("moss", 3)]
    ]


def test_reassigned_suite_matches_only_when_both_fields_agree():
    tree = _tree("fern")
    contracts = {"fern": _counter("fern", 4, "fold")}
    suite = _cases("fern", 3, "fold")
    suites = {"fern": suite}

    _assert_mismatches(analyze_project(tree, contracts, suites), "fern", versions=(4, 3))
    suite.component_id = "moss"
    _assert_mismatches(
        analyze_project(tree, contracts, suites), "fern", suite_id="moss", versions=(4, 3),
    )
    suite.contract_version = 4
    _assert_mismatches(analyze_project(tree, contracts, suites), "fern", suite_id="moss")
    suite.component_id = "fern"
    assert analyze_project(tree, contracts, suites).findings == []


def test_matching_versions_with_complete_coverage_have_no_findings():
    report = analyze_project(
        _tree("fern"), {"fern": _counter("fern", 4, "fold")},
        {"fern": _cases("fern", 4, "fold")},
    )

    assert report.findings == []


def test_newer_suite_cannot_establish_function_coverage():
    tree = _tree("pebble")
    contracts = {"pebble": _counter("pebble", 2, "reset")}
    suites = {"pebble": _cases("pebble", 5)}
    report = analyze_project(tree, contracts, suites)

    assert _coverage(report) == []
    _assert_mismatches(report, "pebble", versions=(2, 5))

    suites["pebble"] = _cases("pebble", 2)
    updated = analyze_project(tree, contracts, suites)
    assert updated.errors == []
    _assert_mismatches(updated, "pebble")
    _assert_gap(updated, "pebble", FindingSeverity.warning, "reset")


def test_suite_filed_under_another_component_with_the_same_function(tmp_project: ProjectManager):
    tmp_project.save_tree(_tree("reed", "moss"))
    tmp_project.save_contract(_counter("reed", 2, deps=["moss"]))
    tmp_project.save_contract(_counter("moss", 2))
    reed = tmp_project.save_test_suite(_cases("reed", 2))
    moss = tmp_project.save_test_suite(_cases("moss", 2))
    reed.write_bytes(moss.read_bytes())

    reopened = ProjectManager(tmp_project.project_dir)
    tree = reopened.load_tree()
    assert tree is not None
    report = analyze_project(tree, reopened.load_all_contracts(), reopened.load_all_test_suites())
    _assert_mismatches(report, "reed", suite_id="moss")
    assert _coverage(report) == []
    assert any(
        f.category == FindingCategory.duplication
        and "reed.count" in f.description and "moss.count" in f.description
        for f in report.findings
    )


def test_wrong_contract_id_blocks_coverage_even_at_the_same_version():
    report = analyze_project(
        _tree("clay"), {"clay": _counter("sand", 2, "reset")}, {"clay": _cases("clay", 2)},
    )

    _assert_mismatches(report, "clay", contract_id="sand")
    assert _coverage(report) == []


def test_wrong_contract_id_survives_a_missing_suite():
    report = analyze_project(_tree("clay"), {"clay": _counter("sand", 2, "reset")}, {})

    _assert_mismatches(report, "clay", contract_id="sand")
    _assert_gap(report, "clay", FindingSeverity.error, "no test suite")


def test_wrong_suite_id_survives_a_missing_contract():
    report = analyze_project(_tree("reed"), {}, {"reed": _cases("moss", 2)})

    _assert_mismatches(report, "reed", suite_id="moss")
    _assert_gap(report, "reed", FindingSeverity.error, "no contract")


def test_wrong_suite_id_blocks_coverage_even_at_the_same_version():
    report = analyze_project(
        _tree("reed"), {"reed": _counter("reed", 2, "reset")}, {"reed": _cases("moss", 2)},
    )

    _assert_mismatches(report, "reed", suite_id="moss")
    assert _coverage(report) == []


def test_bad_suite_does_not_hide_coverage_gaps_in_a_matching_pair():
    tree = _tree("reed", "moss")
    contracts = {
        "reed": _counter("reed", 2, "reset", deps=["moss"]),
        "moss": _counter("moss", 2, "reset"),
    }
    suites = {"reed": _cases("reed", 1), "moss": _cases("moss", 2)}
    report = analyze_project(tree, contracts, suites)

    _assert_mismatches(report, "reed", versions=(2, 1))
    _assert_gap(report, "moss", FindingSeverity.warning, "reset")


def test_version_error_does_not_hide_a_missing_child_dependency():
    tree = _tree("reed", "moss")
    contracts = {cid: _counter(cid, 2) for cid in tree.nodes}
    suites = {"reed": _cases("reed", 1), "moss": _cases("moss", 2)}
    report = analyze_project(tree, contracts, suites)

    assert len(report.errors) == 2
    assert all(f.component_id == "reed" and f.category == FindingCategory.consistency
               for f in report.errors)
    assert any("missing dependencies" in f.description and "moss" in f.description
               for f in report.errors)
    assert any("contract_version" in f.description for f in report.errors)


def test_tree_key_wins_even_when_both_files_agree_with_the_node_field():
    tree = _tree("birch")
    tree.nodes["birch"].component_id = "ash"
    report = analyze_project(
        tree, {"birch": _counter("ash", 6, "reset")}, {"birch": _cases("ash", 6)},
    )

    _assert_mismatches(report, "birch", contract_id="ash", suite_id="ash")
    assert _coverage(report) == []


def test_both_ids_and_version_are_three_distinct_errors():
    contracts = {"birch": _counter("ash", 6)}
    suites = {"birch": _cases("elm", 5)}
    report = analyze_project(_tree("birch"), contracts, suites)

    _assert_mismatches(report, "birch", contract_id="ash", suite_id="elm", versions=(6, 5))
    assert report.summary == "3 error(s), 0 warning(s), 0 info(s)"
    assert contracts == {"birch": _counter("ash", 6)}
    assert suites == {"birch": _cases("elm", 5)}


@pytest.mark.parametrize("json_output", [True, False], ids=["json", "markdown"])
def test_reopened_project_reports_only_oak(tmp_project: ProjectManager, capsys, json_output):
    tmp_project.save_tree(_tree("pine", "oak"))
    paths = [
        tmp_project.tree_path,
        tmp_project.save_contract(_counter("pine", 3, deps=["oak"])),
        tmp_project.save_contract(_counter("oak", 4)),
        tmp_project.save_test_suite(_cases("pine", 3)),
        tmp_project.save_test_suite(_cases("oak", 3)),
    ]
    # Preserve even formatting that would be lost by saving the models again.
    for path in paths:
        path.write_bytes(path.read_bytes() + b"\n")
    before = {path: path.read_bytes() for path in paths}

    cmd_analyze(argparse.Namespace(
        project_dir=str(tmp_project.project_dir), json_output=json_output,
    ))
    output = capsys.readouterr().out
    assert {path: path.read_bytes() for path in paths} == before
    saved = ProjectManager(tmp_project.project_dir).load_analysis()
    assert isinstance(saved, AnalysisReport)
    assert len(saved.errors) == 1
    _assert_mismatches(saved, "oak", versions=(4, 3))
    if json_output:
        assert AnalysisReport.model_validate_json(output) == saved
    else:
        assert "## ERRORS (1)" in output
        assert f"[oak] [consistency] {saved.errors[0].description}" in output
        assert "[pine] [consistency]" not in output


def test_repeated_analysis_does_not_run_the_suite_serializer():
    class WillowSuite(ContractTestSuite):
        _journal = PrivateAttr(default_factory=lambda: (Lock(), []))

        @field_serializer("contract_version")
        def record_version(self, value: int) -> int:
            lock, history = self._journal
            with lock:
                history.append(value)
            return value

    tree = _tree("willow")
    contracts = {"willow": _counter("willow", 4)}
    suite = WillowSuite(
        component_id="willow", contract_version=3, test_cases=_cases("willow", 3).test_cases,
    )
    suites: dict[str, ContractTestSuite] = {"willow": suite}
    _, history = suite._journal
    reports = [analyze_project(tree, contracts, suites) for _ in range(2)]

    assert history == []
    assert suite._journal[1] is history
    assert suite.contract_version == 3
    assert contracts["willow"].version == 4
    for report in reports:
        _assert_mismatches(report, "willow", versions=(4, 3))


def test_analysis_reads_only_public_model_fields(monkeypatch):
    tree = _tree("fern")
    contracts = {"fern": _counter("fern", 4)}
    suites = {"fern": _cases("fern", 3)}

    def unexpected_call(*args, **kwargs):
        pytest.fail("Analysis must read the model fields directly")

    for model in (DecompositionTree, ComponentContract, ContractTestSuite):
        monkeypatch.setattr(model, "__pydantic_private__", property(unexpected_call))
        for method in ("__copy__", "__deepcopy__", "model_copy", "model_dump", "model_dump_json"):
            monkeypatch.setattr(model, method, unexpected_call)

    report = analyze_project(tree, contracts, suites)
    _assert_mismatches(report, "fern", versions=(4, 3))
