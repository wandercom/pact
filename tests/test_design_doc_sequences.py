"""Seeded rendering and persistence checks for a paper-trail journal."""

from __future__ import annotations

import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pact.design_doc import render_design_doc
from pact.project import ProjectManager
from pact.schemas import (
    ComponentContract,
    DecompositionNode,
    DecompositionTree,
    DesignDocument,
    FieldSpec,
    TestResults,
    TypeSpec,
)


COMPONENTS = ("journal", "lending", "returns")
RIDGES = ("north ridge", "south ridge")


@pytest.fixture
def tmp_project(tmp_path: Path) -> ProjectManager:
    pm = ProjectManager(tmp_path / "test-project")
    pm.init()
    return pm


@pytest.fixture
def journal() -> DesignDocument:
    page = TypeSpec(
        name="Page", kind="struct",
        fields=[FieldSpec(name="ridge", type_ref="str")],
    )
    nodes = {}
    for name in COMPONENTS:
        description = f"Record {name} pages"
        nodes[name] = DecompositionNode(
            component_id=name, name=name.title(), description=description,
            children=["lending", "returns"] if name == "journal" else [],
            parent_id="" if name == "journal" else "journal",
            contract=ComponentContract(
                component_id=name, name=name.title(), description=description,
                types=[page],
            ),
            test_results=TestResults(total=2, passed=2),
        )
    return DesignDocument(
        project_id="paper-trail", title="Paper Trail Journal",
        decomposition_tree=DecompositionTree(root_id="journal", nodes=nodes),
    )


def _sections(markdown):
    sections = {}
    current = "header"
    sections[current] = []
    for line in markdown.splitlines():
        if line.endswith("`)") and "(`" in line:
            current = line.split("`")[-2]
            assert current not in sections
            sections[current] = []
        sections[current].append(line)
    assert list(sections) == ["header", *COMPONENTS]
    return sections


def _check_counts(section, total, passed, failed, errors):
    summary, = [line.strip() for line in section if line.strip().startswith("Tests:")]
    assert summary.startswith(f"Tests: {passed}/{total} passed")
    for label, expected in (("failed", failed), ("errors?", errors)):
        counts = re.findall(rf"\b(\d+) {label}\b", summary)
        assert counts == [str(expected)] or (expected == 0 and not counts), summary


def _reload(project, doc):
    project.save_design_doc(doc)
    loaded = ProjectManager(project.project_dir).load_design_doc()
    assert loaded == doc
    return loaded


def test_errored_lending_example(journal, tmp_project):
    before = render_design_doc(journal)
    assert render_design_doc(journal) == before
    node = journal.decomposition_tree.nodes["lending"]
    node.test_results = TestResults(total=2, passed=1, failed=0, errors=1)
    assert not node.test_results.all_passed
    after = render_design_doc(journal)
    loaded = _reload(tmp_project, journal)
    assert loaded.decomposition_tree.nodes["lending"].test_results.errors == 1
    assert render_design_doc(loaded) == after
    for name in ("header", "journal", "returns"):
        assert _sections(after)[name] == _sections(before)[name]
    _check_counts(_sections(after)["lending"], 2, 1, 0, 1)


@pytest.mark.parametrize("exponent", [4299, 4300])
def test_lending_error_count_at_decimal_digit_limit(journal, exponent):
    node = journal.decomposition_tree.nodes["lending"]
    node.test_results = TestResults(total=0, passed=0, failed=0, errors=10**exponent)
    section = _sections(render_design_doc(journal))["lending"]
    expected = "1" + "0" * exponent
    assert f"Tests: 0/0 passed, {expected} errors" in [line.strip() for line in section]


def test_interrupted_run_differs_from_skipped_examples(journal):
    node = journal.decomposition_tree.nodes["lending"]
    node.test_results = TestResults(total=0, errors=0)
    assert not node.test_results.all_passed
    skipped = _sections(render_design_doc(journal))["lending"]
    _check_counts(skipped, 0, 0, 0, 0)

    node.test_results = TestResults(total=0, errors=1)
    assert not node.test_results.all_passed
    interrupted = _sections(render_design_doc(journal))["lending"]
    assert interrupted != skipped
    _check_counts(interrupted, 0, 0, 0, 1)


@pytest.mark.parametrize("seed", range(10))
def test_design_doc_sequence(seed, journal, tmp_project):
    rng = random.Random(seed)
    examples = {name: dict.fromkeys(RIDGES, "passed") for name in COMPONENTS}
    interrupted = set()
    before = render_design_doc(journal)
    assert render_design_doc(journal) == before

    with ThreadPoolExecutor(max_workers=4) as readers:
        for step in range(50):
            action = rng.choices(
                ["edit", "skip", "interrupt", "render", "reload"],
                weights=[60, 10, 10, 10, 10],
            )[0]
            name = rng.choice(COMPONENTS)
            outcomes = examples[name]
            changed = None
            if action == "edit":
                ridge = rng.choice(RIDGES)
                options = ["passed", "failed", "error"]
                if outcomes[ridge] in options:
                    options.remove(outcomes[ridge])
                outcomes[ridge] = rng.choice(options)
                interrupted.discard(name)
                changed = name
            elif action in ("skip", "interrupt"):
                outcomes.update(dict.fromkeys(RIDGES, "skipped"))
                interrupted.discard(name)
                if action == "interrupt":
                    interrupted.add(name)
                changed = name
            elif action == "reload":
                journal = _reload(tmp_project, journal)

            if changed:
                values = list(outcomes.values())
                journal.decomposition_tree.nodes[name].test_results = TestResults(
                    total=len(values) - values.count("skipped"),
                    passed=values.count("passed"),
                    failed=values.count("failed"),
                    errors=values.count("error") + int(name in interrupted),
                )

            snapshot = journal.model_dump()
            after = render_design_doc(journal)
            assert render_design_doc(journal) == after
            assert list(readers.map(render_design_doc, [journal] * 4)) == [after] * 4
            assert journal.model_dump() == snapshot
            loaded = _reload(tmp_project, journal)
            assert render_design_doc(loaded) == after

            previous = _sections(before)
            sections = _sections(after)
            for key in sections:
                if key != changed:
                    assert sections[key] == previous[key], (seed, step, action, key)
            for key, cases in examples.items():
                counts = Counter(cases.values())
                passed = counts["passed"]
                failed = counts["failed"]
                total = passed + failed + counts["error"]
                errors = counts["error"] + int(key in interrupted)
                results = loaded.decomposition_tree.nodes[key].test_results
                assert (results.total, results.passed, results.failed, results.errors) == (
                    total, passed, failed, errors,
                )
                assert results.all_passed == (total > 0 and failed == errors == 0)
                _check_counts(sections[key], total, passed, failed, errors)
            before = after
