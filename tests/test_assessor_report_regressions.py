"""Keep dependency counts, finding thresholds and rendered reports consistent."""

from pathlib import Path

import pytest

from pact.assessor import assess_codebase, render_assessment_markdown
from pact.schemas_assess import AssessmentCategory
from pact.schemas_tasks import FindingSeverity


@pytest.fixture
def project(tmp_path: Path) -> Path:
    # The test-gap check searches the parent of the assessed directory.
    root = tmp_path / "src"
    root.mkdir()
    return root


def test_self_import_adds_no_dependency(project):
    (project / "solo.py").write_text("import solo\n")

    (module,) = assess_codebase(project).module_metrics
    assert module.imports == []
    assert module.fan_in == module.fan_out == 0


def test_three_module_cycle_identifies_every_member(project):
    (project / "alpha.py").write_text("import beta\n")
    (project / "beta.py").write_text("import gamma\n")
    (project / "gamma.py").write_text("import alpha\n")

    (cycle,) = [
        f for f in assess_codebase(project).findings
        if f.category == AssessmentCategory.tight_coupling
    ]
    assert cycle.severity == FindingSeverity.error
    assert {cycle.module_path, *cycle.related_modules} == {
        "alpha.py", "beta.py", "gamma.py",
    }


@pytest.fixture
def imports_project(project):
    for name in ("seven", "eight", "fourteen"):
        (project / f"{name}.py").write_text("value = 1\n")
    (project / "shared.py").write_text("first = 1\nsecond = 2\n")

    # Test modules count as dependents without generating test gaps themselves.
    for i in range(15):
        imports = ["import shared"]
        if i < 14:
            imports.append("import fourteen")
        if i < 10:
            imports.append("from shared import first")
        if i < 9:
            imports.append("from shared import second")
        if i < 8:
            imports.append("import eight")
        if i < 7:
            imports.append("import seven")
        (project / f"test_client_{i}.py").write_text("\n".join(imports) + "\n")
    return project


def test_hub_and_scattered_import_boundaries(imports_project):
    report = assess_codebase(imports_project)
    hubs = [
        (f.module_path, f.metric_value, f.severity)
        for f in report.findings if f.category == AssessmentCategory.hub_dependency
    ]
    assert sorted(hubs) == [
        ("eight.py", 8, FindingSeverity.warning),
        ("fourteen.py", 14, FindingSeverity.warning),
        ("shared.py", 15, FindingSeverity.error),
    ]
    scattered = [
        (f.metric_value, f.severity)
        for f in report.findings if f.category == AssessmentCategory.scattered_logic
    ]
    assert sorted(scattered) == [
        (9, FindingSeverity.info),
        (10, FindingSeverity.warning),
    ]


def test_warning_override_preserves_default_error_threshold(imports_project):
    def hubs(report):
        return {
            f.module_path: f.severity for f in report.findings
            if f.category == AssessmentCategory.hub_dependency
        }

    before = hubs(assess_codebase(imports_project))
    after = hubs(assess_codebase(imports_project, thresholds={"hub_fan_in_warning": 9}))
    assert before["eight.py"] == FindingSeverity.warning
    assert after == {
        "fourteen.py": FindingSeverity.warning,
        "shared.py": FindingSeverity.error,
    }


def test_report_order_and_summary(imports_project):
    report = assess_codebase(imports_project)
    # Two hub warnings and one scattered warning, plus four gaps and one info.
    assert [f.severity for f in report.findings] == (
        [FindingSeverity.error] + [FindingSeverity.warning] * 3 + [FindingSeverity.info] * 5
    )
    for severity in (FindingSeverity.warning, FindingSeverity.info):
        ids = [f.id for f in report.findings if f.severity == severity]
        assert ids == sorted(ids)
    assert report.summary == "19 modules analyzed. 1 error(s), 3 warning(s), 5 info(s)."

    markdown = render_assessment_markdown(report)
    assert report.summary in markdown
    rows = markdown.split("## Top Modules by Fan-In")[1].strip().splitlines()[2:]
    assert [row.split("|")[1].strip() for row in rows[:4]] == [
        "shared.py", "fourteen.py", "eight.py", "seven.py",
    ]
