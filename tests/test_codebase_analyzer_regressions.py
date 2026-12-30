"""Guard analyzer scope and the source evidence behind coverage and risk ratings."""

import pytest

from pact.codebase_analyzer import (
    analyze_codebase,
    discover_source_files,
    extract_functions,
)
from pact.schemas_testgen import SecurityRiskLevel


def test_custom_exclusion_prunes_only_the_named_directory(tmp_path):
    for directory in ("generated", "app"):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "main.py").touch()

    files = discover_source_files(tmp_path, exclude=["generated"])

    assert [file.path for file in files] == ["app/main.py"]


def test_explicit_list_requires_python_files_inside_project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.touch()
    for name in ("main.py", "main.js", "unlisted.py"):
        (root / name).touch()
    (root / "files.txt").write_text(f"main.js\n{outside}\nmain.py\n")

    files = discover_source_files(root, include=["files.txt"])

    assert [file.path for file in files] == ["main.py"]


def test_extraction_preserves_exact_function_boundaries(tmp_path):
    body = """def double(value):
    result = value * 2
    return result"""
    path = tmp_path / "numbers.py"
    path.write_text(f"BEFORE = 1\n{body}\nAFTER = 2\n")

    function, = extract_functions(path)

    assert function.body_source == body


def test_three_case_match_has_complexity_three(tmp_path):
    path = tmp_path / "labels.py"
    path.write_text("""def label(value):
    match value:
        case 0:
            return "zero"
        case 1:
            return "one"
        case _:
            return "other"
""")

    function, = extract_functions(path)

    assert function.complexity == 3


def test_name_alone_covers_login_once(tmp_path):
    (tmp_path / "account.py").write_text("def login(): pass\n")
    (tmp_path / "test_account.py").write_text("def test_login(): pass\n")

    report = analyze_codebase(tmp_path)

    test_file, = report.test_files
    assert test_file.imported_modules == []
    assert test_file.referenced_names == []
    entry, = report.coverage.entries
    assert entry.function_name == "login"
    assert entry.covered
    assert entry.test_count == 1


def test_import_and_reference_without_named_tests_count_as_one(tmp_path):
    # A module-level reference establishes coverage without a countable test function.
    (tmp_path / "account.py").write_text("def login(): pass\n")
    (tmp_path / "test_account.py").write_text("import account\naccount.login()\n")

    report = analyze_codebase(tmp_path)

    entry, = report.coverage.entries
    assert entry.covered
    assert entry.test_count == 1


@pytest.mark.parametrize(
    "complexity, covered, risk",
    [
        (4, False, SecurityRiskLevel.high),
        (5, False, SecurityRiskLevel.critical),
        (5, True, SecurityRiskLevel.low),
    ],
)
def test_security_rating_at_critical_threshold(tmp_path, complexity, covered, risk):
    package = tmp_path / "app"
    package.mkdir()
    extra = "    if pending: return False\n" if complexity == 5 else ""
    (package / "access.py").write_text(
        "def allow(Is_Admin, active, ready, pending):\n"
        "    if Is_Admin: return True\n"
        "    if active: return True\n"
        "    if ready: return True\n"
        f"{extra}"
        "    return False\n"
    )
    if covered:
        (tmp_path / "test_access.py").write_text("def test_allow(): pass\n")

    report = analyze_codebase(tmp_path)

    finding, = report.security.findings
    assert finding.function_name == "allow"
    assert finding.file_path == "app/access.py"
    assert finding.pattern_matched == "variable: Is_Admin"
    assert finding.complexity == complexity
    assert finding.covered is covered
    assert finding.risk_level == risk
