"""Codebase analysis promises, observed through the public entry point."""

from __future__ import annotations

from pathlib import Path

from pact.codebase_analyzer import analyze_codebase


def _write_project(root: Path, filename: str, source: str) -> None:
    """Create a one-file project that does not start optional indexing programs."""
    (root / "pact.yaml").write_text("tool_index_enabled: false\n", encoding="utf-8")
    (root / filename).write_text(source, encoding="utf-8")


def test_adjacent_concise_arrows_are_each_scored_on_their_own_branches(
    tmp_path: Path,
) -> None:
    """A concise TypeScript arrow function's complexity counts only its own branches.

    Its body ends at the line break before a statement indented no further than
    the arrow's own line. Red if a next statement at equal indentation does not
    end the body: the first function would then also count the second's branches.
    """
    _write_project(
        tmp_path,
        "choices.ts",
        "const bothReady = (left: boolean, right: boolean) => left && right\n"
        "const pickSize = (a: boolean, b: boolean, c: boolean) => a || b || c ? 10 : 20\n",
    )

    analysis = analyze_codebase(tmp_path, language="typescript")

    scores = sorted(
        (function.name, function.complexity)
        for source_file in analysis.source_files
        for function in source_file.functions
    )
    assert scores == [
        ("bothReady", 2),  # 1 + one &&
        ("pickSize", 4),  # 1 + two || + one ternary
    ]


def test_commented_out_dynamic_imports_are_not_dependencies(tmp_path: Path) -> None:
    """A commented-out TypeScript import is not a dependency; a live one is.

    Red if line comments or block comments are scanned as code, which would
    report a retired specifier, or if the live dynamic import is missed.
    """
    _write_project(
        tmp_path,
        "panels.ts",
        '// const oldPanel = import("./line-retired")\n'
        'const panel = import("./live-panel")\n'
        "/*\n"
        'const olderPanel = import("./block-retired")\n'
        "*/\n",
    )

    analysis = analyze_codebase(tmp_path, language="typescript")

    assert [source_file.imports for source_file in analysis.source_files] == [
        ["./live-panel"]
    ]


def test_conditional_expression_on_last_line_is_a_security_sensitive_branch(
    tmp_path: Path,
) -> None:
    """A conditional expression on a sensitive name is a security-sensitive branch.

    Red if conditional expressions are not treated as branches, or if a
    function's last line is lost: either way the only finding disappears.
    """
    _write_project(
        tmp_path,
        "labels.py",
        "def choose_label(is_admin):\n"
        '    full = "all rows"\n'
        '    short = "some rows"\n'
        "    return full if is_admin else short\n",
    )

    analysis = analyze_codebase(tmp_path)

    assert [
        (finding.function_name, finding.pattern_matched)
        for finding in analysis.security.findings
    ] == [("choose_label", "variable: is_admin")]
