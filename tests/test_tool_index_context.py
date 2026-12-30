"""Keep failed lookups and out-of-scope symbols out of agent context."""

from pathlib import Path
from unittest.mock import patch

from pact.schemas_testgen import (
    CallGraphEntry,
    CscopeRef,
    CtagsSymbol,
    ToolIndex,
    TreeSitterSymbol,
)
from pact.tool_index import query_kindex, render_tool_index_context


def test_failed_context_with_stdout_returns_search_result():
    results = [(1, "partial context", "lookup failed"), (0, "search hit", "")]
    with (
        patch("pact.tool_index.shutil.which", return_value="kin"),
        patch("pact.tool_index._run_quiet", side_effect=results) as run,
    ):
        assert query_kindex(Path("sample")) == "search hit"

    assert [call.args[0][:3] for call in run.call_args_list] == [
        ["kin", "context", "sample"],
        ["kin", "search", "sample"],
    ]


def test_ctags_filters_by_file_before_limiting_symbols():
    index = ToolIndex(symbols=[
        CtagsSymbol(name="unrelated", file_path="other.py", line_number=1),
        CtagsSymbol(name="read", file_path="data.py", line_number=3),
        CtagsSymbol(name="parse", file_path="data.py", line_number=8),
        CtagsSymbol(name="write", file_path="data.py", line_number=15),
    ])

    text = render_tool_index_context(index, file_path="data.py", max_symbols=2)

    assert [line for line in text.splitlines() if line.startswith("- ")] == [
        "- read [data.py:3]",
        "- parse [data.py:8]",
    ]


def test_tree_sitter_limits_symbols_and_preserves_line_spans():
    index = ToolIndex(tree_sitter_symbols=[
        TreeSitterSymbol(name="read", file_path="data.py", start_line=3, end_line=7),
        TreeSitterSymbol(name="parse", file_path="data.py", start_line=9, end_line=9),
        TreeSitterSymbol(name="write", file_path="data.py", start_line=15, end_line=20),
    ])

    text = render_tool_index_context(index, max_symbols=2)

    assert [line for line in text.splitlines() if line.startswith("- ")] == [
        "- read [data.py:L3-7]",
        "- parse [data.py:L9]",
    ]


def test_call_graph_limits_and_counts_each_direction_separately():
    entry = CallGraphEntry(
        function="parse",
        file_path="data.py",
        callers=[
            CscopeRef(symbol="load", file_path="input.py", line_number=5),
            CscopeRef(symbol="reload", file_path="input.py", line_number=12),
            CscopeRef(symbol="preview", file_path="input.py", line_number=20),
        ],
        callees=[
            CscopeRef(symbol="split", file_path="tokens.py", line_number=2),
            CscopeRef(symbol="trim", file_path="tokens.py", line_number=6),
            CscopeRef(symbol="check", file_path="tokens.py", line_number=10),
            CscopeRef(symbol="merge", file_path="tokens.py", line_number=14),
        ],
    )

    text = render_tool_index_context(
        ToolIndex(call_graph=[entry]), function_name="parse", max_callers=2
    )

    assert text.splitlines()[2:] == [
        "Callers (3):",
        "  <- load [input.py:5]",
        "  <- reload [input.py:12]",
        "  ... and 1 more",
        "",
        "Callees (4):",
        "  -> split [tokens.py:2]",
        "  -> trim [tokens.py:6]",
        "  ... and 2 more",
    ]
