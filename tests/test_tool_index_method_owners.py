"""Check tree-sitter method ownership without installing language grammars."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pact.adopt import _process_one_file, build_decomposition_tree
from pact.codebase_analyzer import analyze_codebase
from pact.schemas import ComponentContract
from pact.schemas_testgen import CtagsSymbol, ToolIndex, TreeSitterSymbol
from pact.tool_index import _walk_tree_sitter, render_tool_index_context


class _Node:
    """Minimal tree-sitter node with parent links and zero-based leaf rows."""

    start_point: tuple[int, int]
    end_point: tuple[int, int]

    def __init__(self, kind: str, *children: _Node, text: bytes = b"", row: int = 0):
        self.type = kind
        self.text = text
        self.children = list(children)
        self.parent: _Node | None = None
        self.start_point = children[0].start_point if children else (row, 0)
        self.end_point = children[-1].end_point if children else (row, len(text))
        for child in children:
            child.parent = self


def _symbols(root: _Node, path: str) -> list[TreeSitterSymbol]:
    symbols: list[TreeSitterSymbol] = []
    _walk_tree_sitter(root, path, symbols)
    return symbols


def _python_class(
    owner: bytes, decorator: bytes, name: bytes, *body: _Node, row: int = 0,
) -> _Node:
    method = _Node(
        "function_definition",
        _Node("identifier", text=name, row=row + 2),
        _Node("block", *body, row=row + 3),
    )
    decorated = _Node(
        "decorated_definition",
        _Node("decorator", text=decorator, row=row + 1),
        method,
    )
    return _Node(
        "class_definition",
        _Node("identifier", text=owner, row=row),
        _Node("block", decorated),
    )


def _script_class(
    owner: bytes, name: bytes, identifier: str, row: int = 0,
    *, kind: str = "class_declaration",
) -> _Node:
    method = _Node(
        "method_definition",
        _Node("property_identifier", text=name, row=row + 1),
    )
    return _Node(
        kind,
        _Node("class", text=b"class", row=row),
        _Node(identifier, text=owner, row=row),
        _Node("class_body", _Node("{", row=row), method, _Node("}", row=row + 2)),
    )


def test_python_classmethod_keeps_owner_and_definition_span():
    root = _python_class(b"Tray", b"@classmethod", b"build")

    build, = [s for s in _symbols(root, "tray.py") if s.name == "build"]

    assert build.kind == "function_definition"
    assert (build.parent, build.parent_kind) == ("Tray", "class")
    assert (build.start_line, build.end_line) == (3, 4)


def test_python_property_renders_with_its_owner():
    root = _python_class(b"Meter", b"@property", b"reading")
    index = ToolIndex(tree_sitter_symbols=_symbols(root, "meter.py"))

    text = render_tool_index_context(index, file_path="meter.py")

    assert "- reading (in Meter) [meter.py:L3-4]" in text.splitlines()
    reading, = [s for s in index.tree_sitter_symbols if s.name == "reading"]
    assert (reading.parent, reading.parent_kind) == ("Meter", "class")


def test_decorated_method_belongs_to_the_innermost_class():
    inner = _python_class(b"Dial", b"@classmethod", b"reset", row=1)
    root = _Node(
        "class_definition",
        _Node("identifier", text=b"Panel"),
        _Node("block", inner),
    )

    reset, = [s for s in _symbols(root, "panel.py") if s.name == "reset"]

    assert (reset.parent, reset.parent_kind) == ("Dial", "class")


def test_javascript_method_in_class_body_has_class_owner():
    root = _script_class(b"Lantern", b"dim", "identifier")

    dim, = [s for s in _symbols(root, "lantern.js") if s.name == "dim"]

    assert (dim.parent, dim.parent_kind) == ("Lantern", "class")
    assert (dim.start_line, dim.end_line) == (2, 2)


def test_typescript_same_named_methods_keep_distinct_owners():
    root = _Node(
        "program",
        _script_class(b"Cabinet", b"open", "type_identifier"),
        _script_class(b"Locker", b"open", "type_identifier", row=4),
    )

    symbols = _symbols(root, "storage.ts")

    assert sorted(
        (s.start_line, s.parent, s.parent_kind) for s in symbols if s.name == "open"
    ) == [(2, "Cabinet", "class"), (6, "Locker", "class")]
    text = render_tool_index_context(ToolIndex(tree_sitter_symbols=symbols))
    assert "- open (in Cabinet) [storage.ts:L2]" in text.splitlines()
    assert "- open (in Locker) [storage.ts:L6]" in text.splitlines()


@pytest.mark.parametrize(
    "kind, identifier, path",
    [
        ("abstract_class_declaration", "type_identifier", "beacon.ts"),
        ("class", "identifier", "beacon.js"),
        ("class", "type_identifier", "beacon.ts"),
    ],
)
def test_abstract_class_and_named_class_expressions_own_methods(kind, identifier, path):
    root = _script_class(b"Beacon", b"flash", identifier, kind=kind)

    symbols = _symbols(root, path)

    flash, = [s for s in symbols if s.name == "flash"]
    assert (flash.parent, flash.parent_kind) == ("Beacon", "class")
    index = ToolIndex(tree_sitter_symbols=symbols)
    text = render_tool_index_context(index)
    assert f"- flash (in Beacon) [{path}:L2]" in text.splitlines()
    limited = render_tool_index_context(index, max_symbols=1)
    assert f"- flash (in Beacon) [{path}:L2]" in limited.splitlines()


@pytest.mark.parametrize("flag_path", [None, "flag.ts", "port.ts"])
def test_typescript_interface_keeps_ctags_with_an_abstract_class(flag_path):
    port = _Node(
        "interface_declaration",
        _Node("type_identifier", text=b"Port"),
        _Node("interface_body", _Node("method_signature", text=b"open(): void")),
        text=b"interface Port { open(): void; }",
    )
    tags = [
        CtagsSymbol(name="Port", file_path="port.ts", line_number=1, kind="interface"),
    ]
    symbols = _symbols(port, "port.ts")
    if flag_path:
        flag = _Node(
            "abstract_class_declaration",
            _Node("abstract", text=b"abstract"),
            _Node("class", text=b"class"),
            _Node("type_identifier", text=b"Flag"),
            _Node("class_body", text=b"{}"),
            text=b"abstract class Flag {}",
        )
        tags.append(CtagsSymbol(
            name="Flag", file_path=flag_path, line_number=1, kind="class",
        ))
        symbols.extend(_symbols(flag, flag_path))

    index = ToolIndex(symbols=tags, tree_sitter_symbols=symbols)
    text = render_tool_index_context(index, file_path="port.ts")

    if flag_path == "port.ts":
        assert "- Flag [port.ts:1]" in text.splitlines()
        assert "- Port [port.ts:1]" in text.splitlines()
    else:
        assert text == "## Symbol Index (ctags)\n\n### interfaces\n- Port [port.ts:1]"
    assert "- Port [port.ts:1]" in render_tool_index_context(index).splitlines()


def test_file_scope_prefers_tree_sitter_only_for_matching_files():
    root = _script_class(b"Lantern", b"dim", "type_identifier")
    tags = [
        CtagsSymbol(name="Lantern", file_path="lantern.ts", kind="class"),
        CtagsSymbol(name="Port", file_path="port.ts", line_number=1, kind="interface"),
    ]
    index = ToolIndex(symbols=tags, tree_sitter_symbols=_symbols(root, "lantern.ts"))

    lantern = render_tool_index_context(index, file_path="lantern.ts")
    port = render_tool_index_context(index, file_path="port.ts", max_symbols=1)

    assert "- Lantern [lantern.ts:L1-3]" in lantern.splitlines()
    assert "- dim (in Lantern) [lantern.ts:L2]" in lantern.splitlines()
    assert "ctags" not in lantern
    assert port == "## Symbol Index (ctags)\n\n### interfaces\n- Port [port.ts:1]"


@pytest.fixture
def tray_index():
    width = CtagsSymbol(
        name="WIDTH", file_path="tray/v2.py", line_number=1, kind="variable",
    )
    return ToolIndex(symbols=[width])


@pytest.mark.parametrize("path", ["tray/v1.py", "tray.v2.py"])
def test_adoption_excludes_ctags_from_another_file(tmp_path, path, tray_index):
    (tmp_path / "tray").mkdir()
    (tmp_path / "tray/v2.py").write_text("WIDTH = 8\n")
    (tmp_path / path).write_text(
        "class Tray:\n    @classmethod\n    def build(cls):\n        return cls()\n"
    )
    root = _python_class(b"Tray", b"@classmethod", b"build")
    tray_index.tree_sitter_symbols = _symbols(root, path)
    with patch("pact.tool_index.build_tool_index", return_value=tray_index):
        analysis = analyze_codebase(tmp_path)
    tray, = [sf for sf in analysis.source_files if sf.functions]
    tree = build_decomposition_tree(analysis)
    project = MagicMock()
    project.load_contract.return_value = None
    budget = MagicMock()
    budget.is_exceeded.side_effect = [False, True]  # Stop after the contract prompt.
    agent = MagicMock()
    contract = ComponentContract(component_id="tray", name="Tray", description="A tray")
    agent.assess_cached = AsyncMock(return_value=(contract, 0, 0))

    asyncio.run(_process_one_file(
        tray, project=project, project_path=tmp_path, tree=tree,
        agent=agent, language="python", budget_tracker=budget, analysis=analysis,
    ))

    prompt = agent.assess_cached.await_args.args[1]
    assert "def build(cls):" in prompt
    assert "WIDTH" not in prompt
    if path == "tray/v1.py":
        assert "- build (in Tray) [tray/v1.py:L3-4]" in prompt.splitlines()


def test_partial_index_keeps_project_notes_on_a_dotted_module_miss(tray_index):
    ctags = render_tool_index_context(tray_index, file_path="tray/v2.py")
    assert ctags == "## Symbol Index (ctags)\n\n### variables\n- WIDTH [tray/v2.py:1]"

    # A partial parse can leave no symbols at all for tray.v2.py.
    tray_index.tree_sitter_symbols = [
        TreeSitterSymbol(name="Meter", file_path="meter.py"),
    ]
    tray_index.kindex_context = "Measurements"

    text = render_tool_index_context(tray_index, file_path="tray/v2.py")

    assert text == "## Existing Project Knowledge\n\nMeasurements"


@pytest.mark.parametrize("decorator", [None, b"@cache"])
def test_local_helper_stays_out_of_the_class_method_list(decorator):
    row = 4 if decorator else 3
    helper = _Node("function_definition", _Node("identifier", text=b"fold", row=row))
    if decorator:
        helper = _Node(
            "decorated_definition",
            _Node("decorator", text=decorator, row=3),
            helper,
        )
    root = _python_class(b"Parcel", b"@staticmethod", b"pack", helper)

    symbols = _symbols(root, "parcel.py")

    assert [(s.name, s.parent) for s in symbols if s.parent_kind == "class"] == [
        ("pack", "Parcel"),
    ]
    fold, = [s for s in symbols if s.name == "fold"]
    assert fold.kind == "function_definition"
    assert fold.parent != "Parcel"


@pytest.mark.parametrize(
    "scope, parent_kind",
    [("impl_item", "impl"), ("trait_item", "class")],
)
def test_rust_method_keeps_declaration_list_scope(scope, parent_kind):
    method = _Node("function_item", _Node("identifier", text=b"turn", row=1))
    root = _Node(
        scope,
        _Node("type_identifier", text=b"Dial"),
        _Node("declaration_list", method),
    )

    turn, = [s for s in _symbols(root, "dial.rs") if s.name == "turn"]

    assert (turn.parent, turn.parent_kind) == ("Dial", parent_kind)
