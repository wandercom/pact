"""Method ownership in the tree-sitter symbol index, without optional parsers."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from pact.schemas_testgen import ToolIndex, TreeSitterSymbol
from pact.tool_index import _walk_tree_sitter, render_tool_index_context, run_tree_sitter


class _Node:
    """Minimal named-node tree with zero-based points and links in both directions."""

    def __init__(self, kind, *children, text="", line=1):
        self.type = kind
        self.text = text if isinstance(text, bytes) else text.encode("utf-8")
        self.children = list(children)
        self.parent = None
        self.start_point = children[0].start_point if children else (line - 1, 0)
        self.end_point = children[-1].end_point if children else (line - 1, len(self.text))
        for child in children:
            child.parent = self


def _python_class(name, line, *body):
    return _Node(
        "class_definition",
        _Node("identifier", text=name, line=line),
        _Node("block", *body),
    )


def _function(name, line, *body, decorator=""):
    parameters = {"classmethod": "(cls)", "property": "(self)"}.get(decorator, "()")
    function = _Node(
        "function_definition",
        _Node("identifier", text=name, line=line),
        _Node("parameters", text=parameters, line=line),
        _Node("block", *body) if body else _Node("block", text="pass", line=line + 1),
    )
    if not decorator:
        return function
    name_node = _Node("identifier", text=decorator, line=line - 1)
    return _Node(
        "decorated_definition",
        _Node("decorator", name_node, text=f"@{decorator}"),
        function,
    )


def _declaration(keyword, line, *names):
    return _Node(
        f"{keyword}_statement",
        *(_Node("identifier", text=name, line=line) for name in names),
        text=f"{keyword} {', '.join(names)}",
    )


def _if_true(line, *body):
    return _Node("if_statement", _Node("true", text="True", line=line), _Node("block", *body))


def _method(name, line):
    return _Node(
        "method_definition",
        _Node("property_identifier", text=name, line=line),
        _Node("formal_parameters", text="()", line=line),
        _Node("statement_block", text="{}", line=line),
    )


def _symbols(path, root):
    symbols: list[TreeSitterSymbol] = []
    _walk_tree_sitter(root, path, symbols)
    return symbols


def _parse_python(tmp_path, source, expected_bytes, module):
    (tmp_path / "grid.py").write_bytes(source)
    with (
        patch("pact.tool_index._HAS_TREE_SITTER", True),
        patch("pact.tool_index._get_tree_sitter_language", return_value=object()),
        patch("pact.tool_index.Parser", create=True) as parser,
    ):
        parser.return_value.parse.return_value.root_node = module
        symbols = run_tree_sitter(tmp_path)

    parser.return_value.parse.assert_called_once_with(expected_bytes)
    return symbols


def _function_owners(symbols):
    return [
        (s.name, s.parent, s.parent_kind)
        for s in symbols if s.kind == "function_definition"
    ]


def test_decorated_global_and_conditional_classmethod():
    tray = _python_class(
        "Tray", 1,
        _declaration("global", 2, "fold"),
        _function("fold", 4, decorator="cache"),
        _if_true(6, _function("build", 8, decorator="classmethod")),
    )

    symbols = _symbols("tray.py", _Node("module", tray))

    assert [s.name for s in symbols] == ["Tray", "fold", "build"]
    assert _function_owners(symbols) == [
        ("fold", "", ""),
        ("build", "Tray", "class"),
    ]


def test_property_context_uses_definition_span():
    meter = _python_class("Meter", 1, _function("reading", 3, decorator="property"))
    symbols = _symbols("meter.py", _Node("module", meter))

    text = render_tool_index_context(ToolIndex(tree_sitter_symbols=symbols))

    assert [line for line in text.splitlines() if line.startswith("- reading ")] == [
        "- reading (in Meter) [meter.py:L3-4]",
    ]
    assert _function_owners(symbols) == [("reading", "Meter", "class")]


def test_local_helper_does_not_inherit_classmethod_owner():
    pack = _function("pack", 3, _function("crease", 4), decorator="classmethod")
    parcel = _python_class("Parcel", 1, pack)

    symbols = _symbols("parcel.py", _Node("module", parcel))

    assert [s.name for s in symbols] == ["Parcel", "pack", "crease"]
    assert _function_owners(symbols) == [
        ("pack", "Parcel", "class"),
        ("crease", "", ""),
    ]


@pytest.mark.parametrize("first, second", [("sort", "stack"), ("stack", "sort")])
def test_conditional_global_applies_only_to_exact_names(first, second):
    shelf = _python_class(
        "Shelf", 1,
        _if_true(2, _declaration("global", 3, first, second)),
        _function("stack", 4),
        _function("stackable", 7, decorator="staticmethod"),
    )

    symbols = _symbols("shelf.py", _Node("module", shelf))

    assert _function_owners(symbols) == [
        ("stack", "", ""),
        ("stackable", "Shelf", "class"),
    ]


@pytest.mark.parametrize("conditional", [False, True])
def test_nonlocal_function_binds_in_enclosing_function(conditional):
    assignment = _Node(
        "assignment",
        _Node("identifier", text="tint", line=2),
        _Node("none", text="None", line=2),
        text="tint = None",
    )
    binding = _Node("expression_statement", assignment)
    declaration = _declaration("nonlocal", 5, "tint")
    mold = _python_class(
        "Mold", 3,
        _if_true(4, declaration) if conditional else declaration,
        _function("tint", 6),
        _function("press", 9, decorator="classmethod"),
    )
    factory = _function("make_mold", 1, binding, mold)

    symbols = _symbols("mold.py", _Node("module", factory))

    assert _function_owners(symbols) == [
        ("make_mold", "", ""),
        ("tint", "", ""),
        ("press", "Mold", "class"),
    ]


@pytest.mark.parametrize("keyword", ["global", "nonlocal"])
@pytest.mark.parametrize("class_name, declared, defined, binding", [
    ("Shelf", "\N{KELVIN SIGN}", "K", "K"),
    ("Shelf", "K", "\N{FULLWIDTH LATIN CAPITAL LETTER K}", "K"),
    ("Shelf", "__stack", "_Shelf__stack", "_Shelf__stack"),
    ("__\N{FULLWIDTH LATIN CAPITAL LETTER S}helf", "_Shelf__stack", "__stack", "_Shelf__stack"),
])
def test_external_names_use_python_bindings(keyword, class_name, declared, defined, binding):
    outer = _Node("expression_statement", text=f"{binding} = None", line=2)
    shelf = _python_class(
        class_name, 3,
        _if_true(4, _declaration(keyword, 5, declared)),
        _function(defined, 7, decorator="staticmethod"),
        _function("__stackable", 9),
    )
    factory = _function("make_shelf", 1, outer, shelf)

    symbols = _symbols("shelf.py", _Node("module", factory))

    assert _function_owners(symbols) == [
        ("make_shelf", "", ""),
        (defined, "", ""),
        ("__stackable", class_name, "class"),
    ]


@pytest.mark.parametrize("class_name, declared, defined", [
    ("Shelf", "K", "k"),
    ("Shelf", "_Shelf__stack__", "__stack__"),
    ("___", "___stack", "__stack"),
])
def test_distinct_python_bindings_keep_their_owner(class_name, declared, defined):
    shelf = _python_class(
        class_name, 1,
        _declaration("global", 2, declared),
        _function(defined, 3),
    )

    symbols = _symbols("shelf.py", _Node("module", shelf))

    assert _function_owners(symbols) == [(defined, class_name, "class")]


@pytest.mark.parametrize("header, owner, rendered", [
    (b"# coding: utf-8", ("ij", "", ""), "- ij [grid.py:L4-5]"),
    (b"# coding: gbk", ("ij", "Grid", "class"), "- ij (in Grid) [grid.py:L4-5]"),
    ("# coding=GBK  示例".encode("gbk"), ("ij", "Grid", "class"), "- ij (in Grid) [grid.py:L4-5]"),
])
def test_python_global_uses_source_encoding(header, owner, rendered):
    # The same bytes spell ĳ (normalized to ij) in UTF-8 and 某 in GBK.
    source = header + b"\nclass Grid:\n    global \xc4\xb3\n    def ij(self):\n        return 7\n"
    identifier = _Node("identifier", text=source.splitlines()[2].split()[1], line=3)
    grid = _python_class(
        "Grid", 2,
        _Node("global_statement", identifier),
        _function("ij", 4, _Node("return_statement", text="return 7", line=5)),
    )
    module = _Node("module", _Node("comment", text=header), grid, text=source)

    symbols = _symbols("grid.py", module)
    text = render_tool_index_context(ToolIndex(tree_sitter_symbols=symbols))

    assert _function_owners(symbols) == [owner]
    assert [line for line in text.splitlines() if line.startswith("- ij ")] == [rendered]


@pytest.mark.parametrize("codec", ["unknown-codec", "hex", "UTF16", "utf-16-be", "punycode"])
def test_unusable_python_encoding_keeps_readable_names(codec):
    source = f"# coding: {codec}\nclass Grid:\n    global other\n    def ij():\n        pass\n"
    grid = _python_class("Grid", 2, _declaration("global", 3, "other"), _function("ij", 4))

    symbols = _symbols("grid.py", _Node("module", grid, text=source))

    assert _function_owners(symbols) == [("ij", "Grid", "class")]


def test_python_parser_receives_utf8_without_changing_line_breaks(tmp_path):
    source = (
        "#!/usr/bin/python\r\n"
        "# -*- coding: Cp936 -*-\r\n"
        "class 某:\r\n"
        "    global Ｋ\r\n"
        "    def K():\r\n"
        "        pass\r\n"
        "    def 某():\r\n"
        "        pass\r\n"
    )
    grid = _python_class(
        "某", 3,
        _declaration("global", 4, "Ｋ"),
        _function("K", 5),
        _function("某", 7),
    )
    module = _Node("module", grid, text=source)

    symbols = _parse_python(tmp_path, source.encode("cp936"), source.encode("utf-8"), module)

    assert _function_owners(symbols) == [("K", "", ""), ("某", "某", "class")]
    assert [(s.start_line, s.end_line) for s in symbols] == [(3, 8), (5, 6), (7, 8)]


def test_escaped_newlines_do_not_shift_method_spans(tmp_path):
    # Decoding adds a newline before the method and removes one after it.
    source = (
        b"# coding: unicode_escape\n# \\n\n"
        b"class Grid:\n    def ij():\n        pass\n"
        b"# \\\n# end\n"
    )
    module = _Node("module", _python_class("Grid", 3, _function("ij", 4)), text=source)

    symbols = _parse_python(tmp_path, source, source, module)

    assert _function_owners(symbols) == [("ij", "Grid", "class")]
    assert [(s.start_line, s.end_line) for s in symbols] == [(3, 5), (4, 5)]


def test_ordinary_method_in_exception_handler_belongs_to_class():
    attempt = _Node(
        "try_statement",
        _Node("block", text="import codec", line=3),
        _Node(
            "except_clause",
            _Node("identifier", text="ImportError", line=4),
            _Node("block", _function("decode", 5)),
        ),
    )
    reader = _python_class("Reader", 1, attempt)

    symbols = _symbols("reader.py", _Node("module", reader))

    assert _function_owners(symbols) == [("decode", "Reader", "class")]


def test_global_in_method_does_not_affect_sibling_method():
    drawer = _python_class(
        "Drawer", 1,
        _function("reset", 2, _declaration("global", 3, "slide")),
        _function("slide", 4),
    )

    symbols = _symbols("drawer.py", _Node("module", drawer))

    assert _function_owners(symbols) == [
        ("reset", "Drawer", "class"),
        ("slide", "Drawer", "class"),
    ]


def test_nested_classes_keep_their_own_global_declarations():
    inner = _python_class(
        "Inner", 3,
        _declaration("global", 4, "close"),
        _function("open", 5),
        _function("close", 7),
    )
    outer = _python_class(
        "Outer", 1,
        _declaration("global", 2, "open"),
        inner,
        _function("close", 9),
    )

    symbols = _symbols("nested.py", _Node("module", outer))

    assert _function_owners(symbols) == [
        ("open", "Inner", "class"),
        ("close", "", ""),
        ("close", "Outer", "class"),
    ]


@pytest.mark.parametrize("path, name_type, field_type", [
    ("lantern.js", "identifier", "field_definition"),
    ("lantern.ts", "type_identifier", "public_field_definition"),
])
def test_class_body_and_object_literal_methods(path, name_type, field_type):
    field = _Node(
        field_type,
        _Node("property_identifier", text="controls", line=3),
        _Node("object", _method("dim", 3)),
    )
    lantern = _Node(
        "class_declaration",
        _Node(name_type, text="Lantern", line=1),
        _Node("class_body", _method("dim", 2), field),
    )

    symbols = _symbols(path, _Node("program", lantern))

    assert [(s.name, s.start_line) for s in symbols] == [
        ("Lantern", 1), ("dim", 2), ("dim", 3),
    ]
    assert _function_owners(symbols) == [
        ("dim", "Lantern", "class"),
        ("dim", "", ""),
    ]


def test_typescript_same_named_methods_keep_source_order_and_context():
    cabinet = _Node(
        "class_declaration",
        _Node("type_identifier", text="Cabinet", line=1),
        _Node("class_body", _method("open", 2)),
    )
    locker = _Node(
        "class_declaration",
        _Node("type_identifier", text="Locker", line=4),
        _Node("class_body", _method("open", 5)),
    )

    symbols = _symbols("locks.ts", _Node("program", cabinet, locker))
    text = render_tool_index_context(ToolIndex(tree_sitter_symbols=symbols))

    assert [s.name for s in symbols] == ["Cabinet", "open", "Locker", "open"]
    assert _function_owners(symbols) == [
        ("open", "Cabinet", "class"),
        ("open", "Locker", "class"),
    ]
    assert text.count("open (in Cabinet)") == 1
    assert text.count("open (in Locker)") == 1


@pytest.mark.parametrize("kind, parent_kind", [
    ("impl_item", "impl"),
    ("trait_item", "class"),
])
def test_rust_declaration_list_preserves_scope(kind, parent_kind):
    function = _Node(
        "function_item",
        _Node("identifier", text="seal", line=2),
        _Node("parameters", text="(&self)", line=2),
        _Node("block", text="{}", line=2),
    )
    item = _Node(
        kind,
        _Node("type_identifier", text="Envelope", line=1),
        _Node("declaration_list", function),
    )

    symbols = _symbols("envelope.rs", _Node("source_file", item))

    assert _function_owners(symbols) == [("seal", "Envelope", parent_kind)]
