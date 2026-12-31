"""Method ownership through the tree-sitter index, without optional grammars."""

from __future__ import annotations

import textwrap
from collections import namedtuple
from unittest.mock import patch

import pytest

from pact.schemas_testgen import ToolIndex
from pact.tool_index import render_tool_index_context, run_tree_sitter

_Point = namedtuple("_Point", ["row", "column"])


class _Node:
    """Named nodes with one-based fixture lines and zero-based tree-sitter points."""

    def __init__(self, kind, line, *children, token="", end=None, **fields):
        self.type = kind
        self.parent = None
        self.children = self.named_children = [*children, *fields.values()]
        self.child_by_field_name = fields.get
        for child in self.children:
            child.parent = self
        self.has_error = kind == "ERROR" or any(c.has_error for c in self.children)
        self.line = line
        self.end = end or (self.children[-1].end if self.children else line)
        self.token = token.encode()

    def locate(self, source):
        lines = source.splitlines(keepends=True)
        first = lines[self.line - 1]
        column = len(first) - len(first.lstrip())
        last = len(lines[self.end - 1].rstrip())
        if self.token:
            column = first.index(self.token)
            last = column + len(self.token)
        elif self.type in {"class_body", "object", "declaration_list"}:
            column = first.index(b"{")
            last = lines[self.end - 1].rindex(b"}") + 1
        self.start_point = _Point(self.line - 1, column)
        self.end_point = _Point(self.end - 1, last)
        self.start_byte = sum(map(len, lines[:self.line - 1])) + column
        self.end_byte = sum(map(len, lines[:self.end - 1])) + last
        if self.parent is None:
            self.end_byte = len(source)
            last_column = len(source.rpartition(b"\n")[2])
            self.end_point = _Point(source.count(b"\n"), last_column)
        self.text = source[self.start_byte:self.end_byte]
        for child in self.children:
            child.locate(source)


def _run(tmp_path, filename, source, *children, language="python"):
    raw = textwrap.dedent(source).encode()
    (tmp_path / filename).write_bytes(raw)
    kind = {"python": "module", "rust": "source_file"}.get(language, "program")
    root = _Node(kind, 1, *children)
    root.locate(raw)
    with (
        patch("pact.tool_index._HAS_TREE_SITTER", True),
        patch("pact.tool_index._get_tree_sitter_language", return_value=object()),
        patch("pact.tool_index.Parser", create=True) as parser,
    ):
        parser.return_value.parse.return_value.root_node = root
        symbols = run_tree_sitter(tmp_path, language)
        parser.return_value.parse.assert_called_once_with(raw)
    return symbols


def _functions(symbols):
    return [
        (s.name, s.parent, s.parent_kind, s.start_line, s.end_line)
        for s in symbols if s.kind == "function_definition"
    ]


def _class(line, name, *body):
    return _Node(
        "class_definition", line,
        name=_Node("identifier", line, token=name),
        body=_Node("block", body[0].line, *body),
    )


def _function(line, name, *body, decorated=False):
    fields = {"name": _Node("identifier", line, token=name)}
    if body:
        fields["body"] = _Node("block", body[0].line, *body)
    function = _Node("function_definition", line, **fields)
    if decorated:
        return _Node(
            "decorated_definition", line - 1, _Node("decorator", line - 1),
            definition=function,
        )
    return function


def _declaration(kind, line, *names):
    return _Node(kind, line, *(_Node("identifier", line, token=name) for name in names))


def test_decorated_global_and_conditional_class_method(tmp_path):
    source = """\
        from functools import cache
        class Tray:
            global fold
            @cache
            def fold(self): pass
            if True:
                @classmethod
                def build(cls): return cls()
    """
    conditional = _Node(
        "if_statement", 6,
        condition=_Node("true", 6, token="True"),
        consequence=_Node("block", 7, _function(8, "build", decorated=True)),
    )
    tray = _class(
        2, "Tray",
        _declaration("global_statement", 3, "fold"),
        _function(5, "fold", decorated=True),
        conditional,
    )

    symbols = _run(tmp_path, "tray.py", source, _Node("import_from_statement", 1), tray)

    assert _functions(symbols) == [
        ("fold", "", "", 5, 5),
        ("build", "Tray", "class", 8, 8),
    ]


def test_property_renders_definition_span_without_decorator(tmp_path):
    source = """\
        class Meter:
            @property
            def reading(self):
                return 7
    """
    reading = _function(3, "reading", _Node("return_statement", 4), decorated=True)
    meter = _class(1, "Meter", reading)
    symbols = _run(tmp_path, "meter.py", source, meter)
    text = render_tool_index_context(ToolIndex(tree_sitter_symbols=symbols))

    assert [line for line in text.splitlines() if line.startswith("- reading")] == [
        "- reading (in Meter) [meter.py:L3-4]",
    ]
    assert _functions(symbols) == [("reading", "Meter", "class", 3, 4)]


def test_nested_function_and_class_keep_their_declarations_local(tmp_path):
    source = """\
        class Parcel:
            @classmethod
            def pack(cls):
                global seal
                def crease(): pass
            class Tag:
                global pack
                @staticmethod
                def mark(): pass
            @staticmethod
            def seal(): pass
    """
    pack = _function(
        3, "pack",
        _declaration("global_statement", 4, "seal"),
        _function(5, "crease"),
        decorated=True,
    )
    tag = _class(
        6, "Tag",
        _declaration("global_statement", 7, "pack"),
        _function(9, "mark", decorated=True),
    )
    parcel = _class(1, "Parcel", pack, tag, _function(11, "seal", decorated=True))

    symbols = _run(tmp_path, "parcel.py", source, parcel)

    assert _functions(symbols) == [
        ("pack", "Parcel", "class", 3, 5),
        ("crease", "", "", 5, 5),
        ("mark", "Tag", "class", 9, 9),
        ("seal", "Parcel", "class", 11, 11),
    ]


def test_untaken_branch_declares_both_exact_global_names(tmp_path):
    source = """\
        class Shelf:
            if False:
                global sort, stack
            def sort(self): pass
            def stack(self): pass
            @staticmethod
            def stackable(): pass
    """
    declaration = _declaration("global_statement", 3, "sort", "stack")
    conditional = _Node(
        "if_statement", 2,
        condition=_Node("false", 2, token="False"),
        consequence=_Node("block", 3, declaration),
    )
    shelf = _class(
        1, "Shelf", conditional,
        _function(4, "sort"),
        _function(5, "stack"),
        _function(7, "stackable", decorated=True),
    )

    symbols = _run(tmp_path, "shelf.py", source, shelf)

    assert _functions(symbols) == [
        ("sort", "", "", 4, 4),
        ("stack", "", "", 5, 5),
        ("stackable", "Shelf", "class", 7, 7),
    ]


def test_nonlocal_binding_in_class_inside_function(tmp_path):
    source = """\
        def make_mold():
            tint = None
            class Mold:
                nonlocal tint
                def tint(self): pass
                @staticmethod
                def press(): pass
    """
    mold = _class(
        3, "Mold",
        _declaration("nonlocal_statement", 4, "tint"),
        _function(5, "tint"),
        _function(7, "press", decorated=True),
    )
    outer = _function(1, "make_mold", _Node("expression_statement", 2), mold)

    symbols = _run(tmp_path, "mold.py", source, outer)

    assert _functions(symbols) == [
        ("make_mold", "", "", 1, 7),
        ("tint", "", "", 5, 5),
        ("press", "Mold", "class", 7, 7),
    ]


@pytest.mark.parametrize(
    "ending", ["", "\n"], ids=["no-final-newline", "final-newline"],
)
@pytest.mark.parametrize("marker, parent, parent_kind", [
    ("~", "Grid", "class"),
    (".", "", ""),
], ids=["joined-comment", "global"])
def test_hz_binding_uses_source_bytes_and_physical_lines(
    tmp_path, ending, marker, parent, parent_kind,
):
    source = (
        "# coding: HZ\n"
        "class Grid:\n"
        "    # ~\n"
        "    global keep\n"
        "    def keep(self): return 7\n"
        "grid = Grid()\n"
        "# ~"
    ).replace("~", marker, 1) + ending
    # Both raw trees contain a declaration. HZ joins lines 3 and 4 only for '~'.
    grid = _class(
        2, "Grid",
        _Node("comment", 3),
        _declaration("global_statement", 4, "keep"),
        _function(5, "keep"),
    )
    symbols = _run(
        tmp_path, "grid.py", source, _Node("comment", 1), grid,
        _Node("expression_statement", 6), _Node("comment", 7),
    )

    assert _functions(symbols) == [("keep", parent, parent_kind, 5, 5)]


def _method(line, name):
    return _Node(
        "method_definition", line, name=_Node("property_identifier", line, token=name),
    )


def test_javascript_object_method_in_field_is_unowned(tmp_path):
    source = """\
        class Lantern {
            dim() {}
            controls = {
                dim() {}
            };
        }
    """
    field = _Node(
        "field_definition", 3,
        property=_Node("property_identifier", 3, token="controls"),
        value=_Node("object", 3, _method(4, "dim"), end=5),
    )
    lantern = _Node(
        "class_declaration", 1,
        name=_Node("identifier", 1, token="Lantern"),
        body=_Node("class_body", 1, _method(2, "dim"), field, end=6),
    )

    symbols = _run(tmp_path, "lantern.js", source, lantern, language="javascript")

    assert _functions(symbols) == [
        ("dim", "Lantern", "class", 2, 2),
        ("dim", "", "", 4, 4),
    ]


def test_typescript_same_named_methods_keep_distinct_owners(tmp_path):
    source = """\
        class Cabinet {
            open() {}
        }
        class Locker {
            open() {}
        }
    """
    cabinet = _Node(
        "class_declaration", 1,
        name=_Node("type_identifier", 1, token="Cabinet"),
        body=_Node("class_body", 1, _method(2, "open"), end=3),
    )
    locker = _Node(
        "class_declaration", 4,
        name=_Node("type_identifier", 4, token="Locker"),
        body=_Node("class_body", 4, _method(5, "open"), end=6),
    )

    symbols = _run(tmp_path, "locks.ts", source, cabinet, locker, language="typescript")
    text = render_tool_index_context(ToolIndex(tree_sitter_symbols=symbols))

    assert _functions(symbols) == [
        ("open", "Cabinet", "class", 2, 2),
        ("open", "Locker", "class", 5, 5),
    ]
    assert text.count("open (in Cabinet)") == 1
    assert text.count("open (in Locker)") == 1


def test_python_syntax_error_preserves_recovered_method(tmp_path):
    source = """\
        class Lamp:
            def light(self): pass
        unfinished =
    """
    lamp = _class(1, "Lamp", _function(2, "light"))

    symbols = _run(tmp_path, "lamp.py", source, lamp, _Node("ERROR", 3))

    assert _functions(symbols) == [("light", "Lamp", "class", 2, 2)]


def test_unknown_python_encoding_preserves_recovered_method(tmp_path):
    source = """\
        # coding: unknown-encoding
        class Fan:
            def spin(self): pass
    """
    fan = _class(2, "Fan", _function(3, "spin"))

    symbols = _run(tmp_path, "fan.py", source, _Node("comment", 1), fan)

    assert _functions(symbols) == [("spin", "Fan", "class", 3, 3)]


def test_python_class_body_is_not_executed(tmp_path, capsys):
    source = """\
        class Bell:
            print("class body executed")
            def ring(self): pass
    """
    bell = _class(1, "Bell", _Node("expression_statement", 2), _function(3, "ring"))

    symbols = _run(tmp_path, "bell.py", source, bell)

    assert "class body executed" not in capsys.readouterr().out
    assert _functions(symbols) == [("ring", "Bell", "class", 3, 3)]


def test_rust_impl_retains_its_scope(tmp_path):
    source = """\
        impl Dial {
            fn turn(&self) {}
        }
    """
    turn = _Node("function_item", 2, name=_Node("identifier", 2, token="turn"))
    impl = _Node(
        "impl_item", 1,
        type=_Node("type_identifier", 1, token="Dial"),
        body=_Node("declaration_list", 1, turn, end=3),
    )

    symbols = _run(tmp_path, "dial.rs", source, impl, language="rust")

    assert [(s.kind, s.name) for s in symbols] == [
        ("impl_item", "Dial"),
        ("function_definition", "turn"),
    ]
    assert _functions(symbols) == [("turn", "Dial", "impl", 2, 2)]


def test_rust_trait_default_method_retains_class_scope(tmp_path):
    source = """\
        trait Button {
            fn push(&self) {}
        }
    """
    push = _Node("function_item", 2, name=_Node("identifier", 2, token="push"))
    trait = _Node(
        "trait_item", 1,
        name=_Node("type_identifier", 1, token="Button"),
        body=_Node("declaration_list", 1, push, end=3),
    )

    symbols = _run(tmp_path, "button.rs", source, trait, language="rust")

    assert _functions(symbols) == [("push", "Button", "class", 2, 2)]
