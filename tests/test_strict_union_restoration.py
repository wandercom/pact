"""Strict response defaults for aliased union items and whole-list unions."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from datetime import date
from typing import Annotated, Literal
from unittest.mock import patch

import pytest
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    RootModel,
    Tag,
    field_validator,
    model_validator,
)

from tests.test_structured_backend_boundaries import _accepts, _client, _request, _strict


class Detail(BaseModel):
    name: str
    detail: str = "borrowed"


@pytest.fixture
def aliased_items():
    class Note(BaseModel):
        name: str
        note: str = "untitled"

    class Envelope(BaseModel):
        x: list[Detail | Note] = Field(validation_alias=AliasPath("X"))

    return Envelope, Note


def test_alias_path_restores_defaults_from_the_field_schema(aliased_items):
    model, Note = aliased_items
    # Pydantic accepts X even though its generated schema names the field x.
    result, request = _request(model, {"X": [{"name": "k", "note": None}]})
    assert request["tools"][0]["function"]["strict"] is True
    assert result.x == [Note(name="k")]
    assert result.x[0].model_fields_set == {"name"}


def test_alias_path_keeps_each_variant_when_the_schema_uses_the_alias(aliased_items):
    model, Note = aliased_items
    original = model.model_json_schema(by_alias=False)
    original["properties"]["X"] = original["properties"].pop("x")
    original["required"] = ["X"]
    items = [{"name": "elm", "note": None}, {"name": "ash", "detail": None}]
    with patch.object(model, "model_json_schema", return_value=original):
        result, _ = _strict(model, {"X": items})
    assert result.x == [Note(name="elm"), Detail(name="ash")]


@pytest.fixture
def whole_list():
    seen = []

    class Note(BaseModel):
        name: str
        note: str = "untitled"

        @model_validator(mode="after")
        def normalize(self):
            seen.append((self.name, self.note))
            if self.name == "blocked":
                raise ValueError("rejected")
            self.note += "!"
            return self

    class Envelope(BaseModel):
        x: list[Detail] | list[Note]

    return Envelope, Note, seen


@pytest.mark.parametrize("names", [["k"], ["fern", "reed"]], ids=["single", "multiple"])
def test_whole_list_validates_each_selected_note_once(whole_list, names):
    model, Note, seen = whole_list
    items = [{"name": name, "note": None} for name in names]
    result, _ = _strict(model, {"x": items})
    assert all(isinstance(item, Note) for item in result.x)
    assert [(item.name, item.note) for item in result.x] == [(name, "untitled!") for name in names]
    assert seen == [(name, "untitled") for name in names]


def test_whole_list_retries_a_rejected_note_without_revalidating_the_next(whole_list):
    model, Note, seen = whole_list
    backend, create, budget = _client([
        ('{"x":[{"name":"blocked","note":null}]}', (31, 7)),
        ('{"x":[{"name":"lime","note":null}]}', (19, 3)),
    ])
    result, _, _ = asyncio.run(backend.assess(model, "Extract", "System"))
    assert create.await_count == 2
    assert budget.records == [(31, 7), (19, 3)]
    for call in create.await_args_list:
        assert call.kwargs["tools"][0]["function"]["strict"] is True
    (item,) = result.x
    assert isinstance(item, Note)
    assert (item.name, item.note) == ("lime", "untitled!")
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]


@pytest.fixture
def checked_rows(whole_list):
    _, CheckedNote, seen = whole_list

    class CheckedRows(RootModel[list[Detail] | list[CheckedNote]]):
        pass

    class Envelope(BaseModel):
        x: CheckedRows | str

    return Envelope, CheckedRows, CheckedNote, seen


@pytest.mark.parametrize("value", [[{"name": "blocked", "detail": None}], [], "plain"])
def test_root_union_keeps_other_choices(checked_rows, value):
    model, CheckedRows, _, seen = checked_rows
    result, _ = _strict(model, {"x": value})
    if isinstance(value, list):
        assert isinstance(result.x, CheckedRows)
        assert result.x.root == [Detail(name=row["name"]) for row in value]
    else:
        assert result.x == value
    assert seen == []


def _retry_rows(model, rejected, accepted):
    replies = [(rejected, (31, 7)), (accepted, (19, 3))]
    backend, create, budget = _client(replies)
    result, _, _ = asyncio.run(backend.assess(model, "Extract", "System"))
    assert create.await_count == 2
    assert budget.records == [(31, 7), (19, 3)]
    for call, (payload, _) in zip(create.await_args_list, replies, strict=True):
        function = call.kwargs["tools"][0]["function"]
        assert function["strict"] is True
        assert _accepts(function["parameters"], json.loads(payload))
    return result


def test_root_union_retries_a_rejected_inner_list(checked_rows):
    model, CheckedRows, CheckedNote, seen = checked_rows
    result = _retry_rows(
        model,
        '{"x":[{"name":"blocked","note":null}]}',
        '{"x":[{"name":"lime","note":null}]}',
    )
    assert isinstance(result.x, CheckedRows)
    (item,) = result.x.root
    assert isinstance(item, CheckedNote)
    assert (item.name, item.note) == ("lime", "untitled!")
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]


@pytest.mark.parametrize("container", [Sequence, deque, Iterable])
def test_sequence_of_root_unions_rejects_bad_items_before_returning(checked_rows, container):
    _, CheckedRows, Note, seen = checked_rows

    class Envelope(BaseModel):
        rows: container[CheckedRows | str]

    result = _retry_rows(
        Envelope,
        '{"rows":["plain",[{"name":"blocked","note":null}]]}',
        '{"rows":["plain",[{"name":"lime","note":null}]]}',
    )
    text, row = result.rows
    assert text == "plain"
    assert isinstance(row, CheckedRows)
    assert isinstance(row.root[0], Note)
    assert (row.root[0].name, row.root[0].note) == ("lime", "untitled!")
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]


def test_iterable_checks_a_selected_row_moved_later_by_a_validator(checked_rows):
    _, CheckedRows, Note, seen = checked_rows

    class Envelope(BaseModel):
        rows: Iterable[CheckedRows | str]

        @field_validator("rows", mode="before")
        @classmethod
        def reverse(cls, rows):
            return rows[::-1]

    result = _retry_rows(
        Envelope,
        '{"rows":[[{"name":"blocked","note":null}],"plain"]}',
        '{"rows":[[{"name":"lime","note":null}],"plain"]}',
    )
    text, row = result.rows
    assert text == "plain"
    assert isinstance(row.root[0], Note)
    assert row.root[0].note == "untitled!"
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]


@pytest.mark.parametrize("change", ["reverse", "copy", "filter", "repeat"])
def test_selected_root_rows_follow_a_before_validator_reordering(checked_rows, change):
    _, CheckedRows, Note, seen = checked_rows

    class Envelope(BaseModel):
        rows: list[CheckedRows | str]

        @field_validator("rows", mode="before")
        @classmethod
        def reorder(cls, rows):
            if change == "copy":
                return [[item.copy() for item in row] for row in reversed(rows)]
            if change == "filter":
                return rows[1:]
            if change == "repeat":
                return [rows[1], rows[1], rows[0]]
            return rows[::-1]

    rows = [[{"name": "elm", "note": None}], [{"name": "ash", "detail": None}]]
    result, _ = _strict(Envelope, {"rows": rows})
    count = 2 if change == "repeat" else 1
    assert [row.root for row in result.rows[:count]] == [[Detail(name="ash")]] * count
    if change == "filter":
        assert len(result.rows) == 1
        assert seen == []
    else:
        (item,) = result.rows[count].root
        assert isinstance(item, Note)
        assert (item.name, item.note) == ("elm", "untitled!")
        assert seen == [("elm", "untitled")]


def test_copied_rows_keep_their_keys_until_the_before_validator_reorders_them(checked_rows):
    _, CheckedRows, Note, seen = checked_rows

    class Envelope(BaseModel):
        rows: list[CheckedRows | str]

        @field_validator("rows", mode="before")
        @classmethod
        def reverse(cls, rows):
            return [[dict(item) for item in row] for row in reversed(rows)]

    rows = [[{"name": "elm", key: None}] for key in ("note", "detail")]
    result, _ = _strict(Envelope, {"rows": rows})
    first, second = result.rows
    assert first.root == [Detail(name="elm")]
    assert isinstance(second.root[0], Note)
    assert second.root[0].note == "untitled!"
    assert seen == [("elm", "untitled")]


@pytest.mark.parametrize("normalize", [False, True])
def test_equal_copies_follow_the_same_selection_after_reordering(checked_rows, normalize):
    _, CheckedRows, Note, seen = checked_rows

    class Envelope(BaseModel):
        rows: list[CheckedRows | str]

        @field_validator("rows", mode="before")
        @classmethod
        def reorder(cls, rows):
            if normalize:
                for row in rows:
                    row[0]["parsed"] = date(2020, 1, 1)
            return [[item.copy() for item in row] for row in reversed(rows)]

    rows = [[{"name": "elm", key: None}] for key in ("note", "note", "detail")]
    result, _ = _strict(Envelope, {"rows": rows})
    first, middle, last = result.rows
    assert first.root == [Detail(name="elm")]
    for row in (middle, last):
        assert isinstance(row.root[0], Note)
        assert row.root[0].note == "untitled!"
    assert seen == [("elm", "untitled")] * 2


def test_nested_root_unions_keep_the_selection_at_each_level(whole_list):
    _, Note, seen = whole_list

    class Item(RootModel[Detail | Note]):
        pass

    class Row(RootModel[int | Item]):
        pass

    class Envelope(BaseModel):
        rows: list[Row | str | None]

    rows = [{"name": "elm", "note": None}, "plain", None, 0, {"name": "ash", "detail": None}]
    result, _ = _strict(Envelope, {"rows": rows})
    first, text, empty, number, last = result.rows
    assert isinstance(first.root.root, Note)
    assert first.root.root.note == "untitled!"
    assert (text, empty, number.root) == ("plain", None, 0)
    assert last.root.root == Detail(name="ash")
    assert seen == [("elm", "untitled")]


def test_matching_root_models_share_only_the_inner_choice(checked_rows):
    _, CheckedRows, CheckedNote, seen = checked_rows

    class OtherRows(CheckedRows):
        pass

    class Envelope(BaseModel):
        x: CheckedRows | OtherRows = Field(union_mode="left_to_right")

    result, _ = _strict(Envelope, {"x": [{"name": "lime", "note": None}]})
    assert type(result.x) is CheckedRows
    assert isinstance(result.x.root[0], CheckedNote)
    assert result.x.root[0].note == "untitled!"
    assert seen == [("lime", "untitled")]


@pytest.mark.parametrize("deeper", [False, True])
def test_tied_root_models_use_their_own_inner_union_positions(checked_rows, deeper):
    _, CheckedRows, Note, seen = checked_rows

    class Reordered(RootModel[list[Note] | list[str] | list[Detail]]):
        pass

    class Nested(RootModel[CheckedRows | int]):
        pass

    other = Nested if deeper else Reordered

    class Envelope(BaseModel):
        x: CheckedRows | other = Field(union_mode="left_to_right")

    result = _retry_rows(
        Envelope,
        '{"x":[{"name":"blocked","note":null}]}',
        '{"x":[{"name":"lime","note":null}]}',
    )
    assert type(result.x) is CheckedRows
    assert isinstance(result.x.root[0], Note)
    assert result.x.root[0].note == "untitled!"
    assert seen[0] == ("blocked", "untitled")
    assert [note for name, note in seen if name == "lime"] == ["untitled"]


def test_matching_whole_and_per_item_unions_keep_the_same_default(whole_list):
    _, Note, seen = whole_list

    class Envelope(BaseModel):
        x: list[Note] | list[Detail | Note] = Field(union_mode="left_to_right")

    result, _ = _strict(Envelope, {"x": [{"name": "lime", "note": None}]})
    assert isinstance(result.x[0], Note)
    assert result.x[0].note == "untitled!"
    assert seen == [("lime", "untitled")]


@pytest.mark.parametrize("tag", ["rows", 0])
def test_callable_discriminator_keeps_the_selected_models_inner_list(checked_rows, tag):
    _, CheckedRows, Note, seen = checked_rows
    calls = []

    class Group(BaseModel):
        x: CheckedRows | str

    def select(value):
        calls.append(type(value))
        return "text" if isinstance(value, str) else tag

    class Envelope(BaseModel):
        group: Annotated[
            Annotated[str, Tag("text")] | Annotated[Group, Tag(tag)],
            Discriminator(select),
        ]

    result = _retry_rows(
        Envelope,
        '{"group":{"x":[{"name":"blocked","note":null}]}}',
        '{"group":{"x":[{"name":"lime","note":null}]}}',
    )
    assert isinstance(result.group, Group)
    assert isinstance(result.group.x.root[0], Note)
    assert result.group.x.root[0].note == "untitled!"
    control, _ = _strict(Envelope, {"group": "plain"})
    assert control.group == "plain"
    assert calls == [dict, dict, str]
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]


@pytest.mark.parametrize("wrapper", ["titled", "flattened", "nullable", "alias", "callable"])
def test_annotated_union_keeps_both_choices_at_the_same_input_path(whole_list, wrapper):
    _, Note, seen = whole_list
    calls = []

    def record(rows):
        calls.append(rows[0].name)
        return rows

    type Rows = list[Detail] | list[Note]
    rows = Rows if wrapper == "alias" else list[Detail] | list[Note]
    checked = Annotated[rows, AfterValidator(record)]
    if wrapper == "titled":
        checked = Annotated[checked, Field(title="Rows")]
    other = type(None) if wrapper == "nullable" else str
    if wrapper == "callable":
        # Pydantic omits this choice from JSON Schema, but keeps its validator.
        other = Callable | str

    class Envelope(BaseModel):
        x: checked | other

    result = _retry_rows(
        Envelope,
        '{"x":[{"name":"blocked","note":null}]}',
        '{"x":[{"name":"lime","note":null}]}',
    )
    assert isinstance(result.x[0], Note)
    assert (result.x[0].name, result.x[0].note) == ("lime", "untitled!")
    value = None if wrapper == "nullable" else "plain"
    control, _ = _strict(Envelope, {"x": value})
    assert control.x == value
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]
    assert calls == ["lime"]


def test_schema_can_fold_a_repeated_alternative_across_union_levels(checked_rows):
    _, CheckedRows, Note, seen = checked_rows

    class Envelope(BaseModel):
        x: str | Annotated[str | CheckedRows, AfterValidator(lambda value: value)]

    result = _retry_rows(
        Envelope,
        '{"x":[{"name":"blocked","note":null}]}',
        '{"x":[{"name":"lime","note":null}]}',
    )
    assert isinstance(result.x.root[0], Note)
    assert result.x.root[0].note == "untitled!"
    control, _ = _strict(Envelope, {"x": "plain"})
    assert control.x == "plain"
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]


def test_flattened_list_choices_can_share_a_schema_with_a_root_reference(checked_rows):
    _, CheckedRows, Note, seen = checked_rows
    rows = Annotated[list[Detail] | list[Note], AfterValidator(list)]

    class Envelope(BaseModel):
        x: rows | CheckedRows = Field(union_mode="left_to_right")

    result, _ = _strict(Envelope, {"x": [{"name": "lime", "note": None}]})
    assert isinstance(result.x[0], Note)
    assert result.x[0].note == "untitled!"
    assert seen == [("lime", "untitled")]


@pytest.mark.parametrize("wrapped", [False, True])
def test_shared_alias_keeps_separate_list_choices(checked_rows, wrapped):
    _, CheckedRows, Note, seen = checked_rows
    rows = CheckedRows | str if wrapped else list[Detail] | list[Note]

    class Envelope(BaseModel):
        first: rows = Field(alias="X")
        second: list[Note] | list[Detail] = Field(alias="X")

    result = _retry_rows(
        Envelope,
        '{"X":[{"name":"blocked","note":null}]}',
        '{"X":[{"name":"lime","note":null}]}',
    )
    first = result.first.root if wrapped else result.first
    for items in (first, result.second):
        (item,) = items
        assert isinstance(item, Note)
        assert (item.name, item.note) == ("lime", "untitled!")
    assert seen == [("blocked", "untitled")] * 2 + [("lime", "untitled")] * 2

    detail, _ = _strict(Envelope, {"X": [{"name": "ash", "detail": None}]})
    first = detail.first.root if wrapped else detail.first
    assert first == detail.second == [Detail(name="ash")]
    assert len(seen) == 4


def test_repeated_alias_preserves_null_for_the_field_hidden_in_the_schema():
    class Envelope(BaseModel):
        first: str | None = Field(default="fallback", alias="X")
        second: str = Field(default="missing", alias="X")

        @field_validator("second", mode="before")
        @classmethod
        def normalize(cls, value):
            return "supplied" if value is None else value

    result, _ = _strict(Envelope, {"X": None})
    assert (result.first, result.second) == (None, "supplied")
    assert result.model_fields_set == {"first", "second"}


def test_shared_list_restores_only_the_non_nullable_consumers_default(checked_rows):
    _, CheckedRows, Note, seen = checked_rows

    class Nullable(BaseModel):
        name: str
        note: str | None = "fallback"

    class Envelope(BaseModel):
        first: CheckedRows | str = Field(alias="X")
        second: list[Nullable] = Field(alias="X")

    result, _ = _strict(Envelope, {"X": [{"name": "lime", "note": None}]})
    assert isinstance(result.first.root[0], Note)
    assert result.first.root[0].note == "untitled!"
    assert result.second == [Nullable(name="lime", note=None)]
    assert result.second[0].model_fields_set == {"name", "note"}
    assert seen == [("lime", "untitled")]


def test_shared_root_model_keeps_nested_aliases():
    class Upper(BaseModel):
        name: str = Field(alias="NAME")
        note: str = Field(default="untitled", alias="NOTE")

    class Rows(RootModel[list[Detail] | list[Upper]]):
        pass

    class Envelope(BaseModel):
        first: Rows | str = Field(alias="X")
        second: Rows | str = Field(alias="X")

    result, _ = _strict(Envelope, {"X": [{"NAME": "elm", "NOTE": None}]})
    assert result.first.root == result.second.root == [Upper(NAME="elm")]
    assert result.first.root[0].model_fields_set == {"name"}
    assert result.second.root[0].model_fields_set == {"name"}


@pytest.mark.parametrize("nested", [True, False])
def test_alias_choice_uses_the_first_available_path(whole_list, nested):
    _, Note, seen = whole_list

    class Bucket(BaseModel):
        items: list[Detail]

    class Envelope(BaseModel):
        bucket: Bucket | None
        x: list[Detail] | list[Note] = Field(
            validation_alias=AliasChoices(AliasPath("bucket", "items"), "X"),
        )

    bucket = {"items": [{"name": "elm", "detail": "given"}]} if nested else None
    result, _ = _strict(Envelope, {"bucket": bucket, "X": [{"name": "ash", "note": None}]})
    if nested:
        assert result.x == [Detail(name="elm", detail="given")]
        assert seen == []
    else:
        assert isinstance(result.x[0], Note)
        assert (result.x[0].name, result.x[0].note) == ("ash", "untitled!")
        assert seen == [("ash", "untitled")]


@pytest.mark.parametrize("alias", [AliasPath("X"), AliasChoices("Y", AliasPath("X"))])
def test_shared_alias_path_keeps_a_null_consumed_by_another_field(alias):
    class Envelope(BaseModel):
        first: str = Field(default="missing", validation_alias=AliasPath("X"))
        second: str | None = Field(default="fallback", validation_alias=alias)

        @field_validator("first", mode="before")
        @classmethod
        def normalize(cls, value):
            return "supplied" if value is None else value

    result, _ = _request(Envelope, {"X": None})
    assert result.first == "supplied"
    assert result.second is None
    assert result.model_fields_set == {"first", "second"}


def test_alias_path_does_not_consume_another_fields_validation_key():
    class Envelope(BaseModel):
        x: str | None = Field(default="first", validation_alias=AliasPath("X"))
        y: str = Field(default="second", validation_alias=AliasPath("x"))

    result, _ = _request(Envelope, {"x": None})
    assert (result.x, result.y) == ("first", "second")
    assert not result.model_fields_set


def test_rejected_list_respects_hidden_inputs_in_retry_logs(whole_list, caplog):
    model, Note, seen = whole_list

    class Envelope(model):
        model_config = ConfigDict(hide_input_in_errors=True)

    backend, create, _ = _client([
        ('{"x":[{"name":"blocked","note":null}]}', (31, 7)),
        ('{"x":[{"name":"lime","note":null}]}', (19, 3)),
    ])
    result, _, _ = asyncio.run(backend.assess(Envelope, "Extract", "System"))
    assert create.await_count == 2
    assert "rejected" in caplog.text
    assert "blocked" not in caplog.text
    assert isinstance(result.x[0], Note)
    assert result.x[0].note == "untitled!"
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]


@pytest.fixture
def labeled_note(whole_list):
    _, Note, seen = whole_list

    class LabeledNote(Note):
        # Even after removing the placeholder, this key identifies the variant.
        label: str

    return LabeledNote, seen


def _retry_labeled(model, seen, *, nested=False, category=None):
    def reply(name):
        data = {"x": [{"name": name, "label": "given", "note": None}]}
        if nested:
            data = {"items": [{**data, "category": category}]}
        return json.dumps(data)

    backend, create, budget = _client([
        (reply("blocked"), (31, 7)), (reply("lime"), (19, 3)),
    ])
    result, _, _ = asyncio.run(backend.assess(model, "Extract", "System"))
    assert create.await_count == 2
    assert budget.records == [(31, 7), (19, 3)]
    assert seen == [("blocked", "untitled"), ("lime", "untitled")]
    assert type(result) is model
    return result


@pytest.mark.parametrize("whole", [True, False])
def test_outer_list_cannot_reinterpret_a_rejected_inner_list(labeled_note, whole):
    Note, seen = labeled_note

    class Other(BaseModel):
        x: list[Detail]
        detail: str = "other"

    class Group(BaseModel):
        x: list[Detail] | list[Note]
        category: str = "group"

    groups = list[Other] | list[Group] if whole else list[Other | Group]

    class Envelope(BaseModel):
        items: groups

    result = _retry_labeled(Envelope, seen, nested=True, category=None if whole else "group")
    (group,) = result.items
    assert isinstance(group, Group)
    assert group.category == "group"
    assert isinstance(group.x[0], Note)
    assert group.x[0].note == "untitled!"


def test_supplied_tag_limits_nested_list_choices_to_its_model(whole_list):
    _, Note, seen = whole_list

    class Group(BaseModel):
        kind: Literal["group"]
        x: list[int] | list[Detail] | list[Note]

    class Other(BaseModel):
        kind: Literal["other"]
        x: list[Detail] | list[Note]

    class Envelope(BaseModel):
        item: Annotated[Group | Other, Field(discriminator="kind")]

    data = {"item": {"kind": "group", "x": [{"name": "elm", "note": None}]}}
    result, _ = _strict(Envelope, data)
    assert isinstance(result.item, Group)
    assert isinstance(result.item.x[0], Note)
    assert result.item.x[0].note == "untitled!"
    assert seen == [("elm", "untitled")]


def test_selected_list_survives_a_delegating_model_validate(labeled_note):
    Note, seen = labeled_note
    calls = []

    class Envelope(BaseModel):
        x: list[Detail] | list[Note]

        @classmethod
        def model_validate(cls, obj, **kwargs):
            calls.append(obj["x"][0]["name"])
            return super().model_validate(obj, **kwargs)

    result = _retry_labeled(Envelope, seen)
    assert calls == ["blocked", "lime"]
    assert isinstance(result.x[0], Note)
    assert result.x[0].note == "untitled!"


def test_selected_list_survives_a_before_validator_copy(labeled_note):
    Note, seen = labeled_note
    calls = []

    class Envelope(BaseModel):
        x: list[Detail] | list[Note]

        @field_validator("x", mode="before")
        @classmethod
        def rebuild(cls, value):
            calls.append(value[0]["name"])
            return [dict(item) for item in value]

    result = _retry_labeled(Envelope, seen)
    assert calls == ["blocked", "lime"]
    assert isinstance(result.x[0], Note)
    assert result.x[0].note == "untitled!"


@pytest.mark.parametrize("wrapper", [BeforeValidator(list), AfterValidator(list)])
def test_selected_list_keeps_annotated_validators(labeled_note, wrapper):
    Note, seen = labeled_note
    calls = []

    def record(items):
        calls.append(items[0].name)
        return items

    class Envelope(BaseModel):
        x: list[Detail] | Annotated[list[Note], wrapper, AfterValidator(record)]

    result = _retry_labeled(Envelope, seen)
    assert calls == ["lime"]
    assert isinstance(result.x[0], Note)
    assert result.x[0].note == "untitled!"


def test_whole_list_uses_the_item_reference_when_schema_choices_are_reversed(whole_list):
    model, Note, seen = whole_list
    original = model.model_json_schema()
    original["properties"]["x"]["anyOf"].reverse()
    with patch.object(model, "model_json_schema", return_value=original):
        result, _ = _strict(model, {"x": [{"name": "elm", "note": None}]})
    assert isinstance(result.x[0], Note)
    assert result.x[0].note == "untitled!"
    assert seen == [("elm", "untitled")]


@pytest.mark.parametrize("as_tuple", [False, True])
def test_copied_groups_keep_separate_list_choices(whole_list, as_tuple):
    _, Note, seen = whole_list
    group = list[Detail] | list[Note]
    groups = tuple[group, ...] if as_tuple else list[group]

    class Envelope(BaseModel):
        rows: groups

        @field_validator("rows", mode="before")
        @classmethod
        def rebuild(cls, rows):
            return [[item.copy() for item in row] for row in rows]

    # Once defaults are removed all three rows have identical contents.
    rows = [[{"name": "elm", key: None}] for key in ("note", "detail", "note")]
    result, _ = _strict(Envelope, {"rows": rows})
    first, middle, last = result.rows
    assert isinstance(first[0], Note)
    assert middle == [Detail(name="elm")]
    assert isinstance(last[0], Note)
    assert first[0].note == last[0].note == "untitled!"
    assert seen == [("elm", "untitled"), ("elm", "untitled")]
