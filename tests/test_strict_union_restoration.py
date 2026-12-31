"""Strict response defaults for aliased union items and whole-list unions."""

from __future__ import annotations

import asyncio
import json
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
    Field,
    field_validator,
    model_validator,
)

from tests.test_structured_backend_boundaries import _client, _request, _strict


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
