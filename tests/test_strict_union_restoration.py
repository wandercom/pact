"""Strict response defaults for aliased union items and whole-list unions."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from pydantic import AliasPath, BaseModel, Field, model_validator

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
