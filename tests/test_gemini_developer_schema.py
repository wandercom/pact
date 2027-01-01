"""Gemini Developer API request conversion and reply accounting, offline."""

from __future__ import annotations

import asyncio
import json
import socket
from functools import partial
from types import SimpleNamespace
from typing import Annotated, Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel, Field, RootModel, WithJsonSchema, create_model

from pact.agents.base import AgentBase
from pact.backends.openai import _schemas
from pact.budget import BudgetExceeded
from pact.schemas import ComponentContract, InterviewResult
from pact.schemas_shaping import Appetite, Place, RegionMap, ShapingPitch
from tests.test_gemini_reply_budget import MODEL, _assess, _reply
from tests.test_gemini_reply_budget import budget as budget
from tests.test_gemini_reply_budget import generate_content as generate_content
from tests.test_structured_backend_boundaries import _accepts


class Metadata(BaseModel):
    extra: Annotated[dict[str, Any], WithJsonSchema({"type": "object"})]


class Labels(BaseModel):
    extra: Annotated[
        dict[str, str],
        WithJsonSchema({"type": "object", "additional_properties": {"type": "string"}}),
    ]


class CanonicalLabels(BaseModel):
    extra: dict[str, str]


def _record_extra(budget, model):
    with patch("pact.backends.gemini.os", environ={"GEMINI_API_KEY": "fake"}):
        agent = AgentBase(budget=budget, model=MODEL, backend="gemini")
        return asyncio.run(agent.assess(model, "Record an extra", ""))


class TestSchemaSelection:
    @pytest.fixture
    def schema_client(self, generate_content, monkeypatch):
        """Expose both config fields on the local reply-budget client."""
        from google.genai import types

        class Config(SimpleNamespace):
            model_fields = {"response_schema": None, "response_json_schema": None}

        monkeypatch.setattr(types, "GenerateContentConfig", Config)
        return generate_content

    @pytest.mark.parametrize("model, raw, field", [
        (Metadata, '{"extra":{"blue":1}}', "response_json_schema"),
        (Place, '{"name":"tray"}', "response_schema"),
    ])
    def test_agent_selects_schema_for_open_and_named_objects(
        self, schema_client, budget, model, raw, field,
    ):
        schema_client.return_value = _reply(raw)
        result, _, _ = _record_extra(budget, model)

        schema_client.assert_awaited_once()
        config = schema_client.await_args.kwargs["config"]
        assert vars(config).keys() & config.model_fields.keys() == {field}
        assert getattr(config, field) == model.model_json_schema()
        assert result.model_dump(exclude_unset=True) == json.loads(raw)

    @pytest.mark.parametrize("shape, field", [
        ({"type": ["object", "null"]}, "response_json_schema"),
        ({"type": ("null", "object")}, "response_json_schema"),
        ({"anyOf": ({"type": "null"}, {"type": "object"})}, "response_json_schema"),
        ({"type": "object", "properties": {}}, "response_json_schema"),
        ({"type": "object", "additionalProperties": {}}, "response_json_schema"),
        ({"type": "object", "additional_properties": {}}, "response_json_schema"),
        ({"type": "object", "additional_properties": True}, "response_json_schema"),
        ({"type": "object", "unevaluatedProperties": {}}, "response_json_schema"),
        ({"patternProperties": {"^blue": {"type": "integer"}}}, "response_json_schema"),
        ({"type": "object", "additionalProperties": False}, "response_schema"),
        ({"type": "object", "additional_properties": False}, "response_schema"),
        ({"type": "object", "additional_properties": None}, "response_schema"),
        ({"type": "object", "unevaluatedProperties": False}, "response_schema"),
        ({"type": "object", "properties": None}, "response_schema"),
    ])
    def test_open_and_closed_object_schemas(self, schema_client, budget, shape, field):
        class Record(BaseModel):
            extra: Annotated[dict[str, Any] | None, WithJsonSchema(shape)]

        extra = {"blue": 1} if field == "response_json_schema" else {}
        schema_client.return_value = _reply(json.dumps({"extra": extra}))
        result, _, _ = _assess(budget, schema=Record)

        config = schema_client.await_args.kwargs["config"]
        expected = json.loads(json.dumps(Record.model_json_schema()))
        if field == "response_json_schema" and "additional_properties" in shape:
            prop = expected["properties"]["extra"]
            prop["additionalProperties"] = prop.pop("additional_properties")
        assert getattr(config, field) == expected
        assert result.extra == extra

    @pytest.mark.parametrize("model", [Labels, CanonicalLabels])
    @pytest.mark.parametrize("nested", [False, True], ids=["direct", "referenced"])
    def test_string_map_rejects_list_values(self, schema_client, budget, model, nested):
        invalid = {"extra": {"Color?": ["blue"]}}
        valid = {"extra": {"Color?": "blue"}}
        if nested:
            model = create_model("Record", labels=(model, ...))
            invalid, valid = {"labels": invalid}, {"labels": valid}
        schema_client.side_effect = [_reply(json.dumps(invalid)), _reply(json.dumps(valid))]
        result, _, _ = _assess(budget, schema=model)

        assert schema_client.await_count == 2
        for call in schema_client.await_args_list:
            config = call.kwargs["config"]
            assert not hasattr(config, "response_schema")
            schema = config.response_json_schema
            assert not _accepts(schema, invalid)
            assert _accepts(schema, valid)
            assert all("additional_properties" not in node for node in _schemas(schema))
        assert result.model_dump() == valid

    def test_legacy_client_keeps_sdk_map_spelling(self, generate_content, budget):
        generate_content.return_value = _reply('{"extra":{"Color?":"blue"}}')
        result, _, _ = _assess(budget, schema=Labels)

        config = generate_content.await_args.kwargs["config"]
        assert not hasattr(config, "response_json_schema")
        assert config.response_schema == Labels.model_json_schema()
        assert result.extra == {"Color?": "blue"}

    def test_explicit_json_schema_keyword_takes_precedence(self, schema_client, budget):
        class Record(BaseModel):
            extra: dict[str, str] = Field(json_schema_extra={"additional_properties": True})

        cached = Record.model_json_schema()
        schema_client.return_value = _reply('{"extra":{"Color?":"blue"}}')
        with patch.object(Record, "model_json_schema", return_value=cached):
            _assess(budget, schema=Record)

        schema = schema_client.await_args.kwargs["config"].response_json_schema
        assert schema["properties"] == CanonicalLabels.model_json_schema()["properties"]
        assert cached == Record.model_json_schema()

    def test_nested_map_keywords_and_literal_keys(self, schema_client, budget):
        example = {"additional_properties": {"Color?": "blue"}}
        shape = {
            "type": "object",
            "additional_properties": {
                "type": "object", "additional_properties": {"type": "string"},
            },
            "examples": [example],
        }
        closed = {"type": "object", "additional_properties": False}

        class Record(BaseModel):
            additional_properties: Annotated[dict[str, dict[str, str]], WithJsonSchema(shape)]
            fixed: Annotated[dict[str, Any], WithJsonSchema(closed)]

        data = {"additional_properties": example, "fixed": {}}
        schema_client.return_value = _reply(json.dumps(data))
        result, _, _ = _assess(budget, schema=Record)

        schema = schema_client.await_args.kwargs["config"].response_json_schema
        assert schema["properties"]["additional_properties"]["examples"] == [example]
        assert _accepts(schema, data)
        bad = {"additional_properties": {"Color?": ["blue"]}}
        assert not _accepts(schema, {**data, "additional_properties": bad})
        assert not _accepts(schema, {**data, "fixed": {"unexpected": 1}})
        assert result.model_dump() == data

    def test_deep_examples_remain_literal_data(self, schema_client, budget):
        example: Any = {"$ref": "literal", "default": 0}
        for _ in range(550):
            example = [example]
        shape = {"type": "object", "examples": [{"levels": example}]}

        class Record(BaseModel):
            extra: Annotated[dict[str, Any], WithJsonSchema(shape)]

        schema_client.return_value = _reply('{"extra":{}}')
        result, _, _ = _assess(budget, schema=Record)

        wire = schema_client.await_args.kwargs["config"].response_json_schema
        assert wire["properties"]["extra"]["examples"] == [{"levels": example}]
        assert result.extra == {}

    def test_blocked_request_preserves_cached_schema(self, schema_client, budget):
        cached = ShapingPitch.model_json_schema()
        budget.per_project_cap = 0.00005
        assert not budget.record_tokens(100, 20)
        with (
            patch.object(ShapingPitch, "model_json_schema", return_value=cached),
            pytest.raises(BudgetExceeded),
        ):
            _assess(budget, schema=ShapingPitch)

        schema_client.assert_not_awaited()
        assert cached == ShapingPitch.model_json_schema()

    @pytest.mark.parametrize("constraint", [
        {"required": ["regions"]},
        {"anyOf": [{"required": ["regions"]}, {"required": ["annotations"]}]},
    ])
    def test_referenced_map_preserves_field_constraints(
        self, schema_client, budget, constraint,
    ):
        class Group(BaseModel):
            places: RegionMap = Field(description="Named regions", json_schema_extra=constraint)

        class Groups(RootModel[Group]):
            pass

        data = {"places": {"regions": {"north": ["tray"]}}}
        schema_client.return_value = _reply(json.dumps(data))
        result, _, _ = _assess(budget, schema=Groups)

        schema = schema_client.await_args.kwargs["config"].response_json_schema
        assert schema["title"] == "Groups"
        assert any(node.get("description") == "Named regions" for node in _schemas(schema))
        for node in _schemas(schema):
            if "$ref" in node:
                assert all(key.startswith("$") for key in node), node
        assert _accepts(schema, data)
        assert _accepts(schema, {"places": {"annotations": None}}) is ("anyOf" in constraint)
        assert not _accepts(schema, {"places": {}})
        assert not _accepts(schema, {"places": {"regions": {"north": [1]}}})
        assert result.root.places.regions == {"north": ["tray"]}


@pytest.fixture
def developer_api(monkeypatch, budget):
    """Capture requests after SDK conversion and serve local HTTP replies."""
    from google import genai

    def reject_outbound(*args, **kwargs):
        pytest.fail("Gemini Developer API tests must stay offline")

    monkeypatch.setattr(socket, "getaddrinfo", reject_outbound)
    monkeypatch.setattr(socket.socket, "connect", reject_outbound)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_outbound)

    # Legacy clients are covered separately by test_gemini_reply_budget.
    assert "response_json_schema" in genai.types.GenerateContentConfig.model_fields, (
        "Developer API schema tests require google-genai with response_json_schema"
    )
    replies = []
    requests = []

    async def respond(request):
        requests.append((json.loads(request.content), budget.project_tokens))
        assert replies, "Unexpected Gemini request"
        # The response stream must belong to the SDK's HTTP client.
        if isinstance(request, httpx.Request):
            return httpx.Response(200, json=replies.pop(0))
        import httpx2

        return httpx2.Response(200, json=replies.pop(0))

    options = genai.types.HttpOptions(
        async_client_args={"transport": httpx.MockTransport(respond)},
    )
    client = partial(genai.Client, vertexai=False, http_options=options)
    monkeypatch.setattr(genai, "Client", client)
    # _assess supplies a fake API key. Keep ambient Vertex AI settings out.
    with patch.dict("os.environ", {}, clear=True):
        yield replies, requests


def _response(data, input_tokens=100, output_tokens=30):
    text = json.dumps(data, separators=(",", ":"))
    return {
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": text}]},
            "finishReason": "STOP",
        }],
        "usageMetadata": {
            "promptTokenCount": input_tokens,
            "candidatesTokenCount": output_tokens,
            "totalTokenCount": input_tokens + output_tokens,
        },
    }


def _schema(request, before=(0, 0)):
    body, charged = request
    assert charged == before
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert "responseSchema" not in config
    schema = config["responseJsonSchema"]
    for node in _schemas(schema):
        if "$ref" in node:
            assert all(key.startswith("$") for key in node), node
    return schema


def test_sdk_map_spelling_in_developer_request(developer_api, budget):
    replies, requests = developer_api
    data = {"extra": {"Color?": "blue"}}
    replies.append(_response(data))

    result, _, _ = _assess(budget, "Choose a color", schema=Labels)

    (request,) = requests
    schema = _schema(request)
    assert _accepts(schema, data)
    assert not _accepts(schema, {"extra": {"Color?": ["blue"]}})
    assert schema["properties"]["extra"]["additionalProperties"] == {"type": "string"}
    assert "additional_properties" not in schema["properties"]["extra"]
    assert result.model_dump() == data


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "referenced"])
def test_implicit_map_in_developer_request(developer_api, budget, nested):
    class Record(BaseModel):
        metadata: Metadata = Field(description="Extra values")

    def payload(fields):
        return {"metadata": fields} if nested else fields

    replies, requests = developer_api
    data = payload({"extra": {"blue": 1}})
    replies.append(_response(data))

    result, _, _ = _record_extra(budget, Record if nested else Metadata)

    (request,) = requests
    schema = _schema(request)
    assert _accepts(schema, data)
    assert not _accepts(schema, payload({}))
    assert not _accepts(schema, payload({"extra": []}))
    assert result.model_dump() == data


def test_pitch_without_optional_region_map(developer_api, budget):
    replies, requests = developer_api
    data = {"problem": "Sort beads", "appetite": "small"}
    replies.append(_response(data, 80, 20))

    result, in_tok, out_tok = _assess(budget, "Pitch", "", ShapingPitch)

    (request,) = requests
    schema = _schema(request)
    assert _accepts(schema, data)
    assert set(schema["required"]) == {"problem", "appetite"}
    assert not _accepts(schema, {**data, "appetite": "medium"})
    # The defaulted status reference must still enforce its enum.
    assert _accepts(schema, {**data, "status": "shaped"})
    assert not _accepts(schema, {**data, "status": "unknown"})
    assert result == ShapingPitch(problem="Sort beads", appetite=Appetite.small)
    assert (in_tok, out_tok) == budget.project_tokens == (80, 20)
    assert budget.records == [(80, 20)]


def test_pitch_preserves_region_lists_and_nullable_annotations(developer_api, budget):
    replies, requests = developer_api
    region_map = {"regions": {"north": ["tray", "shelf"]}, "annotations": None}
    data = {
        "problem": "Group marbles",
        "appetite": "big",
        "solution_region_map": region_map,
    }
    replies.append(_response(data))

    result, _, _ = _assess(budget, "Group marbles", schema=ShapingPitch)

    (request,) = requests
    schema = _schema(request)
    # Follow the schema from the pitch, including any references to RegionMap.
    assert _accepts(schema, data)
    assert _accepts(schema, {**data, "solution_region_map": None})
    annotated = {**region_map, "annotations": "Upper shelf"}
    assert _accepts(schema, {**data, "solution_region_map": annotated})
    assert not _accepts(schema, {**data, "solution_region_map": {"annotations": 1}})
    for regions in (["tray"], {"north": "tray"}, {"north": [1]}):
        invalid = {**region_map, "regions": regions}
        assert not _accepts(schema, {**data, "solution_region_map": invalid})
    assert result.problem == "Group marbles"
    assert result.appetite == Appetite.big
    assert result.solution_region_map is not None
    assert result.solution_region_map.regions == {"north": ["tray", "shelf"]}
    assert "annotations" in result.solution_region_map.model_fields_set
    assert result.solution_region_map.annotations is None


def test_interview_requests_string_answers_without_local_fields(developer_api, budget):
    replies, requests = developer_api
    data = {"questions": ["Keep scraps?"], "user_answers": {"Keep scraps?": "yes"}}
    replies.append(_response(data))

    result, _, _ = _assess(budget, "Ask about scraps", schema=InterviewResult)

    (request,) = requests
    schema = _schema(request)
    assert _accepts(schema, data)
    properties = schema["properties"]
    assert properties["user_answers"]["type"] == "object"
    assert properties["user_answers"]["additionalProperties"]["type"] == "string"
    assert "question_rows" not in properties
    assert "revision" not in properties
    invalid = {"testing": {"level": "unknown"}}
    assert not _accepts(schema, {**data, "readiness_profile": invalid})
    assert result.questions == ["Keep scraps?"]
    assert result.user_answers == {"Keep scraps?": "yes"}
    assert result.answered_count == 1
    assert [row.text for row in result.question_rows] == ["Keep scraps?"]


def test_contract_preserves_dependency_lists(developer_api, budget):
    replies, requests = developer_api
    data = {
        "component_id": "sieve",
        "name": "Sieve",
        "description": "Sort seeds",
        "dependency_contracts": {"bin": ["store"]},
    }
    replies.append(_response(data))

    result, _, _ = _assess(budget, "Describe a sieve", schema=ComponentContract)

    (request,) = requests
    schema = _schema(request)
    assert _accepts(schema, data)
    assert set(schema["required"]) == {"component_id", "name", "description"}
    dependencies = schema["properties"]["dependency_contracts"]
    assert dependencies["type"] == "object"
    assert dependencies["additionalProperties"]["type"] == "array"
    assert dependencies["additionalProperties"]["items"]["type"] == "string"
    assert not _accepts(schema, {**data, "authority": {"domains": [1]}})
    assert result.dependency_contracts == {"bin": ["store"]}


def test_invalid_answer_is_charged_before_retry(developer_api, budget):
    replies, requests = developer_api
    invalid = {"questions": ["Color?"], "user_answers": {"Color?": ["blue"]}}
    valid = {"questions": ["Color?"], "user_answers": {"Color?": "blue"}}
    replies.extend([_response(invalid, 100, 30), _response(valid, 100, 30)])

    result, in_tok, out_tok = _assess(budget, "Choose a color", schema=InterviewResult)

    first, second = requests
    for schema in (_schema(first), _schema(second, before=(100, 30))):
        assert not _accepts(schema, invalid)
        assert _accepts(schema, valid)
    assert result.user_answers == {"Color?": "blue"}
    assert result.answered_count == 1
    assert (in_tok, out_tok) == (100, 30)
    assert budget.records == [(100, 30), (100, 30)]
    assert budget.project_tokens == (200, 60)


def test_over_budget_reply_stops_before_question_binding(developer_api, budget):
    replies, requests = developer_api
    budget.per_project_cap = 0.00005
    data = {"questions": ["Label?"], "user_answers": {"Label?": "red"}}
    replies.append(_response(data, 100, 20))

    with (
        patch.object(
            InterviewResult, "bind_questions", autospec=True,
            side_effect=InterviewResult.bind_questions,
        ) as bind,
        pytest.raises(BudgetExceeded),
    ):
        _assess(budget, "Choose a label", schema=InterviewResult)

    (request,) = requests
    assert _accepts(_schema(request), data)
    bind.assert_not_called()
    assert budget.records == [(100, 20)]
    assert budget.project_tokens == (100, 20)
    assert budget.project_spend == 0.0001


def test_recheck_shared_budget_before_retrying_invalid_answer(developer_api, budget):
    replies, requests = developer_api
    budget.per_project_cap = 0.00015
    invalid = {"questions": ["Color?"], "user_answers": {"Color?": ["blue"]}}
    replies.append(_response(invalid, 100, 30))
    record = budget.record_tokens

    def record_then_spend(input_tokens, output_tokens):
        allowed = record(input_tokens, output_tokens)
        if allowed:
            # A sibling takes the shared total over the cap before the retry.
            record(70, 1)
        return allowed

    with patch.object(budget, "record_tokens", side_effect=record_then_spend):
        with pytest.raises(BudgetExceeded):
            _assess(budget, "Choose a color", schema=InterviewResult)

    (request,) = requests
    assert not _accepts(_schema(request), invalid)
    assert budget.records == [(100, 30), (70, 1)]
    assert budget.project_tokens == (170, 31)
