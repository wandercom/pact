"""Gemini Developer API request conversion and reply accounting, offline."""

from __future__ import annotations

import json
import socket
from functools import partial
from unittest.mock import patch

import httpx
import pytest

from pact.backends.openai import _schemas
from pact.budget import BudgetExceeded
from pact.schemas import ComponentContract, InterviewResult
from pact.schemas_shaping import Appetite, ShapingPitch
from tests.test_gemini_reply_budget import _assess
from tests.test_gemini_reply_budget import budget as budget
from tests.test_structured_backend_boundaries import _accepts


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
