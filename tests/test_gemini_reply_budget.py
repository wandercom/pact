"""Offline Gemini reply accounting and budget checks across retries."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, Field, ValidationError, model_validator

from pact.adopt import adopt_codebase
from pact.agents.base import AgentBase
from pact.agents.code_author import author_code
from pact.backends.gemini import GeminiBackend
from pact.budget import (
    BudgetExceeded,
    BudgetTracker,
    PhaseBudget,
    estimate_tokens,
    load_pricing_file,
)
from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    InterviewResult,
    PlanEvaluation,
    ResearchReport,
)
from pact.schemas_shaping import Appetite, Place, ShapingPitch
from pact.schemas_testgen import ToolIndex


PROMPT = "x" * 450
MODEL = "gemini-2.5-flash"


@pytest.fixture
def generate_content(monkeypatch):
    """Keep the real backend and give it a local client and configuration type."""
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock()
    types = SimpleNamespace(GenerateContentConfig=SimpleNamespace)
    genai = SimpleNamespace(Client=MagicMock(return_value=client), types=types)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=genai))
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", types)
    return client.aio.models.generate_content


class RecordingBudget(BudgetTracker):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.records = []

    def record_tokens(self, input_tokens, output_tokens):
        self.records.append((input_tokens, output_tokens))
        return super().record_tokens(input_tokens, output_tokens)


@pytest.fixture
def budget():
    return RecordingBudget(input_cost_per_million=1.00, output_cost_per_million=0.00)


def _reply(text, usage=None, parsed=None):
    return SimpleNamespace(text=text, parsed=parsed, usage_metadata=usage)


def _sdk_parse(config, raw):
    """A model class lets the SDK run its validators before returning a reply."""
    if isinstance(config.response_schema, type):
        return config.response_schema.model_validate_json(raw)
    return json.loads(raw)


def _assess(budget, prompt=PROMPT, system="", schema=Place):
    backend = GeminiBackend(budget=budget, model=MODEL, api_key="fake")
    return asyncio.run(backend.assess(schema, prompt, system))


@pytest.mark.parametrize("strict, source", [
    (True, "both"), (False, "both"), (True, "text"), (True, "parsed"),
])
def test_agent_validates_date_as_json_once(generate_content, budget, strict, source):
    class Dated(BaseModel):
        when: date = Field(strict=strict)

    raw = '{"when":"2026-12-31"}'
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=10)

    def reply(*, model, contents, config):
        text = None if source == "parsed" else raw
        parsed = None if source == "text" else _sdk_parse(config, raw)
        return _reply(text, usage, parsed=parsed)

    generate_content.side_effect = reply
    with patch("pact.backends.gemini.os", environ={"GEMINI_API_KEY": "fake"}):
        agent = AgentBase(budget=budget, model=MODEL, backend="gemini")
        result, in_tok, out_tok = asyncio.run(agent.assess(Dated, PROMPT, ""))

    generate_content.assert_awaited_once()
    assert result.when == date(2026, 12, 31)
    assert (in_tok, out_tok) == budget.project_tokens == (100, 10)
    assert budget.records == [(100, 10)]


@pytest.mark.parametrize("spend, cap, remaining", [
    ("0.21999999999999999", "0.22", True),
    ("0.22", "0.22000000000000001", True),
    ("0.22", "0.22", False),
])
def test_phase_budget_preserves_json_digits(generate_content, budget, spend, cap, remaining):
    raw = f'{{"phase_spend":{{"shape":{spend}}},"phase_caps":{{"shape":{cap}}}}}'

    def reply(*, model, contents, config):
        return _reply(raw, parsed=_sdk_parse(config, raw))

    generate_content.side_effect = reply
    result, in_tok, out_tok = _assess(budget, schema=PhaseBudget)

    generate_content.assert_awaited_once()
    assert result.check_phase_budget("shape", 1.00) is remaining
    assert (in_tok, out_tok) == budget.project_tokens == (100, estimate_tokens(raw))
    assert budget.records == [(100, estimate_tokens(raw))]


def test_parsed_phase_values_keep_precision_without_text(generate_content, budget):
    raw = '{"phase_spend":{"shape":0.21999999999999999},"phase_caps":{"shape":0.22}}'
    fields = dict(PhaseBudget.model_validate_json(raw))
    generate_content.return_value = _reply(None, parsed=fields)

    result, in_tok, out_tok = _assess(budget, schema=PhaseBudget)

    generate_content.assert_awaited_once()
    assert result.check_phase_budget("shape", 1.00) is True
    compact = json.dumps(fields, separators=(",", ":"))
    assert (in_tok, out_tok) == budget.project_tokens == (100, estimate_tokens(compact))


@pytest.mark.parametrize("depth", [2, 550])
def test_parsed_nested_json_keeps_valid_fields(generate_content, budget, depth):
    class MappingResponse(BaseModel):
        fields: dict

    values = "[" * depth + "0" + "]" * depth
    raw = '{"fields":{"values":' + values + "}}"
    generate_content.return_value = _reply(None, parsed=json.loads(raw))

    result, in_tok, out_tok = _assess(budget, schema=MappingResponse)

    generate_content.assert_awaited_once()
    assert json.dumps(result.fields["values"]) == values
    assert (in_tok, out_tok) == budget.project_tokens == (100, estimate_tokens(raw))


@pytest.mark.parametrize("metadata", [{}, {"usage_metadata": None}], ids=["absent", "null"])
def test_unreported_usage(generate_content, budget, metadata):
    generate_content.return_value = SimpleNamespace(
        text='{"name":"fern"}', parsed=None, **metadata,
    )
    result, in_tok, out_tok = _assess(budget)

    generate_content.assert_awaited_once()
    request = generate_content.await_args.kwargs
    assert request["contents"] == PROMPT
    assert request["config"].system_instruction == ""
    assert result.name == "fern"
    assert (in_tok, out_tok) == budget.project_tokens == (100, 4)
    assert budget.records == [(100, 4)]


@pytest.mark.parametrize("counts", [{}, {"candidates_token_count": None}], ids=["absent", "null"])
def test_parsed_pitch_counts_only_supplied_fields(generate_content, budget, counts):
    pitch = ShapingPitch(problem="Sort jars", appetite=Appetite.small)
    usage = SimpleNamespace(prompt_token_count=250, **counts)
    generate_content.return_value = _reply(None, usage, parsed=pitch)

    result, in_tok, out_tok = _assess(budget, "Pitch", schema=ShapingPitch)

    assert result is pitch
    assert (in_tok, out_tok) == budget.project_tokens == (250, 12)


def test_parsed_reply_excludes_persistence_metadata(generate_content, budget):
    # PhaseBudget saves extra precision in a separate field when persisted.
    raw = '{"phase_spend":{"shape":0.12345678901234567},"phase_caps":{}}'
    parsed = PhaseBudget.model_validate_json(raw)
    generate_content.return_value = _reply("", parsed=parsed)

    result, in_tok, out_tok = _assess(budget, schema=PhaseBudget)

    assert result is parsed
    assert (in_tok, out_tok) == budget.project_tokens == (100, estimate_tokens(raw))


@pytest.mark.parametrize("raw", ["{}", '{"risks":[]}', '{"questions":["Sort?"]}'])
def test_preconstructed_interview_excludes_bound_defaults(generate_content, budget, raw):
    parsed = InterviewResult.model_validate_json(raw)
    generate_content.return_value = _reply(None, parsed=parsed)

    result, in_tok, out_tok = _assess(budget, schema=InterviewResult)

    generate_content.assert_awaited_once()
    assert result is parsed
    assert (in_tok, out_tok) == budget.project_tokens == (100, estimate_tokens(raw))
    assert budget.records == [(100, estimate_tokens(raw))]


@pytest.mark.parametrize("identifier, questions, added", [
    ("q_007", ["Sort?"], 1),
    ("q_007", ["Sort?", "Sort?"], 2),
    (" Q1 ", ["Sort?"], 0),
])
def test_preconstructed_interview_counts_only_supplied_audits(
    generate_content, budget, identifier, questions, added,
):
    # An explicit unknown answer can look exactly like a locally appended one.
    data = {
        "questions": questions,
        "user_answers": {"Sort?": "yes"},
        "audited_answers": [
            {
                "question_id": identifier, "answer": "yes",
                "source": "user_interactive", "confidence": 1.0,
            },
            {"question_id": "q_000", "answer": "yes", "source": "unknown", "confidence": 0.0},
        ],
    }
    raw = json.dumps(data, separators=(",", ":"))
    parsed = InterviewResult.model_validate_json(raw)
    generate_content.return_value = _reply(None, parsed=parsed)

    result, in_tok, out_tok = _assess(budget, schema=InterviewResult)

    generate_content.assert_awaited_once()
    assert result is parsed
    assert len(result.audited_answers) == 2 + added
    assert (in_tok, out_tok) == budget.project_tokens == (100, estimate_tokens(raw))
    assert budget.records == [(100, estimate_tokens(raw))]


@pytest.mark.parametrize("raw, audits", [
    ("{}", 0),
    ('{"questions":[]}', 0),
    (
        '{"questions":["Sort?"],"user_answers":{"Sort?":"yes"},'
        '"audited_answers":[{"question_id":"q_007","answer":"yes",'
        '"source":"user_interactive","confidence":1.0}]}',
        2,
    ),
])
def test_parsed_interview_counts_only_fields_before_binding(generate_content, budget, raw, audits):
    def reply(*, model, contents, config):
        return _reply(None, parsed=_sdk_parse(config, raw))

    generate_content.side_effect = reply
    result, in_tok, out_tok = _assess(budget, schema=InterviewResult)

    generate_content.assert_awaited_once()
    config = generate_content.await_args.kwargs["config"]
    assert config.response_schema == InterviewResult.model_json_schema()
    assert result.questions == json.loads(raw).get("questions", [])
    assert len(result.audited_answers) == audits
    assert (in_tok, out_tok) == budget.project_tokens == (100, estimate_tokens(raw))
    assert budget.records == [(100, estimate_tokens(raw))]


def test_prefer_parsed_result_but_charge_actual_text(generate_content, budget):
    parsed = Place(name="fern")
    text = '{\n    "name": "fern"\n}'
    generate_content.return_value = _reply(text, parsed=parsed)

    # Combining the symbol-heavy system instruction with prose changes the estimate.
    result, in_tok, out_tok = _assess(budget, system="{}" * 35)

    assert result is parsed
    assert (in_tok, out_tok) == budget.project_tokens == (120, 6)


@pytest.mark.parametrize("counts", [{}, {"prompt_token_count": None}], ids=["absent", "null"])
def test_unreported_input_includes_system_instruction(generate_content, budget, counts):
    usage = SimpleNamespace(candidates_token_count=80, **counts)
    generate_content.return_value = _reply('{"name":"mint"}', usage)

    result, in_tok, out_tok = _assess(budget, "label", system="s" * 450)

    assert result.name == "mint"
    assert (in_tok, out_tok) == budget.project_tokens == (101, 80)


@pytest.mark.parametrize("reported_in, reported_out, expected", [
    (1, 90, (100, 90)),
    (250, 1, (250, 4)),
])
def test_larger_count_on_each_side(generate_content, budget, reported_in, reported_out, expected):
    usage = SimpleNamespace(prompt_token_count=reported_in, candidates_token_count=reported_out)
    generate_content.return_value = _reply('{"name":"moss"}', usage)

    result, in_tok, out_tok = _assess(budget)

    assert result.name == "moss"
    assert (in_tok, out_tok) == budget.project_tokens == expected


@pytest.mark.parametrize("text, output_tokens", [
    ('{"name":', 2),
    ("", 0),
    ('{"name":"fern"}', 4),
])
def test_over_budget_reply_stops_before_validation_or_retry(
    generate_content, budget, text, output_tokens,
):
    validated = []

    class CheckedPlace(Place):
        @model_validator(mode="before")
        @classmethod
        def observe(cls, data):
            validated.append(data)
            return data

    budget.per_project_cap = 0.00005
    generate_content.return_value = _reply(text)
    with pytest.raises(BudgetExceeded):
        _assess(budget, schema=CheckedPlace)

    generate_content.assert_awaited_once()
    assert validated == []
    assert budget.records == [(100, output_tokens)]
    assert budget.project_tokens == (100, output_tokens)
    assert budget.project_spend == 0.0001


@pytest.fixture
def code_response():
    """Get the code author's local CodeResponse schema through its agent call."""
    agent = AsyncMock(spec=AgentBase)
    agent.assess_cached.side_effect = [
        (ResearchReport(task_summary="Sort jars"), 0, 0),
        (PlanEvaluation(plan_summary="Sort by name"), 0, 0),
        (SimpleNamespace(files={}), 0, 0),
    ]
    contract = ComponentContract(component_id="fern", name="Fern", description="Sort jars")
    suite = ContractTestSuite(component_id="fern", contract_version=1)
    asyncio.run(author_code(agent, contract, suite))
    return agent.assess_cached.await_args.args[0]


@pytest.mark.parametrize("over_cap", [True, False], ids=["refused", "retry"])
def test_charge_malformed_code_before_validation(generate_content, budget, code_response, over_cap):
    # CodeResponse's before-validator calls .get() even if the reply is an array.
    valid = '{"files":{"fern.py":"pass"}}'
    replies = iter(["[]", "[]", valid])

    def reply(*, model, contents, config):
        text = next(replies)
        return _reply(text, parsed=_sdk_parse(config, text))

    generate_content.side_effect = reply
    if over_cap:
        budget.per_project_cap = 0.00005
        with pytest.raises(BudgetExceeded):
            _assess(budget, schema=code_response)
        generate_content.assert_awaited_once()
        assert budget.records == [(100, 1)]
    else:
        result, in_tok, out_tok = _assess(budget, schema=code_response)
        assert result.files == {"fern.py": "pass"}
        assert (in_tok, out_tok) == (100, estimate_tokens(valid))
        assert generate_content.await_count == 3
        assert budget.records == [(100, 1), (100, 1), (100, estimate_tokens(valid))]


def test_reported_usage_on_three_malformed_code_replies(generate_content, budget, code_response):
    budget.per_project_cap = 0.002
    usage = SimpleNamespace(prompt_token_count=1_000, candidates_token_count=10)

    def reply(*, model, contents, config):
        return _reply("[]", usage, parsed=_sdk_parse(config, "[]"))

    generate_content.side_effect = reply
    with pytest.raises(BudgetExceeded):
        _assess(budget, schema=code_response)

    assert generate_content.await_count == 3
    assert budget.records == [(1_000, 10)] * 3
    assert budget.project_tokens == (3_000, 30)


def test_charge_each_reply_before_retry_and_return_only_success_counts(generate_content, budget):
    budget.per_project_cap = 0.00030
    replies = iter([_reply(""), _reply('{"name":'), _reply('{"name":"fern"}')])
    before_request = []

    def reply(**kwargs):
        before_request.append(budget.project_tokens)
        return next(replies)

    generate_content.side_effect = reply
    result, in_tok, out_tok = _assess(budget)

    assert result.name == "fern"
    assert (in_tok, out_tok) == (100, 4)
    assert generate_content.await_count == 3
    assert before_request == [(0, 0), (100, 0), (200, 2)]
    assert budget.records == [(100, 0), (100, 2), (100, 4)]
    assert budget.project_tokens == (300, 6)
    assert budget.project_spend == 0.00030


@pytest.mark.parametrize("text, error, output_tokens", [
    ("", RuntimeError, 0),
    ('{"name":', json.JSONDecodeError, 2),
    ('{"name":""}', ValidationError, 3),
])
def test_three_unsuccessful_replies_are_all_charged(
    generate_content, budget, text, error, output_tokens,
):
    generate_content.return_value = _reply(text)
    with pytest.raises(error):
        _assess(budget)

    assert generate_content.await_count == 3
    assert budget.records == [(100, output_tokens)] * 3
    assert budget.project_tokens == (300, 3 * output_tokens)


def test_timeouts_without_replies_are_free(generate_content, budget):
    generate_content.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        _assess(budget)

    assert generate_content.await_count == 3
    assert budget.records == []
    assert budget.project_tokens == (0, 0)


def test_last_attempt_still_raises_on_budget_refusal(generate_content, budget):
    budget.per_project_cap = 0.00005
    generate_content.side_effect = [TimeoutError(), TimeoutError(), _reply('{"name":"fern"}')]
    with pytest.raises(BudgetExceeded):
        _assess(budget)

    assert generate_content.await_count == 3
    assert budget.records == [(100, 4)]
    assert budget.project_tokens == (100, 4)


def test_daily_excess_during_timeout_prevents_third_request(generate_content, budget):
    budget.daily_cap = 0.0001

    def reply(**kwargs):
        if generate_content.await_count == 1:
            return _reply("", SimpleNamespace(prompt_token_count=100, candidates_token_count=0))
        # The first reply reached the cap. A sibling now takes the daily total over it.
        budget.record_tokens(1, 0)
        raise TimeoutError

    generate_content.side_effect = reply
    with pytest.raises(BudgetExceeded):
        _assess(budget)

    assert generate_content.await_count == 2
    assert budget.records == [(100, 0), (1, 0)]
    assert budget.project_tokens == (101, 0)


@pytest.mark.parametrize("text, output_tokens", [
    ("", 0),
    ('{"name":', 2),
    ('{"name":""}', 3),
])
def test_recheck_after_unusable_reply_before_retry(generate_content, budget, text, output_tokens):
    budget.per_project_cap = 0.00015
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=output_tokens)
    generate_content.return_value = _reply(text, usage)
    record = budget.record_tokens

    def record_then_spend(input_tokens, output_tokens):
        allowed = record(input_tokens, output_tokens)
        if allowed:
            # A sibling charges after this reply releases the tracker's spend lock.
            record(70, 1)
        return allowed

    with patch.object(budget, "record_tokens", side_effect=record_then_spend):
        with pytest.raises(BudgetExceeded):
            _assess(budget)

    generate_content.assert_awaited_once()
    assert budget.records == [(100, output_tokens), (70, 1)]
    assert budget.project_tokens == (170, output_tokens + 1)


def test_reply_already_in_flight_is_charged_after_exhaustion(generate_content, budget):
    budget.per_project_cap = 0.00005

    def reply(**kwargs):
        # Another call finishes while this request is outstanding.
        budget.record_tokens(70, 1)
        return _reply('{"name":"fern"}')

    generate_content.side_effect = reply
    with pytest.raises(BudgetExceeded):
        _assess(budget)

    generate_content.assert_awaited_once()
    assert budget.records == [(70, 1), (100, 4)]
    assert budget.project_tokens == (170, 5)


@pytest.mark.parametrize("resume_at", [0.0, 60.0], ids=["immediate", "paused"])
@pytest.mark.parametrize("usage", [
    None,
    SimpleNamespace(prompt_token_count=1_000, candidates_token_count=10),
], ids=["unmetered", "reported"])
def test_adoption_does_not_retry_after_sibling_exhausts_budget(
    tmp_path, generate_content, usage, resume_at,
):
    for module in ("mint", "sage"):
        (tmp_path / f"{module}.py").write_text("def sort():\n    return 1\n")

    sage_started = asyncio.Event()
    mint_returned = asyncio.Event()

    async def reply(*, model, contents, config):
        if "Module: mint" in contents:
            await sage_started.wait()
            # Simulate a suspended runner with both requests in flight, without sleeping.
            clock.return_value = resume_at
            mint_returned.set()
            return _reply('{"name":', usage)
        sage_started.set()
        await mint_returned.wait()
        raise TimeoutError

    generate_content.side_effect = reply
    with (
        patch("pact.tool_index.build_tool_index", return_value=ToolIndex()),
        patch("pact.backends.gemini.os", environ={"GEMINI_API_KEY": "fake"}),
        patch("pact.budget.pricing_for_model", return_value=(0.30, 2.50)),
        asyncio.Runner() as runner,
        patch.object(runner.get_loop(), "time", return_value=0.0) as clock,
    ):
        adoption = adopt_codebase(
            tmp_path, budget=0.00005, model=MODEL, backend="gemini", workers=2,
        )
        result = runner.run(adoption)

    assert generate_content.await_count == 2
    requests = [call.kwargs for call in generate_content.await_args_list]
    assert all(request["model"] == MODEL for request in requests)
    assert any("Module: sage" in request["contents"] for request in requests)
    (mint,) = [request for request in requests if "Module: mint" in request["contents"]]
    if usage is None:
        input_tokens = estimate_tokens(mint["config"].system_instruction)
        input_tokens += estimate_tokens(mint["contents"])
        rates = BudgetTracker(input_cost_per_million=0.30, output_cost_per_million=2.50)
        assert result.total_cost_usd == rates.tokens_to_dollars(input_tokens, 2)
    else:
        assert result.total_cost_usd == 0.000325


@pytest.mark.parametrize("daily", [True, False], ids=["daily", "project"])
def test_exact_excess_blocks_first_request(tmp_path, generate_content, daily):
    path = tmp_path / "pricing.json"
    path.write_text('{"gemini-2.5-flash":[1,2.20000000000000001]}')
    inp, out = load_pricing_file(path)[MODEL]
    budget = RecordingBudget(
        per_project_cap=1.00 if daily else 0.22,
        daily_cap=0.22 if daily else 1.00,
        input_cost_per_million=inp,
        output_cost_per_million=out,
    )
    assert budget.record_tokens(0, 100_000) is False
    if daily:
        budget.start_project()
    assert budget.daily_spend == 0.22
    generate_content.return_value = _reply('{"name":"iris"}')

    with pytest.raises(BudgetExceeded):
        _assess(budget, "iris")

    generate_content.assert_not_awaited()
    assert budget.records == [(0, 100_000)]
    assert budget.project_tokens == ((0, 0) if daily else (0, 100_000))


def test_exact_caps_allow_request_then_charge_excess(generate_content, budget):
    budget.per_project_cap = budget.daily_cap = 0.0001
    assert budget.record_tokens(100, 0) is True
    generate_content.return_value = _reply('{"name":"fern"}')

    with pytest.raises(BudgetExceeded):
        _assess(budget)

    generate_content.assert_awaited_once()
    assert budget.records == [(100, 0), (100, 4)]
    assert budget.project_tokens == (200, 4)


@patch("pact.budget.time")
def test_daily_reset_before_request(clock, generate_content):
    clock.monotonic.return_value = 0.0
    budget = RecordingBudget(daily_cap=0.0001, input_cost_per_million=1.00)
    assert budget.record_tokens(101, 0) is False
    budget.start_project()
    clock.monotonic.return_value = 86_400
    generate_content.return_value = _reply('{"name":"iris"}')

    result, in_tok, out_tok = _assess(budget)

    generate_content.assert_awaited_once()
    assert result.name == "iris"
    assert (in_tok, out_tok) == budget.project_tokens == (100, 4)
    assert budget.records == [(101, 0), (100, 4)]
    assert budget.daily_spend == 0.0001
