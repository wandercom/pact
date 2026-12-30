"""Protect prompt content and correction details across cache and preview boundaries."""

import pytest
from pydantic import BaseModel, ValidationError

from pact.backends.anthropic import AnthropicBackend


@pytest.fixture
def backend():
    # The prompt helpers need no client or credentials.
    return AnthropicBackend.__new__(AnthropicBackend)


@pytest.mark.parametrize("system", ["abc", "abcd", "abcde"])
@pytest.mark.parametrize("cache", [False, True])
def test_system_cache_requires_opt_in_and_four_characters(backend, system, cache):
    plain = {"type": "text", "text": system}
    expected = plain.copy()
    if cache and len(system) >= 4:
        expected["cache_control"] = {"type": "ephemeral"}

    assert backend._build_system_blocks(system, cache=cache) == [expected]
    if not cache:
        assert backend._build_system_blocks(system) == [plain]


@pytest.mark.parametrize("length, cached", [(299, False), (300, True), (301, True)])
def test_only_eligible_prefix_is_cached(backend, length, cached):
    prefix = f"begin-{length}:".ljust(length - 4, ".") + ":end"
    prompt = "dynamic request " * 20
    expected = {"type": "text", "text": prefix}
    if cached:
        expected["cache_control"] = {"type": "ephemeral"}

    assert backend._build_user_blocks(prefix, prompt) == [
        expected,
        {"type": "text", "text": prompt},
    ]


def test_validation_correction_preserves_paths_and_limits_each_preview(backend):
    class Item(BaseModel):
        label: str
        count: int

    class Batch(BaseModel):
        items: list[Item]

    label = {"invalid": "abcdefghij" * 15}
    count = "not a number " * 12
    with pytest.raises(ValidationError) as exc:
        Batch.model_validate({"items": [{"label": label, "count": count}]})

    correction = backend._format_validation_correction(exc.value)
    errors = exc.value.errors()
    assert len(errors) == 2
    for error, field, value in zip(errors, ("label", "count"), (label, count)):
        assert (
            f"  - Field 'items -> 0 -> {field}': {error['msg']} "
            f"(error type: {error['type']}). You provided: {repr(value)[:120]}"
        ) in correction.splitlines()
    assert correction.endswith("String fields must be plain strings (not objects).")
