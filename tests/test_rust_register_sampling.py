"""Register drift sampling for Rust and mixed-language implementations."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from pact.agents.base import AgentBase
from pact.register import _DriftCheckResponse, check_artifacts_for_drift


@pytest.fixture
def mock_agent():
    agent = AsyncMock(spec=AgentBase)
    agent.assess.return_value = (
        _DriftCheckResponse(consistent=True, confidence=0.91),
        200, 10,
    )
    return agent


def _source_dir(tmp_path, component_id):
    src_dir = tmp_path / "src" / component_id
    src_dir.mkdir(parents=True)
    return src_dir


def _check_component(tmp_path, agent, component_id):
    results = asyncio.run(check_artifacts_for_drift(
        agent, tmp_path, "rigorous-analytical", [component_id], check_rate=1.0,
    ))
    agent.assess.assert_awaited_once()
    assert [cid for cid, _, _ in results] == [component_id]
    return results, agent.assess.await_args.args[1]


def test_rust_library_returns_consistent_verdict(tmp_path, mock_agent):
    src_dir = _source_dir(tmp_path, "fern")
    (src_dir / "lib.rs").write_text("pub fn unfurl() {}\n")

    results, prompt = _check_component(tmp_path, mock_agent, "fern")

    assert results == [("fern", True, 0.91)]
    assert "pub fn unfurl()" in prompt


def test_rust_module_returns_drift_verdict(tmp_path, mock_agent):
    src_dir = _source_dir(tmp_path, "clay")
    (src_dir / "parser.rs").write_text("pub fn parse_clay() {}\n")
    mock_agent.assess.return_value = (
        _DriftCheckResponse(consistent=False, confidence=0.84),
        200, 10,
    )

    results, prompt = _check_component(tmp_path, mock_agent, "clay")

    assert results == [("clay", False, 0.84)]
    assert "pub fn parse_clay()" in prompt


def test_rust_sources_assessed_together_in_filename_order(tmp_path, mock_agent):
    src_dir = _source_dir(tmp_path, "grove")
    beta = src_dir / "beta.rs"
    alpha = src_dir / "alpha.rs"
    beta.write_text("pub fn bud() {}\n")
    alpha.write_text("pub fn sprout() {}\n")

    # Filesystems can already list files alphabetically regardless of creation order.
    with patch.object(Path, "iterdir", lambda path: iter([beta, alpha])):
        _, prompt = _check_component(tmp_path, mock_agent, "grove")

    assert 0 <= prompt.find("pub fn sprout()") < prompt.find("pub fn bud()")


def test_python_and_rust_share_one_sample(tmp_path, mock_agent):
    src_dir = _source_dir(tmp_path, "brook")
    (src_dir / "helper.py").write_text("def ripple():\n    pass\n")
    (src_dir / "lib.rs").write_text("pub fn flow() {}\n")

    _, prompt = _check_component(tmp_path, mock_agent, "brook")

    assert "def ripple()" in prompt
    assert "pub fn flow()" in prompt
    assert prompt.index("def ripple()") < prompt.index("pub fn flow()")


def test_rust_sample_truncated_at_2000_characters(tmp_path, mock_agent):
    src_dir = _source_dir(tmp_path, "dune")
    source = "// DUNE_START\n// " + "x" * 2500 + "\n// DUNE_END\n"
    (src_dir / "lib.rs").write_text(source)

    _, prompt = _check_component(tmp_path, mock_agent, "dune")

    assert source[:2000] in prompt
    assert source[:2001] not in prompt
    assert "DUNE_END" not in prompt
    assert "truncated" in prompt


def test_rust_sampling_rate_applies_per_component(tmp_path, mock_agent):
    components = ["ash", "elm", "oak", "yew"]
    for cid in components:
        src_dir = _source_dir(tmp_path, cid)
        (src_dir / "lib.rs").write_text(f"pub fn {cid}() {{}}\n")

    with patch("pact.register.random.random", side_effect=[0.49, 0.5, 0.25, 0.75]):
        results = asyncio.run(check_artifacts_for_drift(
            mock_agent, tmp_path, "rigorous-analytical", components, check_rate=0.5,
        ))

    assert results == [("ash", True, 0.91), ("oak", True, 0.91)]
    first, second = (call.args[1] for call in mock_agent.assess.await_args_list)
    assert "pub fn ash()" in first
    assert "pub fn ash()" not in second
    assert "pub fn oak()" in second
    assert "pub fn oak()" not in first
    assert "pub fn elm()" not in first + second
    assert "pub fn yew()" not in first + second


def test_rust_read_failure_keeps_other_sources(tmp_path, mock_agent, monkeypatch):
    src_dir = _source_dir(tmp_path, "moss")
    missing = src_dir / "branch.rs"
    missing.write_text("pub fn branch() {}\n")
    (src_dir / "lib.rs").write_text("pub fn root() {}\n")
    read_text = Path.read_text

    def read_source(path, *args, **kwargs):
        if path == missing:
            raise FileNotFoundError(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_source)
    _, prompt = _check_component(tmp_path, mock_agent, "moss")

    assert "pub fn root()" in prompt
    assert "pub fn branch()" not in prompt


def test_rust_assessment_failure_is_nonfatal(tmp_path, mock_agent):
    src_dir = _source_dir(tmp_path, "reed")
    (src_dir / "lib.rs").write_text("pub fn bend() {}\n")
    mock_agent.assess.side_effect = RuntimeError("Assessment unavailable")

    results, _ = _check_component(tmp_path, mock_agent, "reed")

    assert results == [("reed", True, 0.0)]
