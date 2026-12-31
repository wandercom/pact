"""Tests for SlackNotifier bot and webhook delivery."""

from __future__ import annotations

import asyncio
import logging
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pact.human.slack import SlackNotifier

WEBHOOK_URL = "https://hooks.example.test/lantern"


@pytest.fixture
def mock_post(monkeypatch):
    mock_response = MagicMock(status_code=200)
    mock_response.json.return_value = {"ok": True, "ts": "123.456"}

    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response
    mock_client.__aenter__.return_value = mock_client
    httpx = MagicMock()
    httpx.AsyncClient.return_value = mock_client
    monkeypatch.setitem(sys.modules, "httpx", httpx)
    return mock_client.post


@pytest.fixture
def notifier(monkeypatch):
    monkeypatch.delenv("CF_SLACK_WEBHOOK", raising=False)
    return SlackNotifier(bot_token="xoxb-test-token", channel="CEDAR")


def _bot_text(mock_post, channel):
    mock_post.assert_called_once()
    mock_post.assert_awaited_once()
    call_args = mock_post.await_args
    assert call_args.args[0] == "https://slack.com/api/chat.postMessage"
    payload = call_args.kwargs["json"]
    assert payload["channel"] == channel
    return payload["text"]


@pytest.mark.parametrize("webhook_url, channel", [
    pytest.param("", "CEDAR", id="bot"),
    pytest.param(WEBHOOK_URL, "CEDAR", id="webhook"),
    pytest.param("", "", id="bot-without-channel"),
])
def test_missing_httpx_warns_once(webhook_url, channel, monkeypatch, caplog):
    monkeypatch.delenv("CF_SLACK_WEBHOOK", raising=False)
    monkeypatch.setitem(sys.modules, "httpx", None)
    s = SlackNotifier(
        webhook_url=webhook_url, bot_token="xoxb-test-token", channel=channel,
    )

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(s.notify_decomposition_complete("Lantern", 4))

    assert result is False
    warning = "httpx not installed — skipping Slack notification"
    assert caplog.record_tuples == [("pact.human.slack", logging.WARNING, warning)]


class TestBotNotifications:
    def test_decomposition_complete(self, notifier, mock_post):
        with patch.object(
            notifier, "post_message", wraps=notifier.post_message,
        ) as post_message:
            result = asyncio.run(notifier.notify_decomposition_complete("Lantern", 4))

        post_message.assert_awaited_once()
        text = _bot_text(mock_post, "CEDAR")
        assert "Lantern" in text
        assert "decomposition complete" in text
        assert " 4 components" in text
        assert result is True

    def test_decomposition_propagates_bot_rejection(self, notifier, mock_post):
        reply = {"ok": False, "ts": "", "channel": ""}
        with patch.object(notifier, "post_message", return_value=reply) as post_message:
            result = asyncio.run(notifier.notify_decomposition_complete("Lantern", 4))

        post_message.assert_awaited_once()
        mock_post.assert_not_called()
        assert result is False

    def test_component_complete(self, notifier, mock_post):
        result = asyncio.run(
            notifier.notify_component_complete("Lantern", "wick", "3/3")
        )

        text = _bot_text(mock_post, "CEDAR")
        assert "wick" in text
        assert "passed" in text
        assert "3/3" in text.split()
        assert result is True

    def test_component_failed(self, notifier, mock_post):
        result = asyncio.run(
            notifier.notify_component_failed("Lantern", "shade", "missing hinge")
        )

        text = _bot_text(mock_post, "CEDAR")
        assert "shade" in text
        assert "failed" in text
        assert "missing hinge" in text
        assert result is True

    def test_explicit_channel_overrides_default(self, notifier, mock_post):
        result = asyncio.run(notifier.notify("Lantern", channel="MAPLE"))

        assert _bot_text(mock_post, "MAPLE") == "Lantern"
        assert result is True

    def test_bot_without_default_channel(self, monkeypatch, mock_post, caplog):
        monkeypatch.delenv("CF_SLACK_WEBHOOK", raising=False)
        s = SlackNotifier(bot_token="xoxb-test-token")

        with caplog.at_level(logging.WARNING):
            assert asyncio.run(s.notify("Lantern")) is False
            mock_post.assert_not_called()
            warning = "Slack channel not configured — skipping notification"
            assert caplog.record_tuples == [
                ("pact.human.slack", logging.WARNING, warning),
            ]

            caplog.clear()
            assert asyncio.run(s.notify("Lantern", channel="MAPLE")) is True

        assert _bot_text(mock_post, "MAPLE") == "Lantern"
        assert caplog.records == []

    def test_bot_rejection_does_not_fall_back_to_webhook(self, notifier, mock_post):
        mock_post.return_value.json.return_value = {
            "ok": False,
            "error": "channel_not_found",
        }

        result = asyncio.run(notifier.notify("Lantern"))

        assert _bot_text(mock_post, "CEDAR") == "Lantern"
        assert result is False

    def test_bot_transport_error(self, notifier, mock_post):
        mock_post.side_effect = OSError("connection failed")

        result = asyncio.run(notifier.notify("Lantern"))

        assert _bot_text(mock_post, "CEDAR") == "Lantern"
        assert result is False


class TestWebhookNotifications:
    @pytest.fixture
    def webhook_only(self, monkeypatch):
        monkeypatch.delenv("PACT_SLACK_BOT_TOKEN", raising=False)
        return SlackNotifier(webhook_url=WEBHOOK_URL)

    def test_webhook_only(self, webhook_only, mock_post):
        result = asyncio.run(webhook_only.notify("Lantern"))

        mock_post.assert_awaited_once_with(WEBHOOK_URL, json={"text": "Lantern"})
        assert result is True

    def test_webhook_takes_priority_over_bot(self, mock_post):
        s = SlackNotifier(
            webhook_url=WEBHOOK_URL, bot_token="xoxb-test-token", channel="CEDAR",
        )

        result = asyncio.run(s.notify("Lantern", channel="MAPLE"))

        mock_post.assert_awaited_once_with(
            WEBHOOK_URL, json={"text": "Lantern", "channel": "MAPLE"},
        )
        assert result is True

    def test_webhook_rejection(self, webhook_only, mock_post):
        mock_post.return_value.status_code = 400

        result = asyncio.run(webhook_only.notify("Lantern"))

        mock_post.assert_awaited_once_with(WEBHOOK_URL, json={"text": "Lantern"})
        assert result is False
