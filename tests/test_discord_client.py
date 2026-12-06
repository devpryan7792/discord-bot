"""Unit tests for the rate-limited Option B Discord REST client."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from bot.discord_client import (
    DISCORD_MAX_CONTENT_LEN,
    DiscordAuthOrPermissionError,
    DiscordBotClient,
    DiscordRateLimitError,
    RateLimiter,
)


@dataclass
class FakeClock:
    now: float = 100.0
    sleeps: list[float] = field(default_factory=list)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: Any = None,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.reason = f"HTTP {status_code}"

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("No JSON body")
        return self._payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        if not self._responses:
            raise AssertionError("Unexpected extra HTTP call")
        return self._responses.pop(0)


def test_send_message_with_native_reply_and_clipping() -> None:
    clock = FakeClock()
    session = FakeSession([FakeResponse(200, {"id": "999", "content": "ok"})])
    client = DiscordBotClient(
        "rohan",
        "secret-token-123",
        rate_limiter=RateLimiter(sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, jitter_seconds=0.0),
        session=session,  # type: ignore[arg-type]
        sleep_fn=clock.sleep,
    )

    long_text = "x" * (DISCORD_MAX_CONTENT_LEN + 50)
    res = client.send_message("chan-1", content=long_text, reply_to_message_id="msg-42")

    assert res["id"] == "999"
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["method"] == "POST"
    assert call["url"].endswith("/channels/chan-1/messages")
    assert call["headers"]["Authorization"] == "Bot secret-token-123"
    assert len(call["json"]["content"]) == DISCORD_MAX_CONTENT_LEN
    assert call["json"]["content"].endswith("...")
    assert call["json"]["message_reference"] == {
        "message_id": "msg-42",
        "fail_if_not_exists": False,
    }


def test_add_reaction_url_encodes_emoji_and_handles_204() -> None:
    clock = FakeClock()
    session = FakeSession([FakeResponse(204)])
    client = DiscordBotClient(
        "zoe",
        "tok",
        rate_limiter=RateLimiter(sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, jitter_seconds=0.0),
        session=session,  # type: ignore[arg-type]
        sleep_fn=clock.sleep,
    )

    client.add_reaction("chan-1", "msg-7", "🙄")

    assert len(session.calls) == 1
    assert session.calls[0]["method"] == "PUT"
    assert session.calls[0]["url"].endswith("/channels/chan-1/messages/msg-7/reactions/%F0%9F%99%84/@me")


@pytest.mark.parametrize("status_code", [401, 403])
def test_auth_and_permission_errors_fail_fast_without_retrying(status_code: int) -> None:
    clock = FakeClock()
    session = FakeSession(
        [
            FakeResponse(status_code, {"code": 50001, "message": "Missing Access"}),
            FakeResponse(200, {"id": "should-never-reach"}),
        ]
    )
    client = DiscordBotClient(
        "devon",
        "super-secret-bot-token",
        rate_limiter=RateLimiter(sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, jitter_seconds=0.0),
        session=session,  # type: ignore[arg-type]
        max_retries=3,
        sleep_fn=clock.sleep,
    )

    with pytest.raises(DiscordAuthOrPermissionError) as exc_info:
        client.send_message("chan-1", content="hello")

    assert len(session.calls) == 1
    assert clock.sleeps == []
    assert exc_info.value.status_code == status_code
    assert exc_info.value.code == 50001
    assert "super-secret-bot-token" not in str(exc_info.value)
    assert "super-secret-bot-token" not in repr(client)


def test_proactive_bucket_wait_when_remaining_hits_zero() -> None:
    clock = FakeClock()
    limiter = RateLimiter(sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, jitter_seconds=0.1)
    session = FakeSession(
        [
            FakeResponse(
                200,
                {"id": "1"},
                headers={
                    "X-RateLimit-Bucket": "bucket-abc",
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset-After": "2.5",
                },
            ),
            FakeResponse(
                200,
                {"id": "2"},
                headers={
                    "X-RateLimit-Bucket": "bucket-abc",
                    "X-RateLimit-Remaining": "4",
                    "X-RateLimit-Reset-After": "5.0",
                },
            ),
        ]
    )
    client = DiscordBotClient(
        "rohan",
        "tok",
        rate_limiter=limiter,
        session=session,  # type: ignore[arg-type]
        sleep_fn=clock.sleep,
    )

    client.send_message("chan-1", content="first")
    assert clock.sleeps == []

    client.send_message("chan-1", content="second")
    assert clock.sleeps == [pytest.approx(2.6)]


def test_429_retries_using_retry_after_and_respects_shared_scope() -> None:
    clock = FakeClock()
    limiter = RateLimiter(sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, jitter_seconds=0.1)

    shared_session_a = FakeSession(
        [
            FakeResponse(
                429,
                {"message": "You are being rate limited.", "retry_after": 1.5},
                headers={"X-RateLimit-Scope": "shared"},
            ),
            FakeResponse(200, {"id": "10"}),
        ]
    )
    shared_session_b = FakeSession([FakeResponse(200, {"id": "11"})])

    bot_a = DiscordBotClient(
        "signal",
        "tok-a",
        rate_limiter=limiter,
        session=shared_session_a,  # type: ignore[arg-type]
        sleep_fn=clock.sleep,
    )
    bot_b = DiscordBotClient(
        "rohan",
        "tok-b",
        rate_limiter=limiter,
        session=shared_session_b,  # type: ignore[arg-type]
        sleep_fn=clock.sleep,
    )

    res_a = bot_a.send_message("lounge-1", content="ping")
    assert res_a["id"] == "10"
    # Slept once for 1.5 + 0.1 = 1.6s, without double-sleeping before retry
    assert clock.sleeps == [pytest.approx(1.6)]

    # Reset clock back inside the shared window to verify bot_b also honors shared channel cooldown
    clock.now = 100.5
    bot_b.send_message("lounge-1", content="pong")
    # Remaining shared window (101.6 - 100.5 = 1.1) + jitter 0.1 = 1.2
    assert clock.sleeps[-1] == pytest.approx(1.2)


def test_429_exhausted_raises_rate_limit_error() -> None:
    clock = FakeClock()
    session = FakeSession(
        [
            FakeResponse(429, {"message": "Too Many Requests", "retry_after": 0.5}),
            FakeResponse(429, {"message": "Too Many Requests", "retry_after": 0.5}),
            FakeResponse(429, {"message": "Too Many Requests", "retry_after": 0.5}),
        ]
    )
    client = DiscordBotClient(
        "zoe",
        "tok",
        rate_limiter=RateLimiter(sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, jitter_seconds=0.0),
        session=session,  # type: ignore[arg-type]
        max_retries=2,
        sleep_fn=clock.sleep,
    )

    with pytest.raises(DiscordRateLimitError):
        client.send_message("chan-1", content="hi")

    assert len(session.calls) == 3
    assert len(clock.sleeps) == 2


def test_edit_delete_and_get_reactions_handle_404_gracefully() -> None:
    clock = FakeClock()
    session = FakeSession(
        [
            FakeResponse(200, {"id": "msg-1", "embeds": [{"title": "edited"}]}),
            FakeResponse(200, [{"id": "human-1", "username": "pryan"}]),
            FakeResponse(204),
            FakeResponse(404, {"code": 10008, "message": "Unknown Message"}),
        ]
    )
    client = DiscordBotClient(
        "nora",
        "tok",
        rate_limiter=RateLimiter(sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, jitter_seconds=0.0),
        session=session,  # type: ignore[arg-type]
        sleep_fn=clock.sleep,
    )

    edited = client.edit_message("chan-1", "msg-1", embeds=[{"title": "edited"}])
    assert edited is not None and edited["id"] == "msg-1"

    users = client.get_reaction_users("chan-1", "msg-1", "✅")
    assert len(users) == 1 and users[0]["id"] == "human-1"

    assert client.delete_message("chan-1", "msg-1") is True
    assert client.delete_message("chan-1", "msg-gone") is False

