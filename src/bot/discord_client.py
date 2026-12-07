"""Strict rate-limited Discord REST API client for Option B bot accounts."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import quote

import requests

DISCORD_API_BASE = "https://discord.com/api/v10"
DISCORD_MAX_CONTENT_LEN = 2000


class DiscordAPIError(RuntimeError):
    """Base error for Discord REST API failures (never exposes bot tokens)."""

    def __init__(self, status_code: int, message: str, code: int | None = None) -> None:
        self.status_code = status_code
        self.code = code
        self.api_message = message
        code_part = f" (code={code})" if code is not None else ""
        super().__init__(f"Discord API HTTP {status_code}{code_part}: {message}")


class DiscordAuthOrPermissionError(DiscordAPIError):
    """Raised immediately on 401/403 so invalid requests are never retried."""


class DiscordRateLimitError(DiscordAPIError):
    """Raised when rate-limit retries are exhausted."""


class DiscordNotFoundError(DiscordAPIError):
    """Raised when Discord returns 404 (e.g., deleted message)."""


@dataclass
class _BucketState:
    remaining: int
    reset_at: float


class RateLimiter:
    """Tracks Discord per-bucket, global, and shared channel rate limits."""

    def __init__(
        self,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        jitter_seconds: float = 0.15,
    ) -> None:
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._jitter = jitter_seconds
        # Map (bot_name, route_key) -> Discord X-RateLimit-Bucket hash
        self._route_to_bucket: dict[tuple[str, str], str] = {}
        # Map (bot_name, bucket_key) -> _BucketState
        self._buckets: dict[tuple[str, str], _BucketState] = {}
        # Map bot_name -> epoch timestamp for global rate limit expiry
        self._bot_global_reset: dict[str, float] = {}
        # Map shared resource key (e.g. channel_id) -> reset timestamp
        self._shared_reset: dict[str, float] = {}

    def wait_before_request(
        self,
        bot_name: str,
        route_key: str,
        shared_key: str | None = None,
    ) -> None:
        """Sleep only if a known global, shared, or route bucket is exhausted."""
        now = self._monotonic()
        wait_until = self._bot_global_reset.get(bot_name, 0.0)

        if shared_key:
            wait_until = max(wait_until, self._shared_reset.get(shared_key, 0.0))

        bucket_id = self._route_to_bucket.get((bot_name, route_key), route_key)
        bucket = self._buckets.get((bot_name, bucket_id))
        if bucket and bucket.remaining <= 0:
            wait_until = max(wait_until, bucket.reset_at)

        delay = wait_until - now
        if delay > 0:
            self._sleep(delay + self._jitter)

    def update_from_headers(
        self,
        bot_name: str,
        route_key: str,
        headers: dict[str, str] | Any,
    ) -> None:
        """Record remaining quota and reset window from Discord response headers."""
        normalized = {str(k).lower(): str(v) for k, v in headers.items()}
        bucket_hash = normalized.get("x-ratelimit-bucket")
        bucket_key = bucket_hash or route_key
        if bucket_hash:
            self._route_to_bucket[(bot_name, route_key)] = bucket_hash

        remaining_raw = normalized.get("x-ratelimit-remaining")
        reset_after_raw = normalized.get("x-ratelimit-reset-after")
        if remaining_raw is None or reset_after_raw is None:
            return

        try:
            remaining = int(remaining_raw)
            reset_after = max(0.0, float(reset_after_raw))
        except ValueError:
            return

        self._buckets[(bot_name, bucket_key)] = _BucketState(
            remaining=remaining,
            reset_at=self._monotonic() + reset_after,
        )

    def record_429(
        self,
        bot_name: str,
        route_key: str,
        retry_after: float,
        scope: str | None,
        shared_key: str | None = None,
    ) -> float:
        """Update rate-limit windows on HTTP 429 and return sleep duration."""
        delay = max(0.1, retry_after) + self._jitter
        until = self._monotonic() + delay

        if scope == "global":
            self._bot_global_reset[bot_name] = max(self._bot_global_reset.get(bot_name, 0.0), until)
        elif scope == "shared" and shared_key:
            self._shared_reset[shared_key] = max(self._shared_reset.get(shared_key, 0.0), until)
        else:
            bucket_id = self._route_to_bucket.get((bot_name, route_key), route_key)
            self._buckets[(bot_name, bucket_id)] = _BucketState(remaining=0, reset_at=until)

        return delay


class DiscordBotClient:
    """REST-only Discord Bot client with bucket tracking and strict fail-fast rules."""

    def __init__(
        self,
        bot_name: str,
        token: str,
        *,
        rate_limiter: RateLimiter | None = None,
        session: requests.Session | None = None,
        timeout: float = 15.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not token.strip():
            raise ValueError(f"Bot token for '{bot_name}' must not be empty")
        self.bot_name = bot_name
        self._token = token.strip()
        self._limiter = rate_limiter or RateLimiter(sleep_fn=sleep_fn)
        self._session = session or requests.Session()
        self._timeout = timeout
        self._max_retries = max_retries
        self._sleep = sleep_fn
        self._me_cache: dict[str, Any] | None = None

    def __repr__(self) -> str:
        return f"DiscordBotClient(bot_name={self.bot_name!r})"

    def get_me(self) -> dict[str, Any]:
        """Fetch and cache this bot's Discord user profile (`GET /users/@me`)."""
        if self._me_cache is None:
            data = self._request("GET", "/users/@me", route_key="GET:/users/@me")
            if not isinstance(data, dict):
                raise DiscordAPIError(500, "Unexpected payload from /users/@me")
            self._me_cache = data
        return self._me_cache

    def get_application_info(self) -> dict[str, Any]:
        """Fetch application metadata including `id` and `verify_key` (`GET /oauth2/applications/@me`)."""
        data = self._request("GET", "/oauth2/applications/@me", route_key="GET:/oauth2/applications/@me")
        if not isinstance(data, dict):
            raise DiscordAPIError(500, "Unexpected payload from /oauth2/applications/@me")
        return data

    def fetch_messages(
        self,
        channel_id: str,
        *,
        limit: int = 20,
        after: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read recent messages in a channel (`GET /channels/{id}/messages`)."""
        params: dict[str, Any] = {"limit": max(1, min(limit, 100))}
        if after:
            params["after"] = after
        data = self._request(
            "GET",
            f"/channels/{channel_id}/messages",
            route_key=f"GET:/channels/{channel_id}/messages",
            shared_key=channel_id,
            params=params,
        )
        return data if isinstance(data, list) else []

    def send_message(
        self,
        channel_id: str,
        *,
        content: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
        reply_to_message_id: str | None = None,
        allowed_mentions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Post a message or native inline reply (`POST /channels/{id}/messages`)."""
        if content is None and not embeds:
            raise ValueError("Either content or embeds must be provided")

        payload: dict[str, Any] = {}
        if content is not None:
            payload["content"] = _clip_content(content)
        if embeds:
            payload["embeds"] = embeds
        if reply_to_message_id:
            payload["message_reference"] = {
                "message_id": str(reply_to_message_id),
                "fail_if_not_exists": False,
            }
        if allowed_mentions is not None:
            payload["allowed_mentions"] = allowed_mentions

        data = self._request(
            "POST",
            f"/channels/{channel_id}/messages",
            route_key=f"POST:/channels/{channel_id}/messages",
            shared_key=channel_id,
            json=payload,
        )
        if not isinstance(data, dict):
            raise DiscordAPIError(500, "Unexpected response payload when creating message")
        return data

    def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> None:
        """Add an emoji reaction to a message (`PUT .../reactions/{emoji}/@me`)."""
        encoded_emoji = quote(emoji, safe=":")
        self._request(
            "PUT",
            f"/channels/{channel_id}/messages/{message_id}/reactions/{encoded_emoji}/@me",
            route_key=f"PUT:/channels/{channel_id}/reactions",
            shared_key=channel_id,
        )

    def get_reaction_users(
        self,
        channel_id: str,
        message_id: str,
        emoji: str,
        *,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """List users who reacted with `emoji` (`GET .../reactions/{emoji}`)."""
        encoded_emoji = quote(emoji, safe=":")
        try:
            data = self._request(
                "GET",
                f"/channels/{channel_id}/messages/{message_id}/reactions/{encoded_emoji}",
                route_key=f"GET:/channels/{channel_id}/reactions",
                shared_key=channel_id,
                params={"limit": max(1, min(limit, 100))},
            )
            return data if isinstance(data, list) else []
        except DiscordNotFoundError:
            return []

    def edit_message(
        self,
        channel_id: str,
        message_id: str,
        *,
        content: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Edit an existing bot message (`PATCH /channels/{id}/messages/{msg_id}`)."""
        if content is None and embeds is None:
            raise ValueError("Either content or embeds must be provided")
        payload: dict[str, Any] = {}
        if content is not None:
            payload["content"] = _clip_content(content)
        if embeds is not None:
            payload["embeds"] = embeds

        try:
            data = self._request(
                "PATCH",
                f"/channels/{channel_id}/messages/{message_id}",
                route_key=f"PATCH:/channels/{channel_id}/messages",
                shared_key=channel_id,
                json=payload,
            )
            return data if isinstance(data, dict) else None
        except DiscordNotFoundError:
            return None

    def delete_message(self, channel_id: str, message_id: str) -> bool:
        """Delete a bot-authored message (`DELETE /channels/{id}/messages/{msg_id}`)."""
        try:
            self._request(
                "DELETE",
                f"/channels/{channel_id}/messages/{message_id}",
                route_key=f"DELETE:/channels/{channel_id}/messages",
                shared_key=channel_id,
            )
            return True
        except DiscordNotFoundError:
            return False

    def register_slash_commands(
        self,
        application_id: str,
        commands: list[dict[str, Any]],
        *,
        guild_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Bulk overwrite global or guild slash commands (`PUT /applications/{id}/commands`)."""
        path = (
            f"/applications/{application_id}/guilds/{guild_id}/commands"
            if guild_id
            else f"/applications/{application_id}/commands"
        )
        data = self._request(
            "PUT",
            path,
            route_key=f"PUT:{path}",
            json=commands,
        )
        return data if isinstance(data, list) else []

    def edit_interaction_response(
        self,
        application_id: str,
        interaction_token: str,
        *,
        content: str,
    ) -> dict[str, Any]:
        """Edit the deferred `@original` Discord interaction response via webhook."""
        url = f"{DISCORD_API_BASE}/webhooks/{application_id}/{interaction_token}/messages/@original"
        resp = self._session.patch(
            url,
            json={"content": _clip_content(content)},
            timeout=self._timeout,
        )
        if resp.status_code >= 400:
            code, msg, _ = _parse_error_body(resp)
            raise DiscordAPIError(resp.status_code, msg, code=code)
        return resp.json() if resp.text else {}

    def send_interaction_followup(
        self,
        application_id: str,
        interaction_token: str,
        *,
        content: str,
    ) -> dict[str, Any]:
        """Send an additional chunk for an active Discord interaction token."""
        url = f"{DISCORD_API_BASE}/webhooks/{application_id}/{interaction_token}"
        resp = self._session.post(
            url,
            json={"content": _clip_content(content)},
            timeout=self._timeout,
        )
        if resp.status_code >= 400:
            code, msg, _ = _parse_error_body(resp)
            raise DiscordAPIError(resp.status_code, msg, code=code)
        return resp.json() if resp.text else {}

    def _request(
        self,
        method: str,
        path: str,
        *,
        route_key: str,
        shared_key: str | None = None,
        **kwargs: Any,
    ) -> Any:
        url = f"{DISCORD_API_BASE}{path}"
        headers = {
            "Authorization": f"Bot {self._token}",
            "User-Agent": "DiscordBot (https://github.com/personal-radar, 1.0)",
        }

        for attempt in range(self._max_retries + 1):
            self._limiter.wait_before_request(self.bot_name, route_key, shared_key=shared_key)
            resp = self._session.request(method, url, headers=headers, timeout=self._timeout, **kwargs)
            self._limiter.update_from_headers(self.bot_name, route_key, resp.headers)

            if resp.status_code in (200, 201):
                return resp.json()
            if resp.status_code == 204:
                return None

            code, msg, retry_after = _parse_error_body(resp)

            # Fail fast on auth/permission errors to protect Cloudflare invalid-request budget.
            if resp.status_code in (401, 403):
                raise DiscordAuthOrPermissionError(resp.status_code, msg, code=code)
            if resp.status_code == 404:
                raise DiscordNotFoundError(resp.status_code, msg, code=code)

            if resp.status_code == 429:
                scope = _get_header_ci(resp.headers, "x-ratelimit-scope")
                header_retry = _get_header_ci(resp.headers, "retry-after")
                parsed_retry = retry_after if retry_after is not None else _safe_float(header_retry, 1.0)
                delay = self._limiter.record_429(
                    self.bot_name,
                    route_key,
                    parsed_retry,
                    scope,
                    shared_key=shared_key,
                )
                if attempt >= self._max_retries:
                    raise DiscordRateLimitError(resp.status_code, msg, code=code)
                self._sleep(delay)
                continue

            if 500 <= resp.status_code < 600 and attempt < self._max_retries:
                self._sleep(min(4.0, float(2**attempt)))
                continue

            raise DiscordAPIError(resp.status_code, msg, code=code)

        raise DiscordRateLimitError(429, "Exceeded maximum retries")


def _clip_content(content: str) -> str:
    if len(content) <= DISCORD_MAX_CONTENT_LEN:
        return content
    return content[: DISCORD_MAX_CONTENT_LEN - 3] + "..."


def _get_header_ci(headers: dict[str, str] | Any, target: str) -> str | None:
    target_l = target.lower()
    for k, v in headers.items():
        if str(k).lower() == target_l:
            return str(v)
    return None


def _safe_float(raw: str | None, default: float) -> float:
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_error_body(resp: requests.Response) -> tuple[int | None, str, float | None]:
    try:
        data = resp.json()
    except ValueError:
        return None, resp.text.strip() or resp.reason or "Unknown error", None

    if not isinstance(data, dict):
        return None, str(data), None

    raw_code = data.get("code")
    code = int(raw_code) if isinstance(raw_code, int) else None
    msg = str(data.get("message") or resp.reason or "Unknown error")
    retry = data.get("retry_after")
    retry_after = float(retry) if isinstance(retry, (int, float)) else None
    return code, msg, retry_after
