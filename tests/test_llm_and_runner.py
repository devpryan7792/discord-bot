"""Unit tests for Phase 4 LLM integration/anti-slop guards and Phase 5 unified runner."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from bot.llm import (
    FallbackChainChatBackend,
    GeminiChatBackend,
    GroqChatBackend,
    LlmConfig,
    LlmDialogueGenerator,
    LlmRadarSummarizer,
    OpenRouterChatBackend,
    try_create_news_backend,
    validate_and_clean_lounge_line,
)
from bot.lounge_engine import TurnAction
from bot.personas import load_personas_config
from bot.radar.models import RadarItem
from bot.run_all import run_all
from bot.state import ChatMessage, LatestRadarHook


class StubChatBackend:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if not self._outputs:
            return ""
        return self._outputs.pop(0)


def test_validate_and_clean_lounge_line_rejects_slop_lists_and_repeats() -> None:
    recent = ["already said this line"]

    assert validate_and_clean_lounge_line(
        "As an AI language model, I cannot do that.",
        speaker_display_name="Rohan",
        recent_contents=recent,
    ) is None

    assert validate_and_clean_lounge_line(
        "- bullet one\n- bullet two",
        speaker_display_name="Devon",
        recent_contents=recent,
    ) is None

    assert validate_and_clean_lounge_line(
        "Already said this line!",
        speaker_display_name="Zoe",
        recent_contents=recent,
    ) is None

    # Strips echoed speaker prefix and surrounding quotes cleanly
    cleaned = validate_and_clean_lounge_line(
        '"Rohan: wait until compliance sees that PR"',
        speaker_display_name="Rohan",
        recent_contents=recent,
    )
    assert cleaned == "wait until compliance sees that PR"


def test_llm_dialogue_generator_retries_on_slop_then_accepts_clean_line() -> None:
    rules = load_personas_config("config/personas.yaml")
    zoe = rules.personas["zoe"]
    rel = zoe.attitude_toward["rohan"]
    backend = StubChatBackend(
        [
            "Certainly! Here's a response for you: that sounds great!",
            "bro nobody in here is running enterprise k8s pls 😭",
        ]
    )
    gen = LlmDialogueGenerator(backend, LlmConfig())
    action = TurnAction(
        kind="reply",
        speaker="zoe",
        target_bot="rohan",
        target_message_id="m-1",
        mode="banter_reply",
        tone=rel.tone,
    )

    line = gen.generate_line(
        action=action,
        persona=zoe,
        relationship=rel,
        recent_history=[ChatMessage(message_id="m-1", speaker="rohan", content="compliance check", timestamp="t")],
        time_phase="afternoon",
        radar_topic=None,
        rng=random.Random(1),
    )

    assert line == "bro nobody in here is running enterprise k8s pls 😭"
    assert len(backend.calls) == 2
    assert "annoyed or eye-rolly" in backend.calls[0]["user_prompt"]


def test_llm_dialogue_generator_falls_back_when_all_attempts_are_slop() -> None:
    rules = load_personas_config("config/personas.yaml")
    zoe = rules.personas["zoe"]
    rel = zoe.attitude_toward["rohan"]
    backend = StubChatBackend(["As an AI, nope", "As an AI, still nope"])
    gen = LlmDialogueGenerator(backend, LlmConfig())
    action = TurnAction(
        kind="reply",
        speaker="zoe",
        target_bot="rohan",
        target_message_id="m-1",
        mode="banter_reply",
        tone=rel.tone,
    )

    line = gen.generate_line(
        action=action,
        persona=zoe,
        relationship=rel,
        recent_history=[],
        time_phase="afternoon",
        radar_topic=None,
        rng=random.Random(2),
    )
    assert line  # Fell back to deterministic template
    assert "as an ai" not in line.lower()


def test_llm_radar_summarizer_falls_back_on_error() -> None:
    class BrokenBackend:
        def chat(self, **kwargs: Any) -> str:
            raise RuntimeError("boom")

    summarizer = LlmRadarSummarizer(BrokenBackend(), LlmConfig())
    item = RadarItem(
        item_id="hn:1",
        canonical_url="https://example.com/a",
        url="https://example.com/a",
        title="Fast Local RAG",
        summary="Runs local hybrid search in SQLite. Zero cloud dependencies.",
        source_name="HN",
        channel="ai_news",
    )
    assert "Runs local hybrid search in SQLite." in summarizer.summarize_item(item)


def test_run_all_dry_run_skip_radar_does_not_write_state(tmp_path: Path) -> None:
    radar_state = tmp_path / "radar_state.json"
    chat_state = tmp_path / "chat_state.json"

    exit_code = run_all(
        dry_run=True,
        skip_radar=True,
        skip_lounge=False,
        no_llm=True,
        radar_state_path=str(radar_state),
        chat_state_path=str(chat_state),
        seed=42,
    )

    assert exit_code == 0
    assert not radar_state.exists()
    assert not chat_state.exists()


def test_llm_radar_summarizer_rejects_slop_and_strips_title_echo() -> None:
    item = RadarItem(
        item_id="hn:2",
        canonical_url="https://example.com/qwen4",
        url="https://example.com/qwen4",
        title="Fast Local RAG",
        summary="Runs local hybrid search in SQLite. Zero cloud dependencies.",
        source_name="HN",
        channel="ai_news",
    )

    slop_backend = StubChatBackend(["Qwen 4 drops. Builders rejoice, apps run faster."])
    slop_out = LlmRadarSummarizer(slop_backend, LlmConfig()).summarize_item(item)
    assert "builders rejoice" not in slop_out.lower()
    assert "Runs local hybrid search in SQLite." in slop_out

    echo_backend = StubChatBackend(["Fast Local RAG — Keeps hybrid vector search inside one local SQLite file."])
    echo_out = LlmRadarSummarizer(echo_backend, LlmConfig()).summarize_item(item)
    assert echo_out == "Keeps hybrid vector search inside one local SQLite file."


def test_openrouter_gemini_groq_backends_and_failover_chain(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._payload

    class FakeSession:
        def post(self, url: str, **kwargs: Any) -> FakeResp:
            captured.append({"url": url, **kwargs})
            if "openrouter.ai" in url:
                return FakeResp(
                    {"choices": [{"message": {"content": "Plain OpenRouter summary."}}]}
                )
            if "generativelanguage.googleapis.com" in url:
                return FakeResp(
                    {"candidates": [{"content": {"parts": [{"text": "Plain Gemini summary."}]}}]}
                )
            return FakeResp(
                {"choices": [{"message": {"content": "Plain Groq summary."}}]}
            )

    sess = FakeSession()
    openrouter = OpenRouterChatBackend("or-secret", session=sess)  # type: ignore[arg-type]
    assert (
        openrouter.chat(
            system_prompt="Be clear.",
            user_prompt="Summarize X.",
            max_tokens=100,
            temperature=0.2,
        )
        == "Plain OpenRouter summary."
    )
    assert captured[0]["headers"]["Authorization"] == "Bearer or-secret"

    gemini = GeminiChatBackend("gem-secret", session=sess)  # type: ignore[arg-type]
    assert (
        gemini.chat(
            system_prompt="Be clear.",
            user_prompt="Summarize X.",
            max_tokens=100,
            temperature=0.2,
        )
        == "Plain Gemini summary."
    )
    assert captured[1]["headers"]["x-goog-api-key"] == "gem-secret"
    assert "params" not in captured[1]
    assert "system_instruction" in captured[1]["json"]

    groq = GroqChatBackend("groq-secret", session=sess)  # type: ignore[arg-type]
    assert (
        groq.chat(
            system_prompt="Be clear.",
            user_prompt="Summarize X.",
            max_tokens=100,
            temperature=0.2,
        )
        == "Plain Groq summary."
    )
    assert captured[2]["headers"]["Authorization"] == "Bearer groq-secret"

    # Failover chain: broken OpenRouter automatically fails over to Gemini cleanly
    class FailingOpenRouter:
        backend_name = "openrouter/broken"

        def chat(self, **kwargs: Any) -> str:
            raise RuntimeError("429 Too Many Requests")

    chain = FallbackChainChatBackend([FailingOpenRouter(), gemini], max_calls=4)
    assert (
        chain.chat(
            system_prompt="Be clear.",
            user_prompt="Fallback check.",
            max_tokens=100,
            temperature=0.2,
        )
        == "Plain Gemini summary."
    )
    assert chain.calls_made == 1
    assert chain.attempts_made == 2

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-1")
    monkeypatch.setenv("GEMINI_API_KEY", "g-1")
    monkeypatch.setenv("GROQ_API_KEY", "q-1")
    built = try_create_news_backend(LlmConfig(enabled=False), max_calls=8)
    assert isinstance(built, FallbackChainChatBackend)
    assert "openrouter/" in built.backend_name
    assert "gemini/" in built.backend_name

    monkeypatch.delenv("OPENROUTER_API_KEY")
    built_gem = try_create_news_backend(LlmConfig(enabled=False))
    assert isinstance(built_gem, FallbackChainChatBackend)
    assert built_gem.backend_name.startswith("gemini/")

    monkeypatch.delenv("GEMINI_API_KEY")
    built_groq = try_create_news_backend(LlmConfig(enabled=False))
    assert isinstance(built_groq, FallbackChainChatBackend)
    assert built_groq.backend_name.startswith("groq/")

    monkeypatch.delenv("GROQ_API_KEY")
    assert try_create_news_backend(LlmConfig(enabled=False), allow_local_fallback=False) is None


def test_latest_radar_hook_roundtrip_and_clear(tmp_path: Path) -> None:
    hook_file = tmp_path / "latest_hook.json"
    assert LatestRadarHook.load(hook_file) is None

    hook = LatestRadarHook(topic="codebase-memory-mcp", created_at="2026-12-06T09:11:00+05:30")
    hook.save(hook_file)
    loaded = LatestRadarHook.load(hook_file)
    assert loaded == hook

    LatestRadarHook.clear(hook_file)
    assert LatestRadarHook.load(hook_file) is None

