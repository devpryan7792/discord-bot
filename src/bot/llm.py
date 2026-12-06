"""Tiny local GGUF LLM integration with anti-slop guardrails and graceful fallback."""

from __future__ import annotations

import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Protocol

import requests
import yaml
from pydantic import BaseModel, Field

from bot.lounge_engine import (
    DialogueGenerator,
    RuleTemplateDialogueGenerator,
    TimePhase,
    TurnAction,
)
from bot.personas import PersonaRule, RelationshipRule
from bot.radar.formatter import HeuristicRadarSummarizer
from bot.radar.models import RadarItem
from bot.state import ChatMessage

logger = logging.getLogger(__name__)

_SLOP_PHRASES = (
    "as an ai",
    "language model",
    "i'm an ai",
    "i am an ai",
    "certainly!",
    "sure thing!",
    "here's a",
    "here is a",
    "let me know if",
    "happy to help",
    "feel free to",
)
_BULLET_OR_HEADING_RE = re.compile(r"(^|\n)\s*([-*•]|\d+\.|#)\s+")
_SPEAKER_PREFIX_RE = re.compile(r"^[a-z0-9_.-]{2,20}:\s+", re.IGNORECASE)


class LlmConfig(BaseModel):
    """Configuration for the local quantized GGUF model."""

    enabled: bool = True
    repo_id: str = "Qwen/Qwen2.5-3B-Instruct-GGUF"
    filename: str = "qwen2.5-3b-instruct-q4_k_m.gguf"
    download_url: str = (
        "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"
    )
    model_dir: str = "models/gguf"
    n_ctx: int = Field(default=2048, ge=512, le=8192)
    n_threads: int = Field(default=4, ge=1, le=32)
    max_tokens_summary: int = Field(default=110, ge=32, le=300)
    max_tokens_lounge: int = Field(default=90, ge=24, le=200)
    temperature_summary: float = Field(default=0.25, ge=0.0, le=1.5)
    temperature_lounge: float = Field(default=0.80, ge=0.0, le=1.5)


def load_llm_config(path: str | Path = "config/llm.yaml") -> LlmConfig:
    """Load and validate config/llm.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return LlmConfig.model_validate(raw)


class ChatBackend(Protocol):
    """Minimal chat completion interface implemented by LlamaCppBackend and mocks."""

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Generate a single assistant message string."""


def ensure_model_file(
    cfg: LlmConfig,
    *,
    session: requests.Session | None = None,
) -> Path:
    """Return local GGUF model path, streaming download atomically if not cached."""
    target = Path(cfg.model_dir) / cfg.filename
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".gguf.tmp")
    sess = session or requests.Session()
    logger.info("Downloading local GGUF model %s -> %s", cfg.filename, target)

    with sess.get(cfg.download_url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    os.replace(tmp_path, target)
    return target


class LlamaCppBackend:
    """Lazy-loading llama-cpp-python wrapper optimized for 4 CPU threads / 16 GB RAM."""

    def __init__(self, cfg: LlmConfig) -> None:
        self.cfg = cfg
        self._llm: Any = None

    def _get_client(self) -> Any:
        if self._llm is None:
            from llama_cpp import Llama  # type: ignore[import-not-found]

            model_path = ensure_model_file(self.cfg)
            threads = min(self.cfg.n_threads, os.cpu_count() or self.cfg.n_threads)
            self._llm = Llama(
                model_path=str(model_path),
                n_ctx=self.cfg.n_ctx,
                n_threads=threads,
                verbose=False,
            )
        return self._llm

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        llm = self._get_client()
        out = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
        )
        choices = out.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content") or "").strip()


def try_create_llm_backend(cfg: LlmConfig) -> ChatBackend | None:
    """Create LlamaCppBackend if enabled and llama_cpp is installed; else return None."""
    if not cfg.enabled:
        return None
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        logger.info("llama-cpp-python not installed; using deterministic templates/heuristics.")
        return None
    return LlamaCppBackend(cfg)


def validate_and_clean_lounge_line(
    raw_text: str,
    *,
    speaker_display_name: str,
    recent_contents: list[str],
    max_len: int = 280,
) -> str | None:
    """Enforce short casual Discord phrasing and reject AI slop, lists, or repeats."""
    text = " ".join(raw_text.strip().splitlines()).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()

    # Strip echoed speaker prefix like "Rohan: ..." or "Zoe: ..."
    match = _SPEAKER_PREFIX_RE.match(text)
    if match and match.group(0).rstrip(": ").lower() == speaker_display_name.lower():
        text = text[match.end() :].strip()

    if len(text) < 4 or len(text) > max_len:
        return None

    lowered = text.lower()
    if any(phrase in lowered for phrase in _SLOP_PHRASES):
        return None
    if _BULLET_OR_HEADING_RE.search(raw_text):
        return None

    normalized = _normalize_for_dup(text)
    recent_norm = {_normalize_for_dup(prev) for prev in recent_contents[-8:]}
    if normalized in recent_norm:
        return None

    return text


class LlmRadarSummarizer:
    """Summarizes radar drops via local GGUF LLM with heuristic fallback."""

    def __init__(self, backend: ChatBackend, cfg: LlmConfig) -> None:
        self._backend = backend
        self._cfg = cfg
        self._fallback = HeuristicRadarSummarizer()

    def summarize_item(self, item: RadarItem) -> str:
        system_prompt = (
            "You write ultra-concise AI & tech newsletter blurbs for a Discord board. "
            "Write 2 tight plain sentences grounded strictly in the provided snippet: "
            "(1) what dropped or changed, (2) why builders care or key caveat/reaction. "
            "Never invent details missing from the snippet. No bullet points, no markdown headings, max 280 characters."
        )
        user_prompt = (
            f"Title: {item.title}\n"
            f"Source: {item.source_name}\n"
            f"Snippet: {item.summary[:1200]}"
        )
        try:
            out = self._backend.chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=self._cfg.max_tokens_summary,
                temperature=self._cfg.temperature_summary,
            ).strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM summary failed for '%s': %s", item.title, exc)
            return self._fallback.summarize_item(item)

        cleaned = " ".join(out.splitlines()).strip()
        lowered = cleaned.lower()
        if (
            len(cleaned) < 12
            or len(cleaned) > 320
            or any(p in lowered for p in _SLOP_PHRASES)
        ):
            return self._fallback.summarize_item(item)
        return cleaned


class LlmDialogueGenerator:
    """Generates relationship-aware #lounge persona turns via local GGUF LLM."""

    def __init__(
        self,
        backend: ChatBackend,
        cfg: LlmConfig,
        *,
        fallback: DialogueGenerator | None = None,
    ) -> None:
        self._backend = backend
        self._cfg = cfg
        self._fallback = fallback or RuleTemplateDialogueGenerator()

    def generate_line(
        self,
        *,
        action: TurnAction,
        persona: PersonaRule,
        relationship: RelationshipRule | None,
        recent_history: list[ChatMessage],
        time_phase: TimePhase,
        radar_topic: str | None,
        rng: random.Random,
    ) -> str:
        system_prompt = (
            f"You roleplay '{persona.display_name}' in a small casual Discord chat.\n"
            f"Personality: {persona.style_hint.strip()}\n"
            "Rules:\n"
            "- Write ONLY 1 or 2 short Discord-style sentences (under 220 characters).\n"
            "- No bullet lists, no hashtags, no quotation marks, no name prefix.\n"
            "- Sound like a normal human friend/coworker on Discord, never an AI assistant."
        )

        history_lines = [
            f"{m.speaker.capitalize()}: {m.content}" for m in recent_history[-5:]
        ]
        history_block = "\n".join(history_lines) if history_lines else "(chat is quiet)"

        task_parts = [f"Time of day: {time_phase.replace('_', ' ')}."]
        if action.mode == "radar_drop" and radar_topic:
            task_parts.append(
                f"Casually mention this new thing '{radar_topic}' in 1 short line and ask Rohan what he thinks."
            )
        elif action.mode == "scatter_offtopic":
            task_parts.append(
                "Everyone has been talking tech too long. Steer the vibe off-topic to food, sleep, coffee, or normal life."
            )
        elif action.target_bot and relationship is not None:
            task_parts.append(
                f"You are replying directly to {action.target_bot.capitalize()} (tone={action.tone}). "
                f"Relationship rule: {relationship.instruction.strip()}"
            )
        elif not action.is_tech:
            task_parts.append("Keep the vibe casual and non-technical (no coding/AI jargon).")
        else:
            task_parts.append("Start a short, natural message fitting your personality and the time of day.")

        user_prompt = (
            f"Recent chat:\n{history_block}\n\n"
            f"Your move:\n{' '.join(task_parts)}"
        )
        recent_texts = [m.content for m in recent_history]

        for attempt in range(2):
            temp = min(1.0, self._cfg.temperature_lounge + 0.1 * attempt)
            try:
                raw = self._backend.chat(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=self._cfg.max_tokens_lounge,
                    temperature=temp,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM lounge call failed for %s: %s", action.speaker, exc)
                break

            cleaned = validate_and_clean_lounge_line(
                raw,
                speaker_display_name=persona.display_name,
                recent_contents=recent_texts,
            )
            if cleaned is not None:
                return cleaned

        return self._fallback.generate_line(
            action=action,
            persona=persona,
            relationship=relationship,
            recent_history=recent_history,
            time_phase=time_phase,
            radar_topic=radar_topic,
            rng=rng,
        )


def _normalize_for_dup(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())
