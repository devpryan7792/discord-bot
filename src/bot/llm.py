"""LLM backends (OpenRouter primary + Gemini/Groq fallback + local GGUF for #lounge)."""

from __future__ import annotations

import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Protocol, Sequence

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
from bot.radar.formatter import HeuristicRadarSummarizer, clip_to_clean_sentences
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
_RADAR_SLOP_PHRASES = _SLOP_PHRASES + (
    "builders rejoice",
    "rejoice",
    "key caveat",
    "builders get",
    "builders wary",
    "dropped to v",
    "game changer",
    "revolutionize",
    "delve into",
    "in conclusion",
)
_BULLET_OR_HEADING_RE = re.compile(r"(^|\n)\s*([-*•]|\d+\.|#)\s+")
_SPEAKER_PREFIX_RE = re.compile(r"^[a-z0-9_.-]{2,20}:\s+", re.IGNORECASE)
_BANNED_REPLY_PREFIX_RE = re.compile(
    r"^(?:(?:good\s+)?morning\b|(?:good\s+)?even(?:s|ing)\s+folks\b|night\s+owl\s+(?:here|indeed)\b|hey\s+all\b|i\s+(?:gotta|have\s+to)\s+agree\b|agree\s+with\s+you\b)",
    re.IGNORECASE,
)
_CLICHE_LOOP_PHRASES = (
    "go-to comfort food",
    "go-to comfort snack",
    "what's your go-to",
    "whats your go-to",
    "comfort food first thing",
)
_ECHO_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "you",
        "that",
        "this",
        "with",
        "for",
        "your",
        "just",
        "like",
        "about",
        "what",
        "have",
        "are",
        "not",
        "but",
        "all",
        "get",
        "got",
        "how",
        "too",
        "out",
        "really",
        "gonna",
        "actually",
        "honestly",
        "mean",
        "some",
        "here",
        "there",
        "when",
        "they",
        "them",
        "from",
        "into",
        "still",
        "always",
        "never",
        "pretty",
        "thing",
    }
)
_OPENER_SEEDS: dict[str, list[str]] = {
    "zoe": [
        "ask if anyone actually finishes side projects or just tweaks editor/config settings for hours",
        "rant casually about a lecture or tutorial overcomplicating a tiny concept",
        "bring up GPU/VRAM prices vs trying to squeeze bigger models onto normal hardware",
        "mention queueing one game instead of finishing an assignment/code cleanup",
        "ask a blunt beginner question about whether Docker/Kubernetes is overkill for tiny apps",
        "laugh about having 40+ tabs open while chasing one weird async/CSS bug",
    ],
    "rohan": [
        "mention someone wanting to jam an AI wrapper onto a simple cron job by Friday",
        "complain dryly about a test that passes locally and blows up only in staging",
        "wonder why green dashboards on a quiet afternoon feel more suspicious than red alerts",
        "mention meeting bloat eating the only deep-work window of the day",
        "ask a practical question about laptop SSD/battery upgrades vs overpriced new hardware",
    ],
    "devon": [
        "share a crisp win from ripping out heavyweight dependencies for one clean local script",
        "drop a wry comment about simple desktop utilities eating 2GB RAM just to draw text",
        "mention testing a lightweight terminal tool, Linux tweak, or offline utility",
        "wonder why every tiny app demands an account and cloud sync now",
        "mention getting nerd-sniped tweaking shell scripts or keyboard bindings too late",
    ],
    "nora": [
        "bring up a new wave of tiny fast local models trying to replace cloud API calls",
        "note an interesting split in dev releases between lean local tools and bloated agents",
        "ask casually whether anyone actually switches browsers or editors when a shiny one trends",
    ],
    "sam": [
        "mention stepping outside without a phone and noticing how fried everyone's attention span is",
        "ask what game, album, or low-effort show people are using to decompress this week",
        "bring up chaotic sleep schedules vs actually turning off monitors before midnight",
        "joke about resetting a messy desk taking 5 minutes after ignoring it all week",
    ],
}
_SCATTER_SEEDS: list[str] = [
    "step away from screens/terminals and ask if people actually went outside or slept properly",
    "tease everyone for turning chill chat into a Monday tech standup and mention a game/music/show tangent",
    "pivot cleanly to late-night errands, chaotic sleep habits, weather, or touching grass",
    "bring up a non-tech everyday observation (tea/coffee jitter, crowded commute, gym soreness, cooking dinner)",
]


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


def _post_openai_chat(
    *,
    session: requests.Session,
    endpoint: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    extra_headers: dict[str, str] | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> str:
    """Shared OpenAI-compatible chat completion helper for OpenRouter and Groq."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    base_payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    payload = {**base_payload, **extra_payload} if extra_payload else base_payload

    resp = session.post(
        endpoint,
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    if extra_payload and getattr(resp, "status_code", 200) == 400:
        resp = session.post(
            endpoint,
            headers=headers,
            json=base_payload,
            timeout=timeout,
        )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


_KEY_QUERY_RE = re.compile(r"([?&]key=)[^&\s]+", re.IGNORECASE)


def _redact_secrets(text: str) -> str:
    return _KEY_QUERY_RE.sub(r"\1***", text)


class OpenRouterChatBackend:
    """Primary free-tier OpenRouter backend (`nvidia/nemotron-3.5-lightning:free` or configured model)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        session: requests.Session | None = None,
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")
        self.backend_name = f"openrouter/{self.model}"
        self._session = session or requests.Session()
        self._timeout = timeout

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        return _post_openai_chat(
            session=self._session,
            endpoint="https://openrouter.ai/api/v1/chat/completions",
            api_key=self.api_key,
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self._timeout,
            extra_headers={
                "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "https://github.com/devpryan7792/discord-bot"),
                "X-Title": "Nora AI & Tech Daily",
            },
            extra_payload={"reasoning": {"effort": "none"}},
        )


class GeminiChatBackend:
    """Google Gemini REST fallback/primary backend for #ai-news synthesis."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        session: requests.Session | None = None,
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.backend_name = f"gemini/{self.model}"
        self._session = session or requests.Session()
        self._timeout = timeout

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        resp = self._session.post(
            url,
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        return " ".join(str(p.get("text") or "").strip() for p in parts if p.get("text")).strip()


class GroqChatBackend:
    """Optional free-tier Groq backend for crisp #ai-news writing."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        session: requests.Session | None = None,
        timeout: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.backend_name = f"groq/{self.model}"
        self._session = session or requests.Session()
        self._timeout = timeout

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        return _post_openai_chat(
            session=self._session,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            api_key=self.api_key,
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self._timeout,
        )


class FallbackChainChatBackend:
    """Executes API chat calls across ordered providers with failover and call budgeting."""

    def __init__(
        self,
        backends: Sequence[ChatBackend],
        *,
        max_calls: int = 8,
    ) -> None:
        if not backends:
            raise ValueError("FallbackChainChatBackend requires at least one backend")
        self._backends = list(backends)
        self.max_calls = max_calls
        self.calls_made = 0
        self.attempts_made = 0
        self.backend_name = " -> ".join(
            getattr(b, "backend_name", type(b).__name__) for b in self._backends
        )

    @property
    def calls_remaining(self) -> int:
        return max(0, self.max_calls - self.calls_made)

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        if self.calls_made >= self.max_calls:
            raise RuntimeError(f"API call budget reached ({self.calls_made}/{self.max_calls})")

        self.calls_made += 1
        last_exc: Exception | None = None
        for idx, backend in enumerate(self._backends):
            name = getattr(backend, "backend_name", type(backend).__name__)
            try:
                self.attempts_made += 1
                out = backend.chat(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                ).strip()
                if out:
                    return out
                raise ValueError(f"{name} returned empty completion")
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if idx + 1 < len(self._backends):
                    next_name = getattr(self._backends[idx + 1], "backend_name", "next")
                    logger.warning(
                        "LLM provider '%s' failed (%s); failing over to '%s'.",
                        name,
                        _redact_secrets(str(exc)),
                        next_name,
                    )
        assert last_exc is not None
        raise last_exc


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


def is_api_chat_backend(backend: ChatBackend | None) -> bool:
    """Return True if backend is an API model (OpenRouter/Gemini/Groq/Chain) rather than local GGUF."""
    return isinstance(
        backend,
        (OpenRouterChatBackend, GeminiChatBackend, GroqChatBackend, FallbackChainChatBackend),
    )


def try_create_news_backend(
    cfg: LlmConfig,
    *,
    allow_local_fallback: bool = True,
    max_calls: int = 8,
) -> ChatBackend | None:
    """Build OpenRouter -> Gemini -> Groq failover chain, optionally falling back to local GGUF."""
    chain: list[ChatBackend] = []
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        pinned_model = os.getenv("OPENROUTER_MODEL", "").strip()
        if pinned_model:
            chain.append(OpenRouterChatBackend(openrouter_key, model=pinned_model))
        else:
            chain.append(OpenRouterChatBackend(openrouter_key, model="nvidia/nemotron-3.5-lightning:free"))
            chain.append(OpenRouterChatBackend(openrouter_key, model="nvidia/nemotron-3-ultra-550b-a55b:free"))

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        chain.append(GeminiChatBackend(gemini_key))

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        chain.append(GroqChatBackend(groq_key))

    if chain:
        wrapped = FallbackChainChatBackend(chain, max_calls=max_calls)
        logger.info("Using API news backend chain: %s (budget=%d)", wrapped.backend_name, max_calls)
        return wrapped

    if allow_local_fallback:
        return try_create_llm_backend(cfg)
    return None


def _content_tokens(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in _ECHO_STOPWORDS
    ]


def _is_parrot_echo(candidate: str, target_text: str) -> bool:
    cand_tokens = _content_tokens(candidate)
    targ_tokens = _content_tokens(target_text)
    if len(cand_tokens) < 3 or len(targ_tokens) < 3:
        return False
    cand_set = set(cand_tokens)
    targ_set = set(targ_tokens)
    overlap_ratio = len(cand_set & targ_set) / min(len(cand_set), len(targ_set))
    if overlap_ratio >= 0.50:
        return True
    cand_bigrams = set(zip(cand_tokens, cand_tokens[1:]))
    targ_bigrams = set(zip(targ_tokens, targ_tokens[1:]))
    return len(cand_bigrams & targ_bigrams) >= 2


def validate_and_clean_lounge_line(
    raw_text: str,
    *,
    speaker_display_name: str,
    recent_contents: list[str],
    reply_to_text: str | None = None,
    is_reply: bool = False,
    max_len: int = 260,
) -> str | None:
    """Enforce crisp casual Discord phrasing and reject AI slop, greeting loops, echoes, or repeats."""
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
    if any(phrase in lowered for phrase in _CLICHE_LOOP_PHRASES):
        return None
    if _BULLET_OR_HEADING_RE.search(raw_text):
        return None
    if is_reply and _BANNED_REPLY_PREFIX_RE.match(text):
        return None
    if reply_to_text and _is_parrot_echo(text, reply_to_text):
        return None

    normalized = _normalize_for_dup(text)
    recent_norm = {_normalize_for_dup(prev) for prev in recent_contents[-10:]}
    if normalized in recent_norm:
        return None

    return text


class LlmRadarSummarizer:
    """Summarizes radar drops in plain casual English with anti-slop & heuristic fallback."""

    def __init__(self, backend: ChatBackend, cfg: LlmConfig) -> None:
        self._backend = backend
        self._cfg = cfg
        self._fallback = HeuristicRadarSummarizer()

    def summarize_item(self, item: RadarItem) -> str:
        system_prompt = (
            "You are Nora, a friendly, sharp tech friend summarizing one AI or dev story for Discord in plain English "
            "(casual 13-minute AI news video vibe, zero corporate hype or jargon).\n"
            "Rules:\n"
            "- Write 1 or 2 short sentences (max 280 chars total).\n"
            "- Explain WHAT it actually does or what changed, plus WHY it's cool or useful in simple everyday words.\n"
            "- Stick strictly to facts in the provided context. Never invent details.\n"
            "- Never say 'builders rejoice', 'key caveat', 'game changer', 'here is', bullet points, or hashtags.\n\n"
            "Examples of good tone:\n"
            "- Someone wired up local Qwen 2.5 to control Blender via MCP, so you can build 3D scenes just by chatting with it.\n"
            "- Google open-sourced a tiny speech model that runs offline on phones and cuts latency in half compared to last gen.\n"
            "- A new Rust linter replaces five JS config tools with one binary and checks whole monorepos in under a second."
        )
        user_prompt = (
            f"Title: {item.title}\n"
            f"Source: {item.source_name}\n"
            f"Context: {item.summary[:1400]}\n\n"
            "Write the 1-2 sentence plain-English explanation:"
        )
        try:
            out = self._backend.chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max(self._cfg.max_tokens_summary, 120),
                temperature=self._cfg.temperature_summary,
            ).strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM summary failed for '%s': %s", item.title, exc)
            return self._fallback.summarize_item(item)

        cleaned = " ".join(out.splitlines()).strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip()

        # Strip accidental echoed title prefix (e.g. "MyRepo - What it does...")
        title_low = item.title.strip().lower()
        if title_low and cleaned.lower().startswith(title_low):
            remainder = cleaned[len(item.title.strip()) :].lstrip(" :-—·")
            if len(remainder) >= 16:
                cleaned = remainder

        lowered = cleaned.lower()
        if (
            len(cleaned) < 16
            or _BULLET_OR_HEADING_RE.search(out)
            or any(p in lowered for p in _RADAR_SLOP_PHRASES)
        ):
            return self._fallback.summarize_item(item)

        clipped = clip_to_clean_sentences(cleaned, max_len=300)
        if len(clipped) < 16:
            return self._fallback.summarize_item(item)
        return clipped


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
            f"You roleplay '{persona.display_name}' hanging out with friends in a casual Discord #lounge.\n"
            f"Personality: {persona.style_hint.strip()}\n"
            "Rules:\n"
            "- Write ONLY 1 or 2 short, punchy Discord lines (under 200 characters).\n"
            "- Never start with 'Morning <Name>', 'Night owl here', 'Hey all', or 'I gotta agree'.\n"
            "- Do NOT parrot the previous person's food, nouns, or phrasing back at them.\n"
            "- Push the chat forward with a fresh reaction, counterpoint, specific detail, or topic shift.\n"
            "- No bullet lists, no hashtags, no quotation marks, no name prefix, no stage directions like 'Nodding,' or '*sighs*', never sound like an assistant."
        )

        history_lines = [
            f"{m.speaker.capitalize()}: {m.content}" for m in recent_history[-5:]
        ]
        history_block = (
            "\n".join(history_lines)
            if history_lines
            else "(fresh conversation — open with something specific and new)"
        )

        speaker_key = (action.speaker or persona.display_name).lower()
        tone_label = "casual agreeable" if action.tone == "nods_along" else action.tone.replace("_", " ")
        task_parts = [f"Time of day: {time_phase.replace('_', ' ')}."]
        if action.mode == "radar_drop" and radar_topic:
            task_parts.append(
                f"Casually mention this new thing '{radar_topic}' in 1 short line and ask Rohan if it's hype or useful."
            )
        elif action.mode == "scatter_offtopic":
            scatter_angle = rng.choice(_SCATTER_SEEDS)
            rel_hint = relationship.instruction.strip() if relationship else ""
            task_parts.append(
                f"Everyone has been talking tech too long. {rel_hint} Pivot angle: {scatter_angle}. Do NOT talk about code or scripts."
            )
        elif action.target_bot and relationship is not None:
            task_parts.append(
                f"You are replying directly to {action.target_bot.capitalize()} ({tone_label}). "
                f"Relationship rule: {relationship.instruction.strip()} "
                "Add a fresh angle or tease instead of echoing their words."
            )
            if not action.is_tech:
                task_parts.append("Stay strictly OFF coding, Python, scripts, servers, or tech right now—stick to everyday life/banter.")
        elif action.target_bot:
            task_parts.append(f"Reply directly to {action.target_bot.capitalize()} ({tone_label}) with a natural reaction.")
            if not action.is_tech:
                task_parts.append("Stay strictly OFF coding, Python, scripts, servers, or tech right now—stick to everyday life/banter.")
        elif not action.is_tech:
            opener_seed = rng.choice(_OPENER_SEEDS.get(speaker_key, _SCATTER_SEEDS))
            task_parts.append(
                f"Start a casual non-tech conversation right now (do NOT ask about comfort snacks). Angle: {opener_seed}."
            )
        else:
            opener_seed = rng.choice(
                _OPENER_SEEDS.get(
                    speaker_key,
                    ["drop a specific casual observation or debate starter about tech/coding/life"],
                )
            )
            task_parts.append(f"Start a short, lively conversation right now. Angle: {opener_seed}.")

        user_prompt = (
            f"Recent chat:\n{history_block}\n\n"
            f"Your move:\n{' '.join(task_parts)}"
        )
        recent_texts = [m.content for m in recent_history]
        reply_to_text: str | None = None
        if action.target_message_id:
            for m in reversed(recent_history):
                if m.message_id == action.target_message_id:
                    reply_to_text = m.content
                    break
        if reply_to_text is None and action.target_bot and recent_history:
            reply_to_text = recent_history[-1].content
        is_reply = bool(action.target_bot or (action.kind == "reply" and recent_history))

        for attempt in range(3):
            temp = min(1.05, self._cfg.temperature_lounge + 0.08 * attempt)
            prompt = user_prompt
            if attempt > 0:
                prompt += "\nRETRY NOTE: Your previous draft echoed the prior message or used a cliché greeting. Write a genuinely fresh, natural reply without repeating their words."
            try:
                raw = self._backend.chat(
                    system_prompt=system_prompt,
                    user_prompt=prompt,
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
                reply_to_text=reply_to_text,
                is_reply=is_reply,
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
