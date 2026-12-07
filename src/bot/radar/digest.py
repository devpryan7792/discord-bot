"""Daily casual #ai-news digest selection, 4-category classification, dedup, and delivery."""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable

import numpy as np

from bot.discord_client import DiscordBotClient
from bot.radar.config import DedupConfig, DigestConfig, RadarChannelConfig
from bot.radar.embeddings import Embedder
from bot.radar.formatter import (
    HeuristicRadarSummarizer,
    RadarSummarizer,
    clip_to_clean_sentences,
    format_digest_messages,
    get_digest_time_phase,
)
from bot.radar.models import DigestCategory, RadarItem, RadarState, RankedRadarItem

logger = logging.getLogger(__name__)

_PRIMARY_CURATED_SOURCES = (
    "smol ai",
    "openai",
    "deepmind",
    "hugging face",
    "simon willison",
    "releases",
)

_BREAKTHROUGH_GROUPS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(gpt-?\d*|claude|gemini|qwen\d*|llama\s*\d*|deepseek|mistral)\b", re.I),
    re.compile(r"\b(new model|open[- ]weights?|sota|benchmark|reasoning model)\b", re.I),
    re.compile(r"\b(announcing|introducing|released|release|v[1-9]\.\d+)\b", re.I),
    re.compile(r"\b(programming language|compiler|runtime|rust|zig|typescript|python)\b", re.I),
    re.compile(r"\b(mcp|model context protocol|rag|coding agent|agentic|gguf|llama\.cpp)\b", re.I),
    re.compile(r"\b(open[- ]source|breakthrough|framework|database|engine|show hn)\b", re.I),
)

_MODELS_RE = re.compile(
    r"\b(gpt-?\d*|claude|gemini|qwen\d*|llama\s*\d*|deepseek|mistral|gemma|phi-\d|"
    r"o[134]-?(?:mini|pro)?|weights|checkpoint|fine-?tun|reasoning model|multimodal|"
    r"speech model|vision model|diffusion|video model|text-to-|benchmark|arxiv|paper)\b",
    re.I,
)
_BUILDS_RE = re.compile(
    r"\b(show hn|i built|we built|built a|made a|weekend project|playing doom|"
    r"in excel|in minecraft|from scratch|on a calculator|live demo|experiment|"
    r"side project|agent swarm|webgpu|in the browser|runs offline on)\b",
    re.I,
)
_TOOLS_RE = re.compile(
    r"\b(mcp|model context protocol|cli|sdk|plugin|extension|skill|coding agent|"
    r"agent harness|rag|sqlite|library|package|docker|neovim|vscode|cursor|"
    r"claude code|codex|open[- ]source tool|workflow|toolkit|server|app)\b",
    re.I,
)
_SHIFTS_RE = re.compile(
    r"\b(programming language|new language|compiler|type checker|transpiler|runtime|"
    r"standard|specification|rfc|w3c|ecmascript|rust|zig|gleam|mojo|odin|bun|deno|"
    r"typescript|python \d\.\d+|go \d\.\d+|linux kernel|webassembly|wasm|http/?3|"
    r"postgres|framework|deprecat|architecture shift|industry standard|benchmark suite)\b",
    re.I,
)


@dataclass
class DigestRunReport:
    """Summary of #ai-news digest selection, dedup stats, and posted Discord chunks."""

    selected: list[RankedRadarItem] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    dropped_exact_dup: int = 0
    dropped_semantic_dup: int = 0
    dropped_below_threshold: int = 0
    dropped_stale: int = 0
    dropped_non_english: int = 0
    dropped_capped: int = 0
    dropped_daily_cap: int = 0
    top_lounge_topic: str | None = None


def classify_item_category(item: RadarItem) -> DigestCategory:
    """Classify an item into models, builds, tools, or shifts for digest grouping."""
    title_low = item.title.lower()
    src_low = item.source_name.lower()
    tags_low = {t.lower() for t in item.tags}
    body_low = item.summary[:600].lower()

    scores: dict[DigestCategory, int] = {
        "models": 0,
        "builds": 0,
        "tools": 0,
        "shifts": 0,
    }

    # Source & origin priors
    if "show_hn" in tags_low or "show hn" in src_low or title_low.startswith("show hn:"):
        scores["builds"] += 6
    if "hf daily papers" in src_low or "hugging face papers" in src_low:
        scores["models"] += 6
    if any(lab in src_low for lab in ("openai", "deepmind", "hugging face blog", "ollama")):
        scores["models"] += 4
    if item.item_id.startswith("gh:"):
        scores["tools"] += 4
    if "lobsters" in src_low:
        scores["shifts"] += 2
    if item.domain == "privacy_security" or any(kw in title_low for kw in ("cve", "breach", "vulnerability", "exploit", "privacy")):
        scores["shifts"] += 5
    if item.domain == "hardware_gaming":
        scores["shifts"] += 3

    # Weighted regex matches (title weight 3, body weight 1)
    scores["models"] += 3 * len(_MODELS_RE.findall(title_low)) + len(_MODELS_RE.findall(body_low))
    scores["builds"] += 3 * len(_BUILDS_RE.findall(title_low)) + len(_BUILDS_RE.findall(body_low))
    scores["tools"] += 3 * len(_TOOLS_RE.findall(title_low)) + len(_TOOLS_RE.findall(body_low))
    scores["shifts"] += 3 * len(_SHIFTS_RE.findall(title_low)) + len(_SHIFTS_RE.findall(body_low))

    best_cat: DigestCategory = "tools"
    best_score = -1
    for cat in ("models", "builds", "tools", "shifts"):
        cat_key: DigestCategory = cat  # type: ignore[assignment]
        if scores[cat_key] > best_score:
            best_score = scores[cat_key]
            best_cat = cat_key

    if best_score <= 0:
        return "tools" if item.item_id.startswith("gh:") else "models"
    return best_cat


def compute_impact_score(
    item: RadarItem,
    *,
    relevance_score: float,
    backend_name: str,
    cross_source_count: int = 1,
    now: datetime | None = None,
) -> int:
    """Compute an internal 0..100 quality & momentum score for filtering/ranking."""
    if backend_name == "hash":
        rel_pts = min(28.0, max(0.0, relevance_score) * 75.0)
    else:
        rel_pts = min(28.0, max(0.0, relevance_score - 0.12) * 55.0)

    if item.score_hint > 0:
        momentum_pts = min(26.0, 4.0 * math.log1p(item.score_hint))
    elif any(tag in item.source_name.lower() for tag in _PRIMARY_CURATED_SOURCES):
        momentum_pts = 20.0
    else:
        momentum_pts = 8.0

    haystack = f"{item.title} {item.summary}"
    matches = sum(1 for pat in _BREAKTHROUGH_GROUPS if pat.search(haystack))
    breakthrough_pts = min(20.0, matches * 5.0)

    freshness_pts = 4.0
    if now is not None:
        age_hours = _published_age_hours(item.published_at, now)
        if age_hours is not None:
            if age_hours <= 24.0:
                freshness_pts = 14.0
            elif age_hours <= 48.0:
                freshness_pts = 10.0
            elif age_hours <= 72.0:
                freshness_pts = 6.0
            else:
                freshness_pts = 1.0

    cross_pts = 12.0 if cross_source_count >= 2 else 0.0
    raw = rel_pts + momentum_pts + breakthrough_pts + freshness_pts + cross_pts
    return max(0, min(100, int(round(raw))))


def _is_clean_english_item(item: RadarItem) -> bool:
    """Reject titles dominated by non-Latin scripts so the English feed stays readable."""
    alpha_chars = [ch for ch in item.title if ch.isalpha()]
    if not alpha_chars:
        return True
    ascii_alpha = sum(1 for ch in alpha_chars if ch.isascii())
    return (ascii_alpha / len(alpha_chars)) >= 0.70


def _migrate_legacy_board(state: RadarState, now: datetime) -> None:
    """Ensure items from legacy scoreboard state stay in 14-day dedup memory."""
    if not state.active_board:
        return
    for card in state.active_board:
        state.mark_retired(card, now)
    state.active_board = []


def select_and_summarize_digest(
    *,
    candidates: list[RadarItem],
    channel_cfg: RadarChannelConfig,
    dedup_cfg: DedupConfig,
    digest_cfg: DigestConfig,
    state: RadarState,
    embedder: Embedder,
    summarizer: RadarSummarizer | None = None,
    enricher: Callable[[RadarItem], RadarItem] | None = None,
    nora_client: DiscordBotClient | None = None,
    channel_id: str = "",
    channel_name: str = "ai_news",
    timezone_name: str = "Asia/Kolkata",
    now: datetime,
    dry_run: bool = False,
    post_delay_seconds: float = 1.2,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DigestRunReport:
    """Filter, deduplicate, categorize, enrich, summarize, and post the casual #ai-news digest."""
    summarizer = summarizer or HeuristicRadarSummarizer()
    report = DigestRunReport()

    _migrate_legacy_board(state, now)

    remaining_daily = max(0, channel_cfg.daily_post_cap - state.count_today(channel_name))
    if remaining_daily <= 0:
        report.dropped_daily_cap = len(candidates)
        return report

    blocked = [kw.lower() for kw in channel_cfg.blocked_keywords]
    clean_candidates: list[RadarItem] = []
    for item in candidates:
        haystack = f"{item.title} {item.summary}".lower()
        if any(kw in haystack for kw in blocked):
            continue
        if not _is_clean_english_item(item):
            report.dropped_non_english += 1
            continue
        clean_candidates.append(item)

    if not clean_candidates:
        return report

    cand_vecs = embedder.embed_texts([_embed_text(c) for c in clean_candidates])
    interest_vecs = embedder.embed_texts(channel_cfg.interests)
    max_interest_sim = np.max(cand_vecs @ interest_vecs.T, axis=1)

    sim_thresh = (
        dedup_cfg.hash_similarity_threshold
        if embedder.backend_name == "hash"
        else dedup_cfg.semantic_similarity_threshold
    )
    inrun_thresh = (
        dedup_cfg.hash_similarity_threshold
        if embedder.backend_name == "hash"
        else dedup_cfg.in_run_similarity_threshold
    )

    seen_ids = set(state.seen_ids)
    seen_urls = set(state.seen_urls)
    dim = cand_vecs.shape[1]
    hist_entries = [e for e in state.recent_entries if len(e.embedding) == dim]
    hist_matrix = (
        np.asarray([e.embedding for e in hist_entries], dtype=np.float32)
        if hist_entries
        else np.zeros((0, max(1, dim)), dtype=np.float32)
    )

    deduped_fresh: list[tuple[int, RadarItem, np.ndarray, float]] = []
    batch_id_to_pos: dict[str, int] = {}
    batch_url_to_pos: dict[str, int] = {}
    batch_vecs: list[np.ndarray] = []
    batch_sources: list[set[str]] = []

    for idx, item in enumerate(clean_candidates):
        if item.item_id in seen_ids or (item.canonical_url and item.canonical_url in seen_urls):
            report.dropped_exact_dup += 1
            continue

        existing_pos = batch_id_to_pos.get(item.item_id)
        if existing_pos is None and item.canonical_url:
            existing_pos = batch_url_to_pos.get(item.canonical_url)
        if existing_pos is not None:
            batch_sources[existing_pos].add(item.source_name)
            prev_item = deduped_fresh[existing_pos][1]
            if item.score_hint > prev_item.score_hint:
                vec = cand_vecs[idx]
                rel = float(max_interest_sim[idx])
                deduped_fresh[existing_pos] = (idx, item, vec, rel)
                batch_vecs[existing_pos] = vec
                batch_id_to_pos[item.item_id] = existing_pos
                if item.canonical_url:
                    batch_url_to_pos[item.canonical_url] = existing_pos
            report.dropped_exact_dup += 1
            continue

        vec = cand_vecs[idx]
        if hist_entries and float(np.max(hist_matrix @ vec)) >= sim_thresh:
            report.dropped_semantic_dup += 1
            continue

        matched_batch = -1
        if batch_vecs:
            sims = np.asarray(batch_vecs, dtype=np.float32) @ vec
            best_i = int(np.argmax(sims))
            if float(sims[best_i]) >= inrun_thresh:
                matched_batch = best_i

        if matched_batch >= 0:
            batch_sources[matched_batch].add(item.source_name)
            prev_item = deduped_fresh[matched_batch][1]
            if item.score_hint > prev_item.score_hint:
                rel = float(max_interest_sim[idx])
                deduped_fresh[matched_batch] = (idx, item, vec, rel)
                batch_vecs[matched_batch] = vec
            report.dropped_semantic_dup += 1
            continue

        pos = len(deduped_fresh)
        batch_id_to_pos[item.item_id] = pos
        if item.canonical_url:
            batch_url_to_pos[item.canonical_url] = pos
        batch_vecs.append(vec)
        batch_sources.append({item.source_name})
        deduped_fresh.append((idx, item, vec, float(max_interest_sim[idx])))

    max_age_hours = digest_cfg.max_item_age_days * 24.0
    scored: list[RankedRadarItem] = []
    for pos, (_, item, vec, rel_score) in enumerate(deduped_fresh):
        age_hours = _published_age_hours(item.published_at, now)
        if age_hours is not None and age_hours > max_age_hours:
            report.dropped_stale += 1
            continue

        sources_list = sorted(batch_sources[pos])
        impact = compute_impact_score(
            item,
            relevance_score=rel_score,
            backend_name=embedder.backend_name,
            cross_source_count=len(sources_list),
            now=now,
        )
        if impact < digest_cfg.min_entry_score:
            report.dropped_below_threshold += 1
            continue

        scored.append(
            RankedRadarItem(
                item=item,
                relevance_score=round(rel_score, 4),
                total_score=float(impact),
                impact_score=impact,
                category=classify_item_category(item),
                sources_seen=sources_list,
                embedding=[round(float(x), 4) for x in vec.tolist()],
            )
        )

    scored.sort(
        key=lambda r: (r.impact_score, r.relevance_score, r.item.score_hint),
        reverse=True,
    )

    max_select = min(digest_cfg.max_items_per_run, channel_cfg.max_posts_per_run, remaining_daily)
    cat_counts: dict[DigestCategory, int] = {}
    source_counts: dict[str, int] = {}
    chosen_raw: list[RankedRadarItem] = []

    for ranked in scored:
        if len(chosen_raw) >= max_select:
            break
        src_fam = _source_family(ranked.item.source_name)
        if cat_counts.get(ranked.category, 0) >= digest_cfg.max_per_category:
            report.dropped_capped += 1
            continue
        if source_counts.get(src_fam, 0) >= digest_cfg.max_per_source:
            report.dropped_capped += 1
            continue
        chosen_raw.append(ranked)
        cat_counts[ranked.category] = cat_counts.get(ranked.category, 0) + 1
        source_counts[src_fam] = source_counts.get(src_fam, 0) + 1

    if not chosen_raw:
        return report

    enriched_selected: list[RankedRadarItem] = []
    for ranked in chosen_raw:
        enriched_item = enricher(ranked.item) if enricher is not None else ranked.item
        summary = summarizer.summarize_item(enriched_item)
        enriched_selected.append(
            ranked.model_copy(
                update={
                    "item": enriched_item,
                    "summary_text": summary,
                }
            )
        )

    time_phase = get_digest_time_phase(now, timezone_name)
    messages = format_digest_messages(enriched_selected, time_phase=time_phase)
    report.selected = enriched_selected
    report.messages = messages

    top_item = enriched_selected[0]
    short_hint = clip_to_clean_sentences(top_item.summary_text, max_len=120)
    report.top_lounge_topic = (
        f"{top_item.item.title} — {short_hint}" if short_hint else top_item.item.title
    )

    if not dry_run and messages:
        if nora_client is None or not channel_id:
            raise ValueError("nora_client and channel_id are required for live #ai-news digest")
        for idx, chunk in enumerate(messages):
            if idx > 0 and post_delay_seconds > 0:
                sleep_fn(post_delay_seconds)
            nora_client.send_message(channel_id, content=chunk)

        for ranked in enriched_selected:
            state.mark_posted(ranked, now)

    return report


def _published_age_hours(published_raw: str, now: datetime) -> float | None:
    raw = published_raw.strip()
    if not raw:
        return None
    dt: datetime | None = None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 3600.0)


def _source_family(source_name: str) -> str:
    low = source_name.lower()
    if "github" in low:
        return "github"
    if "show hn" in low:
        return "hn_show"
    if "hacker news" in low:
        return "hn"
    return low


def _embed_text(item: RadarItem) -> str:
    tags_part = f" [{' '.join(item.tags)}]" if item.tags else ""
    return f"{item.title}.{tags_part} {item.summary[:320]}".strip()
