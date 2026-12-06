"""Summarizer protocol and Discord embed formatting for the live #ai-news board."""

from __future__ import annotations

import re
from typing import Any, Protocol

from bot.radar.models import ActiveBoardItem, RadarItem, RankedRadarItem

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_COLOR_READ = 0x5C6470
_COLOR_SURGE = 0xFFE869
_COLOR_NEW = 0x7CE89A
_COLOR_COOLING = 0x8FD3FF


class RadarSummarizer(Protocol):
    """Interface upgraded in Phase 4 to use the tiny local LLM."""

    def summarize_item(self, item: RadarItem) -> str:
        """Return a concise 1-3 line summary for a Discord radar embed."""


class HeuristicRadarSummarizer:
    """Clean zero-LLM summary formatter used in offline dry runs or fallbacks."""

    def summarize_item(self, item: RadarItem) -> str:
        raw = item.summary.strip()
        if not raw or raw.startswith(("http://", "https://")):
            return f"Spotted on {item.source_name}."

        sentences = _SENTENCE_SPLIT_RE.split(raw)
        kept: list[str] = []
        total_len = 0
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            if total_len + len(s) > 260 and kept:
                break
            kept.append(s)
            total_len += len(s)
            if len(kept) >= 2:
                break

        summary = " ".join(kept) if kept else raw
        if len(summary) > 280:
            summary = summary[:277].rstrip() + "..."
        return summary


def build_board_embed(card: ActiveBoardItem) -> dict[str, Any]:
    """Build a living Discord embed card showing score, +/- delta, and ✓ Read mark."""
    if card.is_read:
        prefix = "✓ [Read] "
        color = _COLOR_READ
        status_label = "✓ Read"
    elif card.score <= 0:
        prefix = "[Archived] "
        color = _COLOR_READ
        status_label = "Expired"
    elif card.age_runs > 0 and card.last_delta > 0:
        prefix = "🔥 "
        color = _COLOR_SURGE
        status_label = f"TRENDING (+{card.last_delta} ▲)"
    elif card.age_runs == 0:
        prefix = ""
        color = _COLOR_NEW
        status_label = "NEW"
    else:
        prefix = ""
        color = _COLOR_COOLING
        delta_txt = f" ({card.last_delta} ▼)" if card.last_delta < 0 else ""
        status_label = f"Active{delta_txt}"

    title = f"{prefix}{card.title}"[:256]
    description = (card.summary_text or f"Via {card.source_name}").strip()
    if len(description) > 350:
        description = description[:347].rstrip() + "..."

    footer_parts = [status_label, f"Score {card.score}/100", card.source_name]
    if card.score_hint >= 1:
        metric_label = "stars" if card.item_id.startswith("gh:") else "pts"
        footer_parts.append(f"{int(card.score_hint)} {metric_label}")
    if not card.is_read and card.score > 0:
        footer_parts.append("React ✅ to mark read")

    return {
        "title": title,
        "url": card.url,
        "description": description,
        "color": color,
        "footer": {"text": " · ".join(footer_parts)},
    }


def build_radar_embed(
    ranked: RankedRadarItem,
    *,
    embed_color: int,
    summary_override: str | None = None,
) -> dict[str, Any]:
    """Legacy static embed helper kept for direct embed callers."""
    item = ranked.item
    description = (summary_override or ranked.summary_text or item.summary or "").strip()
    if len(description) > 350:
        description = description[:347].rstrip() + "..."

    footer_parts = [item.source_name]
    if item.score_hint >= 1:
        label = "stars" if item.item_id.startswith("gh:") else "pts"
        footer_parts.append(f"{int(item.score_hint)} {label}")
    footer_parts.append(f"match {ranked.relevance_score:.2f}")

    return {
        "title": item.title[:256],
        "url": item.url,
        "description": description or f"Via {item.source_name}",
        "color": embed_color,
        "footer": {"text": " · ".join(footer_parts)},
    }
