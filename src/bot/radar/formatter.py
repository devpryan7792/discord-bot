"""Summarizer protocol, heuristics, and casual digest message formatting for #ai-news."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Protocol
from zoneinfo import ZoneInfo

from bot.radar.models import (
    IMPORTANCE_BADGES,
    ArchivedStory,
    DigestCategory,
    EditorialBucket,
    RadarItem,
    RankedRadarItem,
)

EDITORIAL_ORDER: tuple[EditorialBucket, ...] = (
    "ai_models",
    "coding_tech",
    "crazy_builds",
    "hardware_gaming",
    "privacy_security",
    "tech_tea",
)

BUCKET_HEADERS: dict[EditorialBucket, str] = {
    "ai_models": "🚀 **AI, Models & Research**",
    "coding_tech": "🛠️ **Coding, Tools & New Techniques**",
    "crazy_builds": "🤯 **Crazy Builds & Viral Demos**",
    "hardware_gaming": "🎮 **Hardware, Gaming & Linux/FOSS**",
    "privacy_security": "🛡️ **Privacy, Security & Major Alerts**",
    "tech_tea": "☕ **Industry Tea & Drama**",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_RAW_URL_RE = re.compile(r"https?://\S+")
_MARKDOWN_HEADING_RE = re.compile(r"(?:^|\s)#{1,6}\s*")
_NOISE_PREFIX_RE = re.compile(
    r"^(?:Show HN:|Ask HN:|Launch HN:|What'?s Changed\s*:?|New Contributors\s*:?|README\s*:?|Comments\s*:?|Top HN takes\s*:?)\s*",
    re.IGNORECASE,
)
_CHANGELOG_TAIL_RE = re.compile(r"\bFull Changelog\b.*$", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

CATEGORY_ORDER: tuple[DigestCategory, ...] = ("models", "builds", "tools", "shifts")

CATEGORY_HEADERS: dict[DigestCategory, str] = {
    "models": "🚀 **New Models & AI Drops**",
    "builds": "🤯 **Crazy Builds & Demos**",
    "tools": "🛠️ **New Tools & Viral Repos**",
    "shifts": "🧭 **Tech Shifts & Standards**",
}

_OPENERS_BY_PHASE: dict[str, str] = {
    "morning": "☕ **Morning AI & tech catch-up** — fresh drops worth checking out:",
    "afternoon": "👋 **Midday AI & tech rundown** — a few standout drops just landed:",
    "evening": "🌆 **Evening AI & tech wrap** — cool builds and releases from today:",
    "late_night": "🌙 **Late-night AI & tech notes** — quick recap of what popped off:",
}


class RadarSummarizer(Protocol):
    """Interface for plain-English summarization of selected radar stories."""

    def summarize_item(self, item: RadarItem) -> str:
        """Return a concise 1-2 sentence plain-English explanation."""


def clean_context_for_heuristic(raw_summary: str) -> str:
    """Strip markdown noise, raw URLs, and changelog boilerplate from snippet text."""
    text = raw_summary.strip()
    if not text:
        return ""
    text = _CHANGELOG_TAIL_RE.sub("", text)
    text = _RAW_URL_RE.sub("", text)
    text = _MARKDOWN_HEADING_RE.sub(" ", text)
    text = text.replace("|", ". ").replace("`", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _NOISE_PREFIX_RE.sub("", text).strip()
    return text


def clip_to_clean_sentences(text: str, *, max_len: int = 300) -> str:
    """Keep whole sentences within max_len; snap oversized single sentence to word boundary."""
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned if cleaned[-1] in ".!?" else f"{cleaned}."

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    kept: list[str] = []
    total = 0
    for sent in sentences:
        sep = 1 if kept else 0
        if total + sep + len(sent) <= max_len:
            kept.append(sent)
            total += sep + len(sent)
        else:
            break

    if kept:
        joined = " ".join(kept)
        return joined if joined[-1] in ".!?" else f"{joined}."

    cut = cleaned[: max_len - 3].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}..." if cut else cleaned[: max_len - 3].rstrip() + "..."


class HeuristicRadarSummarizer:
    """Clean zero-LLM summary formatter used when no API/local LLM runs or on fallback."""

    def summarize_item(self, item: RadarItem) -> str:
        cleaned = clean_context_for_heuristic(item.summary)
        if not cleaned or len(cleaned) < 12:
            return f"Trending pick spotted via {item.source_name}."

        sentences = _SENTENCE_SPLIT_RE.split(cleaned)
        kept: list[str] = []
        total_len = 0
        for sent in sentences:
            s = _NOISE_PREFIX_RE.sub("", sent.strip()).strip()
            if len(s) < 8:
                continue
            if total_len + len(s) > 250 and kept:
                break
            kept.append(s)
            total_len += len(s)
            if len(kept) >= 2:
                break

        summary = " ".join(kept) if kept else cleaned
        return clip_to_clean_sentences(summary, max_len=280)


def get_digest_time_phase(now: datetime, timezone_name: str = "Asia/Kolkata") -> str:
    """Return coarse time-of-day label for casual opener tone."""
    hour = now.astimezone(ZoneInfo(timezone_name)).hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "late_night"


def _clean_item_title(title: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", title).strip()
    if len(cleaned) > 140:
        cleaned = cleaned[:137].rstrip() + "..."
    return cleaned


def format_digest_messages(
    items: list[RankedRadarItem],
    *,
    time_phase: str = "afternoon",
    max_chars: int = 1950,
) -> list[str]:
    """Render selected items into clean, readable Discord digest message chunks."""
    if not items:
        return []

    by_category: dict[DigestCategory, list[RankedRadarItem]] = {cat: [] for cat in CATEGORY_ORDER}
    for ranked in items:
        by_category[ranked.category].append(ranked)

    blocks: list[str] = []
    for cat in CATEGORY_ORDER:
        cat_items = by_category[cat]
        if not cat_items:
            continue
        lines = [CATEGORY_HEADERS[cat]]
        for r in cat_items:
            title = _clean_item_title(r.item.title)
            url = r.item.url.strip()
            raw_sum = (r.summary_text or f"Spotted via {r.item.source_name}.").strip()
            summary = clip_to_clean_sentences(raw_sum, max_len=320)
            lines.append(f"• **[{title}](<{url}>)** — {summary}")
        blocks.append("\n".join(lines))

    if not blocks:
        return []

    opener = _OPENERS_BY_PHASE.get(time_phase, _OPENERS_BY_PHASE["afternoon"])
    messages: list[str] = []
    current = opener

    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            messages.append(current)
            current = ""

        if len(block) <= max_chars:
            current = block
        else:
            # Rare fallback: split a single oversized category across lines cleanly.
            block_lines = block.splitlines()
            header = block_lines[0]
            part = header
            for line in block_lines[1:]:
                joined = f"{part}\n{line}"
                if len(joined) <= max_chars:
                    part = joined
                else:
                    messages.append(part)
                    part = f"{header} (cont.)\n{line}"
            if part:
                current = part

    if current:
        messages.append(current)

    return messages


def pack_markdown_chunks(blocks: list[str], *, max_chars: int = 1950, separator: str = "\n\n") -> list[str]:
    """Pack logical markdown blocks into <= max_chars Discord messages without splitting inside blocks."""
    messages: list[str] = []
    current = ""

    for raw_block in blocks:
        block = raw_block.strip()
        if not block:
            continue

        candidate = f"{current}{separator}{block}" if current else block
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            messages.append(current)
            current = ""

        if len(block) <= max_chars:
            current = block
            continue

        # Fallback only if an individual block exceeds max_chars: split by paragraph/line boundaries
        part = ""
        for para in block.splitlines():
            joined = f"{part}\n{para}" if part else para
            if len(joined) <= max_chars:
                part = joined
            else:
                if part:
                    messages.append(part)
                part = para if len(para) <= max_chars else clip_to_clean_sentences(para, max_len=max_chars)
        if part:
            current = part

    if current:
        messages.append(current)
    return messages


def render_editorial_story_blocks(stories: list[ArchivedStory]) -> list[str]:
    """Render archived stories grouped by bucket with section headers attached to first entries."""
    by_bucket: dict[EditorialBucket, list[ArchivedStory]] = {b: [] for b in EDITORIAL_ORDER}
    for s in stories:
        by_bucket[s.bucket].append(s)

    blocks: list[str] = []
    for bucket in EDITORIAL_ORDER:
        bucket_stories = by_bucket[bucket]
        if not bucket_stories:
            continue
        for idx, s in enumerate(bucket_stories):
            badge = IMPORTANCE_BADGES[s.importance]
            remark = s.remark.strip()
            tag_line = f"{badge} — {remark}" if remark else badge
            extra_links = " · ".join(f"[more](<{u}>)" for u in s.extra_urls[:2] if u != s.url)
            src_label = f" · *via {', '.join(s.sources[:3])}*" if s.sources else ""
            tail = f" ({extra_links})" if extra_links else ""
            entry = (
                f"**[{_clean_item_title(s.title)}](<{s.url.strip()}>)**{src_label}{tail}\n"
                f"{tag_line}\n"
                f"{s.explanation.strip()}"
            )
            # Attach section header directly to first story so headers are never orphaned across chunks
            if idx == 0:
                blocks.append(f"{BUCKET_HEADERS[bucket]}\n\n{entry}")
            else:
                blocks.append(entry)
    return blocks


def format_editorial_messages(
    *,
    intro_tldr: str,
    stories: list[ArchivedStory],
    date_label: str = "",
    max_chars: int = 1950,
) -> list[str]:
    """Render Nora's full daily assistant edition grouped by domain with importance remarks."""
    if not stories:
        return []

    header_line = f"🗞️ **Nora's Daily AI & Tech Edition{f' · {date_label}' if date_label else ''}**"
    blocks: list[str] = [f"{header_line}\n{intro_tldr.strip()}".strip()]
    blocks.extend(render_editorial_story_blocks(stories))
    return pack_markdown_chunks(blocks, max_chars=max_chars, separator="\n\n")
