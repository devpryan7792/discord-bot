"""Live self-updating #ai-news board engine with +/- momentum, decay to 0, and ✅ read sync."""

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
from bot.radar.config import BoardConfig, DedupConfig, RadarChannelConfig
from bot.radar.embeddings import Embedder
from bot.radar.formatter import HeuristicRadarSummarizer, RadarSummarizer, build_board_embed
from bot.radar.models import ActiveBoardItem, RadarItem, RadarState, RankedRadarItem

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
    re.compile(r"\b(open[- ]source|breakthrough|framework|database|engine)\b", re.I),
)


@dataclass
class BoardSyncReport:
    """Summary of what changed on #ai-news during a single run."""

    newly_read: list[str] = field(default_factory=list)
    surged: list[tuple[str, int, int]] = field(default_factory=list)   # (title, old_score, new_score)
    cooled: list[tuple[str, int, int]] = field(default_factory=list)   # (title, old_score, new_score)
    expired: list[str] = field(default_factory=list)
    replaced: list[tuple[str, str]] = field(default_factory=list)      # (evicted_title, new_title)
    added: list[tuple[str, int]] = field(default_factory=list)         # (title, score)
    dropped_exact_dup: int = 0
    dropped_semantic_dup: int = 0
    dropped_below_threshold: int = 0
    dropped_stale: int = 0
    dropped_source_cap: int = 0
    top_lounge_topic: str | None = None


def compute_impact_score(
    item: RadarItem,
    *,
    relevance_score: float,
    backend_name: str,
    cross_source_count: int = 1,
    now: datetime | None = None,
) -> int:
    """Compute an interpretable 0..100 impact score combining relevance, momentum, freshness, and signal."""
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


def sync_board_read_marks(
    state: RadarState,
    *,
    board_cfg: BoardConfig,
    nora_client: DiscordBotClient,
    nora_user_id: str,
    channel_id: str,
) -> list[str]:
    """Check ✅ reactions on unread active cards; return titles newly marked read."""
    newly_read: list[str] = []
    for card in state.active_board:
        if card.is_read or not card.discord_message_id:
            continue
        users = nora_client.get_reaction_users(
            channel_id,
            card.discord_message_id,
            board_cfg.read_emoji,
            limit=10,
        )
        human_reacted = any(str(u.get("id", "")) != str(nora_user_id) for u in users)
        if human_reacted:
            card.is_read = True
            newly_read.append(card.title)
    return newly_read


def update_and_reconcile_board(
    *,
    candidates: list[RadarItem],
    channel_cfg: RadarChannelConfig,
    dedup_cfg: DedupConfig,
    board_cfg: BoardConfig,
    state: RadarState,
    embedder: Embedder,
    summarizer: RadarSummarizer | None = None,
    enricher: Callable[[RadarItem], RadarItem] | None = None,
    nora_client: DiscordBotClient | None = None,
    channel_id: str = "",
    now: datetime,
    dry_run: bool = False,
    post_delay_seconds: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> BoardSyncReport:
    """Update live board scores (+/-), retire 0-score items, sync ✅ reads, and admit top new items."""
    summarizer = summarizer or HeuristicRadarSummarizer()
    report = BoardSyncReport()
    nora_user_id = ""

    if not dry_run:
        if nora_client is None or not channel_id:
            raise ValueError("nora_client and channel_id are required for live board updates")
        nora_user_id = str(nora_client.get_me().get("id", ""))
        report.newly_read = sync_board_read_marks(
            state,
            board_cfg=board_cfg,
            nora_client=nora_client,
            nora_user_id=nora_user_id,
            channel_id=channel_id,
        )

    dirty_existing_ids: set[str] = {
        card.item_id for card in state.active_board if card.title in report.newly_read
    }

    # Filter blocked keywords up front
    blocked = [kw.lower() for kw in channel_cfg.blocked_keywords]
    clean_candidates = [
        item
        for item in candidates
        if not any(kw in f"{item.title} {item.summary}".lower() for kw in blocked)
    ]

    cand_vecs = (
        embedder.embed_texts([_embed_text(c) for c in clean_candidates])
        if clean_candidates
        else np.zeros((0, 384), dtype=np.float32)
    )
    interest_vecs = embedder.embed_texts(channel_cfg.interests)
    max_interest_sim = (
        np.max(cand_vecs @ interest_vecs.T, axis=1)
        if len(clean_candidates) > 0
        else np.zeros((0,), dtype=np.float32)
    )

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

    # Track which fresh candidates matched an already-active board story
    matched_candidate_indices: set[int] = set()

    # 1. Re-score active board items (+ surge if bigger, - decay toward 0 if static)
    surviving_board: list[ActiveBoardItem] = []
    for card in state.active_board:
        card.age_runs += 1
        old_score = card.score
        age_days = _age_in_days(card.created_at, now)

        matched_idx = _find_matching_candidate(
            card,
            clean_candidates,
            cand_vecs,
            sim_thresh=sim_thresh,
        )
        surged = False

        if matched_idx is not None:
            matched_candidate_indices.add(matched_idx)
            fresh = clean_candidates[matched_idx]
            prev_source_count = len(card.sources_seen)
            if fresh.source_name not in card.sources_seen:
                card.sources_seen.append(fresh.source_name)

            gained_source = len(card.sources_seen) > prev_source_count
            grew_metrics = fresh.score_hint > (card.peak_score_hint * 1.15 + 15)

            if (grew_metrics or gained_source) and age_days < board_cfg.max_age_days:
                fresh_rel = float(max_interest_sim[matched_idx])
                fresh_impact = compute_impact_score(
                    fresh,
                    relevance_score=fresh_rel,
                    backend_name=embedder.backend_name,
                    cross_source_count=max(1, len(card.sources_seen)),
                    now=now,
                )
                boost = (10 if gained_source else 0) + (6 if grew_metrics else 0)
                new_score = min(100, max(old_score + boost, fresh_impact))
                if new_score > old_score:
                    card.last_delta = new_score - old_score
                    card.score = new_score
                    card.score_hint = max(card.score_hint, fresh.score_hint)
                    card.peak_score_hint = max(card.peak_score_hint, fresh.score_hint)
                    card.last_updated_at = now.isoformat()
                    dirty_existing_ids.add(card.item_id)
                    report.surged.append((card.title, old_score, new_score))
                    surged = True

        if not surged:
            if age_days >= board_cfg.max_age_days:
                new_score = 0
            else:
                decay = board_cfg.decay_per_run_read if card.is_read else board_cfg.decay_per_run_unread
                new_score = max(0, old_score - decay)
            card.last_delta = new_score - old_score
            card.score = new_score
            card.last_updated_at = now.isoformat()
            if new_score != old_score:
                dirty_existing_ids.add(card.item_id)
                if new_score > 0:
                    report.cooled.append((card.title, old_score, new_score))

        if card.score <= 0:
            _retire_card(
                card,
                state=state,
                board_cfg=board_cfg,
                nora_client=nora_client,
                channel_id=channel_id,
                now=now,
                dry_run=dry_run,
            )
            report.expired.append(card.title)
        else:
            surviving_board.append(card)

    state.active_board = surviving_board

    # 2. Rank genuinely new candidates not already on board or in 14-day history
    seen_ids = set(state.seen_ids)
    seen_urls = set(state.seen_urls)
    active_ids = {c.item_id for c in state.active_board}
    active_urls = {c.canonical_url for c in state.active_board if c.canonical_url}

    dim = cand_vecs.shape[1] if len(clean_candidates) > 0 else 0
    board_vecs = [
        np.asarray(c.embedding, dtype=np.float32)
        for c in state.active_board
        if dim > 0 and len(c.embedding) == dim
    ]
    hist_entries = [
        e for e in state.recent_entries if dim > 0 and len(e.embedding) == dim
    ]
    hist_matrix = (
        np.asarray([e.embedding for e in hist_entries], dtype=np.float32)
        if hist_entries
        else np.zeros((0, max(1, dim)), dtype=np.float32)
    )

    # Collapse duplicate candidates across multiple sources within this batch while counting corroboration
    deduped_fresh: list[tuple[int, RadarItem, np.ndarray, float]] = []
    batch_id_to_pos: dict[str, int] = {}
    batch_url_to_pos: dict[str, int] = {}
    batch_vecs: list[np.ndarray] = []
    batch_sources: list[set[str]] = []

    for idx, item in enumerate(clean_candidates):
        if idx in matched_candidate_indices:
            report.dropped_exact_dup += 1
            continue
        if (
            item.item_id in seen_ids
            or item.item_id in active_ids
            or (item.canonical_url and (
                item.canonical_url in seen_urls
                or item.canonical_url in active_urls
            ))
        ):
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
        if board_vecs:
            if float(np.max(np.asarray(board_vecs, dtype=np.float32) @ vec)) >= sim_thresh:
                report.dropped_semantic_dup += 1
                continue
        if hist_entries and float(np.max(hist_matrix @ vec)) >= sim_thresh:
            report.dropped_semantic_dup += 1
            continue

        # Check within-batch semantic match (same story from 2 sources -> cross-source boost!)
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

    scored_new: list[tuple[int, RankedRadarItem, list[str]]] = []
    max_age_hours = board_cfg.max_item_age_days * 24.0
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
        if impact < board_cfg.min_entry_score:
            report.dropped_below_threshold += 1
            continue
        ranked = RankedRadarItem(
            item=item,
            relevance_score=round(rel_score, 4),
            total_score=float(impact),
            impact_score=impact,
            embedding=[round(float(x), 4) for x in vec.tolist()],
        )
        scored_new.append((impact, ranked, sources_list))

    scored_new.sort(key=lambda row: row[0], reverse=True)

    # 3. Edit surviving existing cards whose score/read badge changed
    if not dry_run:
        assert nora_client is not None
        for card in state.active_board:
            if card.item_id in dirty_existing_ids and card.discord_message_id:
                embed = build_board_embed(card)
                edited = nora_client.edit_message(channel_id, card.discord_message_id, embeds=[embed])
                if edited is None:
                    logger.warning("Could not edit missing Discord message for '%s'", card.title)
                if post_delay_seconds > 0:
                    sleep_fn(min(post_delay_seconds, 1.0))

    # 4. Admit top new items into open slots (respecting per-source diversity cap)
    remaining_daily = max(0, channel_cfg.daily_post_cap - state.count_today("ai_news"))
    posted_this_run = 0

    for impact, ranked, sources_list in scored_new:
        if posted_this_run >= min(channel_cfg.max_posts_per_run, remaining_daily):
            break

        family = _source_family(ranked.item.source_name)
        family_count = sum(1 for c in state.active_board if _source_family(c.source_name) == family)
        if family_count >= board_cfg.max_per_source:
            report.dropped_source_cap += 1
            continue

        evict_idx: int | None = None
        if len(state.active_board) >= board_cfg.max_active_slots:
            evict_idx = _pick_replacement_victim(
                state.active_board,
                new_score=impact,
                replace_margin=board_cfg.replace_margin,
            )
            if evict_idx is None:
                continue

        if evict_idx is not None:
            victim = state.active_board.pop(evict_idx)
            _retire_card(
                victim,
                state=state,
                board_cfg=board_cfg,
                nora_client=nora_client,
                channel_id=channel_id,
                now=now,
                dry_run=dry_run,
            )
            report.replaced.append((victim.title, ranked.item.title))

        enriched_item = enricher(ranked.item) if enricher is not None else ranked.item
        ranked.summary_text = summarizer.summarize_item(enriched_item)
        new_card = ActiveBoardItem(
            item_id=ranked.item.item_id,
            canonical_url=ranked.item.canonical_url,
            title=ranked.item.title,
            url=ranked.item.url,
            source_name=ranked.item.source_name,
            summary_text=ranked.summary_text,
            score=impact,
            initial_score=impact,
            last_delta=0,
            score_hint=ranked.item.score_hint,
            peak_score_hint=ranked.item.score_hint,
            sources_seen=sources_list,
            is_read=False,
            age_runs=0,
            created_at=now.isoformat(),
            last_updated_at=now.isoformat(),
            embedding=ranked.embedding,
        )

        if not dry_run:
            assert nora_client is not None
            if posted_this_run > 0 and post_delay_seconds > 0:
                sleep_fn(post_delay_seconds)
            embed = build_board_embed(new_card)
            sent = nora_client.send_message(channel_id, embeds=[embed])
            new_card.discord_message_id = str(sent["id"])
            nora_client.add_reaction(channel_id, new_card.discord_message_id, board_cfg.read_emoji)
            state.posts_today_by_channel["ai_news"] = state.count_today("ai_news") + 1

        state.active_board.append(new_card)
        state.mark_retired(new_card, now)  # also record in seen_ids/seen_urls/history
        posted_this_run += 1
        report.added.append((new_card.title, new_card.score))

        if report.top_lounge_topic is None:
            report.top_lounge_topic = new_card.title

    return report


def _pick_replacement_victim(
    board: list[ActiveBoardItem],
    *,
    new_score: int,
    replace_margin: int,
) -> int | None:
    """Prefer evicting read cards first, then lowest-scoring unread cards if margin clears."""
    candidates = sorted(
        enumerate(board),
        key=lambda pair: (0 if pair[1].is_read else 1, pair[1].score),
    )
    if not candidates:
        return None
    idx, weakest = candidates[0]
    if weakest.is_read and new_score >= weakest.score:
        return idx
    if new_score >= weakest.score + replace_margin:
        return idx
    return None


def _retire_card(
    card: ActiveBoardItem,
    *,
    state: RadarState,
    board_cfg: BoardConfig,
    nora_client: DiscordBotClient | None,
    channel_id: str,
    now: datetime,
    dry_run: bool,
) -> None:
    state.mark_retired(card, now)
    if dry_run or nora_client is None or not card.discord_message_id:
        return
    if board_cfg.delete_expired_messages:
        nora_client.delete_message(channel_id, card.discord_message_id)
    else:
        archived = card.model_copy(update={"score": 0})
        nora_client.edit_message(channel_id, card.discord_message_id, embeds=[build_board_embed(archived)])


def _find_matching_candidate(
    card: ActiveBoardItem,
    candidates: list[RadarItem],
    cand_vecs: np.ndarray,
    *,
    sim_thresh: float,
) -> int | None:
    for idx, cand in enumerate(candidates):
        if cand.item_id == card.item_id:
            return idx
        if card.canonical_url and cand.canonical_url == card.canonical_url:
            return idx

    if len(candidates) == 0 or not card.embedding or len(card.embedding) != cand_vecs.shape[1]:
        return None

    card_vec = np.asarray(card.embedding, dtype=np.float32)
    sims = cand_vecs @ card_vec
    best_idx = int(np.argmax(sims))
    if float(sims[best_idx]) >= sim_thresh:
        return best_idx
    return None


def _age_in_days(created_iso: str, now: datetime) -> float:
    try:
        dt = datetime.fromisoformat(created_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=now.tzinfo)
        return max(0.0, (now - dt).total_seconds() / 86400.0)
    except ValueError:
        return 0.0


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
    if "hacker news" in low:
        return "hn"
    return low


def _embed_text(item: RadarItem) -> str:
    tags_part = f" [{' '.join(item.tags)}]" if item.tags else ""
    return f"{item.title}.{tags_part} {item.summary[:320]}".strip()
