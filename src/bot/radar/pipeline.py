"""End-to-end radar pipeline orchestrating fetch -> casual digest -> Discord."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import requests

from bot.discord_client import DiscordBotClient
from bot.radar.config import RadarConfig
from bot.radar.digest import DigestRunReport, select_and_summarize_digest
from bot.radar.embeddings import Embedder
from bot.radar.enricher import enrich_item_context
from bot.radar.fetchers import fetch_source_items
from bot.radar.formatter import HeuristicRadarSummarizer, RadarSummarizer
from bot.radar.models import RadarItem, RadarState


@dataclass
class RadarRunResult:
    """Result summary for Nora's #ai-news digest."""

    digest_report: DigestRunReport
    top_lounge_topic: str | None = None


def run_radar(
    *,
    radar_cfg: RadarConfig,
    state: RadarState,
    embedder: Embedder,
    nora_client: DiscordBotClient | None,
    channel_id_map: dict[str, str],
    summarizer: RadarSummarizer | None = None,
    session: requests.Session | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
    post_delay_seconds: float = 1.2,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> RadarRunResult:
    """Fetch sources, select fresh AI/dev drops, and send casual #ai-news digest."""
    now = now or datetime.now(timezone.utc)
    summarizer = summarizer or HeuristicRadarSummarizer()
    sess = session or requests.Session()

    state.sync_date_and_prune(now, radar_cfg.timezone, radar_cfg.dedup.retention_days)

    ch_name = "ai_news"
    ch_cfg = radar_cfg.channels[ch_name]
    candidates: list[RadarItem] = []
    for source in ch_cfg.sources:
        candidates.extend(fetch_source_items(source, ch_name, session=sess, now=now))

    working_state = state.model_copy(deep=True) if dry_run else state

    digest_report = select_and_summarize_digest(
        candidates=candidates,
        channel_cfg=ch_cfg,
        dedup_cfg=radar_cfg.dedup,
        digest_cfg=radar_cfg.digest,
        state=working_state,
        embedder=embedder,
        summarizer=summarizer,
        enricher=lambda item: enrich_item_context(item, session=sess),
        nora_client=nora_client,
        channel_id=channel_id_map.get(ch_name, ""),
        channel_name=ch_name,
        timezone_name=radar_cfg.timezone,
        now=now,
        dry_run=dry_run,
        post_delay_seconds=post_delay_seconds,
        sleep_fn=sleep_fn,
    )

    return RadarRunResult(
        digest_report=digest_report,
        top_lounge_topic=digest_report.top_lounge_topic,
    )
