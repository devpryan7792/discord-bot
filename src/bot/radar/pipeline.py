"""End-to-end radar pipeline orchestrating fetch -> API editorial synthesis / digest -> Discord."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import requests

from bot.discord_client import DiscordBotClient
from bot.llm import ChatBackend
from bot.radar.config import RadarConfig
from bot.radar.digest import DigestRunReport, select_and_summarize_digest
from bot.radar.editor import EditorialRunReport, run_api_editorial_pipeline
from bot.radar.embeddings import Embedder
from bot.radar.enricher import enrich_item_context
from bot.radar.fetchers import fetch_source_items
from bot.radar.formatter import HeuristicRadarSummarizer, RadarSummarizer
from bot.radar.models import ArchivedStory, CandidateSnapshot, NewsArchive, RadarItem, RadarState


@dataclass
class RadarRunResult:
    """Result summary for Nora's daily #ai-news edition or fallback digest."""

    digest_report: DigestRunReport
    editorial_report: EditorialRunReport | None = None
    top_lounge_topic: str | None = None


def run_radar(
    *,
    radar_cfg: RadarConfig,
    state: RadarState,
    embedder: Embedder,
    nora_client: DiscordBotClient | None,
    channel_id_map: dict[str, str],
    archive: NewsArchive | None = None,
    api_backend: ChatBackend | None = None,
    summarizer: RadarSummarizer | None = None,
    session: requests.Session | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
    post_delay_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> RadarRunResult:
    """Fetch all domain sources and run either the 6-8 call API editorial edition or offline digest."""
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
    working_archive = (archive.model_copy(deep=True) if archive else NewsArchive()) if dry_run else (archive or NewsArchive())

    if api_backend is not None:
        ed_rep = run_api_editorial_pipeline(
            candidates=candidates,
            channel_cfg=ch_cfg,
            dedup_cfg=radar_cfg.dedup,
            digest_cfg=radar_cfg.digest,
            state=working_state,
            archive=working_archive,
            embedder=embedder,
            backend=api_backend,
            session=sess,
            nora_client=nora_client,
            channel_id=channel_id_map.get(ch_name, ""),
            channel_name=ch_name,
            timezone_name=radar_cfg.timezone,
            now=now,
            dry_run=dry_run,
            post_delay_seconds=post_delay_seconds,
            sleep_fn=sleep_fn,
        )
        summary_rep = DigestRunReport(
            selected=ed_rep.ranked_items,
            messages=ed_rep.messages,
            dropped_exact_dup=ed_rep.dropped_exact_dup,
            dropped_semantic_dup=ed_rep.dropped_semantic_dup,
            dropped_stale=ed_rep.dropped_stale,
            dropped_non_english=ed_rep.dropped_non_english,
            top_lounge_topic=ed_rep.top_lounge_topic,
        )
        return RadarRunResult(
            digest_report=summary_rep,
            editorial_report=ed_rep,
            top_lounge_topic=ed_rep.top_lounge_topic,
        )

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

    # Also keep rolling archive fresh even in non-API runs so /major and /ask stay populated
    if not dry_run and digest_report.selected:
        now_iso = now.isoformat()
        bucket_map = {
            "models": "ai_models",
            "builds": "crazy_builds",
            "tools": "coding_tech",
            "shifts": "coding_tech",
        }
        archived_stories = [
            ArchivedStory(
                story_id=r.item.item_id,
                title=r.item.title,
                url=r.item.url,
                domain=r.item.domain,
                bucket=bucket_map.get(r.category, "coding_tech"),  # type: ignore[arg-type]
                importance="big_news" if r.impact_score >= 75 else "good_to_know",
                remark="High-signal pick",
                explanation=r.summary_text,
                sources=r.sources_seen or [r.item.source_name],
                impact_score=r.impact_score,
                published_at=r.item.published_at,
                archived_at=now_iso,
                embedding=r.embedding,
            )
            for r in digest_report.selected
        ]
        cand_snaps = [
            CandidateSnapshot(
                cluster_id=c.item_id,
                title=c.title,
                url=c.url,
                domain=c.domain,
                sources=[c.source_name],
                snippet=c.summary[:300],
                published_at=c.published_at,
                archived_at=now_iso,
            )
            for c in candidates[:60]
        ]
        working_archive.record_run(
            stories=archived_stories,
            candidates=cand_snaps,
            now=now,
            retention_days=radar_cfg.digest.archive_retention_days,
        )

    return RadarRunResult(
        digest_report=digest_report,
        editorial_report=None,
        top_lounge_topic=digest_report.top_lounge_topic,
    )
