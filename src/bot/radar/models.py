"""Data models and persistent state for Nora's #ai-news digest."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

DigestCategory = Literal["models", "builds", "tools", "shifts"]
ImportanceLevel = Literal["big_news", "good_to_know", "cool_build", "nice_to_know"]
EditorialBucket = Literal[
    "ai_models",
    "coding_tech",
    "crazy_builds",
    "hardware_gaming",
    "privacy_security",
    "tech_tea",
]

IMPORTANCE_BADGES: dict[ImportanceLevel, str] = {
    "big_news": "🔴 **Big News**",
    "good_to_know": "🟡 **Good to Know**",
    "cool_build": "🟢 **Cool Build**",
    "nice_to_know": "☕ **Nice to Know**",
}

_TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "ref",
        "source",
        "fbclid",
        "gclid",
    }
)


def canonicalize_url(raw_url: str) -> str:
    """Normalize URL by stripping tracking query params, fragments, and trailing slashes."""
    url = raw_url.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    scheme = "https" if parsed.scheme in ("http", "https") else parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = re.sub(r"/+$", "", parsed.path) or "/"
    filtered_qs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(sorted(filtered_qs))
    return urlunparse((scheme, netloc, path, "", query, ""))


class RadarItem(BaseModel):
    """Normalized candidate item fetched from any news, paper, video, Reddit, or repo source."""

    item_id: str
    canonical_url: str
    url: str
    title: str
    summary: str = ""
    source_name: str
    channel: str
    domain: str = "ai"
    published_at: str = ""
    score_hint: float = 0.0
    tags: list[str] = Field(default_factory=list)


class StoryCluster(BaseModel):
    """Cross-source group of items covering the same launch, build, paper, or incident."""

    cluster_id: str
    title: str
    primary_url: str
    canonical_url: str
    domain: str = "ai"
    sources: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    item_ids: list[str] = Field(default_factory=list)
    snippet: str = ""
    peak_score_hint: float = 0.0
    relevance_score: float = 0.0
    impact_score: int = 0
    published_at: str = ""
    tags: list[str] = Field(default_factory=list)
    embedding: list[float] = Field(default_factory=list)


class RankedRadarItem(BaseModel):
    """Selected item ready for summarization and Discord delivery."""

    item: RadarItem
    relevance_score: float
    total_score: float
    impact_score: int = 0
    category: DigestCategory = "tools"
    importance: ImportanceLevel = "good_to_know"
    importance_remark: str = ""
    domain_bucket: EditorialBucket = "coding_tech"
    summary_text: str = ""
    sources_seen: list[str] = Field(default_factory=list)
    urls_seen: list[str] = Field(default_factory=list)
    embedding: list[float] = Field(default_factory=list)


class ActiveBoardItem(BaseModel):
    """Live story card currently displayed in #ai-news and updated across runs."""

    item_id: str
    canonical_url: str
    title: str
    url: str
    source_name: str
    summary_text: str
    discord_message_id: str | None = None
    score: int
    initial_score: int
    last_delta: int = 0
    score_hint: float = 0.0
    peak_score_hint: float = 0.0
    sources_seen: list[str] = Field(default_factory=list)
    is_read: bool = False
    age_runs: int = 0
    created_at: str
    last_updated_at: str
    embedding: list[float] = Field(default_factory=list)


class SeenEntry(BaseModel):
    """Compact historical fingerprint kept for semantic deduplication."""

    item_id: str
    canonical_url: str
    title: str
    channel: str
    posted_at: str
    embedding: list[float] = Field(default_factory=list)


class RadarState(BaseModel):
    """Persistent radar dedup & live board state committed to git between runs."""

    date_str: str = ""
    posts_today_by_channel: dict[str, int] = Field(default_factory=dict)
    seen_ids: list[str] = Field(default_factory=list)
    seen_urls: list[str] = Field(default_factory=list)
    recent_entries: list[SeenEntry] = Field(default_factory=list)
    active_board: list[ActiveBoardItem] = Field(default_factory=list)

    def sync_date_and_prune(self, now: datetime, timezone_name: str, retention_days: int) -> None:
        """Reset daily channel counters on local date rollover and prune old entries."""
        local_dt = now.astimezone(ZoneInfo(timezone_name))
        today = local_dt.date().isoformat()
        if self.date_str != today:
            self.date_str = today
            self.posts_today_by_channel = {}

        cutoff = now - timedelta(days=retention_days)
        kept: list[SeenEntry] = []
        for entry in self.recent_entries:
            try:
                dt = datetime.fromisoformat(entry.posted_at)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=now.tzinfo)
                if dt >= cutoff:
                    kept.append(entry)
            except ValueError:
                kept.append(entry)
        self.recent_entries = kept

        if len(self.seen_ids) > 5000:
            self.seen_ids = self.seen_ids[-5000:]
        if len(self.seen_urls) > 5000:
            self.seen_urls = self.seen_urls[-5000:]

    def count_today(self, channel: str) -> int:
        return self.posts_today_by_channel.get(channel, 0)

    def mark_retired(self, card: ActiveBoardItem, retired_at: datetime) -> None:
        """Ensure an expired or evicted board card stays in 14-day dedup memory."""
        if card.item_id not in self.seen_ids:
            self.seen_ids.append(card.item_id)
        if card.canonical_url and card.canonical_url not in self.seen_urls:
            self.seen_urls.append(card.canonical_url)
        if not any(e.item_id == card.item_id for e in self.recent_entries):
            self.recent_entries.append(
                SeenEntry(
                    item_id=card.item_id,
                    canonical_url=card.canonical_url,
                    title=card.title,
                    channel="ai_news",
                    posted_at=retired_at.isoformat(),
                    embedding=card.embedding,
                )
            )

    def mark_posted(self, ranked: RankedRadarItem, posted_at: datetime) -> None:
        """Record posted item ID, URL, and rounded embedding vector."""
        item = ranked.item
        if item.item_id not in self.seen_ids:
            self.seen_ids.append(item.item_id)
        if item.canonical_url and item.canonical_url not in self.seen_urls:
            self.seen_urls.append(item.canonical_url)

        self.posts_today_by_channel[item.channel] = self.count_today(item.channel) + 1
        rounded_vec = [round(float(x), 4) for x in ranked.embedding]
        self.recent_entries.append(
            SeenEntry(
                item_id=item.item_id,
                canonical_url=item.canonical_url,
                title=item.title,
                channel=item.channel,
                posted_at=posted_at.isoformat(),
                embedding=rounded_vec,
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> "RadarState":
        state_path = Path(path)
        if not state_path.is_file():
            return cls()
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def save(self, path: str | Path) -> None:
        state_path = Path(path)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_suffix(".tmp")
        tmp_path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, state_path)


class ArchivedStory(BaseModel):
    """Published daily story persisted so /major and /ask work across days and exam weeks."""

    story_id: str
    title: str
    url: str
    domain: str
    bucket: EditorialBucket
    importance: ImportanceLevel
    remark: str = ""
    explanation: str
    sources: list[str] = Field(default_factory=list)
    extra_urls: list[str] = Field(default_factory=list)
    impact_score: int = 0
    published_at: str = ""
    archived_at: str
    embedding: list[float] = Field(default_factory=list)


class CandidateSnapshot(BaseModel):
    """Fresh candidate cluster retained for /more and /ask even if skipped from top edition."""

    cluster_id: str
    title: str
    url: str
    domain: str
    sources: list[str] = Field(default_factory=list)
    snippet: str = ""
    impact_score: int = 0
    published_at: str = ""
    archived_at: str
    embedding: list[float] = Field(default_factory=list)


class NewsArchive(BaseModel):
    """Rolling 14-day structured memory powering /major, /ask, and /more."""

    last_updated: str = ""
    selected_stories: list[ArchivedStory] = Field(default_factory=list)
    candidate_pool: list[CandidateSnapshot] = Field(default_factory=list)

    def prune(self, now: datetime, retention_days: int = 14) -> None:
        """Keep rolling window of published stories and unpicked candidate clusters."""
        cutoff = now - timedelta(days=retention_days)

        def _recent(iso_ts: str) -> bool:
            try:
                dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt >= cutoff
            except ValueError:
                return True

        self.selected_stories = [s for s in self.selected_stories if _recent(s.archived_at)]
        self.candidate_pool = [c for c in self.candidate_pool if _recent(c.archived_at)][-450:]

    def record_run(
        self,
        *,
        stories: list[ArchivedStory],
        candidates: list[CandidateSnapshot],
        now: datetime,
        retention_days: int = 14,
    ) -> None:
        """Append today's synthesized stories & candidate pool while deduplicating by ID/URL."""
        existing_story_urls = {canonicalize_url(s.url) for s in self.selected_stories}
        for story in stories:
            cu = canonicalize_url(story.url)
            if cu not in existing_story_urls:
                self.selected_stories.append(story)
                existing_story_urls.add(cu)

        existing_cand_urls = {canonicalize_url(c.url) for c in self.candidate_pool}
        for cand in candidates:
            cu = canonicalize_url(cand.url)
            if cu not in existing_cand_urls:
                self.candidate_pool.append(cand)
                existing_cand_urls.add(cu)

        self.last_updated = now.isoformat()
        self.prune(now, retention_days=retention_days)

    def query_stories(
        self,
        *,
        now: datetime,
        window_hours: int = 168,
        domain: str = "all",
    ) -> tuple[list[ArchivedStory], list[CandidateSnapshot]]:
        """Filter archived stories and candidates inside `[now - window_hours, now]`."""
        cutoff = now - timedelta(hours=max(1, window_hours))

        def _in_window(iso_ts: str) -> bool:
            try:
                dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt >= cutoff
            except ValueError:
                return False

        def _matches_domain(item_domain: str, item_bucket: str = "") -> bool:
            if not domain or domain == "all":
                return True
            d_low = domain.lower()
            if d_low in item_domain.lower() or d_low in item_bucket.lower():
                return True
            aliases = {
                "ai": ("ai", "ai_models"),
                "coding": ("coding", "coding_tech", "crazy_builds"),
                "hardware_gaming": ("hardware", "gaming", "linux", "hardware_gaming"),
                "privacy_security": ("privacy", "security", "privacy_security", "tech_tea"),
            }
            for target_d in aliases.get(d_low, ()):
                if target_d in item_domain.lower() or target_d in item_bucket.lower():
                    return True
            return False

        matched_stories = [
            s
            for s in self.selected_stories
            if _in_window(s.archived_at) and _matches_domain(s.domain, s.bucket)
        ]
        matched_cands = [
            c
            for c in self.candidate_pool
            if _in_window(c.archived_at) and _matches_domain(c.domain)
        ]
        return matched_stories, matched_cands

    @classmethod
    def load(cls, path: str | Path) -> "NewsArchive":
        archive_path = Path(path)
        if not archive_path.is_file():
            return cls()
        raw = json.loads(archive_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def save(self, path: str | Path) -> None:
        archive_path = Path(path)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = archive_path.with_suffix(".tmp")
        tmp_path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, archive_path)


class WeeklyState(BaseModel):
    """Persistent execution state ensuring once-a-week recap delivery across fallback crons."""

    last_weekly_recap_at: str = ""
    last_stories_reviewed: int = 0
    last_window_label: str = ""

    def record_recap_sent(
        self,
        *,
        now: datetime,
        timezone_name: str,
        stories_reviewed: int,
        window_label: str,
    ) -> None:
        """Persist completion metadata for cooldown gating."""
        self.last_weekly_recap_at = now.astimezone(ZoneInfo(timezone_name)).isoformat()
        self.last_stories_reviewed = stories_reviewed
        self.last_window_label = window_label

    @classmethod
    def load(cls, path: str | Path) -> "WeeklyState":
        state_path = Path(path)
        if not state_path.is_file():
            return cls()
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def save(self, path: str | Path) -> None:
        state_path = Path(path)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_suffix(".tmp")
        tmp_path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, state_path)
