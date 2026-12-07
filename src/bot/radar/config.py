"""Validated configuration models for config/radar.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class DedupConfig(BaseModel):
    """Deduplication retention and similarity thresholds."""

    retention_days: int = Field(default=14, ge=1, le=90)
    semantic_similarity_threshold: float = Field(default=0.78, ge=0.1, le=0.99)
    in_run_similarity_threshold: float = Field(default=0.76, ge=0.1, le=0.99)
    hash_similarity_threshold: float = Field(default=0.65, ge=0.1, le=0.99)


class DigestConfig(BaseModel):
    """Selection, diversity, and freshness rules for Nora's #ai-news digest."""

    max_items_per_run: int = Field(default=5, ge=1, le=15)
    max_per_category: int = Field(default=2, ge=1, le=10)
    max_per_source: int = Field(default=2, ge=1, le=10)
    min_entry_score: int = Field(default=42, ge=0, le=100)
    max_item_age_days: int = Field(default=4, ge=1, le=30)


class SourceConfig(BaseModel):
    """Single external source feed definition."""

    kind: Literal["hn_algolia", "hf_daily_papers", "rss", "github_search"]
    name: str
    url: str | None = None
    query: str | None = None
    tags: str = "story"
    min_points: int = Field(default=30, ge=0)
    limit: int = Field(default=15, ge=1, le=50)
    queries: list[str] = Field(default_factory=list)
    created_within_days: int | None = Field(default=14, ge=1, le=90)
    pushed_within_days: int | None = Field(default=None, ge=1, le=90)
    limit_per_query: int = Field(default=10, ge=1, le=30)


class RadarChannelConfig(BaseModel):
    """Filtering, ranking, and posting rules for the news board."""

    max_posts_per_run: int = Field(default=7, ge=1, le=20)
    daily_post_cap: int = Field(default=14, ge=1, le=50)
    min_relevance_score: float = Field(default=0.12, ge=-1.0, le=1.0)
    embed_color: int = 0x7CE89A
    interests: list[str] = Field(min_length=1)
    blocked_keywords: list[str] = Field(default_factory=list)
    sources: list[SourceConfig] = Field(min_length=1)


class RadarConfig(BaseModel):
    """Top-level configuration loaded from config/radar.yaml."""

    timezone: str = "Asia/Kolkata"
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    digest: DigestConfig = Field(default_factory=DigestConfig)
    channels: dict[str, RadarChannelConfig]


def load_radar_config(path: str | Path = "config/radar.yaml") -> RadarConfig:
    """Load and validate radar feed and board configuration."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return RadarConfig.model_validate(raw)
