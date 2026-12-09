"""Unit tests for Nora's Sunday/Monday Weekly Recap pipeline and cooldown gate."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bot.radar.config import load_radar_config
from bot.radar.models import (
    ArchivedStory,
    CandidateSnapshot,
    NewsArchive,
    WeeklyState,
)
from bot.radar.weekly import build_weekly_recap, should_run_weekly_recap
from bot.weekly_cooldown import (
    check_weekly_files_cooldown,
    load_weekly_cooldown_settings,
)
from bot.weekly_recap import run_weekly_recap

IST = ZoneInfo("Asia/Kolkata")


class StubWeeklyBackend:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.calls_made = 0

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        self.calls_made += 1
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return self._responses.pop(0) if self._responses else "{}"


def _sample_archive(now: datetime) -> NewsArchive:
    return NewsArchive(
        last_updated=now.isoformat(),
        selected_stories=[
            ArchivedStory(
                story_id="s1",
                title="DeepSeek R2 Open Weights Drop",
                url="https://example.com/deepseek-r2",
                domain="ai",
                bucket="ai_models",
                importance="big_news",
                remark="Major open reasoning release catching frontier models",
                explanation="DeepSeek released open-weight reasoning checkpoints with strong coding benchmarks and Apache licensing.",
                sources=["Hugging Face Blog", "Reddit r/LocalLLaMA"],
                impact_score=91,
                archived_at=(now - timedelta(days=2)).isoformat(),
            ),
            ArchivedStory(
                story_id="s2",
                title="Critical OpenSSL Memory Flaw Patched",
                url="https://example.com/cve-openssl",
                domain="privacy_security",
                bucket="privacy_security",
                importance="big_news",
                remark="Patch Linux servers immediately",
                explanation="A remote heap overflow in TLS parsing affects default server builds; distro security updates shipped today.",
                sources=["BleepingComputer", "LWN.net"],
                impact_score=88,
                archived_at=(now - timedelta(days=1)).isoformat(),
            ),
            ArchivedStory(
                story_id="s3",
                title="Single-Binary Rust Linter Replaces Five Configs",
                url="https://example.com/rust-lint",
                domain="coding",
                bucket="coding_tech",
                importance="good_to_know",
                remark="Fast drop-in speedup for JS/TS repos",
                explanation="Checks monorepos in under a second without plugins.",
                sources=["Hacker News"],
                impact_score=74,
                archived_at=(now - timedelta(days=3)).isoformat(),
            ),
            ArchivedStory(
                story_id="s4",
                title="Show HN: 3D CAD Inside Terminal via Braille Unicode",
                url="https://example.com/tty-cad",
                domain="coding",
                bucket="crazy_builds",
                importance="cool_build",
                remark="Wild terminal rendering flex over SSH",
                explanation="Renders shaded rotating meshes over SSH at 30fps using sub-cell braille pixels.",
                sources=["Hacker News (Show HN)"],
                impact_score=70,
                archived_at=(now - timedelta(days=4)).isoformat(),
            ),
            ArchivedStory(
                story_id="s5",
                title="Proton Experimental Unlocks Anti-Cheat Fixes on Steam Deck",
                url="https://example.com/proton-fix",
                domain="hardware_gaming",
                bucket="hardware_gaming",
                importance="good_to_know",
                remark="Big Linux gaming compatibility win",
                explanation="Valve shipped shader and EasyAntiCheat shims improving handheld frame pacing across major titles.",
                sources=["GamingOnLinux", "Phoronix"],
                impact_score=76,
                archived_at=(now - timedelta(days=2)).isoformat(),
            ),
            ArchivedStory(
                story_id="s6",
                title="Cloud IDE Startup Rehires Laid-Off Core Engineers",
                url="https://example.com/rehire-drama",
                domain="coding",
                bucket="tech_tea",
                importance="nice_to_know",
                remark="Classic post-AI-hype course correction",
                explanation="After betting automation could replace infra support, leadership quietly hired back half the original maintainers.",
                sources=["404 Media"],
                impact_score=65,
                archived_at=(now - timedelta(days=5)).isoformat(),
            ),
        ],
        candidate_pool=[
            CandidateSnapshot(
                cluster_id="c1",
                title="Local SQLite Vector Search Extension Hits 1.0",
                url="https://example.com/sqlite-vec",
                domain="coding",
                sources=["GitHub Breakout Repos", "Simon Willison"],
                snippet="Zero-dependency vector extension runs hybrid FTS + cosine similarity inside one .db file.",
                impact_score=78,
                archived_at=(now - timedelta(days=1)).isoformat(),
            ),
            CandidateSnapshot(
                cluster_id="stale",
                title="Ancient 3-Week Old Story",
                url="https://example.com/old",
                domain="ai",
                sources=["Old Blog"],
                snippet="Should be excluded outside 7d window.",
                impact_score=99,
                archived_at=(now - timedelta(days=12)).isoformat(),
            ),
        ],
    )


def test_weekly_cooldown_blocks_same_week_and_allows_monday_catchup_on_outage(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    cfg = load_radar_config("config/radar.yaml")
    state = WeeklyState()
    sunday = datetime(2026, 12, 13, 17, 7, tzinfo=IST)

    # First run on Sunday succeeds
    assert (
        should_run_weekly_recap(
            state,
            min_hours_between_recaps=cfg.digest.weekly_min_hours_between_recaps,
            timezone_name=cfg.timezone,
            now=sunday,
        ).should_run
        is True
    )
    state.record_recap_sent(now=sunday, timezone_name=cfg.timezone, stories_reviewed=12, window_label="last 1 week")

    # Later Sunday fallback (~1.7h later) & Monday catch-up (~15.7h later, even across ISO week!) stay blocked
    sunday_fallback = datetime(2026, 12, 13, 18, 49, tzinfo=IST)
    monday_fallback = datetime(2026, 12, 14, 8, 47, tzinfo=IST)
    assert (
        should_run_weekly_recap(
            state,
            min_hours_between_recaps=cfg.digest.weekly_min_hours_between_recaps,
            timezone_name=cfg.timezone,
            now=sunday_fallback,
        ).should_run
        is False
    )
    assert (
        should_run_weekly_recap(
            state,
            min_hours_between_recaps=cfg.digest.weekly_min_hours_between_recaps,
            timezone_name=cfg.timezone,
            now=monday_fallback,
        ).should_run
        is False
    )

    # If Sunday missed completely (~7.6 days since previous recap), Monday morning catch-up runs,
    # AND next Sunday (~6d 8h = 152h >= 120h later) snaps right back onto Sunday cleanly!
    missed_prev = WeeklyState(last_weekly_recap_at=sunday.isoformat())
    monday_after_missed_sunday = datetime(2026, 12, 21, 8, 47, tzinfo=IST)
    assert (
        should_run_weekly_recap(
            missed_prev,
            min_hours_between_recaps=cfg.digest.weekly_min_hours_between_recaps,
            timezone_name=cfg.timezone,
            now=monday_after_missed_sunday,
        ).should_run
        is True
    )
    missed_prev.record_recap_sent(
        now=monday_after_missed_sunday,
        timezone_name=cfg.timezone,
        stories_reviewed=10,
        window_label="last 1 week",
    )
    next_sunday = datetime(2026, 12, 27, 17, 7, tzinfo=IST)
    assert (
        should_run_weekly_recap(
            missed_prev,
            min_hours_between_recaps=cfg.digest.weekly_min_hours_between_recaps,
            timezone_name=cfg.timezone,
            now=next_sunday,
        ).should_run
        is True
    )

    # Pure-stdlib YAML + file gate check matches Pydantic config (both with & without PyYAML)
    state_file = tmp_path / "weekly_state.json"
    state.save(state_file)
    assert check_weekly_files_cooldown(weekly_state_path=state_file, now=monday_fallback).should_run is False
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert load_weekly_cooldown_settings("config/radar.yaml") == (
        cfg.timezone,
        cfg.digest.weekly_min_hours_between_recaps,
    )


def test_news_archive_pruning_retains_newest_450_candidates() -> None:
    now = datetime(2026, 12, 13, 17, 0, tzinfo=timezone.utc)
    cands = [
        CandidateSnapshot(
            cluster_id=f"c:{i}",
            title=f"Candidate {i}",
            url=f"https://example.com/{i}",
            domain="coding",
            archived_at=(now - timedelta(minutes=500 - i)).isoformat(),
        )
        for i in range(470)
    ]
    archive = NewsArchive(candidate_pool=cands)
    archive.prune(now, retention_days=14)
    assert len(archive.candidate_pool) == 450
    assert archive.candidate_pool[0].cluster_id == "c:20"
    assert archive.candidate_pool[-1].cluster_id == "c:469"


def test_build_weekly_recap_llm_editorial_and_chunking() -> None:
    now = datetime(2026, 12, 13, 17, 7, tzinfo=IST)
    archive = _sample_archive(now)

    triage_json = json.dumps(
        {
            "big_picture": "Open-weight reasoning models pushed ahead this week alongside critical OpenSSL patches and handheld Linux gaming wins.",
            "selected_ids": [0, 1, 2, 3, 4, 5, 6],
            "watch_next_week": [
                "Update OpenSSL packages across Linux hosts before Monday (ID 1).",
                "Benchmark sqlite-vec if you want local hybrid search in one file (ID 6).",
            ],
        }
    )
    group_a_json = json.dumps(
        {
            "stories": [
                {
                    "id": 0,
                    "bucket": "ai_models",
                    "importance": "big_news",
                    "remark": "Strong open-weight reasoning drop",
                    "explanation": "DeepSeek R2 closed much of the coding gap against frontier closed APIs with Apache-2.0 weights.",
                },
                {
                    "id": 1,
                    "bucket": "coding_tech",
                    "importance": "good_to_know",
                    "remark": "Replaces 5 JS config linters",
                    "explanation": "Single Rust binary validates monorepos in under a second without Node plugin sprawl.",
                },
            ]
        }
    )
    group_b_json = json.dumps(
        {
            "stories": [
                {
                    "id": 0,
                    "bucket": "privacy_security",
                    "importance": "big_news",
                    "remark": "Patch production TLS servers now",
                    "explanation": "Distro packages already shipped fixes for the remote OpenSSL TLS heap flaw.",
                }
            ]
        }
    )

    backend = StubWeeklyBackend([triage_json, group_a_json, group_b_json])
    recap = build_weekly_recap(archive=archive, backend=backend, now=now)

    assert recap.stories_reviewed == 7  # 6 selected + 1 standout candidate (stale filtered out)
    assert recap.api_calls_used == 3
    assert len(recap.messages) >= 1
    assert all(len(m) <= 1950 for m in recap.messages)
    full = "\n\n".join(recap.messages)
    assert "Nora's Weekly AI & Tech Recap" in full
    assert "DeepSeek R2" in full
    assert "Critical OpenSSL Memory Flaw Patched" in full
    assert "Steam Deck" in full
    assert "What to Try or Watch Next Week" in full
    assert "<https://example.com/deepseek-r2>" in full
    assert "Ancient 3-Week Old Story" not in full
    assert "(ID 1)" not in full
    assert "(ID 6)" not in full


def test_build_weekly_recap_fallback_and_empty_archive() -> None:
    now = datetime(2026, 12, 13, 17, 7, tzinfo=IST)
    empty = build_weekly_recap(archive=NewsArchive(), backend=None, now=now)
    assert empty.stories_reviewed == 0
    assert empty.messages == []

    recap = build_weekly_recap(archive=_sample_archive(now), backend=None, max_stories=5, now=now)
    assert recap.stories_reviewed == 7
    assert len(recap.selected_stories) == 5
    full = "\n".join(recap.messages)
    assert "The Week in 60 Seconds" in full
    assert "DeepSeek R2 Open Weights Drop" in full


def test_run_weekly_recap_dry_run_cooldown_skip_and_channel_selection(
    monkeypatch: Any,
    tmp_path: Path,
    capsys: Any,
) -> None:
    now = datetime(2026, 12, 13, 17, 7, tzinfo=IST)
    archive_path = tmp_path / "news_archive.json"
    weekly_state_path = tmp_path / "weekly_state.json"
    _sample_archive(now).save(archive_path)

    # 1. Dry-run previews cleanly and never writes weekly_state.json
    rc_dry = run_weekly_recap(
        dry_run=True,
        no_llm=True,
        archive_state_path=str(archive_path),
        weekly_state_path=str(weekly_state_path),
        now=now,
    )
    assert rc_dry == 0
    assert not weekly_state_path.exists()
    assert "Weekly Chunk 1/" in capsys.readouterr().out

    # 2. Recent weekly_state blocks scheduled run cleanly without needing Discord env
    WeeklyState(last_weekly_recap_at=(now - timedelta(hours=24)).isoformat()).save(weekly_state_path)
    rc_skip = run_weekly_recap(
        dry_run=False,
        force=False,
        no_llm=True,
        archive_state_path=str(archive_path),
        weekly_state_path=str(weekly_state_path),
        now=now,
    )
    assert rc_skip == 0
    assert "[Weekly Recap] skipped (cooldown_active:" in capsys.readouterr().out

    # 3. Live delivery posts to DISCORD_WEEKLY_CHANNEL_ID if set (or falls back to DISCORD_AI_NEWS_CHANNEL_ID)
    sent_posts: list[tuple[str, str]] = []

    class FakeClient:
        def __init__(self, name: str, token: str) -> None:
            self.name = name

        def send_message(self, channel_id: str, *, content: str) -> dict[str, str]:
            sent_posts.append((channel_id, content))
            return {"id": f"m-{len(sent_posts)}"}

    import bot.weekly_recap as wr_mod

    monkeypatch.setenv("NORA_BOT_TOKEN", "nora-tok")
    monkeypatch.setenv("DISCORD_AI_NEWS_CHANNEL_ID", "ch-news")
    monkeypatch.setenv("DISCORD_LOUNGE_CHANNEL_ID", "ch-lounge")
    monkeypatch.setenv("DISCORD_WEEKLY_CHANNEL_ID", "ch-weekly")
    monkeypatch.setattr(wr_mod, "DiscordBotClient", FakeClient)

    rc_live = run_weekly_recap(
        dry_run=False,
        force=True,
        no_llm=True,
        archive_state_path=str(archive_path),
        weekly_state_path=str(weekly_state_path),
        now=now,
        post_delay_seconds=0.0,
    )
    assert rc_live == 0
    assert sent_posts and all(ch == "ch-weekly" for ch, _ in sent_posts)
    saved = WeeklyState.load(weekly_state_path)
    assert saved.last_stories_reviewed == 7
    assert saved.last_weekly_recap_at != ""
