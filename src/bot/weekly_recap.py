"""CLI & workflow runner for Nora's Sunday/Monday Weekly AI & Tech Recap."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Callable

from bot.config import RuntimeConfig
from bot.discord_client import DiscordAPIError, DiscordBotClient
from bot.env import load_dotenv
from bot.llm import load_llm_config, try_create_news_backend
from bot.radar.config import load_radar_config
from bot.radar.models import NewsArchive, WeeklyState
from bot.radar.weekly import build_weekly_recap, should_run_weekly_recap

logger = logging.getLogger(__name__)


def run_weekly_recap(
    *,
    dry_run: bool = False,
    force: bool = False,
    no_llm: bool = False,
    window: str = "1w",
    radar_config_path: str = "config/radar.yaml",
    archive_state_path: str = "state/news_archive.json",
    weekly_state_path: str = "state/weekly_state.json",
    llm_config_path: str = "config/llm.yaml",
    now: datetime | None = None,
    post_delay_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Execute Nora's weekly Week-in-Review recap and deliver chunks to Discord."""
    load_dotenv()
    current = now or datetime.now(timezone.utc)
    radar_cfg = load_radar_config(radar_config_path)
    weekly_state = WeeklyState.load(weekly_state_path)

    gate = should_run_weekly_recap(
        weekly_state,
        min_hours_between_recaps=radar_cfg.digest.weekly_min_hours_between_recaps,
        timezone_name=radar_cfg.timezone,
        now=current,
    )
    if not dry_run and not force and not gate.should_run:
        print(f"[Weekly Recap] skipped ({gate.reason})")
        return 0

    nora_client: DiscordBotClient | None = None
    target_channel = ""
    if not dry_run:
        runtime_cfg = RuntimeConfig.from_env(require_all_core=False)
        token = runtime_cfg.bot_tokens.get("nora", "")
        target_channel = runtime_cfg.channels.weekly_recap_id or runtime_cfg.channels.ai_news_id
        if not token or not target_channel:
            raise ValueError(
                "NORA_BOT_TOKEN and DISCORD_AI_NEWS_CHANNEL_ID (or DISCORD_WEEKLY_CHANNEL_ID) are required"
            )
        nora_client = DiscordBotClient("nora", token)

    archive = NewsArchive.load(archive_state_path)
    llm_cfg = load_llm_config(llm_config_path)
    api_backend = (
        None
        if no_llm
        else try_create_news_backend(llm_cfg, allow_local_fallback=False, max_calls=6)
    )

    result = build_weekly_recap(
        archive=archive,
        backend=api_backend,
        window=window,
        max_stories=radar_cfg.digest.weekly_max_stories,
        timezone_name=radar_cfg.timezone,
        now=current,
    )

    print(
        f"[#ai-news Weekly Recap] range='{result.date_range_label}' reviewed={result.stories_reviewed} "
        f"selected={len(result.selected_stories)} chunks={len(result.messages)} api_calls={result.api_calls_used}/6"
    )

    if dry_run:
        if not result.messages:
            print("[Weekly Dry-Run] Archive has no stories in the requested weekly window yet.")
        for idx, chunk in enumerate(result.messages, start=1):
            print(f"\n--- Weekly Chunk {idx}/{len(result.messages)} ({len(chunk)} chars) ---\n{chunk}")
        return 0

    if not result.messages:
        print("[Weekly Recap] No stories in weekly archive window; skipped posting cleanly.")
        return 0

    assert nora_client is not None
    for idx, chunk in enumerate(result.messages):
        if idx > 0 and post_delay_seconds > 0:
            sleep_fn(post_delay_seconds)
        nora_client.send_message(target_channel, content=chunk)

    weekly_state.record_recap_sent(
        now=current,
        timezone_name=radar_cfg.timezone,
        stories_reviewed=result.stories_reviewed,
        window_label=result.window_label,
    )
    weekly_state.save(weekly_state_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Nora's Sunday/Monday Weekly AI & Tech Recap.")
    parser.add_argument("--dry-run", action="store_true", help="Preview without posting to Discord or saving state.")
    parser.add_argument("--force", action="store_true", help="Bypass weekly cooldown check for manual runs.")
    parser.add_argument("--no-llm", action="store_true", help="Disable OpenRouter/Gemini API calls and use deterministic layout.")
    parser.add_argument("--window", default="1w", help="Archive lookback window (default: 1w).")
    args = parser.parse_args(argv)

    try:
        return run_weekly_recap(
            dry_run=args.dry_run,
            force=args.force,
            no_llm=args.no_llm,
            window=args.window,
        )
    except (ValueError, DiscordAPIError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
