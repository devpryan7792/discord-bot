"""CLI entry point to dry-run or live-run the unified #ai-news board."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

from bot.config import RuntimeConfig
from bot.discord_client import DiscordAPIError, DiscordBotClient
from bot.env import load_dotenv
from bot.radar.config import load_radar_config
from bot.radar.embeddings import EmbedderBackend, create_embedder
from bot.radar.models import RadarState
from bot.radar.pipeline import run_radar


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Nora's live #ai-news board.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Post/edit/retire cards in Discord and save state (default is dry-run).",
    )
    parser.add_argument(
        "--reset-board",
        action="store_true",
        help="Delete current active board Discord messages and reset active_board + today count.",
    )
    parser.add_argument(
        "--embedder",
        choices=["auto", "fastembed", "hash"],
        default="auto",
        help="Embedding backend to use (default: auto).",
    )
    parser.add_argument(
        "--state-file",
        default="state/radar_state.json",
        help="Path to persistent radar & board state JSON.",
    )
    args = parser.parse_args(argv)

    load_dotenv()
    radar_cfg = load_radar_config("config/radar.yaml")
    state = RadarState.load(args.state_file)

    if args.reset_board:
        runtime_cfg = RuntimeConfig.from_env(require_all_core=False)
        nora_client = DiscordBotClient("nora", runtime_cfg.bot_tokens["nora"])
        deleted = 0
        for card in state.active_board:
            if card.discord_message_id and nora_client.delete_message(
                runtime_cfg.channels.ai_news_id,
                card.discord_message_id,
            ):
                deleted += 1
        state.active_board = []
        state.posts_today_by_channel["ai_news"] = 0
        state.save(args.state_file)
        print(f"Cleared active board ({deleted} Discord message(s) deleted) and reset today's post counter.")
        return 0
    backend: EmbedderBackend = args.embedder  # type: ignore[assignment]
    embedder = create_embedder(backend)
    print(f"Using embedder backend: {embedder.backend_name}")

    nora_client: DiscordBotClient | None = None
    channel_map: dict[str, str] = {}

    if args.live:
        try:
            runtime_cfg = RuntimeConfig.from_env(require_all_core=False)
            if "nora" not in runtime_cfg.bot_tokens:
                raise ValueError("Missing NORA_BOT_TOKEN")
            if not runtime_cfg.channels.ai_news_id:
                raise ValueError("Missing DISCORD_AI_NEWS_CHANNEL_ID")
            nora_client = DiscordBotClient("nora", runtime_cfg.bot_tokens["nora"])
            channel_map = {"ai_news": runtime_cfg.channels.ai_news_id}
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1

    try:
        res = run_radar(
            radar_cfg=radar_cfg,
            state=state,
            embedder=embedder,
            nora_client=nora_client,
            channel_id_map=channel_map,
            now=datetime.now(timezone.utc),
            dry_run=not args.live,
        )
    except DiscordAPIError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    rep = res.board_report
    print(
        f"\n=== #ai-news Board (added={len(rep.added)}, surged={len(rep.surged)}, "
        f"cooled={len(rep.cooled)}, expired={len(rep.expired)}, "
        f"read={len(rep.newly_read)}, stale={rep.dropped_stale}, "
        f"source_cap={rep.dropped_source_cap}, "
        f"active_now={len(state.active_board) if args.live else 'dry'}) ==="
    )
    for title in rep.newly_read:
        print(f"  [✓ READ] {title}")
    for title, old_s, new_s in rep.surged:
        print(f"  [+{new_s - old_s} ▲ -> {new_s}] {title}")
    for title, old_s, new_s in rep.cooled:
        print(f"  [-{old_s - new_s} ▼ -> {new_s}] {title}")
    for title in rep.expired:
        print(f"  [0 EXPIRED] {title}")
    for evicted, new_title in rep.replaced:
        print(f"  [REPLACED] '{evicted}' -> '{new_title}'")
    for title, score in rep.added:
        print(f"  [NEW · Score {score}] {title}")

    if res.top_lounge_topic:
        print(f"\nTop lounge hook for Nora: {res.top_lounge_topic}")

    if args.live:
        state.save(args.state_file)
        print(f"Saved board state to {args.state_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
