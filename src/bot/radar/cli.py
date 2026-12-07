"""CLI entry point to dry-run or live-run Nora's daily #ai-news edition."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

from bot.config import RuntimeConfig
from bot.discord_client import DiscordAPIError, DiscordBotClient
from bot.env import load_dotenv
from bot.llm import load_llm_config, try_create_news_backend
from bot.radar.config import load_radar_config
from bot.radar.embeddings import EmbedderBackend, create_embedder
from bot.radar.formatter import BUCKET_HEADERS, CATEGORY_HEADERS, HeuristicRadarSummarizer
from bot.radar.models import NewsArchive, RadarState
from bot.radar.pipeline import run_radar


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Nora's daily #ai-news AI & Tech edition.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Post edition message(s) in Discord and save state/archive (default is dry-run).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable OpenRouter/Gemini API calls and preview fast heuristic mode.",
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
        help="Path to persistent radar dedup state JSON.",
    )
    parser.add_argument(
        "--archive-file",
        default="state/news_archive.json",
        help="Path to rolling 14-day news archive JSON.",
    )
    args = parser.parse_args(argv)

    load_dotenv()
    radar_cfg = load_radar_config("config/radar.yaml")
    llm_cfg = load_llm_config("config/llm.yaml")
    state = RadarState.load(args.state_file)
    archive = NewsArchive.load(args.archive_file)

    backend: EmbedderBackend = args.embedder  # type: ignore[assignment]
    embedder = create_embedder(backend)
    api_backend = (
        None
        if args.no_llm
        else try_create_news_backend(
            llm_cfg,
            allow_local_fallback=False,
            max_calls=radar_cfg.digest.max_api_calls,
        )
    )
    backend_label = getattr(api_backend, "backend_name", "heuristic (no API key)")
    print(f"Using embedder={embedder.backend_name} | news_brain={backend_label}")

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
            archive=archive,
            api_backend=api_backend,
            summarizer=HeuristicRadarSummarizer(),
            now=datetime.now(timezone.utc),
            dry_run=not args.live,
        )
    except DiscordAPIError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    ed = res.editorial_report
    rep = res.digest_report
    if ed is not None:
        print(
            f"\n=== #ai-news Daily Editorial Edition (stories={len(ed.stories)}, chunks={len(ed.messages)}, "
            f"clusters={ed.clusters_formed}, api_calls={ed.api_calls_used}/{radar_cfg.digest.max_api_calls}, "
            f"exact_dup={ed.dropped_exact_dup}, sem_dup={ed.dropped_semantic_dup}, stale={ed.dropped_stale}) ==="
        )
        for st in ed.stories:
            print(f"  [{st.importance} | {BUCKET_HEADERS[st.bucket]}] {st.title}")
    else:
        print(
            f"\n=== #ai-news Fallback Digest (selected={len(rep.selected)}, chunks={len(rep.messages)}, "
            f"exact_dup={rep.dropped_exact_dup}, sem_dup={rep.dropped_semantic_dup}, "
            f"below_thresh={rep.dropped_below_threshold}, stale={rep.dropped_stale}) ==="
        )
        for item in rep.selected:
            print(f"  [{CATEGORY_HEADERS[item.category]}] {item.item.title} ({item.item.source_name})")

    if rep.messages:
        print("\n--- Discord Preview ---")
        for i, chunk in enumerate(rep.messages, start=1):
            print(f"\n[Message {i}/{len(rep.messages)} | {len(chunk)} chars]\n{chunk}")
    else:
        print("\n(No new worthwhile items right now — skipped posting.)")

    if res.top_lounge_topic:
        print(f"\nTop lounge hook for Nora: {res.top_lounge_topic}")

    if args.live:
        state.save(args.state_file)
        archive.save(args.archive_file)
        print(f"Saved dedup state to {args.state_file} and archive to {args.archive_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
