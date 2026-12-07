"""CLI & workflow runner for Nora's on-demand /major, /more, and /ask assistant."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timezone

from bot.config import RuntimeConfig
from bot.discord_client import DiscordAPIError, DiscordBotClient
from bot.env import load_dotenv
from bot.llm import load_llm_config, try_create_news_backend
from bot.radar.ask import deliver_ask_result, run_ask_nora
from bot.radar.embeddings import EmbedderBackend, create_embedder
from bot.radar.models import NewsArchive


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ask Nora for /major catch-up, /more picks, or /ask.")
    parser.add_argument("--mode", choices=["major", "more", "ask"], default="major")
    parser.add_argument("--window", default="1w", help="Timeframe like 24h, 48h, 1w, 2w (default: 1w).")
    parser.add_argument(
        "--domain",
        choices=["all", "ai", "coding", "hardware_gaming", "privacy_security"],
        default="all",
    )
    parser.add_argument("--query", default="", help="Question or topic when mode=ask.")
    parser.add_argument("--archive-file", default="state/news_archive.json")
    parser.add_argument("--embedder", choices=["auto", "fastembed", "hash"], default="auto")
    parser.add_argument("--no-llm", action="store_true", help="Disable OpenRouter/Gemini API calls.")
    parser.add_argument("--live", action="store_true", help="Post reply to Discord (channel or interaction).")
    parser.add_argument("--application-id", default=os.getenv("DISCORD_APPLICATION_ID", ""))
    parser.add_argument("--interaction-token", default=os.getenv("DISCORD_INTERACTION_TOKEN", ""))
    args = parser.parse_args(argv)

    load_dotenv()
    llm_cfg = load_llm_config("config/llm.yaml")
    archive = NewsArchive.load(args.archive_file)
    backend: EmbedderBackend = args.embedder  # type: ignore[assignment]
    embedder = create_embedder(backend)
    api_backend = None if args.no_llm else try_create_news_backend(llm_cfg, allow_local_fallback=False, max_calls=4)

    res = run_ask_nora(
        mode=args.mode,
        archive=archive,
        backend=api_backend,
        embedder=embedder,
        window=args.window,
        domain=args.domain,
        query=args.query,
        now=datetime.now(timezone.utc),
    )

    print(f"=== Nora /{res.mode} ({res.window_label}, matches={res.matched_count}, chunks={len(res.messages)}) ===")
    for i, chunk in enumerate(res.messages, start=1):
        print(f"\n[Chunk {i}/{len(res.messages)} | {len(chunk)} chars]\n{chunk}")

    if args.live:
        try:
            runtime_cfg = RuntimeConfig.from_env(require_all_core=False)
            if "nora" not in runtime_cfg.bot_tokens:
                raise ValueError("Missing NORA_BOT_TOKEN")
            nora_client = DiscordBotClient("nora", runtime_cfg.bot_tokens["nora"])
            deliver_ask_result(
                result=res,
                nora_client=nora_client,
                channel_id=runtime_cfg.channels.ai_news_id,
                application_id=args.application_id.strip(),
                interaction_token=args.interaction_token.strip(),
            )
            print("Delivered Nora reply to Discord.")
        except (ValueError, DiscordAPIError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
