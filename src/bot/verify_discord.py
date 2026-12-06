"""CLI smoke check to verify bot tokens, channel permissions, and optional live reply test."""

from __future__ import annotations

import argparse
import sys
import time

from bot.config import RuntimeConfig
from bot.discord_client import DiscordAPIError, DiscordBotClient, RateLimiter
from bot.env import load_dotenv


def run_verification(*, post_test: bool = False) -> int:
    """Verify configured Discord bots can authenticate and read channels."""
    load_dotenv()
    cfg = RuntimeConfig.from_env(require_all_core=True)

    shared_limiter = RateLimiter()
    clients: dict[str, DiscordBotClient] = {
        name: DiscordBotClient(name, token, rate_limiter=shared_limiter)
        for name, token in cfg.bot_tokens.items()
    }

    print(f"Checking {len(clients)} configured bot(s)...")
    for name, client in clients.items():
        me = client.get_me()
        username = me.get("username", "unknown")
        user_id = me.get("id", "unknown")
        print(f"  [OK] {name}: authenticated as @{username} (id={user_id})")

        # Verify channel access (403 raises DiscordAuthOrPermissionError if missing View Channel)
        client.fetch_messages(cfg.channels.lounge_id, limit=1)
        print(f"       can access #lounge ({cfg.channels.lounge_id})")

    # Verify Nora (news teller) can access #ai-news
    nora_client = clients["nora"]
    nora_client.fetch_messages(cfg.channels.ai_news_id, limit=1)
    print(f"  [OK] nora can access #ai-news ({cfg.channels.ai_news_id})")

    if post_test:
        print("\nRunning live Option B reply + reaction test in #lounge...")
        msg = nora_client.send_message(
            cfg.channels.lounge_id,
            content="setup check: nora online — waiting on rohan.",
        )
        time.sleep(2.0)
        reply = clients["rohan"].send_message(
            cfg.channels.lounge_id,
            content="rohan online. reply chain works.",
            reply_to_message_id=msg["id"],
        )
        time.sleep(1.5)
        clients["zoe"].add_reaction(cfg.channels.lounge_id, reply["id"], "🙄")
        print("  [OK] Posted Nora -> Rohan inline reply -> Zoe 🙄 reaction.")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Option B Discord bots and permissions.")
    parser.add_argument(
        "--post-test",
        action="store_true",
        help="Post a tiny Signal -> Rohan reply -> Zoe reaction smoke test in #lounge.",
    )
    args = parser.parse_args(argv)
    try:
        return run_verification(post_test=args.post_test)
    except (ValueError, DiscordAPIError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
