"""One-command installer registering Discord slash commands (/major, /more, /ask) for Nora."""

from __future__ import annotations

import argparse
import os
import sys

from bot.config import RuntimeConfig
from bot.discord_client import DiscordAPIError, DiscordBotClient
from bot.env import load_dotenv

_WINDOW_CHOICES = [
    {"name": "24 hours (quick check)", "value": "24h"},
    {"name": "48 hours", "value": "48h"},
    {"name": "1 week (exam catch-up)", "value": "1w"},
    {"name": "2 weeks", "value": "2w"},
]

_DOMAIN_CHOICES = [
    {"name": "All domains", "value": "all"},
    {"name": "AI & Models", "value": "ai"},
    {"name": "Coding, Builds & Tools", "value": "coding"},
    {"name": "Hardware, Gaming & Linux/FOSS", "value": "hardware_gaming"},
    {"name": "Privacy, Security & Blow-Ups", "value": "privacy_security"},
]

NORA_SLASH_COMMANDS = [
    {
        "name": "major",
        "description": "Catch up on major developments (or verify nothing critical broke during exams)",
        "options": [
            {
                "name": "window",
                "description": "Lookback timeframe (e.g. 24h, 48h, 1w, 2w)",
                "type": 3,
                "required": False,
                "choices": _WINDOW_CHOICES,
            },
            {
                "name": "domain",
                "description": "Optional domain focus",
                "type": 3,
                "required": False,
                "choices": _DOMAIN_CHOICES,
            },
        ],
    },
    {
        "name": "more",
        "description": "Get bonus deeper updates that didn't fit in the main daily edition",
        "options": [
            {
                "name": "domain",
                "description": "Topic domain",
                "type": 3,
                "required": False,
                "choices": _DOMAIN_CHOICES,
            },
            {
                "name": "window",
                "description": "Lookback timeframe",
                "type": 3,
                "required": False,
                "choices": _WINDOW_CHOICES,
            },
        ],
    },
    {
        "name": "ask",
        "description": "Ask Nora about any recent launch, technique, privacy alert, or repo",
        "options": [
            {
                "name": "question",
                "description": "What do you want explained or looked up?",
                "type": 3,
                "required": True,
            },
            {
                "name": "window",
                "description": "Lookback timeframe",
                "type": 3,
                "required": False,
                "choices": _WINDOW_CHOICES,
            },
        ],
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register Nora's Discord slash commands.")
    parser.add_argument(
        "--guild-id",
        default=os.getenv("DISCORD_GUILD_ID", ""),
        help="Optional Server/Guild ID for instant propagation (omit for global commands).",
    )
    args = parser.parse_args(argv)

    load_dotenv()
    try:
        runtime_cfg = RuntimeConfig.from_env(require_all_core=False)
        token = runtime_cfg.bot_tokens.get("nora", "")
        if not token:
            raise ValueError("Missing NORA_BOT_TOKEN")
        client = DiscordBotClient("nora", token)
        app_info = client.get_application_info()
        app_id = str(app_info["id"])
        verify_key = str(app_info.get("verify_key") or "")
        registered = client.register_slash_commands(
            app_id,
            NORA_SLASH_COMMANDS,
            guild_id=args.guild_id.strip() or None,
        )
    except (ValueError, DiscordAPIError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    scope = f"guild {args.guild_id}" if args.guild_id else "global (takes up to 1h to sync)"
    print(f"Registered {len(registered)} command(s) on {scope}: {[c.get('name') for c in registered]}")
    print(f"Application ID: {app_id}")
    if verify_key:
        print(f"Discord Public Key (for optional Cloudflare Worker): {verify_key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
