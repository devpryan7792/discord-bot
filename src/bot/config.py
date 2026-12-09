"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


BOT_TOKEN_ENV_VARS: dict[str, tuple[str, ...]] = {
    "nora": ("NORA_BOT_TOKEN", "SIGNAL_BOT_TOKEN"),
    "rohan": ("ROHAN_BOT_TOKEN",),
    "zoe": ("ZOE_BOT_TOKEN",),
    "devon": ("DEVON_BOT_TOKEN",),
    "sam": ("SAM_BOT_TOKEN",),
}


@dataclass(frozen=True)
class ChannelsConfig:
    """Discord channel IDs for unified news board and lounge chat."""

    ai_news_id: str
    lounge_id: str
    new_skills_id: str = ""
    weekly_recap_id: str = ""


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated channel IDs and configured bot tokens."""

    channels: ChannelsConfig
    bot_tokens: dict[str, str]

    @classmethod
    def from_env(cls, *, require_all_core: bool = True) -> "RuntimeConfig":
        """Build RuntimeConfig from process environment variables."""
        missing: list[str] = []

        def _get(var_name: str, *, required: bool) -> str:
            val = os.environ.get(var_name, "").strip()
            if required and not val:
                missing.append(var_name)
            return val

        channels = ChannelsConfig(
            ai_news_id=_get("DISCORD_AI_NEWS_CHANNEL_ID", required=require_all_core),
            lounge_id=_get("DISCORD_LOUNGE_CHANNEL_ID", required=True),
            new_skills_id=_get("DISCORD_NEW_SKILLS_CHANNEL_ID", required=False),
            weekly_recap_id=_get("DISCORD_WEEKLY_CHANNEL_ID", required=False),
        )

        core_bots = ("nora", "rohan", "zoe", "devon")
        bot_tokens: dict[str, str] = {}
        for bot_name, env_vars in BOT_TOKEN_ENV_VARS.items():
            token = ""
            for env_var in env_vars:
                val = os.environ.get(env_var, "").strip()
                if val:
                    token = val
                    break
            if require_all_core and bot_name in core_bots and not token:
                missing.append(env_vars[0])
            if token:
                bot_tokens[bot_name] = token

        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

        return cls(channels=channels, bot_tokens=bot_tokens)
