"""Unit tests for .env loading and runtime config validation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bot.config import RuntimeConfig
from bot.env import load_dotenv


def test_load_dotenv_does_not_override_existing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "DISCORD_LOUNGE_CHANNEL_ID=from_dotenv\n"
        "NORA_BOT_TOKEN='from_dotenv_token'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DISCORD_LOUNGE_CHANNEL_ID", "from_github_secret")
    monkeypatch.delenv("NORA_BOT_TOKEN", raising=False)

    load_dotenv(env_file)

    assert os.environ["DISCORD_LOUNGE_CHANNEL_ID"] == "from_github_secret"
    assert os.environ["NORA_BOT_TOKEN"] == "from_dotenv_token"


def test_runtime_config_supports_4_or_5_bots(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "DISCORD_AI_NEWS_CHANNEL_ID",
        "DISCORD_LOUNGE_CHANNEL_ID",
        "NORA_BOT_TOKEN",
        "ROHAN_BOT_TOKEN",
        "ZOE_BOT_TOKEN",
        "DEVON_BOT_TOKEN",
    ):
        monkeypatch.setenv(var, f"val_{var}")
    monkeypatch.delenv("DISCORD_NEW_SKILLS_CHANNEL_ID", raising=False)
    monkeypatch.delenv("SAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SIGNAL_BOT_TOKEN", raising=False)

    cfg_4 = RuntimeConfig.from_env()
    assert set(cfg_4.bot_tokens) == {"nora", "rohan", "zoe", "devon"}
    assert cfg_4.channels.new_skills_id == ""

    monkeypatch.setenv("SAM_BOT_TOKEN", "val_sam")
    cfg_5 = RuntimeConfig.from_env()
    assert set(cfg_5.bot_tokens) == {"nora", "rohan", "zoe", "devon", "sam"}


def test_runtime_config_accepts_legacy_signal_token_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "DISCORD_AI_NEWS_CHANNEL_ID",
        "DISCORD_LOUNGE_CHANNEL_ID",
        "ROHAN_BOT_TOKEN",
        "ZOE_BOT_TOKEN",
        "DEVON_BOT_TOKEN",
    ):
        monkeypatch.setenv(var, f"val_{var}")
    monkeypatch.delenv("NORA_BOT_TOKEN", raising=False)
    monkeypatch.setenv("SIGNAL_BOT_TOKEN", "legacy_sig")

    cfg = RuntimeConfig.from_env()
    assert cfg.bot_tokens["nora"] == "legacy_sig"


def test_runtime_config_raises_on_missing_core_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DISCORD_LOUNGE_CHANNEL_ID", raising=False)
    monkeypatch.delenv("NORA_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SIGNAL_BOT_TOKEN", raising=False)

    with pytest.raises(ValueError, match="DISCORD_LOUNGE_CHANNEL_ID"):
        RuntimeConfig.from_env()
