"""Shared stdlib-only cooldown gate ensuring the Sunday Weekly Recap fires once per week."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from bot.lounge_cooldown import hours_since_timestamp


@dataclass(frozen=True)
class WeeklyCooldownDecision:
    """Decision whether a scheduled Sunday/Monday weekly recap run should execute."""

    should_run: bool
    reason: str
    elapsed_hours: float | None = None


def evaluate_weekly_cooldown(
    *,
    last_weekly_recap_at: str,
    min_hours_between_recaps: float,
    timezone_name: str,
    now: datetime,
) -> WeeklyCooldownDecision:
    """Ensure fallback Sunday/Monday crons never double-post within the same week."""
    elapsed = hours_since_timestamp(last_weekly_recap_at, timezone_name, now)
    if elapsed is not None and 0.0 <= elapsed < min_hours_between_recaps:
        return WeeklyCooldownDecision(
            should_run=False,
            reason=f"cooldown_active:{elapsed:.1f}h<{min_hours_between_recaps:.1f}h",
            elapsed_hours=elapsed,
        )
    return WeeklyCooldownDecision(
        should_run=True,
        reason="ready",
        elapsed_hours=elapsed,
    )


def load_weekly_cooldown_settings(path: str | Path = "config/radar.yaml") -> tuple[str, float]:
    """Read (timezone, weekly_min_hours_between_recaps) with pure-stdlib fallback for CI gates."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(raw) or {}
        tz = str(parsed.get("timezone", "Asia/Kolkata"))
        digest = parsed.get("digest") or {}
        min_hours = float(digest.get("weekly_min_hours_between_recaps", 120.0))
        return tz, min_hours
    except ImportError:
        tz_match = re.search(r"^timezone:\s*([^\s#]+)", raw, re.MULTILINE)
        hours_match = re.search(
            r"^\s*weekly_min_hours_between_recaps:\s*([0-9]+(?:\.[0-9]+)?)",
            raw,
            re.MULTILINE,
        )
        tz = tz_match.group(1).strip("'\"") if tz_match else "Asia/Kolkata"
        min_hours = float(hours_match.group(1)) if hours_match else 120.0
        return tz, min_hours


def check_weekly_files_cooldown(
    *,
    weekly_state_path: str | Path = "state/weekly_state.json",
    radar_config_path: str | Path = "config/radar.yaml",
    now: datetime | None = None,
) -> WeeklyCooldownDecision:
    """Evaluate weekly recap cooldown gate directly from state JSON and radar config YAML."""
    current = now or datetime.now(timezone.utc)
    tz, min_hours = load_weekly_cooldown_settings(radar_config_path)

    state_file = Path(weekly_state_path)
    data = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    return evaluate_weekly_cooldown(
        last_weekly_recap_at=str(data.get("last_weekly_recap_at", "") or ""),
        min_hours_between_recaps=min_hours,
        timezone_name=tz,
        now=current,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Weekly Recap cooldown gate.")
    parser.add_argument("--weekly-state", default="state/weekly_state.json")
    parser.add_argument("--radar-config", default="config/radar.yaml")
    parser.add_argument("--github-output", default="")
    args = parser.parse_args(argv)

    decision = check_weekly_files_cooldown(
        weekly_state_path=args.weekly_state,
        radar_config_path=args.radar_config,
    )
    print(f"[Weekly Gate] should_run={str(decision.should_run).lower()} reason={decision.reason}")

    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8") as fh:
            fh.write(f"should_run={'true' if decision.should_run else 'false'}\n")
            fh.write(f"reason={decision.reason}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
