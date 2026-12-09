"""Shared stdlib-only burst cooldown gate for #lounge scheduling and CLI pre-checks."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class CooldownDecision:
    """Result of evaluating whether a scheduled #lounge burst should run now."""

    should_run: bool
    reason: str
    bursts_today: int
    max_bursts_per_day: int
    elapsed_hours: float | None = None


def hours_since_timestamp(iso_ts: str, timezone_name: str, now: datetime) -> float | None:
    """Return elapsed hours between an ISO-8601 timestamp string and `now`, or None if invalid/missing."""
    if not iso_ts:
        return None
    tz = ZoneInfo(timezone_name)
    local_now = now.astimezone(tz)
    try:
        parsed = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=tz)
        return (local_now - parsed.astimezone(tz)).total_seconds() / 3600.0
    except ValueError:
        return None


def evaluate_burst_cooldown(
    *,
    date_str: str,
    bursts_today: int,
    last_burst_at: str,
    max_bursts_per_day: int,
    min_hours_between_bursts: float,
    timezone_name: str,
    now: datetime,
) -> CooldownDecision:
    """Enforce daily burst cap and minimum gap between consecutive live bursts."""
    tz = ZoneInfo(timezone_name)
    local_now = now.astimezone(tz)
    today = local_now.date().isoformat()
    effective_bursts = bursts_today if date_str == today else 0
    elapsed_hours = hours_since_timestamp(last_burst_at, timezone_name, now)

    if elapsed_hours is not None and 0.0 <= elapsed_hours < min_hours_between_bursts:
        return CooldownDecision(
            should_run=False,
            reason=f"cooldown_active:{elapsed_hours:.2f}h<{min_hours_between_bursts:.2f}h",
            bursts_today=effective_bursts,
            max_bursts_per_day=max_bursts_per_day,
            elapsed_hours=elapsed_hours,
        )

    if effective_bursts >= max_bursts_per_day:
        return CooldownDecision(
            should_run=False,
            reason=f"max_bursts_per_day_reached:{effective_bursts}/{max_bursts_per_day}",
            bursts_today=effective_bursts,
            max_bursts_per_day=max_bursts_per_day,
            elapsed_hours=elapsed_hours,
        )

    return CooldownDecision(
        should_run=True,
        reason=f"ready:bursts={effective_bursts}/{max_bursts_per_day}",
        bursts_today=effective_bursts,
        max_bursts_per_day=max_bursts_per_day,
        elapsed_hours=elapsed_hours,
    )


def load_cooldown_settings_from_yaml(path: str | Path = "config/personas.yaml") -> tuple[str, int, float]:
    """Read (timezone, max_bursts_per_day, min_hours_between_bursts) without third-party YAML deps."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(raw) or {}
        tz = str(parsed.get("timezone", "Asia/Kolkata"))
        limits = parsed.get("rate_limits") or {}
        max_bursts = int(limits.get("max_bursts_per_day", 5))
        min_hours = float(limits.get("min_hours_between_bursts", 2.8))
        return tz, max_bursts, min_hours
    except ImportError:
        tz_match = re.search(r"^timezone:\s*([^\s#]+)", raw, re.MULTILINE)
        burst_match = re.search(r"^\s*max_bursts_per_day:\s*(\d+)", raw, re.MULTILINE)
        hours_match = re.search(r"^\s*min_hours_between_bursts:\s*([0-9]+(?:\.[0-9]+)?)", raw, re.MULTILINE)
        tz = tz_match.group(1).strip("'\"") if tz_match else "Asia/Kolkata"
        max_bursts = int(burst_match.group(1)) if burst_match else 5
        min_hours = float(hours_match.group(1)) if hours_match else 2.8
        return tz, max_bursts, min_hours


def check_files_cooldown(
    *,
    chat_state_path: str | Path = "state/chat_state.json",
    personas_path: str | Path = "config/personas.yaml",
    now: datetime | None = None,
) -> CooldownDecision:
    """Evaluate cooldown gate directly from state JSON and config YAML files."""
    current = now or datetime.now(timezone.utc)
    tz, max_bursts, min_hours = load_cooldown_settings_from_yaml(personas_path)

    state_file = Path(chat_state_path)
    if state_file.is_file():
        data = json.loads(state_file.read_text(encoding="utf-8"))
    else:
        data = {}

    return evaluate_burst_cooldown(
        date_str=str(data.get("date_str", "")),
        bursts_today=int(data.get("bursts_today", 0) or 0),
        last_burst_at=str(data.get("last_burst_at", "") or ""),
        max_bursts_per_day=max_bursts,
        min_hours_between_bursts=min_hours,
        timezone_name=tz,
        now=current,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check #lounge burst cooldown gate.")
    parser.add_argument("--chat-state", default="state/chat_state.json")
    parser.add_argument("--personas", default="config/personas.yaml")
    parser.add_argument("--github-output", default="")
    args = parser.parse_args(argv)

    decision = check_files_cooldown(
        chat_state_path=args.chat_state,
        personas_path=args.personas,
    )
    print(f"[Lounge Gate] should_run={str(decision.should_run).lower()} reason={decision.reason}")

    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8") as fh:
            fh.write(f"should_run={'true' if decision.should_run else 'false'}\n")
            fh.write(f"reason={decision.reason}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
