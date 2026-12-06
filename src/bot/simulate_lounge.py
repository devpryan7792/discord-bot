"""Offline CLI simulator to preview Pac-Man ghost rules across scheduled runs."""

from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from bot.lounge_engine import (
    LoungeEngine,
    RuleTemplateDialogueGenerator,
    RunStats,
    get_time_phase,
    is_persona_active,
)
from bot.personas import load_personas_config
from bot.state import LoungeState


def simulate_runs(
    *,
    runs: int = 4,
    bots: list[str] | None = None,
    seed: int = 42,
    radar_topic: str | None = "Tiny MCP-to-SQLite bridge",
    personas_path: str = "config/personas.yaml",
    ignore_schedule: bool = False,
) -> None:
    """Simulate scheduled #lounge time windows in terminal without touching Discord."""
    rules = load_personas_config(personas_path)
    engine = LoungeEngine(rules)
    generator = RuleTemplateDialogueGenerator()
    rng = random.Random(seed)
    state = LoungeState()

    active_bots = bots or list(rules.personas.keys())
    tz = ZoneInfo(rules.timezone)
    base_day = datetime(2026, 12, 6, 0, 0, tzinfo=tz)
    slots = [
        timedelta(hours=9, minutes=29),   # Morning: Nora + Rohan + Sam
        timedelta(hours=14, minutes=43),  # Afternoon: Nora + Rohan + Zoe + Sam
        timedelta(hours=19, minutes=37),  # Evening: Everyone
        timedelta(hours=23, minutes=23),  # Late night: Zoe + Devon + Sam (Rohan asleep)
    ]

    msg_counter = 1
    for run_idx in range(runs):
        now = base_day + timedelta(days=run_idx // len(slots)) + slots[run_idx % len(slots)]
        phase = get_time_phase(now, rules.timezone)
        awake = (
            list(active_bots)
            if ignore_schedule
            else [b for b in active_bots if is_persona_active(rules.personas[b], now, rules.timezone)]
        )
        run_stats = RunStats()
        topic = radar_topic if run_idx == 0 else None

        print(
            f"\n=== Run {run_idx + 1} ({now.strftime('%Y-%m-%d %H:%M %Z')} · {phase}) "
            f"awake={awake} ==="
        )
        while True:
            action = engine.plan_next_action(
                state,
                run_stats,
                active_bots,
                now,
                radar_topic=topic,
                ignore_schedule=ignore_schedule,
                rng=rng,
            )
            if action.kind == "stop" or action.speaker is None:
                print(
                    f"  [STOP: {action.reason} | today={state.messages_today}/"
                    f"{rules.rate_limits.daily_message_cap} | tech_streak={state.tech_streak}]"
                )
                break

            persona = rules.personas[action.speaker]
            rel = persona.attitude_toward.get(action.target_bot) if action.target_bot else None

            if action.kind == "reaction":
                print(
                    f"  * {persona.display_name} reacted {action.emoji} to "
                    f"{action.target_bot} ({action.tone}) [{action.reason}]"
                )
                engine.apply_action_result(state, run_stats, action)
                continue

            line = generator.generate_line(
                action=action,
                persona=persona,
                relationship=rel,
                recent_history=state.history[-5:],
                time_phase=phase,
                radar_topic=topic,
                rng=rng,
            )
            msg_id = f"sim-{msg_counter}"
            msg_counter += 1
            reply_tag = f" -> reply to {action.target_bot}" if action.kind == "reply" else ""
            print(f"  [{persona.display_name}{reply_tag} | {action.tone} | {action.reason}]")
            print(f"    {line}")

            engine.apply_action_result(
                state,
                run_stats,
                action,
                message_id=msg_id,
                content=line,
                timestamp=now.isoformat(),
                topic=topic or "",
            )
            if action.mode == "radar_drop":
                topic = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulate Pac-Man ghost rules offline.")
    parser.add_argument("--runs", type=int, default=4, help="Number of scheduled runs to simulate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable simulations.")
    parser.add_argument("--four-bots", action="store_true", help="Simulate without Sam (4-bot mode).")
    parser.add_argument("--ignore-schedule", action="store_true", help="Keep all bots awake in all slots.")
    args = parser.parse_args(argv)
    bots = ["nora", "rohan", "zoe", "devon"] if args.four_bots else None
    simulate_runs(runs=args.runs, bots=bots, seed=args.seed, ignore_schedule=args.ignore_schedule)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
