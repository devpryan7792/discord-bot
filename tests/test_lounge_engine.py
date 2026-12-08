"""Deterministic unit tests for the Pac-Man ghost rule and rate-limit engine."""

from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from bot.lounge_cooldown import evaluate_burst_cooldown, load_cooldown_settings_from_yaml
from bot.lounge_engine import (
    LoungeEngine,
    RuleTemplateDialogueGenerator,
    RunStats,
    TurnAction,
    is_persona_active,
    run_lounge_burst,
    select_prompt_history,
    should_run_lounge_burst,
)
from bot.personas import load_personas_config
from bot.state import ChatMessage, LoungeState, PendingHandoff

IST = ZoneInfo("Asia/Kolkata")
ALL_FIVE = ["nora", "rohan", "zoe", "devon", "sam"]
CORE_FOUR = ["nora", "rohan", "zoe", "devon"]


def _load_engine() -> LoungeEngine:
    return LoungeEngine(load_personas_config("config/personas.yaml"))


def test_nora_waits_for_rohan_and_rohan_always_replies() -> None:
    engine = _load_engine()
    state = LoungeState()
    stats = RunStats()
    now = datetime(2026, 12, 6, 9, 15, tzinfo=IST)

    # Simulate Nora posting first
    nora_action = engine.plan_next_action(state, stats, ALL_FIVE, now, radar_topic="Qwen3-mini", rng=random.Random(0))
    if nora_action.speaker != "nora":
        # Explicitly trigger Nora's turn to test the lock invariant directly
        nora_action = engine.plan_next_action(state, stats, ["nora"], now, radar_topic="Qwen3-mini")

    assert nora_action.speaker == "nora"
    engine.apply_action_result(
        state,
        stats,
        nora_action,
        message_id="msg-nora-1",
        content="saw Qwen3-mini drop",
        timestamp=now.isoformat(),
    )

    # Lock is now set: Nora MUST NOT be eligible until Rohan replies
    assert state.pending_handoff is not None
    assert state.pending_handoff.waiting_bot == "nora"
    assert state.pending_handoff.required_responder == "rohan"
    assert "nora" not in engine.eligible_bots(state, stats, ALL_FIVE)

    # Even if Zoe/Devon/Sam are passed before Rohan, Rohan gets top priority reply
    next_action = engine.plan_next_action(state, stats, ALL_FIVE, now, rng=random.Random(1))
    assert next_action.kind == "reply"
    assert next_action.speaker == "rohan"
    assert next_action.target_bot == "nora"
    assert next_action.target_message_id == "msg-nora-1"
    assert next_action.tone == "practical_skeptic"

    engine.apply_action_result(
        state,
        stats,
        next_action,
        message_id="msg-rohan-1",
        content="cool until prod breaks",
        timestamp=now.isoformat(),
    )
    assert state.pending_handoff is None


def test_zoe_attitude_flips_annoyed_vs_rohan_and_hyped_vs_devon() -> None:
    engine = _load_engine()
    now = datetime(2026, 12, 6, 15, 0, tzinfo=IST)

    # After Rohan speaks -> Zoe is annoyed_uncool
    state_after_rohan = LoungeState(
        date_str="2026-12-06",
        last_speaker="rohan",
        last_message_id="m1",
        history=[ChatMessage(message_id="m1", speaker="rohan", content="jira", timestamp=now.isoformat())],
    )
    action_vs_rohan = engine.plan_next_action(
        state_after_rohan,
        RunStats(messages_sent=1),
        ["rohan", "zoe"],
        now,
        rng=random.Random(99),  # 0.41 > 0.35 reaction prob -> text reply
    )
    assert action_vs_rohan.speaker == "zoe"
    assert action_vs_rohan.tone == "annoyed_uncool"

    # After Devon speaks -> Zoe is super_enthusiastic
    state_after_devon = LoungeState(
        date_str="2026-12-06",
        last_speaker="devon",
        last_message_id="m2",
        history=[ChatMessage(message_id="m2", speaker="devon", content="sqlite", timestamp=now.isoformat())],
    )
    action_vs_devon = engine.plan_next_action(
        state_after_devon,
        RunStats(messages_sent=1),
        ["devon", "zoe"],
        now,
        rng=random.Random(99),
    )
    assert action_vs_devon.speaker == "zoe"
    assert action_vs_devon.tone == "super_enthusiastic"


def test_clyde_scatter_triggers_at_tech_streak_3_and_resets_streak() -> None:
    engine = _load_engine()
    now = datetime(2026, 12, 6, 20, 0, tzinfo=IST)
    state = LoungeState(
        date_str="2026-12-06",
        tech_streak=3,
        last_speaker="devon",
        last_message_id="m3",
        history=[
            ChatMessage(message_id="m1", speaker="rohan", content="k8s", timestamp=now.isoformat()),
            ChatMessage(message_id="m2", speaker="zoe", content="rag", timestamp=now.isoformat()),
            ChatMessage(message_id="m3", speaker="devon", content="sqlite", timestamp=now.isoformat()),
        ],
    )
    stats = RunStats(messages_sent=1)

    action = engine.plan_next_action(state, stats, ALL_FIVE, now, rng=random.Random(7))
    assert action.speaker == "sam"
    assert action.mode == "scatter_offtopic"
    assert action.is_tech is False

    engine.apply_action_result(
        state,
        stats,
        action,
        message_id="m4",
        content="go eat noodles",
        timestamp=now.isoformat(),
    )
    assert state.tech_streak == 0


def test_daily_cap_and_date_rollover_and_four_bot_mode() -> None:
    engine = _load_engine()
    day1 = datetime(2026, 12, 6, 23, 30, tzinfo=IST)
    day2 = day1 + timedelta(hours=1)  # crosses midnight to 2026-12-07 00:30 IST

    state = LoungeState(
        date_str="2026-12-06",
        messages_today=engine.rules.rate_limits.daily_message_cap,
    )
    stop_action = engine.plan_next_action(state, RunStats(), CORE_FOUR, day1)
    assert stop_action.kind == "stop"
    assert stop_action.reason == "daily_message_cap_reached"

    # Crossing midnight IST resets daily budget automatically
    next_day_action = engine.plan_next_action(state, RunStats(), CORE_FOUR, day2, rng=random.Random(5))
    assert next_day_action.kind != "stop"
    assert state.date_str == "2026-12-07"
    assert state.messages_today == 0


def test_never_repeats_same_speaker_twice_in_a_row_and_enforces_burst_cap() -> None:
    engine = _load_engine()
    state = LoungeState()
    generator = RuleTemplateDialogueGenerator()
    now = datetime(2026, 12, 6, 14, 0, tzinfo=IST)
    rng = random.Random(123)

    posted: list[tuple[str, str, str | None]] = []

    class FakeClient:
        def __init__(self, name: str) -> None:
            self.name = name

        def send_message(self, channel_id: str, *, content: str, reply_to_message_id: str | None = None):
            msg_id = f"msg-{len(posted) + 1}"
            posted.append((self.name, content, reply_to_message_id))
            return {"id": msg_id}

        def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> None:
            pass

    clients = {name: FakeClient(name) for name in ALL_FIVE}
    executed = run_lounge_burst(
        engine=engine,
        state=state,
        clients=clients,  # type: ignore[arg-type]
        channel_id="lounge-1",
        generator=generator,
        now=now,
        radar_topic="New local MCP runner",
        rng=rng,
        sleep_fn=lambda _: None,
    )

    assert len(posted) <= engine.rules.rate_limits.per_run_max_messages
    assert len(posted) >= 1
    assert any(a.kind in ("message", "reply") for a in executed)
    for prev, curr in zip(posted, posted[1:]):
        assert prev[0] != curr[0], "No bot may send two messages back-to-back"


def test_state_roundtrip_persistence(tmp_path: Path) -> None:
    state_path = tmp_path / "chat_state.json"
    original = LoungeState(
        date_str="2026-12-06",
        messages_today=4,
        tech_streak=2,
        last_speaker="nora",
        last_message_id="msg-1",
        pending_handoff=PendingHandoff(
            waiting_bot="nora",
            required_responder="rohan",
            message_id="msg-1",
            topic="mcp",
        ),
    )
    original.save(state_path)

    loaded = LoungeState.load(state_path)
    assert loaded == original


def test_offtopic_reply_keeps_nora_quiet_and_avoids_false_tech_streak() -> None:
    engine = _load_engine()
    now = datetime(2026, 12, 6, 18, 0, tzinfo=IST)
    state = LoungeState(
        date_str="2026-12-06",
        tech_streak=0,
        last_speaker="sam",
        last_message_id="m-sam",
        history=[
            ChatMessage(
                message_id="m-sam",
                speaker="sam",
                content="making noodles instead of coding",
                timestamp=now.isoformat(),
                is_tech=False,
                tone="gentle_defuser",
            )
        ],
    )
    stats = RunStats(messages_sent=1)

    for seed in range(15):
        action = engine.plan_next_action(state, stats, ALL_FIVE, now, rng=random.Random(seed))
        assert action.speaker != "nora", "Nora (herald) should stay out of off-topic banter"
        assert action.is_tech is False
        assert action.tone in ("tired_friendly", "chill_friendly", "nods_along")

    # Even if ONLY Nora remains eligible, off-topic chat stops cleanly instead of forcing Nora in
    stop_action = engine.plan_next_action(state, stats, ["nora"], now, rng=random.Random(0))
    assert stop_action.kind == "stop"
    assert stop_action.reason == "no_eligible_offtopic_bots"


def test_active_hours_wrap_around_midnight_and_defer_handoff_until_awake() -> None:
    rules = load_personas_config("config/personas.yaml")
    engine = LoungeEngine(rules)

    # 23:23 IST: Rohan (8..22) and Nora (8..21) are asleep; Zoe (11..2), Devon (15..4), Sam (9..2) awake
    late_night = datetime(2026, 12, 6, 23, 23, tzinfo=IST)
    assert is_persona_active(rules.personas["rohan"], late_night, "Asia/Kolkata") is False
    assert is_persona_active(rules.personas["nora"], late_night, "Asia/Kolkata") is False
    assert is_persona_active(rules.personas["zoe"], late_night, "Asia/Kolkata") is True
    assert is_persona_active(rules.personas["devon"], late_night, "Asia/Kolkata") is True

    # 01:30 IST after midnight: wrap-around windows [11,2] and [15,4] are still awake!
    after_midnight = datetime(2026, 12, 7, 1, 30, tzinfo=IST)
    assert is_persona_active(rules.personas["zoe"], after_midnight, "Asia/Kolkata") is True
    assert is_persona_active(rules.personas["devon"], after_midnight, "Asia/Kolkata") is True
    assert is_persona_active(rules.personas["rohan"], after_midnight, "Asia/Kolkata") is False

    # Pending handoff waiting on Rohan stays paused at 23:23 while night owls chat,
    # then Rohan fulfills it first thing at 09:29 IST!
    state = LoungeState(
        date_str="2026-12-06",
        last_speaker="nora",
        last_message_id="m-nora",
        pending_handoff=PendingHandoff(
            waiting_bot="nora",
            required_responder="rohan",
            message_id="m-nora",
            topic="local mcp",
        ),
        history=[ChatMessage(message_id="m-nora", speaker="nora", content="mcp drop", timestamp=late_night.isoformat())],
    )
    night_action = engine.plan_next_action(state, RunStats(), ALL_FIVE, late_night, rng=random.Random(1))
    assert night_action.speaker in ("zoe", "devon", "sam")
    assert state.pending_handoff is not None

    morning = datetime(2026, 12, 7, 9, 29, tzinfo=IST)
    morning_action = engine.plan_next_action(state, RunStats(), ALL_FIVE, morning, rng=random.Random(1))
    assert morning_action.speaker == "rohan"
    assert morning_action.mode == "handoff_reply"
    assert morning_action.target_message_id == "m-nora"


def test_forced_speaker_and_max_messages_override() -> None:
    engine = _load_engine()
    late_night = datetime(2026, 12, 6, 23, 23, tzinfo=IST)
    state = LoungeState()
    stats = RunStats()

    # Forced speaker opens even outside normal schedule
    first = engine.plan_next_action(
        state,
        stats,
        ALL_FIVE,
        late_night,
        forced_speaker="rohan",
        max_messages_override=1,
    )
    assert first.speaker == "rohan"
    assert first.kind == "message"
    engine.apply_action_result(state, stats, first, message_id="m1", content="late prod alert", timestamp=late_night.isoformat())

    # Stops cleanly at max_messages_override=1
    second = engine.plan_next_action(
        state,
        stats,
        ALL_FIVE,
        late_night,
        forced_speaker="rohan",
        max_messages_override=1,
    )
    assert second.kind == "stop"
    assert second.reason == "per_run_max_messages_reached"


def test_delayed_cron_in_dead_hour_falls_back_instead_of_zero_actions() -> None:
    engine = _load_engine()
    dead_hour = datetime(2026, 12, 7, 6, 15, tzinfo=IST)  # All 5 normally asleep at 06:15 IST
    state = LoungeState()
    action = engine.plan_next_action(state, RunStats(), ALL_FIVE, dead_hour, rng=random.Random(3))
    assert action.kind != "stop"
    assert action.speaker in ALL_FIVE


def test_burst_cooldown_enforces_spacing_daily_cap_and_midnight_reset() -> None:
    rules = load_personas_config("config/personas.yaml")
    state = LoungeState()
    t1 = datetime(2026, 12, 8, 22, 30, tzinfo=IST)

    assert should_run_lounge_burst(state, rules, t1).should_run is True
    state.record_burst_completed(t1, rules.timezone)
    assert state.bursts_today == 1

    # 1.75h later crosses midnight (00:15 IST) -> STILL blocked because < min_hours_between_bursts (2.8h)
    after_midnight = t1 + timedelta(hours=1, minutes=45)
    cross_midnight = should_run_lounge_burst(state, rules, after_midnight)
    assert cross_midnight.should_run is False
    assert cross_midnight.reason.startswith("cooldown_active:")

    # 3.0h later same day with daily bursts < max_bursts_per_day -> allowed
    t2 = datetime(2026, 12, 8, 12, 0, tzinfo=IST)
    state_midday = LoungeState(
        date_str="2026-12-08",
        bursts_today=2,
        last_burst_at=(t2 - timedelta(hours=3)).isoformat(),
    )
    assert should_run_lounge_burst(state_midday, rules, t2).should_run is True

    # Max bursts/day reached even after 4 hours -> blocked until midnight rolls over
    state_capped = LoungeState(
        date_str="2026-12-08",
        bursts_today=rules.rate_limits.max_bursts_per_day,
        last_burst_at=(t2 - timedelta(hours=4)).isoformat(),
    )
    capped = should_run_lounge_burst(state_capped, rules, t2)
    assert capped.should_run is False
    assert capped.reason.startswith("max_bursts_per_day_reached:")

    next_morning = datetime(2026, 12, 9, 8, 0, tzinfo=IST)
    reset_gate = should_run_lounge_burst(state_capped, rules, next_morning)
    assert reset_gate.should_run is True
    assert reset_gate.bursts_today == 0


def test_select_prompt_history_isolates_stale_bursts_and_keeps_handoff() -> None:
    now = datetime(2026, 12, 8, 18, 0, tzinfo=IST)
    stale_food = ChatMessage(
        message_id="m-old",
        speaker="sam",
        content="had oatmeal and toast this morning",
        timestamp=(now - timedelta(hours=4)).isoformat(),
    )
    stale_nora = ChatMessage(
        message_id="m-nora",
        speaker="nora",
        content="saw new sqlite agent repo",
        timestamp=(now - timedelta(hours=10)).isoformat(),
    )
    fresh = ChatMessage(
        message_id="m-cur",
        speaker="zoe",
        content="why does docker need 4gb just to print hello world",
        timestamp=(now - timedelta(minutes=2)).isoformat(),
    )

    opener_ctx = select_prompt_history([stale_food, fresh], TurnAction(kind="message", speaker="devon"), now)
    assert [m.message_id for m in opener_ctx] == ["m-cur"]

    handoff_ctx = select_prompt_history(
        [stale_food, stale_nora],
        TurnAction(kind="reply", speaker="rohan", target_bot="nora", target_message_id="m-nora", mode="handoff_reply"),
        now,
    )
    assert [m.message_id for m in handoff_ctx] == ["m-nora"]


def test_cooldown_yaml_stdlib_loader_matches_pydantic_config(monkeypatch: object) -> None:
    rules = load_personas_config("config/personas.yaml")
    assert load_cooldown_settings_from_yaml("config/personas.yaml") == (
        rules.timezone,
        rules.rate_limits.max_bursts_per_day,
        rules.rate_limits.min_hours_between_bursts,
    )
    # Exercise stdlib regex fallback with yaml module hidden
    monkeypatch.setitem(sys.modules, "yaml", None)  # type: ignore[attr-defined]
    assert load_cooldown_settings_from_yaml("config/personas.yaml") == (
        rules.timezone,
        rules.rate_limits.max_bursts_per_day,
        rules.rate_limits.min_hours_between_bursts,
    )


def test_evaluate_burst_cooldown_handles_invalid_timestamp_gracefully() -> None:
    now = datetime(2026, 12, 8, 15, 0, tzinfo=IST)
    decision = evaluate_burst_cooldown(
        date_str="2026-12-08",
        bursts_today=1,
        last_burst_at="not-an-iso-timestamp",
        max_bursts_per_day=5,
        min_hours_between_bursts=2.8,
        timezone_name="Asia/Kolkata",
        now=now,
    )
    assert decision.should_run is True




