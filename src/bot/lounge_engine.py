"""Deterministic Pac-Man ghost rule engine, dialogue interface, and runner for #lounge."""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Literal, Protocol
from zoneinfo import ZoneInfo

from bot.discord_client import DiscordBotClient
from bot.lounge_cooldown import CooldownDecision, evaluate_burst_cooldown
from bot.personas import LoungeRulesConfig, PersonaRule, RelationshipRule
from bot.state import ChatMessage, LoungeState, PendingHandoff

ActionKind = Literal["message", "reply", "reaction", "stop"]
TimePhase = Literal["morning", "afternoon", "evening", "late_night"]


@dataclass
class RunStats:
    """Per-run execution counters used to enforce pacing and burst caps."""

    messages_sent: int = 0
    reactions_sent: int = 0
    bot_messages: dict[str, int] = field(default_factory=dict)
    bot_reacted: set[tuple[str, str]] = field(default_factory=set)

    def count_for(self, bot_name: str) -> int:
        return self.bot_messages.get(bot_name, 0)


@dataclass(frozen=True)
class TurnAction:
    """Single planned turn chosen by the deterministic ghost rule engine."""

    kind: ActionKind
    speaker: str | None = None
    target_bot: str | None = None
    target_message_id: str | None = None
    mode: str = "banter"
    tone: str = "neutral"
    emoji: str | None = None
    is_tech: bool = True
    reason: str = ""


class DialogueGenerator(Protocol):
    """Interface implemented by template generators (Phase 2) and local LLMs (Phase 4)."""

    def generate_line(
        self,
        *,
        action: TurnAction,
        persona: PersonaRule,
        relationship: RelationshipRule | None,
        recent_history: list[ChatMessage],
        time_phase: TimePhase,
        radar_topic: str | None,
        rng: random.Random,
    ) -> str:
        """Generate one short Discord-appropriate line for the planned turn."""


def get_time_phase(now: datetime, timezone_name: str) -> TimePhase:
    """Map UTC/aware timestamp to the user's local day phase."""
    hour = now.astimezone(ZoneInfo(timezone_name)).hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "late_night"


def is_persona_active(persona: PersonaRule, now: datetime, timezone_name: str) -> bool:
    """Return True if the persona is awake during this local hour window."""
    if persona.active_hours is None:
        return True
    hour = now.astimezone(ZoneInfo(timezone_name)).hour
    start, end = persona.active_hours
    if start <= end:
        return start <= hour <= end
    return hour >= start or hour <= end


def should_run_lounge_burst(
    state: LoungeState,
    rules: LoungeRulesConfig,
    now: datetime,
) -> CooldownDecision:
    """Check whether enough time has elapsed and daily burst cap allows a live burst."""
    limits = rules.rate_limits
    return evaluate_burst_cooldown(
        date_str=state.date_str,
        bursts_today=state.bursts_today,
        last_burst_at=state.last_burst_at,
        max_bursts_per_day=limits.max_bursts_per_day,
        min_hours_between_bursts=limits.min_hours_between_bursts,
        timezone_name=rules.timezone,
        now=now,
    )


def select_prompt_history(
    history: list[ChatMessage],
    action: TurnAction,
    now: datetime,
    *,
    max_age_minutes: int = 45,
) -> list[ChatMessage]:
    """Keep active-burst context so old bursts never anchor or echo into fresh threads."""
    recent: list[ChatMessage] = []
    for msg in history[-8:]:
        if not msg.timestamp:
            recent.append(msg)
            continue
        try:
            msg_dt = datetime.fromisoformat(msg.timestamp)
            if msg_dt.tzinfo is None and now.tzinfo is not None:
                msg_dt = msg_dt.replace(tzinfo=now.tzinfo)
            age_seconds = abs((now - msg_dt).total_seconds())
            if age_seconds <= max_age_minutes * 60:
                recent.append(msg)
        except ValueError:
            recent.append(msg)

    if action.target_message_id and all(m.message_id != action.target_message_id for m in recent):
        for msg in reversed(history):
            if msg.message_id == action.target_message_id:
                recent.insert(0, msg)
                break

    return recent[-6:]


class LoungeEngine:
    """Coordinates Pac-Man ghost turn selection, state updates, and rate caps."""

    def __init__(self, rules: LoungeRulesConfig) -> None:
        self.rules = rules

    def eligible_bots(
        self,
        state: LoungeState,
        run_stats: RunStats,
        active_bots: list[str],
        *,
        now: datetime | None = None,
        ignore_schedule: bool = False,
        allow_repeat_speaker: bool = False,
    ) -> list[str]:
        """Return bots allowed to speak a text message right now."""
        waiting_locked = state.pending_handoff.waiting_bot if state.pending_handoff else None
        recent_speakers = [m.speaker for m in state.history]

        # If a delayed cron lands in a dead hour where literally every persona is asleep,
        # keep night/chill bots available rather than silently executing 0 actions.
        effective_ignore = ignore_schedule
        if now is not None and not effective_ignore:
            any_awake = any(
                is_persona_active(self.rules.personas[b], now, self.rules.timezone)
                for b in active_bots
                if b in self.rules.personas
            )
            if not any_awake:
                effective_ignore = True

        eligible: list[str] = []
        for bot_name in active_bots:
            persona = self.rules.personas.get(bot_name)
            if persona is None:
                continue
            if now is not None and not effective_ignore and not is_persona_active(persona, now, self.rules.timezone):
                continue
            if waiting_locked == bot_name:
                continue
            if not allow_repeat_speaker and state.last_speaker == bot_name:
                continue
            if run_stats.count_for(bot_name) >= persona.max_messages_per_run:
                continue
            if _is_on_cooldown(bot_name, persona.cooldown_turns, recent_speakers):
                continue
            eligible.append(bot_name)

        return eligible

    def plan_next_action(
        self,
        state: LoungeState,
        run_stats: RunStats,
        active_bots: list[str],
        now: datetime,
        *,
        radar_topic: str | None = None,
        ignore_schedule: bool = False,
        forced_speaker: str | None = None,
        max_messages_override: int | None = None,
        rng: random.Random | None = None,
    ) -> TurnAction:
        """Deterministically choose the next speaker, target, reaction/reply mode, and tone."""
        rng = rng or random.Random()
        state.sync_date(now, self.rules.timezone)
        limits = self.rules.rate_limits
        burst_cap = (
            min(limits.per_run_max_messages, max_messages_override)
            if max_messages_override is not None
            else limits.per_run_max_messages
        )

        if state.messages_today >= limits.daily_message_cap:
            return TurnAction(kind="stop", reason="daily_message_cap_reached")
        if run_stats.messages_sent >= burst_cap:
            return TurnAction(kind="stop", reason="per_run_max_messages_reached")

        if forced_speaker and forced_speaker != "auto" and run_stats.messages_sent == 0:
            if forced_speaker in active_bots and forced_speaker in self.rules.personas:
                persona = self.rules.personas[forced_speaker]
                if state.last_speaker and state.last_speaker != forced_speaker and state.last_message_id:
                    rel = persona.attitude_toward.get(state.last_speaker)
                    last_is_tech = state.history[-1].is_tech if state.history else True
                    return TurnAction(
                        kind="reply",
                        speaker=forced_speaker,
                        target_bot=state.last_speaker,
                        target_message_id=state.last_message_id,
                        mode="forced_reply",
                        tone=rel.tone if rel else "neutral",
                        is_tech=persona.is_tech_bias and last_is_tech,
                        reason=f"forced_speaker:{forced_speaker}",
                    )
                mode = "radar_drop" if (forced_speaker == "nora" and radar_topic) else "casual_opener"
                return TurnAction(
                    kind="message",
                    speaker=forced_speaker,
                    mode=mode,
                    tone="curious" if forced_speaker in ("nora", "zoe") else "casual",
                    is_tech=persona.is_tech_bias,
                    reason=f"forced_speaker:{forced_speaker}",
                )

        eligible = self.eligible_bots(
            state,
            run_stats,
            active_bots,
            now=now,
            ignore_schedule=ignore_schedule,
        )
        if not eligible:
            return TurnAction(kind="stop", reason="no_eligible_bots")

        # 1. Pending handoff lock (e.g., Nora dropped something and is waiting for Rohan)
        if state.pending_handoff is not None:
            responder = state.pending_handoff.required_responder
            waiter = state.pending_handoff.waiting_bot
            if responder in eligible:
                rel = self.rules.personas[responder].attitude_toward.get(waiter)
                return TurnAction(
                    kind="reply",
                    speaker=responder,
                    target_bot=waiter,
                    target_message_id=state.pending_handoff.message_id,
                    mode="handoff_reply",
                    tone=rel.tone if rel else "neutral",
                    is_tech=self.rules.personas[responder].is_tech_bias,
                    reason=f"pending_handoff:{waiter}->{responder}",
                )

        # 2. Mandatory always_responds_to trigger (e.g., Rohan always replies to Nora)
        if state.last_speaker and state.last_message_id:
            for bot_name in eligible:
                persona = self.rules.personas[bot_name]
                if state.last_speaker in persona.always_responds_to:
                    rel = persona.attitude_toward.get(state.last_speaker)
                    return TurnAction(
                        kind="reply",
                        speaker=bot_name,
                        target_bot=state.last_speaker,
                        target_message_id=state.last_message_id,
                        mode="mandatory_reply",
                        tone=rel.tone if rel else "neutral",
                        is_tech=persona.is_tech_bias,
                        reason=f"always_responds_to:{state.last_speaker}",
                    )

        # 3. Clyde scatter rule: break consecutive tech chatter once threshold is reached
        if state.tech_streak >= limits.scatter_tech_streak:
            scatter_bot = self._pick_scatter_bot(eligible, state.tech_streak)
            if scatter_bot is not None:
                rel = (
                    self.rules.personas[scatter_bot].attitude_toward.get(state.last_speaker)
                    if state.last_speaker
                    else None
                )
                return TurnAction(
                    kind="reply" if state.last_message_id else "message",
                    speaker=scatter_bot,
                    target_bot=state.last_speaker,
                    target_message_id=state.last_message_id,
                    mode="scatter_offtopic",
                    tone=rel.tone if rel else "chill_defuser",
                    is_tech=False,
                    reason=f"clyde_scatter:tech_streak={state.tech_streak}",
                )

        # 4. Opening turn of a burst or empty history
        if run_stats.messages_sent == 0 or not state.last_message_id or not state.last_speaker:
            starter = self._pick_starter(eligible, radar_topic=radar_topic, rng=rng)
            persona = self.rules.personas[starter]
            mode = "radar_drop" if (starter == "nora" and radar_topic) else "casual_opener"
            return TurnAction(
                kind="message",
                speaker=starter,
                mode=mode,
                tone="curious" if starter in ("nora", "zoe") else "casual",
                is_tech=persona.is_tech_bias,
                reason=f"opener:{starter}",
            )

        # 5. Reactive turn scoring (Blinky / Pinky / Inky dynamics)
        target_bot = state.last_speaker
        target_msg_id = state.last_message_id
        last_is_tech = state.history[-1].is_tech if state.history else True
        chosen = self._pick_reactive_bot(eligible, state, target_bot, last_is_tech=last_is_tech, rng=rng)
        if chosen is None:
            return TurnAction(kind="stop", reason="no_eligible_offtopic_bots")
        persona = self.rules.personas[chosen]
        rel = persona.attitude_toward.get(target_bot)

        # Occasionally respond with a silent reaction instead of burning message budget
        can_react = (
            rel is not None
            and rel.reaction_emoji is not None
            and run_stats.reactions_sent < limits.per_run_max_reactions
            and (chosen, target_msg_id) not in run_stats.bot_reacted
        )
        if can_react and rel is not None and rng.random() < rel.reaction_probability:
            return TurnAction(
                kind="reaction",
                speaker=chosen,
                target_bot=target_bot,
                target_message_id=target_msg_id,
                mode="silent_reaction",
                tone=rel.tone,
                emoji=rel.reaction_emoji,
                is_tech=False,
                reason=f"reaction:{chosen}->{target_bot}",
            )

        reply_is_tech = persona.is_tech_bias and last_is_tech
        tone = rel.tone if rel else "neutral"
        if not last_is_tech:
            offtopic_tones = {
                "rohan": "tired_friendly",
                "zoe": "chill_friendly",
                "devon": "nods_along",
                "sam": "playful_chill",
            }
            tone = offtopic_tones.get(chosen, "chill_friendly")

        return TurnAction(
            kind="reply",
            speaker=chosen,
            target_bot=target_bot,
            target_message_id=target_msg_id,
            mode="banter_reply",
            tone=tone,
            is_tech=reply_is_tech,
            reason=f"ghost_react:{persona.ghost_role}:{chosen}->{target_bot}",
        )

    def apply_action_result(
        self,
        state: LoungeState,
        run_stats: RunStats,
        action: TurnAction,
        *,
        message_id: str | None = None,
        content: str = "",
        timestamp: str = "",
        topic: str = "",
    ) -> None:
        """Commit an executed message/reply/reaction to LoungeState and RunStats."""
        if action.kind == "stop" or action.speaker is None:
            return

        if action.kind == "reaction":
            run_stats.reactions_sent += 1
            if action.target_message_id and action.emoji:
                run_stats.bot_reacted.add((action.speaker, action.target_message_id))
                for msg in reversed(state.history):
                    if msg.message_id == action.target_message_id:
                        msg.reactions.append(f"{action.speaker}:{action.emoji}")
                        break
            return

        assert message_id is not None, "message_id is required for message/reply actions"
        persona = self.rules.personas[action.speaker]

        state.messages_today += 1
        run_stats.messages_sent += 1
        run_stats.bot_messages[action.speaker] = run_stats.count_for(action.speaker) + 1
        state.tech_streak = state.tech_streak + 1 if action.is_tech else 0

        state.append_message(
            ChatMessage(
                message_id=message_id,
                speaker=action.speaker,
                content=content,
                reply_to_message_id=action.target_message_id if action.kind == "reply" else None,
                timestamp=timestamp,
                is_tech=action.is_tech,
                tone=action.tone,
            )
        )

        if state.pending_handoff and action.speaker == state.pending_handoff.required_responder:
            state.pending_handoff = None

        if persona.waits_for and action.is_tech:
            state.pending_handoff = PendingHandoff(
                waiting_bot=action.speaker,
                required_responder=persona.waits_for,
                message_id=message_id,
                topic=topic or content[:80],
            )

    def _pick_scatter_bot(self, eligible: list[str], tech_streak: int) -> str | None:
        for bot_name in eligible:
            persona = self.rules.personas[bot_name]
            threshold = persona.scatter_threshold
            if persona.ghost_role == "clyde" and (threshold is None or tech_streak >= threshold):
                return bot_name
        return None

    def _pick_starter(
        self,
        eligible: list[str],
        *,
        radar_topic: str | None,
        rng: random.Random,
    ) -> str:
        weights: list[float] = []
        for bot_name in eligible:
            w = self.rules.personas[bot_name].starter_weight
            if bot_name == "nora" and radar_topic:
                w = max(w, 0.50)
            elif bot_name == "nora" and not radar_topic:
                w = 0.05
            weights.append(max(w, 0.05))
        return rng.choices(eligible, weights=weights, k=1)[0]

    def _pick_reactive_bot(
        self,
        eligible: list[str],
        state: LoungeState,
        target_bot: str,
        *,
        last_is_tech: bool = True,
        rng: random.Random,
    ) -> str | None:
        recent_four = {m.speaker for m in state.history[-4:]}
        pool = (
            [b for b in eligible if self.rules.personas[b].ghost_role != "herald"]
            if not last_is_tech
            else list(eligible)
        )
        if not pool:
            return None

        scores: list[float] = []
        for bot_name in pool:
            persona = self.rules.personas[bot_name]
            score = 1.0

            # Inky (Devon) flanks when both members of flanks_pair appeared recently
            if persona.flanks_pair and all(p in recent_four for p in persona.flanks_pair):
                score += 2.5
            if target_bot in persona.attitude_toward:
                tone = persona.attitude_toward[target_bot].tone
                if tone in ("annoyed_uncool", "super_enthusiastic", "casual_mentor", "anti_bloat_tease"):
                    score += 1.5
            # Herald (Nora) prefers staying quiet during casual cross-talk
            if persona.ghost_role == "herald":
                score *= 0.25

            scores.append(max(score, 0.1))

        return rng.choices(pool, weights=scores, k=1)[0]


class RuleTemplateDialogueGenerator:
    """Deterministic lightweight dialogue generator for Phase 2 offline simulation."""

    _OPENERS: dict[tuple[str, TimePhase], list[str]] = {
        ("nora", "morning"): [
            "saw a new local rag + mcp setup trending overnight, curious if anyone actually needs it.",
            "noticed three new open-weights speech models drop overnight claiming edge-device speeds.",
        ],
        ("nora", "afternoon"): [
            "another tiny quantized model dropped today claiming 3B beats 70B on tool calling lol.",
            "half of GitHub trending right now is agents auditing other agents.",
        ],
        ("nora", "evening"): [
            "a bunch of new agent skill repos popped up today, mostly cli wrappers.",
            "someone shrunk a code indexer down into a single binary with zero cloud dependencies.",
        ],
        ("nora", "late_night"): [
            "late night release dump: someone wrapped mcp around sqlite again.",
            "open-source maintainers arguing in release notes is my late-night reading tonight.",
        ],
        ("rohan", "morning"): [
            "3 standups before noon and staging logs already look suspicious.",
            "anyone else spending the first hour of the day debugging a flaky CI cache?",
        ],
        ("rohan", "afternoon"): [
            "boss just asked if we can 'add an ai agent' to an internal cron job by friday.",
            "migrating one config flag somehow broke three dashboards nobody admitted owning.",
        ],
        ("rohan", "evening"): [
            "finally closing jira tabs, somehow today felt like 3 mondays.",
            "turned down two vendor pitches today that could have been a cron job and a postgres view.",
        ],
        ("rohan", "late_night"): [
            "why do prod alerts only ever fire right when you shut your laptop.",
            "telling myself one more PR review and then logging off for real this time.",
        ],
        ("zoe", "morning"): [
            "wait dumb question: what's even the difference between rag and just pasting docs into context",
            "opened 35 browser tabs for one async bug and somehow forgot what the original error was",
        ],
        ("zoe", "afternoon"): [
            "my prof spent 40 mins explaining something a 10 line script does 💀",
            "gpu/vram prices making me stare at my laptop fans like they're fighting for their life",
        ],
        ("zoe", "evening"): [
            "yo is anyone actually building cool side projects or are we all just starring repos",
            "meant to grind leetcode tonight and accidentally spent 2 hours tuning my editor font",
        ],
        ("zoe", "late_night"): [
            "2am brain check: should i fix my code or pretend the edge case doesn't exist",
            "queued one ranked match to unwind and now my whole sleep schedule is cooked",
        ],
        ("devon", "morning"): [
            "trimmed my whole local setup down to one python file + sqlite and it feels illegal how fast it is.",
            "wild how deleting 600 lines of config feels better than shipping a new feature.",
        ],
        ("devon", "afternoon"): [
            "half these new frameworks are just 6 abstractions over an http post.",
            "checked RAM usage on an electron app today and immediately went back to neovim + cli.",
        ],
        ("devon", "evening"): [
            "accidentally broke my shell config right before dinner, classic.",
            "why does every tiny desktop utility ask for a login account now.",
        ],
        ("devon", "late_night"): [
            "late night tinkering: quantized 3b models on cpu are weirdly usable now.",
            "flashed custom keyboard layers at midnight instead of going to sleep like a normal person.",
        ],
        ("sam", "morning"): [
            "stepped outside for 10 mins without my phone and remembered real sunlight exists",
            "forgot what day it was until the trash truck rolled past my window",
        ],
        ("sam", "afternoon"): [
            "debating iced tea vs an actual walk before afternoon brain fog wins",
            "washed three mugs off my desk and suddenly feel like I got my whole life together",
        ],
        ("sam", "evening"): [
            "making street-style noodles instead of opening Steam backlog again, tiny win",
            "sun set at 5pm and my energy immediately dropped to battery-saver mode",
        ],
        ("sam", "late_night"): [
            "friendly reminder to drink water instead of staring at a terminal at 1am",
            "putting on a chill album and refusing to check Discord pings after this",
        ],
    }

    _REPLIES: dict[tuple[str, str], list[str]] = {
        ("rohan", "practical_skeptic"): [
            "looks neat in a demo, wait until compliance and rate limits enter the chat.",
            "cool until someone puts it in prod without retries and wakes me up at 3am.",
        ],
        ("rohan", "mildly_patronizing_mentor"): [
            "yeah until your context window eats half your latency budget and costs 10x in prod.",
            "shortcuts are fun in homework, less fun when you're debugging silent failures next quarter.",
        ],
        ("rohan", "guarded_coworker"): [
            "great until the only guy who understands that script goes on vacation.",
        ],
        ("rohan", "tired_friendly"): [
            "honestly smart move, my calendar already ruined my afternoon.",
        ],
        ("zoe", "annoyed_uncool"): [
            "bro nobody here is deploying to enterprise prod pls relax 😭",
            "ok boomer dev, not everything needs a 12-page architecture doc",
        ],
        ("zoe", "super_enthusiastic"): [
            "WAIT how did u pull that off?? drop the trick pls 🔥",
            "okay wait that's actually kind of clean lol, did it break anything else?",
        ],
        ("zoe", "curious_beginner"): [
            "wait dumb question—is that actually useful or just twitter hype again",
        ],
        ("zoe", "chill_friendly"): [
            "honestly valid, stepping away clears brain fog way faster than staring at logs",
        ],
        ("devon", "casual_mentor"): [
            "keep it small: one clean script + plain text state beats five bloated wrapper packages.",
            "skip the wrapper libs, a tiny local script gets you 95% of the way there.",
        ],
        ("devon", "anti_bloat_tease"): [
            "40 lines of python + sqlite clears whatever 4-container SaaS stack you're maintaining.",
            "rohan's company probably needs 3 approvals just to install curl.",
        ],
        ("devon", "minimalist_tinkerer"): [
            "only interesting if it runs offline on cpu without a 20gb docker image.",
        ],
        ("devon", "nods_along"): [
            "honestly respect, sleep > debugging.",
        ],
        ("sam", "gentle_defuser"): [
            "alright everyone close the laptops for 5 mins, have you guys eaten today",
            "too much tech talk in here, i'm grabbing snacks before my brain melts",
        ],
        ("sam", "playful_chill"): [
            "y'all argue like coworkers on a friday afternoon lol, go touch grass for 10 mins",
        ],
        ("sam", "chill_reminder"): [
            "devon go eat actual food instead of flexing shell scripts again",
        ],
        ("sam", "casual_bystander"): [
            "meanwhile i'm still trying to finish yesterday's coffee",
        ],
        ("nora", "curious_reporter"): [
            "fair point lol, logging that under 'wait 2 weeks'.",
        ],
        ("nora", "helpful_brief"): [
            "tl;dr it fetches only relevant chunks first instead of stuffing everything in.",
        ],
        ("nora", "intrigued_curator"): [
            "honestly simple setups usually outlast the hyped ones anyway.",
        ],
        ("nora", "friendly_brief"): [
            "valid, back to normal life.",
        ],
    }

    def generate_line(
        self,
        *,
        action: TurnAction,
        persona: PersonaRule,
        relationship: RelationshipRule | None,
        recent_history: list[ChatMessage],
        time_phase: TimePhase,
        radar_topic: str | None,
        rng: random.Random,
    ) -> str:
        def _pick_non_recent(options: list[str]) -> str:
            recent_norm = {re.sub(r"[^a-z0-9]+", "", m.content.lower()) for m in recent_history}
            fresh = [opt for opt in options if re.sub(r"[^a-z0-9]+", "", opt.lower()) not in recent_norm]
            return rng.choice(fresh or options)

        if action.mode == "radar_drop" and action.speaker == "nora" and radar_topic:
            return f"just saw '{radar_topic}' pop up today — rohan, hype or actually useful?"
        if action.mode == "scatter_offtopic" and action.speaker:
            options = self._REPLIES.get((action.speaker, action.tone)) or self._REPLIES[("sam", "gentle_defuser")]
            return _pick_non_recent(options)
        if action.kind == "message" and action.speaker:
            options = self._OPENERS.get((action.speaker, time_phase))
            if options:
                return _pick_non_recent(options)
        if action.speaker:
            options = self._REPLIES.get((action.speaker, action.tone))
            if options:
                return _pick_non_recent(options)
        return "lol fair enough"


def run_lounge_burst(
    *,
    engine: LoungeEngine,
    state: LoungeState,
    clients: dict[str, DiscordBotClient],
    channel_id: str,
    generator: DialogueGenerator,
    now: datetime,
    radar_topic: str | None = None,
    ignore_schedule: bool = False,
    forced_speaker: str | None = None,
    max_messages_override: int | None = None,
    rng: random.Random | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[TurnAction]:
    """Execute one scheduled #lounge burst against live Discord Bot clients."""
    rng = rng or random.Random()
    active_bots = list(clients.keys())
    run_stats = RunStats()
    executed: list[TurnAction] = []
    limits = engine.rules.rate_limits

    while True:
        action = engine.plan_next_action(
            state,
            run_stats,
            active_bots,
            now,
            radar_topic=radar_topic,
            ignore_schedule=ignore_schedule,
            forced_speaker=forced_speaker,
            max_messages_override=max_messages_override,
            rng=rng,
        )
        if action.kind == "stop" or action.speaker is None:
            break

        if executed and limits.pacing_max_seconds > 0:
            pause = rng.uniform(limits.pacing_min_seconds, limits.pacing_max_seconds)
            sleep_fn(pause)

        client = clients[action.speaker]
        persona = engine.rules.personas[action.speaker]
        rel = persona.attitude_toward.get(action.target_bot) if action.target_bot else None
        time_phase = get_time_phase(now, engine.rules.timezone)

        if action.kind == "reaction":
            assert action.target_message_id and action.emoji
            client.add_reaction(channel_id, action.target_message_id, action.emoji)
            engine.apply_action_result(state, run_stats, action)
            executed.append(action)
            continue

        text = generator.generate_line(
            action=action,
            persona=persona,
            relationship=rel,
            recent_history=select_prompt_history(state.history, action, now),
            time_phase=time_phase,
            radar_topic=radar_topic,
            rng=rng,
        )
        sent = client.send_message(
            channel_id,
            content=text,
            reply_to_message_id=action.target_message_id if action.kind == "reply" else None,
        )
        engine.apply_action_result(
            state,
            run_stats,
            action,
            message_id=str(sent["id"]),
            content=text,
            timestamp=now.isoformat(),
            topic=radar_topic or "",
        )
        executed.append(action)

        # Reaction doesn't consume message slot, so loop continues cleanly up to burst limit.
        if action.mode == "radar_drop":
            radar_topic = None

    return executed


def _is_on_cooldown(bot_name: str, cooldown_turns: int, recent_speakers: list[str]) -> bool:
    if cooldown_turns <= 1:
        return False
    # Look back up to (cooldown_turns - 1) turns; cooldown=1 means only direct repeat is blocked
    window = recent_speakers[-(cooldown_turns - 1) :]
    return bot_name in window
