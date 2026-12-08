"""Unified orchestrator running Nora's casual #ai-news digest and/or #lounge."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone

from bot.config import RuntimeConfig
from bot.discord_client import DiscordAPIError, DiscordBotClient, RateLimiter
from bot.env import load_dotenv
from bot.llm import (
    LlmDialogueGenerator,
    load_llm_config,
    try_create_llm_backend,
    try_create_news_backend,
)
from bot.lounge_engine import (
    DialogueGenerator,
    LoungeEngine,
    RuleTemplateDialogueGenerator,
    RunStats,
    get_time_phase,
    is_persona_active,
    run_lounge_burst,
    select_prompt_history,
    should_run_lounge_burst,
)
from bot.personas import load_personas_config
from bot.radar.config import load_radar_config
from bot.radar.embeddings import EmbedderBackend, create_embedder
from bot.radar.formatter import BUCKET_HEADERS, CATEGORY_HEADERS, HeuristicRadarSummarizer
from bot.radar.models import NewsArchive, RadarState
from bot.radar.pipeline import run_radar
from bot.state import LatestRadarHook, LoungeState

logger = logging.getLogger(__name__)


def run_all(
    *,
    dry_run: bool = False,
    skip_radar: bool = False,
    skip_lounge: bool = False,
    no_llm: bool = False,
    embedder_backend: EmbedderBackend = "auto",
    lounge_hook_prob: float = 0.65,
    forced_speaker: str | None = None,
    max_messages: int | None = None,
    ignore_schedule: bool = False,
    force: bool = False,
    radar_state_path: str = "state/radar_state.json",
    archive_state_path: str = "state/news_archive.json",
    chat_state_path: str = "state/chat_state.json",
    hook_path: str = "state/latest_hook.json",
    seed: int | None = None,
) -> int:
    """Execute scheduled #ai-news board sync and/or #lounge persona burst."""
    load_dotenv()
    now = datetime.now(timezone.utc)
    rng = random.Random(seed)

    radar_cfg = load_radar_config("config/radar.yaml")
    personas_cfg = load_personas_config("config/personas.yaml")
    llm_cfg = load_llm_config("config/llm.yaml")

    clients: dict[str, DiscordBotClient] = {}
    channel_ids: dict[str, str] = {}

    def _ensure_live_clients(*, require_nora_radar: bool = False) -> None:
        nonlocal clients, channel_ids
        if clients:
            if require_nora_radar and ("nora" not in clients or not channel_ids.get("ai_news")):
                raise ValueError("NORA_BOT_TOKEN and DISCORD_AI_NEWS_CHANNEL_ID are required when running Radar")
            return
        runtime_cfg = RuntimeConfig.from_env(require_all_core=(not skip_lounge))
        shared_limiter = RateLimiter()
        clients = {
            name: DiscordBotClient(name, token, rate_limiter=shared_limiter)
            for name, token in runtime_cfg.bot_tokens.items()
        }
        channel_ids = {
            "ai_news": runtime_cfg.channels.ai_news_id,
            "lounge": runtime_cfg.channels.lounge_id,
        }
        if require_nora_radar and ("nora" not in clients or not channel_ids.get("ai_news")):
            raise ValueError("NORA_BOT_TOKEN and DISCORD_AI_NEWS_CHANNEL_ID are required when running Radar")

    if not dry_run and not skip_radar:
        _ensure_live_clients(require_nora_radar=True)

    news_backend = (
        None
        if (no_llm or skip_radar)
        else try_create_news_backend(
            llm_cfg,
            allow_local_fallback=False,
            max_calls=radar_cfg.digest.max_api_calls,
        )
    )

    top_radar_topic: str | None = None

    # 1. Core Job: Nora's Daily API-First #ai-news Edition
    if not skip_radar:
        radar_state = RadarState.load(radar_state_path)
        news_archive = NewsArchive.load(archive_state_path)
        embedder = create_embedder(embedder_backend)
        news_label = getattr(news_backend, "backend_name", "heuristic (no API key)")
        logger.info(
            "Running #ai-news Edition (embedder=%s, news_brain=%s, dry_run=%s)",
            embedder.backend_name,
            news_label,
            dry_run,
        )

        radar_res = run_radar(
            radar_cfg=radar_cfg,
            state=radar_state,
            embedder=embedder,
            nora_client=clients.get("nora"),
            channel_id_map=channel_ids,
            archive=news_archive,
            api_backend=news_backend,
            summarizer=HeuristicRadarSummarizer(),
            now=now,
            dry_run=dry_run,
        )
        ed = radar_res.editorial_report
        rep = radar_res.digest_report
        if ed is not None:
            print(
                f"[#ai-news Daily Edition] stories={len(ed.stories)} chunks={len(ed.messages)} "
                f"clusters={ed.clusters_formed} api_calls={ed.api_calls_used}/{radar_cfg.digest.max_api_calls} "
                f"exact_dup={ed.dropped_exact_dup} sem_dup={ed.dropped_semantic_dup} stale={ed.dropped_stale}"
            )
            for st in ed.stories:
                print(f"  [{st.importance} | {BUCKET_HEADERS[st.bucket]}] {st.title}")
        else:
            print(
                f"[#ai-news Fallback Digest] selected={len(rep.selected)} chunks={len(rep.messages)} "
                f"exact_dup={rep.dropped_exact_dup} sem_dup={rep.dropped_semantic_dup} "
                f"below_thresh={rep.dropped_below_threshold} stale={rep.dropped_stale} "
                f"capped={rep.dropped_capped}"
            )
            for ranked in rep.selected:
                print(f"  [{CATEGORY_HEADERS[ranked.category]}] {ranked.item.title} ({ranked.item.source_name})")

        if dry_run and rep.messages:
            print("\n[#ai-news Dry-Run Preview]")
            for idx, chunk in enumerate(rep.messages, start=1):
                print(f"--- Message {idx}/{len(rep.messages)} ({len(chunk)} chars) ---\n{chunk}")

        if radar_res.top_lounge_topic:
            if not dry_run:
                LatestRadarHook(
                    topic=radar_res.top_lounge_topic,
                    created_at=now.isoformat(),
                ).save(hook_path)
            if rng.random() <= lounge_hook_prob:
                top_radar_topic = radar_res.top_lounge_topic

        if not dry_run:
            radar_state.save(radar_state_path)
            news_archive.save(archive_state_path)

    # 2. Fun Side Act: Pac-Man Ghost Lounge
    if not skip_lounge:
        chat_state = LoungeState.load(chat_state_path)
        engine = LoungeEngine(personas_cfg)
        bypass_cooldown = (
            dry_run
            or force
            or ignore_schedule
            or (forced_speaker is not None and forced_speaker != "auto")
        )
        gate = should_run_lounge_burst(chat_state, personas_cfg, now)
        if not bypass_cooldown and not gate.should_run:
            print(f"[Lounge] skipped ({gate.reason})")
            return 0

        lounge_backend = None if no_llm else try_create_llm_backend(llm_cfg)
        dialogue_gen: DialogueGenerator = (
            LlmDialogueGenerator(lounge_backend, llm_cfg)
            if lounge_backend is not None
            else RuleTemplateDialogueGenerator()
        )

        if top_radar_topic is None:
            saved_hook = LatestRadarHook.load(hook_path)
            nora_rule = personas_cfg.personas.get("nora")
            nora_awake = nora_rule is not None and (
                ignore_schedule or is_persona_active(nora_rule, now, personas_cfg.timezone)
            )
            if saved_hook is not None and nora_awake and rng.random() <= lounge_hook_prob:
                top_radar_topic = saved_hook.topic

        if dry_run:
            active_bots = list(personas_cfg.personas.keys())
            _preview_lounge_dry_run(
                engine=engine,
                state=chat_state,
                active_bots=active_bots,
                generator=dialogue_gen,
                now=now,
                radar_topic=top_radar_topic,
                ignore_schedule=ignore_schedule,
                forced_speaker=forced_speaker,
                max_messages=max_messages,
                rng=rng,
            )
        else:
            _ensure_live_clients()
            executed = run_lounge_burst(
                engine=engine,
                state=chat_state,
                clients=clients,
                channel_id=channel_ids["lounge"],
                generator=dialogue_gen,
                now=now,
                radar_topic=top_radar_topic,
                ignore_schedule=ignore_schedule,
                forced_speaker=forced_speaker,
                max_messages_override=max_messages,
                rng=rng,
            )
            if any(a.kind in ("message", "reply") for a in executed):
                chat_state.record_burst_completed(now, personas_cfg.timezone)
            if any(a.mode == "radar_drop" for a in executed):
                LatestRadarHook.clear(hook_path)
            print(
                f"[Lounge] executed={len(executed)} actions | "
                f"today={chat_state.messages_today}/{personas_cfg.rate_limits.daily_message_cap} | "
                f"bursts={chat_state.bursts_today}/{personas_cfg.rate_limits.max_bursts_per_day} | "
                f"tech_streak={chat_state.tech_streak}"
            )
            chat_state.save(chat_state_path)

    return 0


def _preview_lounge_dry_run(
    *,
    engine: LoungeEngine,
    state: LoungeState,
    active_bots: list[str],
    generator: DialogueGenerator,
    now: datetime,
    radar_topic: str | None,
    ignore_schedule: bool,
    forced_speaker: str | None,
    max_messages: int | None,
    rng: random.Random,
) -> None:
    run_stats = RunStats()
    phase = get_time_phase(now, engine.rules.timezone)
    awake = (
        active_bots
        if ignore_schedule
        else [b for b in active_bots if is_persona_active(engine.rules.personas[b], now, engine.rules.timezone)]
    )
    print(f"\n[Lounge Dry-Run · {phase} · awake={awake}]")
    step = 0
    while True:
        action = engine.plan_next_action(
            state,
            run_stats,
            active_bots,
            now,
            radar_topic=radar_topic,
            ignore_schedule=ignore_schedule,
            forced_speaker=forced_speaker,
            max_messages_override=max_messages,
            rng=rng,
        )
        if action.kind == "stop" or action.speaker is None:
            print(f"  [STOP: {action.reason}]")
            break
        persona = engine.rules.personas[action.speaker]
        rel = persona.attitude_toward.get(action.target_bot) if action.target_bot else None
        if action.kind == "reaction":
            print(f"  * {persona.display_name} reacted {action.emoji} to {action.target_bot} ({action.tone})")
            engine.apply_action_result(state, run_stats, action)
            continue
        step += 1
        line = generator.generate_line(
            action=action,
            persona=persona,
            relationship=rel,
            recent_history=select_prompt_history(state.history, action, now),
            time_phase=phase,
            radar_topic=radar_topic,
            rng=rng,
        )
        print(f"  [{persona.display_name} | {action.tone} | {action.reason}] {line}")
        engine.apply_action_result(
            state,
            run_stats,
            action,
            message_id=f"dry-{step}",
            content=line,
            timestamp=now.isoformat(),
            topic=radar_topic or "",
        )
        if action.mode == "radar_drop":
            radar_topic = None


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Discord #ai-news Digest and/or Ghost Lounge.")
    parser.add_argument("--dry-run", action="store_true", help="Preview without posting or saving state.")
    parser.add_argument("--skip-radar", action="store_true", help="Skip #ai-news digest.")
    parser.add_argument("--skip-lounge", action="store_true", help="Skip #lounge burst.")
    parser.add_argument("--no-llm", action="store_true", help="Disable local GGUF model and use templates.")
    parser.add_argument("--embedder", choices=["auto", "fastembed", "hash"], default="auto")
    parser.add_argument(
        "--speaker",
        choices=["auto", "nora", "rohan", "zoe", "devon", "sam"],
        default="auto",
        help="Force a specific persona to open/reply first.",
    )
    parser.add_argument("--max-messages", type=int, default=None, help="Override max messages for this run.")
    parser.add_argument("--ignore-schedule", action="store_true", help="Ignore persona active_hours windows.")
    parser.add_argument("--force", action="store_true", help="Bypass burst cooldown gate for manual runs.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    try:
        return run_all(
            dry_run=args.dry_run,
            skip_radar=args.skip_radar,
            skip_lounge=args.skip_lounge,
            no_llm=args.no_llm,
            embedder_backend=args.embedder,
            forced_speaker=args.speaker,
            max_messages=args.max_messages,
            ignore_schedule=args.ignore_schedule,
            force=args.force,
            seed=args.seed,
        )
    except (ValueError, DiscordAPIError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
