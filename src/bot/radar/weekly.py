"""Weekly Sunday/Monday comprehensive AI & Tech Week-in-Review synthesizer."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from bot.llm import ChatBackend
from bot.radar.ask import parse_window_hours
from bot.radar.editor import _cluster_domain_to_bucket, extract_json_payload
from bot.radar.formatter import (
    EDITORIAL_ORDER,
    clean_context_for_heuristic,
    clip_to_clean_sentences,
    pack_markdown_chunks,
    render_editorial_story_blocks,
)
from bot.radar.models import (
    ArchivedStory,
    CandidateSnapshot,
    EditorialBucket,
    ImportanceLevel,
    NewsArchive,
    StoryCluster,
    WeeklyState,
    canonicalize_url,
)
from bot.weekly_cooldown import WeeklyCooldownDecision, evaluate_weekly_cooldown

logger = logging.getLogger(__name__)

_IMPORTANCE_RANK: dict[ImportanceLevel, int] = {
    "big_news": 4,
    "good_to_know": 3,
    "cool_build": 2,
    "nice_to_know": 1,
}
_VALID_BUCKETS: set[str] = set(EDITORIAL_ORDER)
_VALID_IMPORTANCE: set[str] = set(_IMPORTANCE_RANK)
_WATCH_ID_RE = re.compile(r"\s*\(\s*IDs?\s*\d+(?:\s*,\s*\d+)*\)", re.IGNORECASE)


@dataclass
class WeeklyRecapResult:
    """Output produced by Nora's weekly Week-in-Review pipeline."""

    window_label: str
    date_range_label: str
    stories_reviewed: int
    selected_stories: list[ArchivedStory] = field(default_factory=list)
    big_picture: str = ""
    watch_next_week: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    api_calls_used: int = 0


def should_run_weekly_recap(
    state: WeeklyState,
    *,
    min_hours_between_recaps: float,
    timezone_name: str,
    now: datetime,
) -> WeeklyCooldownDecision:
    """Evaluate shared cooldown guard ensuring once-per-week recap delivery."""
    return evaluate_weekly_cooldown(
        last_weekly_recap_at=state.last_weekly_recap_at,
        min_hours_between_recaps=min_hours_between_recaps,
        timezone_name=timezone_name,
        now=now,
    )


def _candidate_to_story(cand: CandidateSnapshot) -> ArchivedStory:
    bucket = _cluster_domain_to_bucket(
        StoryCluster(
            cluster_id=cand.cluster_id,
            title=cand.title,
            primary_url=cand.url,
            canonical_url=canonicalize_url(cand.url),
            domain=cand.domain,
            sources=cand.sources,
            snippet=cand.snippet,
        )
    )
    importance: ImportanceLevel = "cool_build" if bucket == "crazy_builds" else "good_to_know"
    cleaned_snip = clean_context_for_heuristic(cand.snippet or "")
    explanation = clip_to_clean_sentences(cleaned_snip or cand.title, max_len=260)
    domain_remarks = {
        "ai": "Notable AI drop this week",
        "coding": "Notable dev release or repo",
        "hardware_gaming": "Notable hardware/Linux update",
        "privacy_security": "Worth tracking for security/privacy",
        "youtube": "Standout video breakdown",
    }
    return ArchivedStory(
        story_id=cand.cluster_id,
        title=cand.title,
        url=cand.url,
        domain=cand.domain,
        bucket=bucket,
        importance=importance,
        remark=domain_remarks.get(cand.domain.lower(), "Notable pick from earlier this week"),
        explanation=explanation,
        sources=list(cand.sources),
        impact_score=cand.impact_score,
        published_at=cand.published_at,
        archived_at=cand.archived_at,
        embedding=list(cand.embedding),
    )


def collect_weekly_pool(
    archive: NewsArchive,
    *,
    now: datetime,
    window_hours: int = 168,
) -> list[ArchivedStory]:
    """Combine all weekly curated stories with standout unpicked candidates."""
    stories, candidates = archive.query_stories(now=now, window_hours=window_hours, domain="all")
    by_url: dict[str, tuple[int, ArchivedStory]] = {}

    for story in stories:
        cu = canonicalize_url(story.url)
        existing = by_url.get(cu)
        if existing is None or story.impact_score > existing[1].impact_score:
            by_url[cu] = (1, story)

    bonus_candidates = sorted(
        (
            c
            for c in candidates
            if canonicalize_url(c.url) not in by_url
            and (c.impact_score >= 66 or len(c.sources) >= 2)
        ),
        key=lambda c: (len(c.sources), c.impact_score, c.archived_at),
        reverse=True,
    )[:15]
    for cand in bonus_candidates:
        cu = canonicalize_url(cand.url)
        if cu not in by_url:
            by_url[cu] = (0, _candidate_to_story(cand))

    ranked = sorted(
        by_url.values(),
        key=lambda pair: (
            _IMPORTANCE_RANK.get(pair[1].importance, 2),
            pair[0],  # prefer already-curated daily stories cleanly on ties
            pair[1].impact_score,
            len(pair[1].sources),
            pair[1].archived_at,
        ),
        reverse=True,
    )
    return [row[1] for row in ranked]


def _heuristic_select_weekly(
    pool: list[ArchivedStory],
    *,
    max_stories: int,
) -> tuple[str, list[ArchivedStory], list[str]]:
    """Deterministic balanced weekly selection across all domains when LLM is skipped or down."""
    selected: list[ArchivedStory] = []
    seen_urls: set[str] = set()
    bucket_counts: dict[EditorialBucket, int] = {}

    # Pass 1: all big_news first (up to max_stories)
    for story in pool:
        if len(selected) >= max_stories:
            break
        if story.importance != "big_news":
            continue
        cu = canonicalize_url(story.url)
        if cu in seen_urls or bucket_counts.get(story.bucket, 0) >= 4:
            continue
        selected.append(story)
        seen_urls.add(cu)
        bucket_counts[story.bucket] = bucket_counts.get(story.bucket, 0) + 1

    # Pass 2: round-robin remaining buckets so no domain is starved
    buckets_pool: dict[EditorialBucket, list[ArchivedStory]] = {b: [] for b in EDITORIAL_ORDER}
    for story in pool:
        if canonicalize_url(story.url) not in seen_urls:
            buckets_pool[story.bucket].append(story)

    cursors: dict[EditorialBucket, int] = {b: 0 for b in EDITORIAL_ORDER}
    while len(selected) < max_stories:
        progressed = False
        for bucket in EDITORIAL_ORDER:
            items = buckets_pool[bucket]
            idx = cursors[bucket]
            if idx < len(items) and bucket_counts.get(bucket, 0) < 4:
                st = items[idx]
                cursors[bucket] = idx + 1
                cu = canonicalize_url(st.url)
                if cu not in seen_urls:
                    selected.append(st)
                    seen_urls.add(cu)
                    bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
                    progressed = True
                    if len(selected) >= max_stories:
                        break
        if not progressed:
            break

    top = selected[0] if selected else pool[0]
    big_news_count = sum(1 for s in selected if s.importance == "big_news")
    big_picture = (
        f"Here is your full week-in-review wrapping {len(selected)} standout developments from {len(pool)} total archived stories "
        f"(headlined by **{top.title}**, plus {big_news_count} major high-impact shifts across AI, coding, Linux/hardware, and security)."
    )
    watch = [
        f"**{s.title}**" + (f" — {s.remark}" if s.remark and s.remark.lower() != "top signal across feeds" else "")
        for s in selected[:3]
    ]
    return big_picture, selected, watch


def _plan_weekly_edition(
    pool: list[ArchivedStory],
    *,
    backend: ChatBackend,
    max_stories: int,
    date_range_label: str,
) -> tuple[str, list[ArchivedStory], list[str]]:
    """API Call #1: Let Nora curate the week's narrative + top cross-domain stories."""
    lines: list[str] = []
    for idx, st in enumerate(pool[:95]):
        day_tag = st.archived_at[:10] if len(st.archived_at) >= 10 else "this-week"
        srcs = ", ".join(st.sources[:2]) or "Web"
        lines.append(
            f"[{idx}] ({day_tag} | {st.bucket} | {st.importance} | impact={st.impact_score} | {srcs}) "
            f"{st.title} — {st.remark or st.explanation[:130]}"
        )

    system_prompt = (
        "You are Nora, preparing ONE crisp Sunday/Monday 'Week-in-Review' recap across the entire past week.\n"
        "You receive every notable AI, coding, indie build, hardware/gaming/Linux, security, and industry story captured this week.\n"
        f"Pick 10 to {max_stories} standout stories balanced across ALL active domains (never let one domain crowd out security, gaming/Linux, or cool builds).\n"
        "Strict rules:\n"
        "- Avoid redundant near-duplicates from different days; pick the definitive version of each story.\n"
        "- In `watch_next_week`, write natural plain English ONLY — NEVER cite index numbers or '(ID X)'!\n"
        "Return strict JSON ONLY matching:\n"
        '{"big_picture":"3-4 clear sentences connecting the biggest themes of the week",'
        '"selected_ids":[0,1,2],"watch_next_week":["2-3 short practical bullets naming the actual tools, updates, or stories"]}'
    )
    user_prompt = (
        f"Week window: {date_range_label} ({len(pool)} total archived picks)\n"
        "Weekly stories:\n" + "\n".join(lines) + "\n\nReturn JSON only:"
    )

    try:
        raw = backend.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1500,
            temperature=0.25,
        )
        data = extract_json_payload(raw)
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object from weekly triage")
        raw_ids = data.get("selected_ids") or []
        chosen: list[ArchivedStory] = []
        seen_idx: set[int] = set()
        for raw_id in raw_ids:
            if isinstance(raw_id, int) and 0 <= raw_id < len(pool) and raw_id not in seen_idx:
                seen_idx.add(raw_id)
                chosen.append(pool[raw_id])
            if len(chosen) >= max_stories:
                break
        if not chosen:
            raise ValueError("Weekly triage returned zero valid selected_ids")

        big_picture = _WATCH_ID_RE.sub("", str(data.get("big_picture") or "")).strip()
        watch_raw = data.get("watch_next_week") or []
        watch = [
            _WATCH_ID_RE.sub("", x).strip()
            for x in watch_raw
            if isinstance(x, str) and len(x.strip()) >= 6
        ][:4]
        if len(big_picture) < 30:
            big_picture, _, fallback_watch = _heuristic_select_weekly(chosen, max_stories=max_stories)
            if not watch:
                watch = fallback_watch
        return big_picture, chosen, watch
    except Exception as exc:  # noqa: BLE001
        logger.warning("Weekly triage LLM call failed (%s); falling back cleanly.", exc)
        return _heuristic_select_weekly(pool, max_stories=max_stories)


def _synthesize_weekly_group(
    *,
    group_label: str,
    stories: list[ArchivedStory],
    backend: ChatBackend,
    date_range_label: str,
) -> list[ArchivedStory]:
    """API Call #2/#3: Refine weekly perspective & explanations for a batch of selected stories."""
    blocks: list[str] = []
    for idx, st in enumerate(stories):
        day_tag = st.archived_at[:10] if len(st.archived_at) >= 10 else ""
        blocks.append(
            f"ID: {idx}\n"
            f"Date: {day_tag} | Bucket: {st.bucket} | Importance: {st.importance}\n"
            f"Title: {st.title}\n"
            f"URL: {st.url}\n"
            f"Remark: {st.remark}\n"
            f"ArchivedContext: {st.explanation}"
        )

    system_prompt = (
        f"You are Nora writing the '{group_label}' section of your Weekly Recap ({date_range_label}).\n"
        "For EACH story ID, write a crisp Week-in-Review summary in plain English explaining WHAT happened and WHY it still matters at the end of the week.\n"
        "Verify and fix `bucket` if a story was misfiled (e.g. Firefox -> coding_tech, NVIDIA hardware/testimony -> hardware_gaming or tech_tea; never leave unrelated stories inside ai_models).\n"
        "Keep `remark` sharp (under 90 chars) and `explanation` punchy (1-2 clear sentences, ~140-260 chars total) without inventing facts.\n"
        'Return strict JSON ONLY: {"stories":[{"id":0,'
        '"bucket":"ai_models|coding_tech|crazy_builds|hardware_gaming|privacy_security|tech_tea",'
        '"importance":"big_news|good_to_know|cool_build|nice_to_know",'
        '"remark":"...","explanation":"..."}]}'
    )
    user_prompt = "Refine these weekly stories:\n\n" + "\n---\n".join(blocks) + "\n\nReturn JSON only:"

    parsed: dict[int, dict[str, str]] = {}
    try:
        raw = backend.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=2000,
            temperature=0.3,
        )
        data = extract_json_payload(raw)
        entries = data.get("stories", []) if isinstance(data, dict) else []
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("id"), int):
                parsed[entry["id"]] = entry
    except Exception as exc:  # noqa: BLE001
        logger.warning("Weekly section '%s' failed (%s); keeping original summaries.", group_label, exc)
        return stories

    refined: list[ArchivedStory] = []
    for idx, st in enumerate(stories):
        out = parsed.get(idx)
        if not out:
            refined.append(st)
            continue
        bucket = str(out.get("bucket") or st.bucket)
        imp = str(out.get("importance") or st.importance)
        remark = str(out.get("remark") or st.remark).strip()
        explanation = str(out.get("explanation") or st.explanation).strip()
        refined.append(
            st.model_copy(
                update={
                    "bucket": bucket if bucket in _VALID_BUCKETS else st.bucket,
                    "importance": imp if imp in _VALID_IMPORTANCE else st.importance,
                    "remark": clip_to_clean_sentences(remark, max_len=120).rstrip(".") if remark else st.remark,
                    "explanation": clip_to_clean_sentences(explanation, max_len=320) if len(explanation) >= 24 else st.explanation,
                }
            )
        )
    return refined


def format_weekly_messages(
    *,
    date_range_label: str,
    stories_reviewed: int,
    big_picture: str,
    stories: list[ArchivedStory],
    watch_next_week: list[str],
    max_chars: int = 1950,
) -> list[str]:
    """Render Nora's Sunday Weekly Recap into clean <=1950 char Discord chunks."""
    if not stories:
        return []

    header = (
        f"🗓️ **Nora's Weekly AI & Tech Recap · {date_range_label}**\n"
        f"*Week-in-review pulling the {len(stories)} biggest takeaways from {stories_reviewed} stories archived this week (daily editions unaffected).*\n\n"
        f"**The Week in 60 Seconds:** {big_picture.strip()}"
    )
    blocks: list[str] = [header]
    blocks.extend(render_editorial_story_blocks(stories))

    if watch_next_week:
        watch_lines = "\n".join(f"• {w.lstrip('•- ')}" for w in watch_next_week)
        blocks.append(f"🔭 **What to Try or Watch Next Week**\n{watch_lines}")

    return pack_markdown_chunks(blocks, max_chars=max_chars, separator="\n\n")


def build_weekly_recap(
    *,
    archive: NewsArchive,
    backend: ChatBackend | None,
    window: str = "1w",
    max_stories: int = 18,
    timezone_name: str = "Asia/Kolkata",
    now: datetime | None = None,
) -> WeeklyRecapResult:
    """Assemble and optionally polish Nora's comprehensive Weekly AI & Tech Recap."""
    current = now or datetime.now(timezone.utc)
    hours, window_label = parse_window_hours(window)
    tz = ZoneInfo(timezone_name)
    local_end = current.astimezone(tz)
    local_start = (current - timedelta(hours=hours)).astimezone(tz)
    date_range_label = f"{local_start.strftime('%b %d')} – {local_end.strftime('%b %d')}"

    pool = collect_weekly_pool(archive, now=current, window_hours=hours)
    if not pool:
        return WeeklyRecapResult(
            window_label=window_label,
            date_range_label=date_range_label,
            stories_reviewed=0,
            api_calls_used=int(getattr(backend, "calls_made", 0)) if backend else 0,
        )

    if backend is not None:
        big_picture, selected, watch_next_week = _plan_weekly_edition(
            pool,
            backend=backend,
            max_stories=max_stories,
            date_range_label=date_range_label,
        )
        groups: list[tuple[str, tuple[EditorialBucket, ...]]] = [
            ("AI Models, Coding Techniques & Crazy Builds", ("ai_models", "coding_tech", "crazy_builds")),
            ("Hardware, Gaming/Linux, Security & Tech Tea", ("hardware_gaming", "privacy_security", "tech_tea")),
        ]
        refined_stories: list[ArchivedStory] = []
        for group_label, group_buckets in groups:
            batch = [s for s in selected if s.bucket in group_buckets]
            if not batch:
                continue
            refined_stories.extend(
                _synthesize_weekly_group(
                    group_label=group_label,
                    stories=batch,
                    backend=backend,
                    date_range_label=date_range_label,
                )
            )
        selected = refined_stories or selected
    else:
        big_picture, selected, watch_next_week = _heuristic_select_weekly(pool, max_stories=max_stories)

    messages = format_weekly_messages(
        date_range_label=date_range_label,
        stories_reviewed=len(pool),
        big_picture=big_picture,
        stories=selected,
        watch_next_week=watch_next_week,
    )
    return WeeklyRecapResult(
        window_label=window_label,
        date_range_label=date_range_label,
        stories_reviewed=len(pool),
        selected_stories=selected,
        big_picture=big_picture,
        watch_next_week=watch_next_week,
        messages=messages,
        api_calls_used=int(getattr(backend, "calls_made", 0)) if backend else 0,
    )
