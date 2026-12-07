"""6-8 API call editorial daily #ai-news pipeline (OpenRouter primary -> Gemini fallback)."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import requests

from bot.discord_client import DiscordBotClient
from bot.llm import ChatBackend
from bot.radar.config import DedupConfig, DigestConfig, RadarChannelConfig
from bot.radar.digest import (
    _embed_text,
    _is_clean_english_item,
    _migrate_legacy_board,
    _published_age_hours,
    classify_item_category,
    compute_impact_score,
)
from bot.radar.embeddings import Embedder
from bot.radar.enricher import enrich_cluster_context
from bot.radar.formatter import (
    HeuristicRadarSummarizer,
    clip_to_clean_sentences,
    format_editorial_messages,
)
from bot.radar.models import (
    ArchivedStory,
    CandidateSnapshot,
    EditorialBucket,
    ImportanceLevel,
    NewsArchive,
    RadarItem,
    RadarState,
    RankedRadarItem,
    StoryCluster,
    canonicalize_url,
)

logger = logging.getLogger(__name__)

_VALID_BUCKETS: tuple[EditorialBucket, ...] = (
    "ai_models",
    "coding_tech",
    "crazy_builds",
    "hardware_gaming",
    "privacy_security",
    "tech_tea",
)
_VALID_IMPORTANCE: tuple[ImportanceLevel, ...] = (
    "big_news",
    "good_to_know",
    "cool_build",
    "nice_to_know",
)
_REDUNDANT_REMARK_PREFIX_RE = re.compile(
    r"^(?:big[ _]news|good[ _]to[ _]know|cool[ _]build|nice[ _]to[ _]know|mid[- ]?tier(?: cool build)?)\s*[-:—·]+\s*",
    re.IGNORECASE,
)


@dataclass
class EditorialRunReport:
    """Result summary for Nora's daily multi-domain API assistant edition."""

    stories: list[ArchivedStory] = field(default_factory=list)
    candidate_snapshots: list[CandidateSnapshot] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    ranked_items: list[RankedRadarItem] = field(default_factory=list)
    api_calls_used: int = 0
    clusters_formed: int = 0
    dropped_exact_dup: int = 0
    dropped_semantic_dup: int = 0
    dropped_stale: int = 0
    dropped_non_english: int = 0
    top_lounge_topic: str | None = None


def _title_overlap(title_a: str, title_b: str) -> float:
    stop = {"show", "ask", "hn", "the", "for", "and", "with", "new", "from", "that", "this"}
    wa = {w for w in re.findall(r"[a-z0-9]+", title_a.lower()) if len(w) >= 3 and w not in stop}
    wb = {w for w in re.findall(r"[a-z0-9]+", title_b.lower()) if len(w) >= 3 and w not in stop}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def extract_json_payload(raw_text: str) -> Any:
    """Extract first valid JSON object or array from an LLM response."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty LLM response")

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid JSON object or array found in LLM output")


def _cluster_domain_to_bucket(cluster: StoryCluster) -> EditorialBucket:
    d_low = cluster.domain.lower()
    if d_low == "hardware_gaming":
        return "hardware_gaming"
    if d_low == "privacy_security":
        return "privacy_security"
    seed = RadarItem(
        item_id=cluster.cluster_id,
        canonical_url=cluster.canonical_url,
        url=cluster.primary_url,
        title=cluster.title,
        summary=cluster.snippet,
        source_name=cluster.sources[0] if cluster.sources else "Web",
        channel="ai_news",
        domain=cluster.domain,
        tags=cluster.tags,
    )
    cat = classify_item_category(seed)
    if cat == "models":
        return "ai_models"
    if cat == "builds":
        return "crazy_builds"
    return "coding_tech"


def cluster_fresh_candidates(
    *,
    candidates: list[RadarItem],
    channel_cfg: RadarChannelConfig,
    dedup_cfg: DedupConfig,
    digest_cfg: DigestConfig,
    state: RadarState,
    embedder: Embedder,
    now: datetime,
) -> tuple[list[StoryCluster], dict[str, int]]:
    """Filter seen/stale items via fastembed and merge multi-source coverage into clusters."""
    _migrate_legacy_board(state, now)

    stats = {
        "exact_dup": 0,
        "sem_dup": 0,
        "stale": 0,
        "non_english": 0,
    }
    blocked = [kw.lower() for kw in channel_cfg.blocked_keywords]
    max_age_hours = digest_cfg.max_item_age_days * 24.0

    fresh_items: list[RadarItem] = []
    seen_ids = set(state.seen_ids)
    seen_urls = set(state.seen_urls)

    for item in candidates:
        haystack = f"{item.title} {item.summary}".lower()
        if any(kw in haystack for kw in blocked):
            continue
        if not _is_clean_english_item(item):
            stats["non_english"] += 1
            continue
        if item.item_id in seen_ids or (item.canonical_url and item.canonical_url in seen_urls):
            stats["exact_dup"] += 1
            continue
        age_hours = _published_age_hours(item.published_at, now)
        if age_hours is not None and age_hours > max_age_hours:
            stats["stale"] += 1
            continue
        fresh_items.append(item)

    if not fresh_items:
        return [], stats

    cand_vecs = embedder.embed_texts([_embed_text(c) for c in fresh_items])
    interest_vecs = embedder.embed_texts(channel_cfg.interests)
    max_rel = np.max(cand_vecs @ interest_vecs.T, axis=1)

    sim_thresh = (
        dedup_cfg.hash_similarity_threshold
        if embedder.backend_name == "hash"
        else dedup_cfg.semantic_similarity_threshold
    )
    inrun_thresh = (
        dedup_cfg.hash_similarity_threshold
        if embedder.backend_name == "hash"
        else dedup_cfg.in_run_similarity_threshold
    )

    dim = cand_vecs.shape[1]
    hist_entries = [e for e in state.recent_entries if len(e.embedding) == dim]
    hist_matrix = (
        np.asarray([e.embedding for e in hist_entries], dtype=np.float32)
        if hist_entries
        else np.zeros((0, max(1, dim)), dtype=np.float32)
    )

    clusters: list[StoryCluster] = []
    cluster_vecs: list[np.ndarray] = []
    url_to_cidx: dict[str, int] = {}

    for idx, item in enumerate(fresh_items):
        vec = cand_vecs[idx]
        if hist_entries and float(np.max(hist_matrix @ vec)) >= sim_thresh:
            stats["sem_dup"] += 1
            continue

        matched_idx = url_to_cidx.get(item.canonical_url) if item.canonical_url else None
        if matched_idx is None and cluster_vecs:
            sims = np.asarray(cluster_vecs, dtype=np.float32) @ vec
            best_i = int(np.argmax(sims))
            if float(sims[best_i]) >= inrun_thresh:
                # Hash embedder is noisy on short placeholder summaries; confirm title overlap cleanly.
                if embedder.backend_name != "hash" or _title_overlap(item.title, clusters[best_i].title) >= 0.35:
                    matched_idx = best_i

        if matched_idx is not None:
            cl = clusters[matched_idx]
            if item.source_name not in cl.sources:
                cl.sources.append(item.source_name)
            if item.url not in cl.urls:
                cl.urls.append(item.url)
            if item.item_id not in cl.item_ids:
                cl.item_ids.append(item.item_id)
            for tag in item.tags:
                if tag not in cl.tags:
                    cl.tags.append(tag)
            if item.summary and len(item.summary) > 25 and len(cl.snippet) < 900:
                if item.summary not in cl.snippet:
                    cl.snippet = f"{cl.snippet} | {item.summary}".strip(" |")
            if item.score_hint > cl.peak_score_hint:
                cl.peak_score_hint = item.score_hint
                cl.title = item.title
                cl.primary_url = item.url
                cl.canonical_url = item.canonical_url
            if item.canonical_url:
                url_to_cidx[item.canonical_url] = matched_idx
            stats["exact_dup"] += 1
            continue

        cidx = len(clusters)
        rel_val = float(max_rel[idx])
        cluster = StoryCluster(
            cluster_id=f"cl:{cidx}:{item.item_id}",
            title=item.title,
            primary_url=item.url,
            canonical_url=item.canonical_url,
            domain=item.domain,
            sources=[item.source_name],
            urls=[item.url],
            item_ids=[item.item_id],
            snippet=item.summary[:700],
            peak_score_hint=item.score_hint,
            relevance_score=round(rel_val, 4),
            published_at=item.published_at,
            tags=list(item.tags),
            embedding=[round(float(x), 4) for x in vec.tolist()],
        )
        clusters.append(cluster)
        cluster_vecs.append(vec)
        if item.canonical_url:
            url_to_cidx[item.canonical_url] = cidx

    for cl in clusters:
        proxy_item = RadarItem(
            item_id=cl.item_ids[0],
            canonical_url=cl.canonical_url,
            url=cl.primary_url,
            title=cl.title,
            summary=cl.snippet,
            source_name=cl.sources[0],
            channel="ai_news",
            domain=cl.domain,
            published_at=cl.published_at,
            score_hint=cl.peak_score_hint,
            tags=cl.tags,
        )
        score = compute_impact_score(
            proxy_item,
            relevance_score=cl.relevance_score,
            backend_name=embedder.backend_name,
            cross_source_count=len(cl.sources),
            now=now,
        )
        # Boost YouTube breakdowns & cross-domain Linux/Security sources so HN points don't starve them
        if len(cl.sources) >= 2:
            score = min(100, score + 8)
        if cl.domain in ("youtube", "privacy_security", "hardware_gaming"):
            score = min(100, score + 6)
        cl.impact_score = score

    clusters.sort(
        key=lambda c: (c.impact_score, len(c.sources), c.peak_score_hint, c.relevance_score),
        reverse=True,
    )
    return clusters, stats


def select_balanced_triage_pool(clusters: list[StoryCluster], *, limit: int = 65) -> list[StoryCluster]:
    """Interleave top items across domains so YouTube, Gaming, Linux & Privacy stay visible."""
    by_domain: dict[str, list[StoryCluster]] = {}
    for cl in clusters:
        by_domain.setdefault(cl.domain, []).append(cl)

    domain_order = ["ai", "coding", "hardware_gaming", "privacy_security", "youtube"]
    extra_domains = [d for d in by_domain if d not in domain_order]
    all_domains = domain_order + extra_domains

    picked: list[StoryCluster] = []
    seen_ids: set[str] = set()
    cursors = {d: 0 for d in all_domains}

    while len(picked) < limit:
        progressed = False
        for dom in all_domains:
            lst = by_domain.get(dom, [])
            idx = cursors[dom]
            if idx < len(lst):
                cl = lst[idx]
                cursors[dom] = idx + 1
                if cl.cluster_id not in seen_ids:
                    picked.append(cl)
                    seen_ids.add(cl.cluster_id)
                    if len(picked) >= limit:
                        break
                progressed = True
        if not progressed:
            break
    return picked


def _heuristic_pick_clusters(
    triage_pool: list[StoryCluster],
    *,
    max_selected: int,
    max_per_bucket: int,
) -> list[tuple[StoryCluster, EditorialBucket, ImportanceLevel, str]]:
    counts: dict[EditorialBucket, int] = {}
    picks: list[tuple[StoryCluster, EditorialBucket, ImportanceLevel, str]] = []
    for cl in triage_pool:
        if len(picks) >= max_selected:
            break
        bucket = _cluster_domain_to_bucket(cl)
        if counts.get(bucket, 0) >= max_per_bucket:
            continue
        imp: ImportanceLevel = "big_news" if cl.impact_score >= 76 or len(cl.sources) >= 2 else (
            "cool_build" if bucket == "crazy_builds" else "good_to_know"
        )
        picks.append((cl, bucket, imp, "Top signal across feeds"))
        counts[bucket] = counts.get(bucket, 0) + 1
    return picks


def _triage_clusters_with_llm(
    triage_pool: list[StoryCluster],
    *,
    backend: ChatBackend,
    max_selected: int,
    max_per_bucket: int,
) -> list[tuple[StoryCluster, EditorialBucket, ImportanceLevel, str]]:
    """API Call #1: Let the LLM pick genuinely noteworthy stories and drop routine noise."""
    lines: list[str] = []
    for idx, cl in enumerate(triage_pool):
        buzz = f"{int(cl.peak_score_hint)}pts/stars" if cl.peak_score_hint > 1 else "fresh"
        sources_txt = ", ".join(cl.sources[:3])
        snip = cl.snippet[:160].replace("\n", " ")
        lines.append(f"[{idx}] ({cl.domain} | {sources_txt} | {buzz}) {cl.title} — {snip}")

    system_prompt = (
        "You are Nora, a sharp personal AI & Tech Chief of Staff curating ONE comprehensive daily briefing.\n"
        "You receive candidates across AI, coding, GitHub, YouTube, Linux/FOSS, hardware, gaming, and privacy/security.\n"
        f"Pick up to {max_selected} GENUINELY interesting stories (no fluff/minor patch schedules/hardware deal spam; max {max_per_bucket} per bucket).\n"
        "Strict rule: EVERY story's `bucket` MUST strictly match its real topic — NEVER stuff an AI model into hardware_gaming or privacy_security to squeeze around bucket caps.\n"
        "Include big breakthroughs AND worthwhile smaller discoveries (cool X/Show HN builds, new engineering techniques, privacy blow-ups, tech tea).\n"
        "Return strict JSON ONLY matching:\n"
        '{"picks":[{"id":0,"bucket":"ai_models|coding_tech|crazy_builds|hardware_gaming|privacy_security|tech_tea",'
        '"importance":"big_news|good_to_know|cool_build|nice_to_know","why":"short reason"}]}\n\n'
        "Bucket guide:\n"
        "- ai_models: new AI models, open weights, labs, papers, LLM inference.\n"
        "- coding_tech: dev tools, languages, compilers, frameworks, coding agents, MCP, security fixes for dev stacks.\n"
        "- crazy_builds: Show HN demos, clever weekend builds, weird technical experiments.\n"
        "- hardware_gaming: GPUs, CPUs, Linux drivers/distros/It's FOSS, SteamOS/Proton, hardware/gadgets.\n"
        "- privacy_security: CVEs, active exploits, data breaches, privacy/tracking scandals.\n"
        "- tech_tea: company policy reversals, layoffs/rehirings, notable industry drama.\n\n"
        "Importance guide:\n"
        "- big_news: major model drop (frontier or top open Chinese lab), serious CVE/security flaw, massive industry/hardware/OS shift.\n"
        "- good_to_know: solid new tool, useful engineering technique, specialized lab paper, relevant gaming/Linux driver update.\n"
        "- cool_build: clever indie/weekend build or Show HN/YouTube flex (fun to see, not urgent to memorize).\n"
        "- nice_to_know: company rehiring laid-off devs, policy reversal, interesting industry tea."
    )
    user_prompt = "Candidates:\n" + "\n".join(lines) + "\n\nReturn JSON only:"

    try:
        raw = backend.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1400,
            temperature=0.2,
        )
        data = extract_json_payload(raw)
        raw_picks = data.get("picks", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Triage LLM call failed (%s); using heuristic curation fallback.", exc)
        return _heuristic_pick_clusters(
            triage_pool,
            max_selected=max_selected,
            max_per_bucket=max_per_bucket,
        )

    picks: list[tuple[StoryCluster, EditorialBucket, ImportanceLevel, str]] = []
    seen_indices: set[int] = set()
    bucket_counts: dict[EditorialBucket, int] = {}

    for entry in raw_picks:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("id")
        if not isinstance(idx, int) or idx < 0 or idx >= len(triage_pool) or idx in seen_indices:
            continue
        raw_bucket = str(entry.get("bucket") or "")
        bucket: EditorialBucket = (
            raw_bucket  # type: ignore[assignment]
            if raw_bucket in _VALID_BUCKETS
            else _cluster_domain_to_bucket(triage_pool[idx])
        )
        if bucket_counts.get(bucket, 0) >= max_per_bucket:
            continue
        raw_imp = str(entry.get("importance") or "good_to_know")
        imp: ImportanceLevel = (
            raw_imp  # type: ignore[assignment]
            if raw_imp in _VALID_IMPORTANCE
            else "good_to_know"
        )
        why = str(entry.get("why") or "").strip()[:140]
        seen_indices.add(idx)
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        picks.append((triage_pool[idx], bucket, imp, why))
        if len(picks) >= max_selected:
            break

    if not picks:
        return _heuristic_pick_clusters(
            triage_pool,
            max_selected=max_selected,
            max_per_bucket=max_per_bucket,
        )
    return picks


def _synthesize_domain_batch(
    *,
    group_label: str,
    items: list[tuple[int, StoryCluster, EditorialBucket, ImportanceLevel, str]],
    backend: ChatBackend,
    now_iso: str,
) -> list[ArchivedStory]:
    """API Call #2..5: Synthesize enriched clusters + YouTube transcripts into assistant briefings."""
    context_blocks: list[str] = []
    for item_idx, cl, bucket, imp, why in items:
        extra = [u for u in cl.urls if u != cl.primary_url][:2]
        context_blocks.append(
            f"ID: {item_idx}\n"
            f"Title: {cl.title}\n"
            f"DefaultBucket: {bucket} | SuggestedImportance: {imp} | Angle: {why}\n"
            f"Sources: {', '.join(cl.sources)}\n"
            f"PrimaryURL: {cl.primary_url}\n"
            + (f"ExtraURLs: {', '.join(extra)}\n" if extra else "")
            + f"FullEnrichedContext:\n{cl.snippet[:2200]}\n"
        )

    system_prompt = (
        f"You are Nora, briefing your busy boss cleanly at the end of the day on '{group_label}'.\n"
        "Write like a smart, honest personal assistant — conversational, fluent, ZERO corporate fluff or cryptic 1-liners.\n"
        "For EACH item:\n"
        "1. Keep the user from needing to click every link: explain WHAT happened or what was built, HOW the technique/fix/tool works in plain English, benchmarks/specs if given, and any honest skepticism from comments/videos.\n"
        "2. Write a 1-line concise `remark` (under 90 chars) explaining who should care and why — do NOT start `remark` with 'big news', 'good to know', 'cool build', or 'nice to know' (e.g. write \"worth updating Linux servers right away\" or \"clever WebGPU demo, skip unless into graphics\").\n"
        "3. `explanation` should be 2 to 4 crisp, informative plain-English sentences (~220-480 chars). Never invent facts missing from context.\n"
        "Return strict JSON ONLY:\n"
        '{"stories":[{"id":0,"title":"clean clear title","bucket":"ai_models|coding_tech|crazy_builds|hardware_gaming|privacy_security|tech_tea",'
        '"importance":"big_news|good_to_know|cool_build|nice_to_know","remark":"short honest remark","explanation":"2-4 clear sentences"}]}'
    )
    user_prompt = "Synthesize these enriched items:\n\n" + "\n---\n".join(context_blocks) + "\n\nReturn JSON only:"

    fallback_summarizer = HeuristicRadarSummarizer()
    parsed_by_id: dict[int, dict[str, Any]] = {}

    try:
        raw = backend.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=2200,
            temperature=0.35,
        )
        data = extract_json_payload(raw)
        raw_stories = data.get("stories", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for entry in raw_stories:
            if isinstance(entry, dict) and isinstance(entry.get("id"), int):
                parsed_by_id[entry["id"]] = entry
    except Exception as exc:  # noqa: BLE001
        logger.warning("Domain synthesis batch '%s' failed (%s); falling back cleanly.", group_label, exc)

    results: list[ArchivedStory] = []
    for item_idx, cl, default_bucket, default_imp, why in items:
        out = parsed_by_id.get(item_idx, {})
        raw_bucket = str(out.get("bucket") or "")
        bucket: EditorialBucket = raw_bucket if raw_bucket in _VALID_BUCKETS else default_bucket  # type: ignore[assignment]
        raw_imp = str(out.get("importance") or "")
        imp: ImportanceLevel = raw_imp if raw_imp in _VALID_IMPORTANCE else default_imp  # type: ignore[assignment]
        title = str(out.get("title") or cl.title).strip() or cl.title
        remark = _REDUNDANT_REMARK_PREFIX_RE.sub("", str(out.get("remark") or why or "")).strip()
        explanation = str(out.get("explanation") or "").strip()

        if len(explanation) < 25:
            proxy = RadarItem(
                item_id=cl.item_ids[0],
                canonical_url=cl.canonical_url,
                url=cl.primary_url,
                title=cl.title,
                summary=cl.snippet,
                source_name=cl.sources[0],
                channel="ai_news",
            )
            explanation = clip_to_clean_sentences(
                fallback_summarizer.summarize_item(proxy),
                max_len=380,
            )

        results.append(
            ArchivedStory(
                story_id=cl.cluster_id,
                title=title,
                url=cl.primary_url,
                domain=cl.domain,
                bucket=bucket,
                importance=imp,
                remark=clip_to_clean_sentences(remark, max_len=140).rstrip(".") if remark else "",
                explanation=clip_to_clean_sentences(explanation, max_len=520),
                sources=list(cl.sources),
                extra_urls=[u for u in cl.urls if u != cl.primary_url][:3],
                impact_score=cl.impact_score,
                published_at=cl.published_at,
                archived_at=now_iso,
                embedding=cl.embedding,
            )
        )
    return results


def _compile_daily_tldr(
    *,
    stories: list[ArchivedStory],
    backend: ChatBackend,
) -> tuple[str, str]:
    """Final Call: Write cohesive daily assistant intro/TL;DR + casual #lounge hook."""
    digest_lines = [
        f"- [{s.importance}] ({s.bucket}) {s.title}: {s.explanation[:220]}"
        for s in stories
    ]
    system_prompt = (
        "You are Nora wrapping up your daily AI & Tech briefing for a developer who reads this at 8 PM.\n"
        "Write:\n"
        "1. `intro_tldr`: A crisp 2-sentence assistant greeting plus 3 short bullet quick-scan takeaways covering today's biggest stories & themes across AI/coding/hardware/privacy (max 520 chars total). Do NOT say 'in conclusion'.\n"
        "2. `lounge_hook`: One short casual topic string (max 110 chars) Nora can naturally drop into #lounge chat later.\n"
        'Return strict JSON ONLY: {"intro_tldr":"...","lounge_hook":"..."}'
    )
    user_prompt = "Today's finished stories:\n" + "\n".join(digest_lines) + "\n\nReturn JSON only:"

    try:
        raw = backend.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=600,
            temperature=0.4,
        )
        data = extract_json_payload(raw)
        if isinstance(data, dict):
            intro = str(data.get("intro_tldr") or "").strip()
            hook = str(data.get("lounge_hook") or "").strip()
            if len(intro) >= 20:
                return intro[:700], (hook[:120] if hook else stories[0].title)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Master TL;DR compiler fell back (%s)", exc)

    top = stories[0]
    fallback_intro = (
        "Evening rundown across AI, dev tools, hardware, gaming, and security — "
        f"leading today with **{top.title}** ({len(stories)} curated stories below)."
    )
    return fallback_intro, f"{top.title} — {top.explanation[:90]}"


def run_api_editorial_pipeline(
    *,
    candidates: list[RadarItem],
    channel_cfg: RadarChannelConfig,
    dedup_cfg: DedupConfig,
    digest_cfg: DigestConfig,
    state: RadarState,
    archive: NewsArchive,
    embedder: Embedder,
    backend: ChatBackend,
    session: requests.Session | None = None,
    nora_client: DiscordBotClient | None = None,
    channel_id: str = "",
    channel_name: str = "ai_news",
    timezone_name: str = "Asia/Kolkata",
    now: datetime,
    dry_run: bool = False,
    post_delay_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> EditorialRunReport:
    """Execute the 6-8 API call daily briefing workflow and update state + rolling archive."""
    sess = session or requests.Session()
    now_iso = now.isoformat()
    report = EditorialRunReport()

    clusters, stats = cluster_fresh_candidates(
        candidates=candidates,
        channel_cfg=channel_cfg,
        dedup_cfg=dedup_cfg,
        digest_cfg=digest_cfg,
        state=state,
        embedder=embedder,
        now=now,
    )
    report.clusters_formed = len(clusters)
    report.dropped_exact_dup = stats["exact_dup"]
    report.dropped_semantic_dup = stats["sem_dup"]
    report.dropped_stale = stats["stale"]
    report.dropped_non_english = stats["non_english"]

    if not clusters:
        return report

    snapshots = [
        CandidateSnapshot(
            cluster_id=c.cluster_id,
            title=c.title,
            url=c.primary_url,
            domain=c.domain,
            sources=c.sources,
            snippet=c.snippet[:350],
            impact_score=c.impact_score,
            published_at=c.published_at,
            archived_at=now_iso,
            embedding=c.embedding,
        )
        for c in clusters[:85]
    ]
    report.candidate_snapshots = snapshots

    triage_pool = select_balanced_triage_pool(
        clusters,
        limit=digest_cfg.max_candidates_for_triage,
    )

    picks = _triage_clusters_with_llm(
        triage_pool,
        backend=backend,
        max_selected=digest_cfg.max_selected_stories,
        max_per_bucket=digest_cfg.max_per_domain_bucket,
    )
    if not picks:
        return report

    # Deep enrichment (README, full articles, HN reactions, YouTube transcripts) — 0 API calls!
    enriched_picks: list[tuple[int, StoryCluster, EditorialBucket, ImportanceLevel, str]] = []
    for idx, (cl, bucket, imp, why) in enumerate(picks):
        enriched_cl = enrich_cluster_context(cl, session=sess, max_chars=2400)
        enriched_picks.append((idx, enriched_cl, bucket, imp, why))

    # Synthesize by 4 domain groups (1 call per non-empty group -> <= 4 calls)
    groups: list[tuple[str, tuple[EditorialBucket, ...]]] = [
        ("AI, Models, Research & Local Inference", ("ai_models",)),
        ("Coding, Techniques, Dev Tools & Crazy Builds", ("coding_tech", "crazy_builds")),
        ("Hardware, Gaming, Linux & FOSS", ("hardware_gaming",)),
        ("Privacy, Security & Tech Industry Tea", ("privacy_security", "tech_tea")),
    ]
    synthesized_stories: list[ArchivedStory] = []
    for label, group_buckets in groups:
        batch = [row for row in enriched_picks if row[2] in group_buckets]
        if not batch:
            continue
        synthesized_stories.extend(
            _synthesize_domain_batch(
                group_label=label,
                items=batch,
                backend=backend,
                now_iso=now_iso,
            )
        )

    if not synthesized_stories:
        return report

    # Final compiler pass (1 call): executive TL;DR + lounge hook
    intro_tldr, lounge_hook = _compile_daily_tldr(
        stories=synthesized_stories,
        backend=backend,
    )
    local_date = now.astimezone(ZoneInfo(timezone_name)).strftime("%b %d")
    messages = format_editorial_messages(
        intro_tldr=intro_tldr,
        stories=synthesized_stories,
        date_label=local_date,
    )

    report.stories = synthesized_stories
    report.messages = messages
    report.top_lounge_topic = lounge_hook
    report.api_calls_used = int(getattr(backend, "calls_made", 0))

    # Build RankedRadarItems so 14-day dedup marks EVERY item in every selected cluster as seen
    for story in synthesized_stories:
        matching_cluster = next((p[1] for p in enriched_picks if p[1].cluster_id == story.story_id), None)
        report.ranked_items.append(
            RankedRadarItem(
                item=RadarItem(
                    item_id=matching_cluster.item_ids[0] if matching_cluster else story.story_id,
                    canonical_url=matching_cluster.canonical_url if matching_cluster else story.url,
                    url=story.url,
                    title=story.title,
                    summary=story.explanation,
                    source_name=story.sources[0] if story.sources else "Web",
                    channel=channel_name,
                    domain=story.domain,
                    published_at=story.published_at,
                ),
                relevance_score=matching_cluster.relevance_score if matching_cluster else 0.5,
                total_score=float(story.impact_score),
                impact_score=story.impact_score,
                importance=story.importance,
                importance_remark=story.remark,
                domain_bucket=story.bucket,
                summary_text=story.explanation,
                sources_seen=story.sources,
                urls_seen=[story.url] + story.extra_urls,
                embedding=story.embedding,
            )
        )

    if not dry_run and messages:
        if nora_client is None or not channel_id:
            raise ValueError("nora_client and channel_id are required for live #ai-news edition")
        for idx, chunk in enumerate(messages):
            if idx > 0 and post_delay_seconds > 0:
                sleep_fn(post_delay_seconds)
            nora_client.send_message(channel_id, content=chunk)

        for ranked in report.ranked_items:
            state.mark_posted(ranked, now)
        # Also record secondary URLs from multi-source clusters into seen_ids / seen_urls so mirrors don't repeat tomorrow
        for _, cl, _, _, _ in enriched_picks:
            for iid in cl.item_ids:
                if iid not in state.seen_ids:
                    state.seen_ids.append(iid)
            for u in cl.urls:
                cu = canonicalize_url(u)
                if cu and cu not in state.seen_urls:
                    state.seen_urls.append(cu)

        archive.record_run(
            stories=synthesized_stories,
            candidates=snapshots,
            now=now,
            retention_days=digest_cfg.archive_retention_days,
        )

    return report
