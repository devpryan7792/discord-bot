"""Post-selection context enrichment for #ai-news winners, including YouTube captions and clusters."""

from __future__ import annotations

import html
import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests

from bot.radar.fetchers import clean_html_text
from bot.radar.models import RadarItem, StoryCluster

logger = logging.getLogger(__name__)

_USER_AGENT = "Mozilla/5.0 (compatible; PersonalRadarBot/1.0; +https://github.com)"
_YT_CAPTION_TRACKS_RE = re.compile(r'"captionTracks"\s*:\s*(\[.*?\])')
_NOISE_BLOCK_RE = re.compile(
    r"<(script|style|noscript|nav|header|footer|aside|svg)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_BODY_EXTRACT_RE = re.compile(r"<body\b[^>]*>(.*?)</body>", re.IGNORECASE | re.DOTALL)
_CSS_JUNK_RE = re.compile(r"(?:@layer\b|@supports\b|@media\b|:root\s*\{|--tw-)", re.I)
_MD_BADGE_RE = re.compile(r"\[?!\[[^\]]*\]\([^)]*\)(?:\]\([^)]*\))?")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_SYNTAX_RE = re.compile(r"(^|\n)\s{0,3}[#>*-]+\s*")
_SPACE_RE = re.compile(r"\s+")


def enrich_item_context(
    item: RadarItem,
    *,
    session: requests.Session | None = None,
    max_chars: int = 1400,
    timeout: float = 8.0,
) -> RadarItem:
    """Fetch opening article/README text and top HN comments for selected winners."""
    sess = session or requests.Session()
    parts: list[str] = []

    base_summary = item.summary.strip()
    is_placeholder = (
        base_summary.startswith("HN discussion:")
        or base_summary.startswith(("http://", "https://"))
        or "Discussion on r/" in base_summary
    )
    if base_summary and not is_placeholder:
        parts.append(base_summary)

    gh_repo = _extract_github_repo(item)
    if gh_repo:
        readme_text = _fetch_github_readme(sess, gh_repo, timeout=timeout, max_chars=max_chars)
        if readme_text:
            parts.append(f"README: {readme_text}")
    elif _extract_youtube_video_id(item.url):
        yt_text = _fetch_youtube_transcript(sess, item.url, timeout=timeout, max_chars=1400)
        if yt_text:
            parts.append(f"Video transcript: {yt_text}")
    elif _needs_article_fetch(item, base_summary):
        article_text = _fetch_article_excerpt(sess, item.url, timeout=timeout, max_chars=1100)
        if article_text:
            parts.append(f"Article: {article_text}")

    if item.item_id.startswith("hn:"):
        hn_id = item.item_id.split(":", 1)[1]
        comments_text = _fetch_hn_top_comments(sess, hn_id, timeout=timeout, max_chars=600)
        if comments_text:
            parts.append(f"HN reactions: {comments_text}")

    if not parts:
        return item

    combined = " | ".join(parts)
    if len(combined) > max_chars:
        combined = combined[: max_chars - 3].rstrip() + "..."
    return item.model_copy(update={"summary": combined})


def enrich_cluster_context(
    cluster: StoryCluster,
    *,
    session: requests.Session | None = None,
    max_chars: int = 2400,
    timeout: float = 8.0,
) -> StoryCluster:
    """Enrich a multi-source story cluster using primary URL, YouTube captions, README, and HN comments."""
    sess = session or requests.Session()
    hn_id = next((iid[3:] for iid in cluster.item_ids if iid.startswith("hn:")), "")
    gh_id = next((iid for iid in cluster.item_ids if iid.startswith("gh:")), "")

    seed_item = RadarItem(
        item_id=gh_id or (f"hn:{hn_id}" if hn_id else cluster.cluster_id),
        canonical_url=cluster.canonical_url,
        url=cluster.primary_url,
        title=cluster.title,
        summary=cluster.snippet,
        source_name=cluster.sources[0] if cluster.sources else "Web",
        channel="ai_news",
        domain=cluster.domain,
        published_at=cluster.published_at,
        score_hint=cluster.peak_score_hint,
        tags=cluster.tags,
    )
    enriched_primary = enrich_item_context(seed_item, session=sess, max_chars=1800, timeout=timeout)
    parts = [enriched_primary.summary] if enriched_primary.summary else []

    # Check if any secondary URL in the cluster is a YouTube video or GitHub repo we haven't read yet
    seen_urls = {cluster.primary_url}
    for extra_url in cluster.urls:
        if extra_url in seen_urls:
            continue
        seen_urls.add(extra_url)
        if _extract_youtube_video_id(extra_url) and not _extract_youtube_video_id(cluster.primary_url):
            yt_text = _fetch_youtube_transcript(sess, extra_url, timeout=timeout, max_chars=900)
            if yt_text:
                parts.append(f"YouTube coverage ({extra_url}): {yt_text}")
                break
        if "github.com/" in extra_url.lower() and not _extract_github_repo(seed_item):
            gh_probe = _extract_github_repo(seed_item.model_copy(update={"url": extra_url, "item_id": ""}))
            if gh_probe:
                rm = _fetch_github_readme(sess, gh_probe, timeout=timeout, max_chars=700)
                if rm:
                    parts.append(f"Repo README ({gh_probe}): {rm}")
                    break

    combined = " | ".join(p for p in parts if p).strip()
    if len(combined) > max_chars:
        combined = combined[: max_chars - 3].rstrip() + "..."
    return cluster.model_copy(update={"snippet": combined or cluster.snippet})


def _extract_github_repo(item: RadarItem) -> str | None:
    if item.item_id.startswith("gh:"):
        repo = item.item_id[3:].strip()
        if "/" in repo:
            return repo
    parsed = urlparse(item.url)
    if parsed.netloc.lower() in ("github.com", "www.github.com"):
        segs = [s for s in parsed.path.strip("/").split("/") if s]
        if len(segs) >= 2 and segs[0] not in ("topics", "explore", "search"):
            return f"{segs[0]}/{segs[1]}"
    return None


def _needs_article_fetch(item: RadarItem, base_summary: str) -> bool:
    if not item.url.startswith(("http://", "https://")):
        return False
    parsed = urlparse(item.url)
    skip_hosts = (
        "news.ycombinator.com",
        "github.com",
        "www.github.com",
        "reddit.com",
        "www.reddit.com",
        "x.com",
        "twitter.com",
        "youtube.com",
        "www.youtube.com",
        "youtu.be",
    )
    if parsed.netloc.lower() in skip_hosts:
        return False
    return len(base_summary) < 260 or base_summary.startswith("HN discussion:") or base_summary.startswith(("http://", "https://"))


def _extract_youtube_video_id(url: str) -> str | None:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host in ("youtu.be", "www.youtu.be"):
        vid = parsed.path.strip("/").split("/", 1)[0]
        return vid or None
    if "youtube.com" in host:
        if parsed.path == "/watch":
            qs = parse_qs(parsed.query)
            vals = qs.get("v")
            return vals[0] if vals else None
        if parsed.path.startswith("/embed/"):
            return parsed.path.split("/", 2)[2] or None
    return None


def _fetch_youtube_transcript(
    session: requests.Session,
    url: str,
    *,
    timeout: float,
    max_chars: int,
) -> str:
    video_id = _extract_youtube_video_id(url)
    if not video_id:
        return ""
    try:
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        resp = session.get(
            watch_url,
            headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            timeout=timeout,
        )
        if resp.status_code >= 400:
            return ""
        match = _YT_CAPTION_TRACKS_RE.search(resp.text)
        if not match:
            return ""
        tracks = json.loads(match.group(1))
        if not isinstance(tracks, list) or not tracks:
            return ""
        chosen = next(
            (t for t in tracks if str(t.get("languageCode", "")).startswith("en")),
            tracks[0],
        )
        base_url = str(chosen.get("baseUrl") or "").replace("\\u0026", "&")
        if not base_url:
            return ""
        cap_resp = session.get(base_url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
        if cap_resp.status_code >= 400 or not cap_resp.text.strip():
            return ""
        root = ET.fromstring(cap_resp.text.lstrip("\ufeff \t\r\n"))
        lines = [
            html.unescape("".join(el.itertext())).strip()
            for el in root.iter()
            if el.tag.split("}", 1)[-1] == "text"
        ]
        joined = _SPACE_RE.sub(" ", " ".join(l for l in lines if l)).strip()
        if len(joined) > max_chars:
            return joined[: max_chars - 3].rstrip() + "..."
        return joined
    except Exception as exc:  # noqa: BLE001
        logger.debug("YouTube caption fetch skipped for %s: %s", url, exc)
        return ""


def _fetch_github_readme(
    session: requests.Session,
    repo: str,
    *,
    timeout: float,
    max_chars: int,
) -> str:
    url = f"https://raw.githubusercontent.com/{repo}/HEAD/README.md"
    try:
        resp = session.get(url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
        if resp.status_code >= 400:
            return ""
        return _clean_markdown(resp.text[:8000], max_chars=max_chars)
    except Exception as exc:  # noqa: BLE001
        logger.debug("README fetch skipped for %s: %s", repo, exc)
        return ""


def _fetch_article_excerpt(
    session: requests.Session,
    url: str,
    *,
    timeout: float,
    max_chars: int,
) -> str:
    try:
        resp = session.get(url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
        if resp.status_code >= 400:
            return ""
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        if ctype and "html" not in ctype and "text/plain" not in ctype and "xml" not in ctype:
            return ""
        raw_html = resp.text[:350_000]
        body_match = _BODY_EXTRACT_RE.search(raw_html)
        target_html = body_match.group(1) if body_match else raw_html
        stripped = _NOISE_BLOCK_RE.sub(" ", target_html)
        cleaned = clean_html_text(stripped, max_len=max_chars)
        if _CSS_JUNK_RE.search(cleaned[:250]):
            return ""
        return cleaned
    except Exception as exc:  # noqa: BLE001
        logger.debug("Article fetch skipped for %s: %s", url, exc)
        return ""


def _fetch_hn_top_comments(
    session: requests.Session,
    hn_id: str,
    *,
    timeout: float,
    max_chars: int,
) -> str:
    url = f"https://hn.algolia.com/api/v1/items/{hn_id}"
    try:
        resp = session.get(url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
        if resp.status_code >= 400:
            return ""
        data: Any = resp.json()
        children = data.get("children") if isinstance(data, dict) else None
        if not isinstance(children, list):
            return ""
        snippets: list[str] = []
        for child in children:
            if not isinstance(child, dict):
                continue
            raw_text = str(child.get("text") or "").strip()
            if not raw_text:
                continue
            cleaned = clean_html_text(raw_text, max_len=240)
            if len(cleaned) >= 20:
                snippets.append(cleaned)
            if len(snippets) >= 2:
                break
        joined = " / ".join(snippets)
        if len(joined) > max_chars:
            return joined[: max_chars - 3].rstrip() + "..."
        return joined
    except Exception as exc:  # noqa: BLE001
        logger.debug("HN comment fetch skipped for %s: %s", hn_id, exc)
        return ""


def _clean_markdown(raw_md: str, *, max_chars: int) -> str:
    text = _MD_CODE_BLOCK_RE.sub(" ", raw_md)
    text = _MD_BADGE_RE.sub(" ", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = clean_html_text(text, max_len=max_chars * 2)
    text = _MD_SYNTAX_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text
