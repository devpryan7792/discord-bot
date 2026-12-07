"""Fault-isolated fetchers for Hacker News, HF Papers, RSS/Atom/YouTube, Reddit (Arctic Shift), and GitHub."""

from __future__ import annotations

import html
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from bot.radar.config import SourceConfig
from bot.radar.models import RadarItem, canonicalize_url

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_PRERELEASE_RE = re.compile(r"(?:^|[-._])(rc|alpha|beta|dev|nightly)\d*\b", re.I)
_VERSION_ONLY_RE = re.compile(r"^v?\d+\.\d+(?:\.\d+)?$", re.I)
_USER_AGENT = "Mozilla/5.0 (compatible; PersonalRadarBot/1.0; +https://github.com)"


def clean_html_text(raw: str, *, max_len: int = 500) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _TAG_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def fetch_source_items(
    source: SourceConfig,
    channel: str,
    *,
    session: requests.Session | None = None,
    now: datetime | None = None,
    timeout: float = 12.0,
) -> list[RadarItem]:
    """Fetch items from one configured source, returning [] on transient errors."""
    sess = session or requests.Session()
    now = now or datetime.now(timezone.utc)

    try:
        if source.kind == "hn_algolia":
            return _fetch_hn_algolia(sess, source, channel, timeout=timeout)
        if source.kind == "hf_daily_papers":
            return _fetch_hf_daily_papers(sess, source, channel, timeout=timeout)
        if source.kind == "rss":
            return _fetch_rss(sess, source, channel, timeout=timeout)
        if source.kind == "github_search":
            return _fetch_github_search(sess, source, channel, now=now, timeout=timeout)
        if source.kind == "reddit_arctic":
            return _fetch_reddit_arctic(sess, source, channel, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 — isolate faulty feeds so other sources succeed
        logger.warning("Source '%s' (%s) failed: %s", source.name, source.kind, exc)
        return []
    return []


def _fetch_hn_algolia(
    session: requests.Session,
    source: SourceConfig,
    channel: str,
    *,
    timeout: float,
) -> list[RadarItem]:
    endpoint = (
        "https://hn.algolia.com/api/v1/search"
        if source.tags == "front_page" and not source.query
        else "https://hn.algolia.com/api/v1/search_by_date"
    )
    params: dict[str, Any] = {
        "tags": source.tags,
        "hitsPerPage": source.limit,
    }
    if source.min_points > 0:
        params["numericFilters"] = f"points>={source.min_points}"
    if source.query:
        params["query"] = source.query

    resp = session.get(
        endpoint,
        params=params,
        headers={"User-Agent": _USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    hits = resp.json().get("hits", [])

    items: list[RadarItem] = []
    for hit in hits:
        title = str(hit.get("title") or "").strip()
        object_id = str(hit.get("objectID") or "").strip()
        if not title or not object_id:
            continue
        url = str(hit.get("url") or f"https://news.ycombinator.com/item?id={object_id}")
        points = float(hit.get("points") or 0)
        comments = int(hit.get("num_comments") or 0)
        story_text = clean_html_text(str(hit.get("story_text") or ""))
        summary = story_text or f"HN discussion: {int(points)} pts · {comments} comments"

        item_tags = ["hn"] + ([source.tags] if source.tags and source.tags != "hn" else [])

        items.append(
            RadarItem(
                item_id=f"hn:{object_id}",
                canonical_url=canonicalize_url(url),
                url=url,
                title=title,
                summary=summary,
                source_name=source.name,
                channel=channel,
                domain=source.domain,
                published_at=str(hit.get("created_at") or ""),
                score_hint=points,
                tags=item_tags,
            )
        )
    return items


def _fetch_hf_daily_papers(
    session: requests.Session,
    source: SourceConfig,
    channel: str,
    *,
    timeout: float,
) -> list[RadarItem]:
    resp = session.get(
        "https://huggingface.co/api/daily_papers",
        headers={"User-Agent": _USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        return []

    items: list[RadarItem] = []
    for entry in payload[: source.limit]:
        paper = entry.get("paper") if isinstance(entry, dict) else None
        if not isinstance(paper, dict):
            continue
        paper_id = str(paper.get("id") or "").strip()
        title = _SPACE_RE.sub(" ", str(paper.get("title") or entry.get("title") or "")).strip()
        if not paper_id or not title:
            continue
        url = f"https://huggingface.co/papers/{paper_id}"
        summary = clean_html_text(str(paper.get("summary") or entry.get("summary") or ""))
        upvotes = float(paper.get("upvotes") or 0)

        items.append(
            RadarItem(
                item_id=f"hfpaper:{paper_id}",
                canonical_url=canonicalize_url(url),
                url=url,
                title=title,
                summary=summary,
                source_name=source.name,
                channel=channel,
                domain=source.domain,
                published_at=str(paper.get("publishedAt") or entry.get("publishedAt") or ""),
                score_hint=upvotes,
                tags=["paper", "hf"],
            )
        )
    return items


def _fetch_reddit_arctic(
    session: requests.Session,
    source: SourceConfig,
    channel: str,
    *,
    timeout: float,
) -> list[RadarItem]:
    subreddit = (source.subreddit or "").strip().lstrip("r/")
    if not subreddit:
        return []
    params = {"subreddit": subreddit, "limit": min(max(source.limit, 10), 50), "sort": "desc"}
    url = "https://arctic-shift.photon-reddit.com/api/posts/search"
    # Polite pause & single retry prevents burst 422 "slow down" across consecutive subreddits
    if isinstance(session, requests.Session):
        time.sleep(0.5)
    resp = session.get(url, params=params, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
    if getattr(resp, "status_code", 200) == 422:
        time.sleep(1.5)
        resp = session.get(url, params=params, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    posts = (resp.json() or {}).get("data") or []
    items: list[RadarItem] = []

    for post in posts:
        if not isinstance(post, dict):
            continue
        post_id = str(post.get("id") or "").strip()
        title = _SPACE_RE.sub(" ", str(post.get("title") or "")).strip()
        if not post_id or not title:
            continue
        if bool(post.get("over_18")) or bool(post.get("stickied")):
            continue
        if _is_mostly_non_english(title):
            continue

        selftext = clean_html_text(str(post.get("selftext") or ""))
        if selftext.lower() in ("[removed]", "[deleted]"):
            continue
        raw_url = str(post.get("url") or "").strip()
        permalink = str(post.get("permalink") or "").strip()
        reddit_link = f"https://www.reddit.com{permalink}" if permalink else f"https://www.reddit.com/r/{subreddit}/comments/{post_id}/"
        url = raw_url if raw_url.startswith(("http://", "https://")) and "reddit.com" not in raw_url else reddit_link

        flair = str(post.get("link_flair_text") or "").strip()
        prefix = f"[{flair}] " if flair else ""
        summary = f"{prefix}{selftext}" if selftext else f"{prefix}Discussion on r/{subreddit}"
        if reddit_link != url:
            summary = f"{summary} (Thread: {reddit_link})"

        created_utc = post.get("created_utc")
        pub_iso = ""
        if isinstance(created_utc, (int, float)) and created_utc > 0:
            pub_iso = datetime.fromtimestamp(float(created_utc), tz=timezone.utc).isoformat()

        items.append(
            RadarItem(
                item_id=f"reddit:{post_id}",
                canonical_url=canonicalize_url(url),
                url=url,
                title=title,
                summary=summary[:500],
                source_name=source.name,
                channel=channel,
                domain=source.domain,
                published_at=pub_iso,
                score_hint=float(post.get("score") or 1),
                tags=["reddit", f"r/{subreddit.lower()}"],
            )
        )
        if len(items) >= source.limit:
            break
    return items


def _fetch_rss(
    session: requests.Session,
    source: SourceConfig,
    channel: str,
    *,
    timeout: float,
) -> list[RadarItem]:
    if not source.url:
        return []
    resp = session.get(source.url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    is_release = source.url.rstrip("/").endswith("releases.atom")
    return parse_rss_or_atom(
        resp.text,
        source.name,
        channel,
        limit=source.limit,
        is_release_feed=is_release,
        domain=source.domain,
    )


def parse_rss_or_atom(
    xml_text: str,
    source_name: str,
    channel: str,
    *,
    limit: int = 15,
    is_release_feed: bool = False,
    domain: str = "ai",
) -> list[RadarItem]:
    """Parse RSS 2.0 or Atom/YouTube XML cleanly using stdlib ElementTree."""
    root = ET.fromstring(xml_text.lstrip("\ufeff \t\r\n"))
    items: list[RadarItem] = []

    # RSS 2.0: <rss><channel><item>...
    rss_items = root.findall("./channel/item")
    if rss_items:
        for node in rss_items[:limit]:
            title = _SPACE_RE.sub(" ", _child_text(node, "title")).strip()
            link = _child_text(node, "link").strip()
            guid = _child_text(node, "guid").strip() or link
            desc = clean_html_text(_child_text(node, "description") or _child_text(node, "encoded"))
            pub = _child_text(node, "pubDate").strip()
            if title and link:
                items.append(
                    RadarItem(
                        item_id=f"rss:{canonicalize_url(guid) or guid}",
                        canonical_url=canonicalize_url(link),
                        url=link,
                        title=title,
                        summary=desc,
                        source_name=source_name,
                        channel=channel,
                        domain=domain,
                        published_at=pub,
                        tags=["rss"],
                    )
                )
        return items

    # Atom / YouTube: <feed><entry>... (strip XML namespaces via localname matching)
    for node in _find_by_localname(root, "entry")[:limit]:
        title = _SPACE_RE.sub(" ", _first_child_local(node, "title")).strip()
        link = _extract_atom_link(node)
        if "/shorts/" in link.lower():
            continue
        video_id = _first_child_local(node, "videoId").strip()
        entry_id = _first_child_local(node, "id").strip() or link
        raw_sum = (
            _first_child_local(node, "summary")
            or _first_child_local(node, "content")
            or _first_descendant_local(node, "description")
        )
        summary = clean_html_text(raw_sum)
        pub = (_first_child_local(node, "published") or _first_child_local(node, "updated")).strip()
        if is_release_feed and title:
            if _PRERELEASE_RE.search(title) or _PRERELEASE_RE.search(link):
                continue
            if _VERSION_ONLY_RE.match(title):
                project_prefix = re.sub(r"\s+releases$", "", source_name, flags=re.I).strip()
                if project_prefix and project_prefix.lower() not in title.lower():
                    title = f"{project_prefix} {title}"
        tags = ["atom", "youtube"] if (video_id or "youtube.com/" in link) else ["atom"]
        if title and link:
            items.append(
                RadarItem(
                    item_id=f"atom:{canonicalize_url(entry_id) or entry_id}",
                    canonical_url=canonicalize_url(link),
                    url=link,
                    title=title,
                    summary=summary,
                    source_name=source_name,
                    channel=channel,
                    domain=domain,
                    published_at=pub,
                    tags=tags,
                )
            )
    return items


def _is_mostly_non_english(text: str) -> bool:
    """Filter items dominated by non-Latin scripts so English board cards stay readable."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 12:
        return False
    non_latin = sum(1 for ch in letters if ord(ch) > 0x024F)
    return (non_latin / len(letters)) > 0.25


def _fetch_github_search(
    session: requests.Session,
    source: SourceConfig,
    channel: str,
    *,
    now: datetime,
    timeout: float,
) -> list[RadarItem]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": _USER_AGENT,
    }
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    if source.created_within_days is not None:
        cutoff_date = (now - timedelta(days=source.created_within_days)).date().isoformat()
        date_qualifier = f"created:>={cutoff_date}"
    else:
        days = source.pushed_within_days or 14
        cutoff_date = (now - timedelta(days=days)).date().isoformat()
        date_qualifier = f"pushed:>={cutoff_date}"

    seen_repo_ids: set[str] = set()
    items: list[RadarItem] = []

    for query in source.queries:
        full_q = f"{query} {date_qualifier}"
        resp = session.get(
            "https://api.github.com/search/repositories",
            params={
                "q": full_q,
                "sort": "stars",
                "order": "desc",
                "per_page": source.limit_per_query,
            },
            headers=headers,
            timeout=timeout,
        )
        if resp.status_code == 403:
            logger.warning("GitHub Search rate-limited for query '%s'; skipping remainder.", query)
            break
        resp.raise_for_status()

        for repo in resp.json().get("items", []):
            full_name = str(repo.get("full_name") or "").strip()
            html_url = str(repo.get("html_url") or "").strip()
            if not full_name or not html_url or full_name in seen_repo_ids:
                continue
            seen_repo_ids.add(full_name)

            raw_desc = clean_html_text(str(repo.get("description") or ""))
            if _is_mostly_non_english(f"{full_name} {raw_desc}"):
                continue

            stars = float(repo.get("stargazers_count") or 0)
            lang = str(repo.get("language") or "").strip()
            meta = f"★ {int(stars)}" + (f" · {lang}" if lang else "")
            summary = f"{raw_desc} ({meta})" if raw_desc else meta
            published = str(repo.get("created_at") or repo.get("pushed_at") or "")

            items.append(
                RadarItem(
                    item_id=f"gh:{full_name.lower()}",
                    canonical_url=canonicalize_url(html_url),
                    url=html_url,
                    title=full_name,
                    summary=summary,
                    source_name=source.name,
                    channel=channel,
                    domain=source.domain,
                    published_at=published,
                    score_hint=stars,
                    tags=[str(t) for t in (repo.get("topics") or [])[:5]],
                )
            )
    return items


def _child_text(node: ET.Element, tag: str) -> str:
    for child in node:
        local = child.tag.split("}", 1)[-1]
        if local == tag:
            return "".join(child.itertext())
    return ""


def _find_by_localname(root: ET.Element, target: str) -> list[ET.Element]:
    return [el for el in root.iter() if el.tag.split("}", 1)[-1] == target]


def _first_child_local(node: ET.Element, target: str) -> str:
    for child in node:
        if child.tag.split("}", 1)[-1] == target:
            return "".join(child.itertext())
    return ""


def _first_descendant_local(node: ET.Element, target: str) -> str:
    for el in node.iter():
        if el.tag.split("}", 1)[-1] == target:
            txt = "".join(el.itertext()).strip()
            if txt:
                return txt
    return ""


def _extract_atom_link(node: ET.Element) -> str:
    fallback = ""
    for child in node:
        if child.tag.split("}", 1)[-1] == "link":
            href = str(child.attrib.get("href") or "").strip()
            rel = str(child.attrib.get("rel") or "alternate").strip()
            if rel == "alternate" and href:
                return href
            if href and not fallback:
                fallback = href
    return fallback
