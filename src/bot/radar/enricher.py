"""Post-selection context enrichment for winning #ai-news board cards."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urlparse

import requests

from bot.radar.fetchers import clean_html_text
from bot.radar.models import RadarItem

logger = logging.getLogger(__name__)

_USER_AGENT = "PersonalRadarBot/1.0 (+https://github.com)"
_NOISE_BLOCK_RE = re.compile(
    r"<(script|style|noscript|nav|header|footer|aside)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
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
    is_generic_hn = base_summary.startswith("HN discussion:")
    if base_summary and not is_generic_hn and not base_summary.startswith(("http://", "https://")):
        parts.append(base_summary)

    gh_repo = _extract_github_repo(item)
    if gh_repo:
        readme_text = _fetch_github_readme(sess, gh_repo, timeout=timeout, max_chars=max_chars)
        if readme_text:
            parts.append(f"README: {readme_text}")
    elif _needs_article_fetch(item, base_summary):
        article_text = _fetch_article_excerpt(sess, item.url, timeout=timeout, max_chars=900)
        if article_text:
            parts.append(f"Article: {article_text}")

    if item.item_id.startswith("hn:"):
        hn_id = item.item_id.split(":", 1)[1]
        comments_text = _fetch_hn_top_comments(sess, hn_id, timeout=timeout, max_chars=500)
        if comments_text:
            parts.append(f"HN reactions: {comments_text}")

    if not parts:
        return item

    combined = " | ".join(parts)
    if len(combined) > max_chars:
        combined = combined[: max_chars - 3].rstrip() + "..."
    return item.model_copy(update={"summary": combined})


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
    if parsed.netloc.lower() in ("news.ycombinator.com", "github.com", "www.github.com"):
        return False
    return len(base_summary) < 220 or base_summary.startswith("HN discussion:") or base_summary.startswith(("http://", "https://"))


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
        stripped = _NOISE_BLOCK_RE.sub(" ", resp.text[:80_000])
        return clean_html_text(stripped, max_len=max_chars)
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
