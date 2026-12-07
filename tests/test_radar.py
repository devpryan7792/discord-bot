"""Unit tests for #ai-news casual digest selection, categorization, formatting, and fetchers."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import json

from bot.radar.ask import deliver_ask_result, parse_window_hours, run_ask_nora
from bot.radar.config import DedupConfig, DigestConfig, RadarChannelConfig, SourceConfig, load_radar_config
from bot.radar.digest import (
    classify_item_category,
    compute_impact_score,
    select_and_summarize_digest,
)
from bot.radar.editor import cluster_fresh_candidates, run_api_editorial_pipeline
from bot.radar.embeddings import HashNgramEmbedder
from bot.radar.enricher import enrich_item_context
from bot.radar.fetchers import fetch_source_items, parse_rss_or_atom
from bot.radar.formatter import (
    BUCKET_HEADERS,
    CATEGORY_HEADERS,
    HeuristicRadarSummarizer,
    clip_to_clean_sentences,
    format_digest_messages,
)
from bot.radar.models import (
    IMPORTANCE_BADGES,
    ActiveBoardItem,
    ArchivedStory,
    CandidateSnapshot,
    NewsArchive,
    RadarItem,
    RadarState,
    RankedRadarItem,
    SeenEntry,
    canonicalize_url,
)
from bot.radar.pipeline import run_radar

IST = ZoneInfo("Asia/Kolkata")


def _make_channel_cfg() -> RadarChannelConfig:
    return RadarChannelConfig(
        max_posts_per_run=5,
        daily_post_cap=20,
        min_relevance_score=0.01,
        interests=[
            "major AI model release open weights GPT Claude Qwen Llama MCP RAG agent",
            "new programming language compiler framework viral open source developer tool",
        ],
        blocked_keywords=["crypto airdrop"],
        sources=[SourceConfig(kind="hn_algolia", name="Hacker News")],
    )


class FakeDigestDiscordClient:
    def __init__(self, *, nora_id: str = "nora-bot-1") -> None:
        self.nora_id = nora_id
        self.sent: list[dict[str, Any]] = []

    def send_message(
        self,
        channel_id: str,
        *,
        content: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        msg_id = f"msg-{len(self.sent) + 1}"
        self.sent.append({"id": msg_id, "channel_id": channel_id, "content": content, "embeds": embeds})
        return {"id": msg_id}


def test_canonicalize_url_and_rss_atom_parsing() -> None:
    a = canonicalize_url("http://www.Example.com/blog/mcp/?utm_source=x&id=2")
    b = canonicalize_url("https://example.com/blog/mcp?id=2")
    assert a == b == "https://example.com/blog/mcp?id=2"

    atom = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>tag:gh,2026:1</id>
        <title>Zig 0.15 Released</title>
        <link rel="alternate" href="https://ziglang.org/news/0.15"/>
        <summary>&lt;p&gt;New incremental compiler backend.&lt;/p&gt;</summary>
      </entry>
    </feed>"""
    items = parse_rss_or_atom(atom, "Zig Blog", "ai_news")
    assert len(items) == 1
    assert items[0].title == "Zig 0.15 Released"
    assert items[0].summary == "New incremental compiler backend."


def test_faulty_source_is_isolated() -> None:
    class FailingSession:
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise TimeoutError("down")

    src = SourceConfig(kind="rss", name="Broken", url="https://broken.invalid/rss.xml")
    assert fetch_source_items(src, "ai_news", session=FailingSession()) == []  # type: ignore[arg-type]


def test_hn_show_hn_tag_fetching() -> None:
    captured_params: list[dict[str, Any]] = []

    class FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {
                "hits": [
                    {
                        "objectID": "9001",
                        "title": "Show HN: I built a local Blender controller with Qwen",
                        "url": "https://example.com/blender-mcp",
                        "points": 140,
                        "num_comments": 35,
                        "created_at": "2026-12-07T08:00:00Z",
                    }
                ]
            }

    class FakeSession:
        def get(self, url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> FakeResp:
            if params:
                captured_params.append(params)
            return FakeResp()

    src = SourceConfig(kind="hn_algolia", name="Hacker News (Show HN)", tags="show_hn", min_points=30)
    items = fetch_source_items(src, "ai_news", session=FakeSession())  # type: ignore[arg-type]
    assert captured_params[0]["tags"] == "show_hn"
    assert len(items) == 1
    assert "show_hn" in items[0].tags
    assert classify_item_category(items[0]) == "builds"


def test_classify_item_category_covers_all_four_buckets() -> None:
    model_item = RadarItem(
        item_id="rss:qwen",
        canonical_url="https://huggingface.co/blog/qwen4",
        url="https://huggingface.co/blog/qwen4",
        title="Welcome Qwen 4: Open-weight reasoning model on-device",
        summary="New open weights benchmark release.",
        source_name="Hugging Face Blog",
        channel="ai_news",
    )
    build_item = RadarItem(
        item_id="hn:build",
        canonical_url="https://example.com/drone",
        url="https://example.com/drone",
        title="Show HN: I built an autonomous room drone wired to local vision",
        summary="Weekend project experiment running locally on CPU.",
        source_name="Hacker News (Show HN)",
        channel="ai_news",
        tags=["show_hn"],
    )
    tool_item = RadarItem(
        item_id="gh:dev/context-mode",
        canonical_url="https://github.com/dev/context-mode",
        url="https://github.com/dev/context-mode",
        title="dev/context-mode",
        summary="MCP plugin using SQLite FTS5 to trim coding agent context bloat.",
        source_name="GitHub Breakout Repos",
        channel="ai_news",
    )
    shift_item = RadarItem(
        item_id="rss:zig",
        canonical_url="https://ziglang.org/news/0.15",
        url="https://ziglang.org/news/0.15",
        title="Zig 0.15 programming language introduces new compiler and async standard",
        summary="Incremental compilation and new standard async I/O interface.",
        source_name="Lobsters",
        channel="ai_news",
    )

    assert classify_item_category(model_item) == "models"
    assert classify_item_category(build_item) == "builds"
    assert classify_item_category(tool_item) == "tools"
    assert classify_item_category(shift_item) == "shifts"


def test_digest_dedup_diversity_stale_filter_and_legacy_migration() -> None:
    embedder = HashNgramEmbedder()
    ch_cfg = _make_channel_cfg()
    digest_cfg = DigestConfig(
        max_items_per_run=4,
        max_per_category=1,
        max_per_source=1,
        min_entry_score=40,
        max_item_age_days=4,
    )
    client = FakeDigestDiscordClient()
    now = datetime(2026, 12, 7, 13, 15, tzinfo=IST)

    # Legacy active_board item + 14-day history item should both be deduplicated away cleanly
    state = RadarState(
        date_str="2026-12-07",
        active_board=[
            ActiveBoardItem(
                item_id="legacy:1",
                canonical_url="https://legacy.example/old-card",
                title="Old Board Story",
                url="https://legacy.example/old-card",
                source_name="HN",
                summary_text="Old card",
                score=55,
                initial_score=70,
                created_at=(now - timedelta(hours=8)).isoformat(),
                last_updated_at=now.isoformat(),
            )
        ],
    )

    cands = [
        RadarItem(
            item_id="legacy:1",
            canonical_url="https://legacy.example/old-card",
            url="https://legacy.example/old-card",
            title="Old Board Story",
            summary="New AI model GPT Claude benchmark released.",
            source_name="OpenAI News",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=900.0,
        ),
        RadarItem(
            item_id="rss:stale",
            canonical_url="https://blog.dev/stale",
            url="https://blog.dev/stale",
            title="Stale Model Announcement",
            summary="GPT Claude open weights benchmark released.",
            source_name="OpenAI News",
            channel="ai_news",
            published_at=(now - timedelta(days=8)).isoformat(),
            score_hint=800.0,
        ),
        RadarItem(
            item_id="rss:cjk",
            canonical_url="https://example.com/cjk",
            url="https://example.com/cjk",
            title="这是一个完全非英文的仓库标题测试",
            summary="New open source MCP agent.",
            source_name="GitHub Breakout Repos",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=9999.0,
        ),
        RadarItem(
            item_id="rss:qwen4",
            canonical_url="https://huggingface.co/blog/qwen4",
            url="https://huggingface.co/blog/qwen4",
            title="Welcome Qwen 4: Cutting-edge intelligence on-device",
            summary="Qwen 4 ships smaller open weights that run fast locally on phones and laptops.",
            source_name="Hugging Face Blog",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=400.0,
        ),
        RadarItem(
            item_id="rss:model2",
            canonical_url="https://openai.com/news/o4",
            url="https://openai.com/news/o4",
            title="OpenAI GPT-5 reasoning model update",
            summary="OpenAI announces GPT-5 reasoning benchmark update.",
            source_name="OpenAI News",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=300.0,
        ),
        RadarItem(
            item_id="hn:show1",
            canonical_url="https://example.com/blender-mcp",
            url="https://example.com/blender-mcp",
            title="Show HN: I built a local voice Blender controller",
            summary="Someone wired local Qwen to control Blender 3D scenes via natural language.",
            source_name="Hacker News (Show HN)",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=350.0,
            tags=["show_hn"],
        ),
        RadarItem(
            item_id="gh:dev/mcp",
            canonical_url="https://github.com/dev/mcp",
            url="https://github.com/dev/mcp",
            title="dev/mcp-context",
            summary="Free SQLite FTS5 plugin that trims giant coding-agent tool outputs out of context.",
            source_name="GitHub Breakout Repos",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=1200.0,
        ),
    ]

    rep = select_and_summarize_digest(
        candidates=cands,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        digest_cfg=digest_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=now,
        post_delay_seconds=0.0,
    )

    assert state.active_board == []
    assert rep.dropped_exact_dup == 1
    assert rep.dropped_stale == 1
    assert rep.dropped_non_english == 1
    assert rep.dropped_capped >= 1
    # Only 1 model kept (max_per_category=1), plus Show HN build and GitHub tool
    selected_ids = {r.item.item_id for r in rep.selected}
    assert selected_ids == {"rss:qwen4", "hn:show1", "gh:dev/mcp"}
    assert len(client.sent) == 1
    msg = client.sent[0]["content"]
    assert client.sent[0]["embeds"] is None
    assert "Score " not in msg
    assert "React " not in msg
    assert "(<https://huggingface.co/blog/qwen4>)" in msg
    assert CATEGORY_HEADERS["models"] in msg
    assert CATEGORY_HEADERS["builds"] in msg
    assert CATEGORY_HEADERS["tools"] in msg
    assert state.count_today("ai_news") == 3
    assert "rss:qwen4" in state.seen_ids


def test_digest_skips_posting_when_empty_and_chunks_under_limit() -> None:
    embedder = HashNgramEmbedder()
    ch_cfg = _make_channel_cfg()
    client = FakeDigestDiscordClient()
    state = RadarState()
    now = datetime(2026, 12, 7, 9, 0, tzinfo=IST)

    empty_rep = select_and_summarize_digest(
        candidates=[],
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(),
        digest_cfg=DigestConfig(),
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=now,
    )
    assert empty_rep.selected == []
    assert empty_rep.messages == []
    assert client.sent == []

    # Verify multi-message chunking enforces max_chars cleanly without losing entries
    items = [
        RankedRadarItem(
            item=RadarItem(
                item_id=f"id:{i}",
                canonical_url=f"https://example.com/{i}",
                url=f"https://example.com/{i}",
                title=f"Cool Project {i}",
                source_name="HN",
                channel="ai_news",
            ),
            relevance_score=0.5,
            total_score=70.0,
            impact_score=70,
            category=cat,
            summary_text="A clean plain-English explanation of what this project actually builds and why people like it.",
        )
        for i, cat in enumerate(["models", "builds", "tools", "shifts"])
    ]
    chunks = format_digest_messages(items, time_phase="morning", max_chars=260)
    assert len(chunks) >= 2
    assert all(len(c) <= 260 for c in chunks)
    joined = "\n".join(chunks)
    for i in range(4):
        assert f"Cool Project {i}" in joined


def test_dry_run_pipeline_does_not_mutate_state_and_heuristic_cleans_noise() -> None:
    radar_cfg = load_radar_config("config/radar.yaml")

    class FakeResp:
        def __init__(self, status_code: int, payload: Any = None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def raise_for_status(self) -> None:
            pass

        def json(self) -> Any:
            return self._payload

    class FakeSession:
        def get(self, url: str, **kwargs: Any) -> FakeResp:
            if "hn.algolia.com" in url:
                return FakeResp(
                    200,
                    {
                        "hits": [
                            {
                                "objectID": "777",
                                "title": "DeepSeek R2 Open Weights Model Released",
                                "url": "https://example.com/deepseek-r2",
                                "points": 620,
                                "num_comments": 200,
                            }
                        ]
                    },
                )
            if "huggingface.co/api/daily_papers" in url:
                return FakeResp(200, [])
            if "api.github.com/search/repositories" in url:
                return FakeResp(200, {"items": []})
            return FakeResp(200, text='<feed xmlns="http://www.w3.org/2005/Atom"></feed>')

    state = RadarState(
        seen_ids=["old-1"],
        recent_entries=[
            SeenEntry(
                item_id="old-1",
                canonical_url="https://old.dev",
                title="Old",
                channel="ai_news",
                posted_at="2026-12-06T09:00:00+05:30",
            )
        ],
    )
    res = run_radar(
        radar_cfg=radar_cfg,
        state=state,
        embedder=HashNgramEmbedder(),
        nora_client=None,
        channel_id_map={},
        session=FakeSession(),  # type: ignore[arg-type]
        now=datetime(2026, 12, 6, 15, 0, tzinfo=IST),
        dry_run=True,
    )
    assert len(res.digest_report.selected) == 1
    assert len(res.digest_report.messages) == 1
    assert "777" not in state.seen_ids  # Dry run leaves state untouched

    bare_url_item = RadarItem(
        item_id="rss:1",
        canonical_url="https://openai.com/index/test",
        url="https://openai.com/index/test",
        title="OpenAI Update",
        summary="https://openai.com/index/test",
        source_name="OpenAI News",
        channel="ai_news",
    )
    assert HeuristicRadarSummarizer().summarize_item(bare_url_item) == "Trending pick spotted via OpenAI News."
    assert compute_impact_score(bare_url_item, relevance_score=0.5, backend_name="fastembed") >= 40


def test_github_uses_created_filter_and_skips_non_english() -> None:
    now = datetime(2026, 12, 6, 15, 0, tzinfo=IST)
    captured_queries: list[str] = []

    class FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {
                "items": [
                    {
                        "full_name": "old/cjk-spam",
                        "html_url": "https://github.com/old/cjk-spam",
                        "stargazers_count": 50000,
                        "language": "Python",
                        "description": "这是一个中文测试仓库介绍，包含很多汉字描述信息。",
                        "created_at": "2026-12-05T10:00:00Z",
                    },
                    {
                        "full_name": "fresh/mcp-agent",
                        "html_url": "https://github.com/fresh/mcp-agent",
                        "stargazers_count": 400,
                        "language": "Python",
                        "description": "Brand new MCP agent framework released.",
                        "created_at": "2026-12-04T10:00:00Z",
                    },
                ]
            }

    class FakeSession:
        def get(self, url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> FakeResp:
            if params and "q" in params:
                captured_queries.append(params["q"])
            return FakeResp()

    src = SourceConfig(
        kind="github_search",
        name="GitHub Breakout Repos",
        queries=["topic:mcp-server stars:>80"],
        created_within_days=14,
    )
    items = fetch_source_items(src, "ai_news", session=FakeSession(), now=now)  # type: ignore[arg-type]
    assert len(captured_queries) == 1
    assert "created:>=" in captured_queries[0]
    assert "pushed:>=" not in captured_queries[0]
    assert [i.title for i in items] == ["fresh/mcp-agent"]


def test_enrich_item_context_handles_github_hn_and_errors() -> None:
    class FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: Any = None, ctype: str = "text/html") -> None:
            self.status_code = status_code
            self.text = text
            self._json = json_data
            self.headers = {"Content-Type": ctype}

        def json(self) -> Any:
            return self._json

    class FakeSession:
        def get(self, url: str, **kwargs: Any) -> FakeResp:
            if "raw.githubusercontent.com/dev/mcp/HEAD/README.md" in url:
                return FakeResp(
                    200,
                    text="[![Build](https://img.shields.io/badge.svg)](https://ci)\n# MCP Tool\nFast local SQLite bridge for coding agents.",
                    ctype="text/plain",
                )
            if "example.com/drone-post" in url:
                return FakeResp(
                    200,
                    text="<html><script>bad()</script><body><p>Autonomous drone runs vision loops locally.</p></body></html>",
                    ctype="text/html",
                )
            if "hn.algolia.com/api/v1/items/555" in url:
                return FakeResp(
                    200,
                    json_data={
                        "children": [
                            {"text": "<p>Latency stays under 40ms on CPU in our test.</p>"},
                            {"text": "too short"},
                            {"text": "<p>Works well indoors, battery limit is 12 minutes.</p>"},
                        ]
                    },
                    ctype="application/json",
                )
            if "example.com/paper.pdf" in url:
                return FakeResp(200, text="%PDF-1.5...", ctype="application/pdf")
            if "example.com/css-page" in url:
                return FakeResp(
                    200,
                    text="<html><head><style>@layer properties{@supports (-webkit-hyphens:none){}}"
                    + ("a" * 90000)
                    + "</style></head><body><p>Actual security bulletin fix note.</p></body></html>",
                    ctype="text/html",
                )
            raise TimeoutError("network timeout")

    sess = FakeSession()

    gh_item = RadarItem(
        item_id="gh:dev/mcp",
        canonical_url="https://github.com/dev/mcp",
        url="https://github.com/dev/mcp",
        title="dev/mcp",
        summary="Bridge (★ 250)",
        source_name="GitHub Breakout Repos",
        channel="ai_news",
    )
    enriched_gh = enrich_item_context(gh_item, session=sess)  # type: ignore[arg-type]
    assert "README:" in enriched_gh.summary
    assert "Fast local SQLite bridge for coding agents." in enriched_gh.summary
    assert "img.shields.io" not in enriched_gh.summary

    hn_item = RadarItem(
        item_id="hn:555",
        canonical_url="https://example.com/drone-post",
        url="https://example.com/drone-post",
        title="I gave Claude a $100 drone",
        summary="HN discussion: 262 pts · 98 comments",
        source_name="Hacker News (Front Page)",
        channel="ai_news",
    )
    enriched_hn = enrich_item_context(hn_item, session=sess)  # type: ignore[arg-type]
    assert "Autonomous drone runs vision loops locally." in enriched_hn.summary
    assert "Latency stays under 40ms" in enriched_hn.summary
    assert "battery limit is 12 minutes" in enriched_hn.summary

    pdf_item = RadarItem(
        item_id="rss:pdf",
        canonical_url="https://example.com/paper.pdf",
        url="https://example.com/paper.pdf",
        title="Paper",
        summary="",
        source_name="Test",
        channel="ai_news",
    )
    enriched_pdf = enrich_item_context(pdf_item, session=sess)  # type: ignore[arg-type]
    assert enriched_pdf.summary == ""

    css_item = RadarItem(
        item_id="rss:css",
        canonical_url="https://example.com/css-page",
        url="https://example.com/css-page",
        title="Security Bulletin",
        summary="",
        source_name="Test",
        channel="ai_news",
    )
    enriched_css = enrich_item_context(css_item, session=sess)  # type: ignore[arg-type]
    assert "@layer" not in enriched_css.summary
    assert "Actual security bulletin fix note." in enriched_css.summary


def test_release_atom_feed_skips_rc_prereleases_and_prefixes_bare_versions() -> None:
    atom = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>tag:gh,2026:rc</id>
        <title>v0.40.21-rc0</title>
        <link rel="alternate" href="https://github.com/ollama/ollama/releases/tag/v0.40.21-rc0"/>
        <summary>Pre-release candidate</summary>
      </entry>
      <entry>
        <id>tag:gh,2026:rc-url-only</id>
        <title>v0.40.22</title>
        <link rel="alternate" href="https://github.com/ollama/ollama/releases/tag/v0.40.22-rc0"/>
        <summary>Hidden RC in release tag URL</summary>
      </entry>
      <entry>
        <id>tag:gh,2026:stable</id>
        <title>v0.40.21</title>
        <link rel="alternate" href="https://github.com/ollama/ollama/releases/tag/v0.40.21"/>
        <summary>Adds Qwen4-35B-A3B support</summary>
      </entry>
    </feed>"""
    items = parse_rss_or_atom(atom, "Ollama Releases", "ai_news", is_release_feed=True)
    assert [i.title for i in items] == ["Ollama v0.40.21"]


def test_clip_to_clean_sentences_avoids_mid_word_cutoffs() -> None:
    text = (
        "Materia-UI is a React UI library inspired by Final Fantasy VII components. "
        "It helps devs drop nostalgic interfaces into React apps without recreating styles from scratch overnight."
    )
    clipped = clip_to_clean_sentences(text, max_len=120)
    assert clipped == "Materia-UI is a React UI library inspired by Final Fantasy VII components."


def test_youtube_atom_captions_and_reddit_arctic_fetcher() -> None:
    yt_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns:media="http://search.yahoo.com/mrss/" xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>yt:video:short1</id>
        <yt:videoId>short1</yt:videoId>
        <title>Quick Short</title>
        <link rel="alternate" href="https://www.youtube.com/shorts/short1"/>
        <published>2026-12-07T10:00:00+00:00</published>
      </entry>
      <entry>
        <id>yt:video:abc123</id>
        <yt:videoId>abc123</yt:videoId>
        <title>New Open Chinese Reasoning Model Explained</title>
        <link rel="alternate" href="https://www.youtube.com/watch?v=abc123"/>
        <published>2026-12-07T12:00:00+00:00</published>
        <updated>2026-12-07T18:00:00+00:00</updated>
        <media:group>
          <media:description>Deep dive on KV cache compression and benchmarks.</media:description>
        </media:group>
      </entry>
    </feed>"""

    yt_items = parse_rss_or_atom(yt_xml, "YouTube — AI Explained", "ai_news", domain="youtube")
    assert len(yt_items) == 1
    assert yt_items[0].title == "New Open Chinese Reasoning Model Explained"
    assert yt_items[0].published_at == "2026-12-07T12:00:00+00:00"
    assert "youtube" in yt_items[0].tags
    assert "KV cache compression" in yt_items[0].summary

    class FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: Any = None) -> None:
            self.status_code = status_code
            self.text = text
            self._json = json_data

        def raise_for_status(self) -> None:
            pass

        def json(self) -> Any:
            return self._json

    class FakeSession:
        def get(self, url: str, **kwargs: Any) -> FakeResp:
            if "watch?v=abc123" in url:
                html_doc = '<script>{"captionTracks":[{"languageCode":"en","baseUrl":"https://www.youtube.com/api/timedtext?v=abc123"}]}</script>'
                return FakeResp(200, text=html_doc)
            if "timedtext?v=abc123" in url:
                return FakeResp(200, text="<transcript><text>It cuts KV cache memory by 4x on 24GB GPUs.</text></transcript>")
            if "arctic-shift.photon-reddit.com" in url:
                return FakeResp(
                    200,
                    json_data={
                        "data": [
                            {
                                "id": "r1",
                                "title": "Removed post",
                                "selftext": "[removed]",
                                "url": "https://reddit.com/r/LocalLLaMA/1",
                                "permalink": "/r/LocalLLaMA/comments/r1/x/",
                            },
                            {
                                "id": "r2",
                                "title": "CUDA sparse flash attention speedup trick",
                                "selftext": "Benchmarked 1.9x faster decode on RTX 4090.",
                                "url": "https://github.com/dev/sparse-fa",
                                "permalink": "/r/LocalLLaMA/comments/r2/sparse/",
                                "score": 180,
                                "created_utc": 1796670000,
                            },
                        ]
                    },
                )
            return FakeResp(404)

    enriched = enrich_item_context(yt_items[0], session=FakeSession())  # type: ignore[arg-type]
    assert "cuts KV cache memory by 4x" in enriched.summary

    reddit_src = SourceConfig(kind="reddit_arctic", name="Reddit r/LocalLLaMA", domain="ai", subreddit="LocalLLaMA")
    r_items = fetch_source_items(reddit_src, "ai_news", session=FakeSession())  # type: ignore[arg-type]
    assert len(r_items) == 1
    assert r_items[0].item_id == "reddit:r2"
    assert r_items[0].domain == "ai"
    assert r_items[0].url == "https://github.com/dev/sparse-fa"


def test_cross_source_clustering_and_api_editorial_pipeline() -> None:
    embedder = HashNgramEmbedder()
    ch_cfg = _make_channel_cfg()
    digest_cfg = DigestConfig(
        max_selected_stories=6,
        max_per_domain_bucket=3,
        max_api_calls=8,
        min_entry_score=30,
    )
    now = datetime(2026, 12, 8, 20, 13, tzinfo=IST)
    state = RadarState()
    archive = NewsArchive()
    client = FakeDigestDiscordClient()

    cands = [
        RadarItem(
            item_id="hn:100",
            canonical_url="https://deepseek.example/v4",
            url="https://deepseek.example/v4",
            title="DeepSeek V4 Open Weights Model Released",
            summary="Open weights coding and reasoning model beats closed baselines on SWE-bench.",
            source_name="Hacker News (Front Page)",
            channel="ai_news",
            domain="ai",
            published_at=now.isoformat(),
            score_hint=950.0,
        ),
        RadarItem(
            item_id="yt:deep4",
            canonical_url="https://deepseek.example/v4",
            url="https://deepseek.example/v4",
            title="DeepSeek V4 Open Weights Model Released (Video)",
            summary="Full benchmark verification on 4-bit local quantization.",
            source_name="YouTube — AI Explained",
            channel="ai_news",
            domain="youtube",
            published_at=now.isoformat(),
        ),
        RadarItem(
            item_id="foss:1",
            canonical_url="https://news.itsfoss.com/mesa-26-gaming",
            url="https://news.itsfoss.com/mesa-26-gaming",
            title="Mesa 26 boosts Linux & Proton ray-tracing FPS by 35%",
            summary="Open-source Vulkan driver lands major optimization for RDNA3/4 gaming.",
            source_name="It's FOSS News",
            channel="ai_news",
            domain="hardware_gaming",
            published_at=now.isoformat(),
        ),
        RadarItem(
            item_id="sec:cve",
            canonical_url="https://bleeping.example/cve-auth",
            url="https://bleeping.example/cve-auth",
            title="Critical OpenSSL auth bypass CVE actively exploited",
            summary="Patch released today for widely deployed Linux servers.",
            source_name="BleepingComputer",
            channel="ai_news",
            domain="privacy_security",
            published_at=now.isoformat(),
        ),
    ]

    clusters, _ = cluster_fresh_candidates(
        candidates=cands,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        digest_cfg=digest_cfg,
        state=state,
        embedder=embedder,
        now=now,
    )
    assert len(clusters) == 3  # Two identical URLs collapsed into one DeepSeek cluster!
    ds_cluster = next(c for c in clusters if "DeepSeek" in c.title)
    assert len(ds_cluster.sources) == 2

    class StubEditorialBackend:
        backend_name = "openrouter/test"

        def __init__(self) -> None:
            self.calls_made = 0

        def chat(self, *, system_prompt: str, user_prompt: str, max_tokens: int, temperature: float) -> str:
            self.calls_made += 1
            if '"picks"' in system_prompt:
                return json.dumps(
                    {
                        "picks": [
                            {"id": 0, "bucket": "ai_models", "importance": "big_news", "why": "major Chinese open model"},
                            {"id": 1, "bucket": "hardware_gaming", "importance": "good_to_know", "why": "Linux gaming driver boost"},
                            {"id": 2, "bucket": "privacy_security", "importance": "big_news", "why": "critical CVE fix"},
                        ]
                    }
                )
            if '"stories"' in system_prompt:
                # Parse incoming IDs so each domain batch returns matching story objects
                ids = [int(line.split(":", 1)[1].strip()) for line in user_prompt.splitlines() if line.startswith("ID: ")]
                stories_out = []
                for sid in ids:
                    if sid == 0:
                        stories_out.append(
                            {
                                "id": 0,
                                "title": "DeepSeek V4 Open Weights Model",
                                "bucket": "ai_models",
                                "importance": "big_news",
                                "remark": "major new Chinese open-weight release worth tracking closely",
                                "explanation": "DeepSeek released V4 under permissive weights, matching proprietary frontier coding baselines while fitting on local multi-GPU boxes via 4-bit quantization.",
                            }
                        )
                    elif sid == 1:
                        stories_out.append(
                            {
                                "id": 1,
                                "title": "Mesa 26 boosts Linux & Proton ray-tracing",
                                "bucket": "hardware_gaming",
                                "importance": "good_to_know",
                                "remark": "solid FPS bump if you game on Linux",
                                "explanation": "It's FOSS reports Mesa 26 reworks shader scheduling for RDNA cards, cutting Proton ray-tracing overhead up to 35 percent in supported titles.",
                            }
                        )
                    else:
                        stories_out.append(
                            {
                                "id": sid,
                                "title": "Critical OpenSSL auth bypass CVE",
                                "bucket": "privacy_security",
                                "importance": "big_news",
                                "remark": "urgent security patch for production servers",
                                "explanation": "A newly discovered certificate verification flaw is seeing active exploitation. Update Linux server packages immediately.",
                            }
                        )
                return json.dumps({"stories": stories_out})

            return json.dumps(
                {
                    "intro_tldr": "Big evening across open models and security — DeepSeek V4 landed alongside an urgent OpenSSL CVE patch and nice Linux gaming gains.",
                    "lounge_hook": "DeepSeek V4 open weights just dropped",
                }
            )

    api_backend = StubEditorialBackend()
    ed_rep = run_api_editorial_pipeline(
        candidates=cands,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        digest_cfg=digest_cfg,
        state=state,
        archive=archive,
        embedder=embedder,
        backend=api_backend,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=now,
        post_delay_seconds=0.0,
    )

    assert 4 <= ed_rep.api_calls_used <= 8
    assert len(ed_rep.stories) == 3
    assert len(ed_rep.messages) >= 1
    assert all(len(m) <= 2000 for m in ed_rep.messages)
    full_text = "\n".join(ed_rep.messages)
    assert IMPORTANCE_BADGES["big_news"] in full_text
    assert BUCKET_HEADERS["hardware_gaming"] in full_text
    assert BUCKET_HEADERS["privacy_security"] in full_text
    assert "(<https://deepseek.example/v4>)" in full_text
    assert len(archive.selected_stories) == 3
    assert len(archive.candidate_pool) == 3


def test_ask_nora_major_exam_catchup_more_ask_and_interaction_delivery() -> None:
    assert parse_window_hours("24h")[0] == 24
    assert parse_window_hours("1 week")[0] == 168
    assert parse_window_hours("2w")[0] == 336

    now = datetime(2026, 12, 8, 20, 30, tzinfo=IST)
    archive = NewsArchive(
        last_updated=now.isoformat(),
        selected_stories=[
            ArchivedStory(
                story_id="s-old-major",
                title="Qwen 4 Open Frontier Reasoning Release",
                url="https://example.com/qwen4",
                domain="ai",
                bucket="ai_models",
                importance="big_news",
                remark="major open model milestone",
                explanation="Ships hybrid thinking modes and native tool use under Apache 2.0.",
                sources=["Hugging Face Blog"],
                impact_score=86,
                archived_at=(now - timedelta(days=4)).isoformat(),
            ),
            ArchivedStory(
                story_id="s-today-minor",
                title="Cute Retro Game Shader Experiment",
                url="https://example.com/shader",
                domain="coding",
                bucket="crazy_builds",
                importance="cool_build",
                remark="fun demo, safe to skip during exams",
                explanation="Weekend CRT shader toy running in WebGPU.",
                sources=["Hacker News (Show HN)"],
                impact_score=52,
                archived_at=(now - timedelta(hours=3)).isoformat(),
            ),
        ],
        candidate_pool=[
            CandidateSnapshot(
                cluster_id="c-extra",
                title="Fedora Atomic adds native Wayland HDR toggle",
                url="https://itsfoss.example/fedora-hdr",
                domain="hardware_gaming",
                sources=["It's FOSS"],
                snippet="Cleaner HDR display management lands for KDE Spin users.",
                impact_score=64,
                archived_at=(now - timedelta(hours=6)).isoformat(),
            )
        ],
    )

    # Exam guard: last 24h has zero big_news -> Nora tells user directly to stay focused on studying!
    res_24h = run_ask_nora(mode="major", archive=archive, backend=None, window="24h", now=now)
    assert "focus" in "\n".join(res_24h.messages).lower()
    assert "no major" in "\n".join(res_24h.messages).lower()

    # Catch-up across 1w surfaces Qwen 4 big_news cleanly!
    res_1w = run_ask_nora(mode="major", archive=archive, backend=None, window="1w", now=now)
    assert "Qwen 4 Open Frontier Reasoning Release" in "\n".join(res_1w.messages)

    # /more hardware_gaming surfaces overlooked candidate pool items!
    res_more = run_ask_nora(mode="more", archive=archive, backend=None, window="48h", domain="hardware_gaming", now=now)
    assert "Fedora Atomic" in "\n".join(res_more.messages)

    # /ask answers topic query from rolling archive!
    res_ask = run_ask_nora(
        mode="ask",
        archive=archive,
        backend=None,
        embedder=HashNgramEmbedder(),
        query="What happened with Wayland HDR in Fedora?",
        window="1w",
        now=now,
    )
    assert "Fedora Atomic" in "\n".join(res_ask.messages)

    # Verify interaction webhook delivery edits @original first then posts followups!
    class FakeInteractionClient:
        def __init__(self) -> None:
            self.edited: list[str] = []
            self.followups: list[str] = []

        def edit_interaction_response(self, app_id: str, token: str, *, content: str) -> dict[str, Any]:
            self.edited.append(content)
            return {}

        def send_interaction_followup(self, app_id: str, token: str, *, content: str) -> dict[str, Any]:
            self.followups.append(content)
            return {}

    fake_ic = FakeInteractionClient()
    res_ask.messages = ["Part 1", "Part 2"]
    deliver_ask_result(
        result=res_ask,
        nora_client=fake_ic,  # type: ignore[arg-type]
        application_id="app-123",
        interaction_token="tok-xyz",
    )
    assert fake_ic.edited == ["Part 1"]
    assert fake_ic.followups == ["Part 2"]


