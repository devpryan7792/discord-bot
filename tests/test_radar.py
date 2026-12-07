"""Unit tests for #ai-news casual digest selection, categorization, formatting, and fetchers."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from bot.radar.config import DedupConfig, DigestConfig, RadarChannelConfig, SourceConfig, load_radar_config
from bot.radar.digest import (
    classify_item_category,
    compute_impact_score,
    select_and_summarize_digest,
)
from bot.radar.embeddings import HashNgramEmbedder
from bot.radar.enricher import enrich_item_context
from bot.radar.fetchers import fetch_source_items, parse_rss_or_atom
from bot.radar.formatter import (
    CATEGORY_HEADERS,
    HeuristicRadarSummarizer,
    clip_to_clean_sentences,
    format_digest_messages,
)
from bot.radar.models import (
    ActiveBoardItem,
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

