"""Unit tests for the unified live #ai-news board, +/- score dynamics, and ✅ read sync."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bot.radar.board import compute_impact_score, update_and_reconcile_board
from bot.radar.config import BoardConfig, DedupConfig, RadarChannelConfig, SourceConfig, load_radar_config
from bot.radar.embeddings import HashNgramEmbedder
from bot.radar.enricher import enrich_item_context
from bot.radar.fetchers import fetch_source_items, parse_rss_or_atom
from bot.radar.formatter import HeuristicRadarSummarizer, build_board_embed
from bot.radar.models import ActiveBoardItem, RadarItem, RadarState, SeenEntry, canonicalize_url
from bot.radar.pipeline import run_radar

IST = ZoneInfo("Asia/Kolkata")


def _make_channel_cfg() -> RadarChannelConfig:
    return RadarChannelConfig(
        max_posts_per_run=7,
        daily_post_cap=14,
        min_relevance_score=0.01,
        interests=[
            "major AI model release open weights GPT Claude Qwen Llama MCP RAG agent",
            "new programming language compiler framework viral open source developer tool",
        ],
        blocked_keywords=["crypto airdrop"],
        sources=[SourceConfig(kind="hn_algolia", name="Hacker News")],
    )


class FakeBoardDiscordClient:
    def __init__(self, *, nora_id: str = "nora-bot-1") -> None:
        self.nora_id = nora_id
        self.sent: list[dict[str, Any]] = []
        self.edited: list[tuple[str, dict[str, Any]]] = []
        self.deleted: list[str] = []
        self.reactions_added: list[tuple[str, str]] = []
        self.reaction_users_by_msg: dict[str, list[dict[str, Any]]] = {}

    def get_me(self) -> dict[str, Any]:
        return {"id": self.nora_id, "username": "Nora"}

    def send_message(self, channel_id: str, *, embeds: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        msg_id = f"msg-{len(self.sent) + 1}"
        self.sent.append({"id": msg_id, "embed": embeds[0]})
        return {"id": msg_id}

    def edit_message(self, channel_id: str, message_id: str, *, embeds: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        self.edited.append((message_id, embeds[0]))
        return {"id": message_id}

    def delete_message(self, channel_id: str, message_id: str) -> bool:
        self.deleted.append(message_id)
        return True

    def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> None:
        self.reactions_added.append((message_id, emoji))

    def get_reaction_users(self, channel_id: str, message_id: str, emoji: str, *, limit: int = 25) -> list[dict[str, Any]]:
        return self.reaction_users_by_msg.get(message_id, [{"id": self.nora_id}])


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


def test_board_lifecycle_surge_decay_zero_expiry_and_read_tick() -> None:
    embedder = HashNgramEmbedder()
    ch_cfg = _make_channel_cfg()
    board_cfg = BoardConfig(
        max_active_slots=2,
        min_entry_score=40,
        decay_per_run_unread=20,
        decay_per_run_read=40,
        delete_expired_messages=True,
    )
    client = FakeBoardDiscordClient()
    state = RadarState()
    t0 = datetime(2026, 12, 6, 9, 11, tzinfo=IST)

    # Run 1: Two stories enter the 2-slot board
    run1_items = [
        RadarItem(
            item_id="hn:1",
            canonical_url="https://example.com/qwen4",
            url="https://example.com/qwen4",
            title="Qwen4 Open Weights Coding Model Released",
            summary="New open weights benchmark SOTA coding agent model.",
            source_name="Hacker News (AI & Dev)",
            channel="ai_news",
            score_hint=150.0,
        ),
        RadarItem(
            item_id="hn:2",
            canonical_url="https://example.com/lang",
            url="https://example.com/lang",
            title="New Rust-Inspired Systems Language v1.0",
            summary="Fast compiler and runtime released as open source.",
            source_name="Hacker News (AI & Dev)",
            channel="ai_news",
            score_hint=80.0,
        ),
    ]
    rep1 = update_and_reconcile_board(
        candidates=run1_items,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=t0,
        post_delay_seconds=0.0,
    )
    assert len(rep1.added) == 2
    assert len(state.active_board) == 2
    assert len(client.sent) == 2
    assert client.reactions_added == [("msg-1", "✅"), ("msg-2", "✅")]

    # User clicks ✅ on msg-2 (the language post), leaving msg-1 unread
    client.reaction_users_by_msg["msg-2"] = [{"id": client.nora_id}, {"id": "human-user-99"}]

    # Run 2 (Next day): Qwen4 blew up on HN (150 -> 1400 pts) + appeared on Smol AI -> SURGES (+)
    # Meanwhile msg-2 got zero new momentum and was marked read -> gets ✓ [Read] and decays (-)
    t1 = t0 + timedelta(hours=12)
    run2_items = [
        RadarItem(
            item_id="hn:1",
            canonical_url="https://example.com/qwen4",
            url="https://example.com/qwen4",
            title="Qwen4 Open Weights Coding Model Released",
            summary="New open weights benchmark SOTA coding agent model.",
            source_name="Smol AI News",
            channel="ai_news",
            score_hint=1400.0,
        ),
    ]
    rep2 = update_and_reconcile_board(
        candidates=run2_items,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=t1,
        post_delay_seconds=0.0,
    )
    assert rep2.newly_read == ["New Rust-Inspired Systems Language v1.0"]
    assert len(rep2.surged) == 1
    assert len(rep2.cooled) == 1
    # Zero new messages posted on a no-new-news day; existing 2 cards edited in place!
    assert len(client.sent) == 2
    assert len(client.edited) == 2
    msg2_edit = dict(client.edited)["msg-2"]
    assert msg2_edit["title"].startswith("✓ [Read] ")

    # Run 3: No fresh momentum for msg-2 again -> decays to 0 and gets deleted, opening slot!
    # A new MCP tool arrives and takes the newly opened slot.
    t2 = t1 + timedelta(hours=12)
    run3_items = [
        RadarItem(
            item_id="gh:new/mcp",
            canonical_url="https://github.com/new/mcp",
            url="https://github.com/new/mcp",
            title="new/mcp-engine",
            summary="Open source Model Context Protocol server and compiler released v1.0.",
            source_name="GitHub Trending Repos",
            channel="ai_news",
            score_hint=650.0,
        ),
    ]
    rep3 = update_and_reconcile_board(
        candidates=run3_items,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=t2,
        post_delay_seconds=0.0,
    )
    assert "New Rust-Inspired Systems Language v1.0" in rep3.expired
    assert "msg-2" in client.deleted
    assert [title for title, _ in rep3.added] == ["new/mcp-engine"]
    assert {c.item_id for c in state.active_board} == {"hn:1", "gh:new/mcp"}


def test_cross_source_dedup_and_stronger_replacement_on_full_board() -> None:
    embedder = HashNgramEmbedder()
    ch_cfg = _make_channel_cfg()
    board_cfg = BoardConfig(max_active_slots=1, min_entry_score=40, replace_margin=5)
    client = FakeBoardDiscordClient()
    t0 = datetime(2026, 12, 6, 9, 0, tzinfo=IST)

    # Full 1-slot board holding a read card with score 45
    state = RadarState(
        date_str="2026-12-06",
        active_board=[
            ActiveBoardItem(
                item_id="old:1",
                canonical_url="https://old.example/1",
                title="Old Read Story",
                url="https://old.example/1",
                source_name="HN",
                summary_text="Old story",
                discord_message_id="msg-old",
                score=45,
                initial_score=60,
                is_read=True,
                created_at=t0.isoformat(),
                last_updated_at=t0.isoformat(),
            )
        ],
    )

    # New story appearing in BOTH HN and GitHub gets cross-source boost and replaces Old Read Story
    cands = [
        RadarItem(
            item_id="hn:99",
            canonical_url="https://github.com/dev/mega-agent",
            url="https://github.com/dev/mega-agent",
            title="Mega Agent Open Source MCP Framework Released",
            summary="Major open weights coding agent framework released v1.0.",
            source_name="Hacker News (AI & Dev)",
            channel="ai_news",
            score_hint=500.0,
        ),
        RadarItem(
            item_id="gh:dev/mega-agent",
            canonical_url="https://github.com/dev/mega-agent",
            url="https://github.com/dev/mega-agent",
            title="Mega Agent Open Source MCP Framework Released",
            summary="Major open weights coding agent framework released v1.0.",
            source_name="GitHub Trending Repos",
            channel="ai_news",
            score_hint=1200.0,
        ),
    ]
    rep = update_and_reconcile_board(
        candidates=cands,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=t0 + timedelta(hours=1),
        post_delay_seconds=0.0,
    )
    assert rep.dropped_exact_dup == 1
    assert rep.replaced == [("Old Read Story", "Mega Agent Open Source MCP Framework Released")]
    assert "msg-old" in client.deleted
    assert len(state.active_board) == 1
    assert state.active_board[0].item_id == "gh:dev/mega-agent"


def test_dry_run_pipeline_does_not_mutate_state_and_heuristic_handles_urls() -> None:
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
    assert len(res.board_report.added) == 1
    # Dry run leaves original state untouched!
    assert state.active_board == []

    bare_url_item = RadarItem(
        item_id="rss:1",
        canonical_url="https://openai.com/index/test",
        url="https://openai.com/index/test",
        title="OpenAI Update",
        summary="https://openai.com/index/test",
        source_name="OpenAI News",
        channel="ai_news",
    )
    assert HeuristicRadarSummarizer().summarize_item(bare_url_item) == "Spotted on OpenAI News."

    card = ActiveBoardItem(
        item_id="hn:1",
        canonical_url="https://x.dev",
        title="Surging Model",
        url="https://x.dev",
        source_name="HN",
        summary_text="Big drop.",
        score=88,
        initial_score=70,
        last_delta=18,
        age_runs=1,
        created_at="2026-12-06T09:00:00+05:30",
        last_updated_at="2026-12-06T15:00:00+05:30",
    )
    embed = build_board_embed(card)
    assert embed["title"].startswith("🔥 ")
    assert "TRENDING (+18 ▲)" in embed["footer"]["text"]
    assert compute_impact_score(bare_url_item, relevance_score=0.5, backend_name="fastembed") >= 40


def test_github_uses_created_filter_skips_non_english_and_enforces_source_diversity() -> None:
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

    # Diversity cap + stale filter check
    embedder = HashNgramEmbedder()
    ch_cfg = _make_channel_cfg()
    board_cfg = BoardConfig(max_active_slots=4, min_entry_score=40, max_per_source=1, max_item_age_days=5)
    client = FakeBoardDiscordClient()
    state = RadarState()
    cands = [
        RadarItem(
            item_id="gh:1",
            canonical_url="https://github.com/a/1",
            url="https://github.com/a/1",
            title="GitHub Repo One Open Source MCP",
            summary="New open source MCP coding agent released v1.0.",
            source_name="GitHub Breakout Repos",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=900.0,
        ),
        RadarItem(
            item_id="gh:2",
            canonical_url="https://github.com/a/2",
            url="https://github.com/a/2",
            title="ziglang/zigfast-compiler",
            summary="New systems programming language compiler and linker v1.0.",
            source_name="GitHub Breakout Repos",
            channel="ai_news",
            published_at=now.isoformat(),
            score_hint=800.0,
        ),
        RadarItem(
            item_id="rss:stale",
            canonical_url="https://blog.dev/old",
            url="https://blog.dev/old",
            title="Stale Model Announcement From Last Month",
            summary="GPT Claude open weights benchmark released.",
            source_name="OpenAI News",
            channel="ai_news",
            published_at=(now - timedelta(days=12)).isoformat(),
        ),
        RadarItem(
            item_id="rss:fresh",
            canonical_url="https://openai.com/news/new-model",
            url="https://openai.com/news/new-model",
            title="OpenAI Releases New Reasoning Model",
            summary="New reasoning model benchmark released today.",
            source_name="OpenAI News",
            channel="ai_news",
            published_at=now.isoformat(),
        ),
    ]
    rep = update_and_reconcile_board(
        candidates=cands,
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=now,
        post_delay_seconds=0.0,
    )
    assert rep.dropped_stale == 1
    assert rep.dropped_source_cap == 1
    assert {c.item_id for c in state.active_board} == {"gh:1", "rss:fresh"}


def test_static_reappearing_item_decays_instead_of_bouncing_back_up() -> None:
    embedder = HashNgramEmbedder()
    ch_cfg = _make_channel_cfg()
    board_cfg = BoardConfig(max_active_slots=2, min_entry_score=40, decay_per_run_unread=12)
    client = FakeBoardDiscordClient()
    t0 = datetime(2026, 12, 6, 9, 0, tzinfo=IST)
    state = RadarState()

    same_item = RadarItem(
        item_id="rss:static",
        canonical_url="https://blog.dev/static-post",
        url="https://blog.dev/static-post",
        title="New Compiler Framework v1.0",
        summary="Open source programming language compiler released.",
        source_name="Simon Willison",
        channel="ai_news",
        published_at=t0.isoformat(),
    )
    update_and_reconcile_board(
        candidates=[same_item],
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=t0,
        post_delay_seconds=0.0,
    )
    score_1 = state.active_board[0].score

    # Next two runs see the exact same un-grown RSS item -> must strictly decay, NEVER bounce up!
    update_and_reconcile_board(
        candidates=[same_item],
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=t0 + timedelta(hours=6),
        post_delay_seconds=0.0,
    )
    score_2 = state.active_board[0].score
    assert score_2 == score_1 - 12

    rep3 = update_and_reconcile_board(
        candidates=[same_item],
        channel_cfg=ch_cfg,
        dedup_cfg=DedupConfig(hash_similarity_threshold=0.65),
        board_cfg=board_cfg,
        state=state,
        embedder=embedder,
        nora_client=client,  # type: ignore[arg-type]
        channel_id="chan-news",
        now=t0 + timedelta(hours=12),
        post_delay_seconds=0.0,
    )
    score_3 = state.active_board[0].score
    assert score_3 == score_2 - 12
    assert rep3.surged == []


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
        <id>tag:gh,2026:stable</id>
        <title>v0.40.21</title>
        <link rel="alternate" href="https://github.com/ollama/ollama/releases/tag/v0.40.21"/>
        <summary>Adds Qwen4-35B-A3B support</summary>
      </entry>
    </feed>"""
    items = parse_rss_or_atom(atom, "Ollama Releases", "ai_news", is_release_feed=True)
    assert [i.title for i in items] == ["Ollama v0.40.21"]




