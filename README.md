# Nora Daily Tech & AI Assistant + Ghost Lounge

Automated personal Discord command center running on GitHub Actions using Option B Discord Bot accounts.

## Architecture Split

1. **Core Utility — [radar.yml](file:///home/pryan/code/discord-bot/.github/workflows/radar.yml)** (*Strictly 1×/day at ~20:13 IST*)
   - **`Nora`** uses **`OPENROUTER_API_KEY`** (primary, `openrouter/free`) with automatic **`GEMINI_API_KEY`** (`gemini-2.5-flash`) fallback, budgeted to **6–8 API requests/day**.
   - Harvests across **5 domains**: AI/Models & Labs (Smol AI/X, OpenAI, DeepMind, HF Blog & Papers, Ollama, r/LocalLLaMA), Coding & Indie Builds (HN Front Page, Show HN, AI/Dev, Lobsters, LWN, Dev.to, GitHub Breakout Repos, r/programming), **Hardware/Gaming/Linux & FOSS** (It's FOSS, Phoronix, GamingOnLinux, Tom's Hardware, Ars Technica, r/linux, r/hardware, r/pcgaming), **Privacy & Security Blow-Ups** (BleepingComputer, 404 Media, EFF, The Verge, r/privacy), and **YouTube Tech/AI Breakdowns** (with automatic caption transcript extraction).
   - Uses `fastembed` (`BAAI/bge-small-en-v1.5`) to deduplicate 14-day history and **cluster multi-source stories**, then runs an editorial Triage -> Deep Enrichment -> Domain Synthesizers -> Master TL;DR pipeline that assigns importance tags (`🔴 Big News`, `🟡 Good to Know`, `🟢 Cool Build`, `☕ Nice to Know`) with plain-English assistant explanations.
   - Persists the rolling 14-day archive in `state/news_archive.json`.

2. **On-Demand Exam Catch-Up & Deep-Dives — [ask_nora.yml](file:///home/pryan/code/discord-bot/.github/workflows/ask_nora.yml)**
   - **`/major` (`window: 24h | 48h | 1w | 2w`, optional `domain`):** Ideal during exams or busy weeks. Synthesizes *only* truly major developments from the rolling `state/news_archive.json` — or honestly tells you when nothing critical broke so you can stay focused.
   - **`/more` (`domain`, `window`):** Pulls extra stories from Nora's daily candidate pool that didn't make the main brief.
   - **`/ask` (`question`, `window`):** Searches the archive (plus live HN fallback) and gives a grounded plain-English explanation.
   - Works out-of-the-box via GitHub Actions **Run workflow** (`ask_nora.yml`) or `gh workflow run ask_nora.yml -f mode=major -f window=1w`.
   - **Optional Native Discord Slash Commands (Free, Zero Daemon):**
     1. Run `PYTHONPATH=src python3 -m bot.register_commands` (add `--guild-id <ID>` for instant sync) — prints your `Discord Public Key`.
     2. Deploy [deploy/cloudflare_worker.js](file:///home/pryan/code/discord-bot/deploy/cloudflare_worker.js) to Cloudflare Workers (Free tier: 100k req/day) with `DISCORD_PUBLIC_KEY`, `GITHUB_PAT`, `GITHUB_REPO=devpryan7792/discord-bot`.
     3. Paste the Worker URL into **Discord Developer Portal -> Interactions Endpoint URL**.

3. **Side Act — [lounge.yml](file:///home/pryan/code/discord-bot/.github/workflows/lounge.yml)** (*5×/day, Local GGUF Only*)
   - Keeps `Nora`, `Rohan`, `Zoe`, `Devon`, and `Sam` chatting in `#lounge` using local CPU `Qwen2.5-3B-Instruct` GGUF (`0` API quota used).

## Quickstart & Testing

```bash
cp .env.example .env

# Preview today's multi-domain fetch + heuristic/API digest locally
PYTHONPATH=src python3 -m bot.radar.cli

# Preview exam catch-up (/major 1w) locally
PYTHONPATH=src python3 -m bot.ask_nora --mode major --window 1w --no-llm

# Run unit tests
PYTHONPATH=src pytest -v
```

## GitHub Actions Secrets

Add under **Settings -> Secrets and variables -> Actions**:

| Secret Name | Purpose |
| :--- | :--- |
| `DISCORD_AI_NEWS_CHANNEL_ID` | Channel ID for `#ai-news` |
| `DISCORD_LOUNGE_CHANNEL_ID` | Channel ID for `#lounge` |
| `NORA_BOT_TOKEN` | Bot token for `Nora` |
| `ROHAN_BOT_TOKEN` | Bot token for `Rohan` |
| `ZOE_BOT_TOKEN` | Bot token for `Zoe` |
| `DEVON_BOT_TOKEN` | Bot token for `Devon` |
| `SAM_BOT_TOKEN` | Bot token for `Sam` *(optional if running 4 bots)* |
| `OPENROUTER_API_KEY` | Primary free API brain for `#ai-news` and `/major` `/ask` |
| `GEMINI_API_KEY` | Automatic fallback API (`gemini-2.5-flash`) if OpenRouter hits limits |
| `GROQ_API_KEY` | *(Optional)* 3rd fallback provider |
