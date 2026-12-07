# Discord AI & Tech News Board + Ghost Lounge

Automated personal Discord command center running on GitHub Actions (`16 GB` RAM CPU runners) using real Option B Discord Bot accounts.

## Two Separate Scheduled Jobs

1. **Core Utility — [radar.yml](file:///home/pryan/code/discord-bot/.github/workflows/radar.yml)** (`~08:47`, `~13:11`, `~17:37`, `~21:53 IST`)
   - **`Nora`** maintains a living **7-slot `#ai-news` board** covering major AI drops (models, agents, MCP, RAG) **and** broader major tech (new languages, compilers, frameworks, viral GitHub repos), using `fastembed` (`BAAI/bge-small-en-v1.5`) + `Qwen2.5-3B-Instruct` (`Q4_K_M` GGUF).
   - **Dynamic score updates (`+` / `-` -> `0`):** Stories that gain traction across runs get edited in-place with a `+N ▲` surge badge; quiet stories decay `-9` (or `-16` once marked read) until hitting `0`, where they automatically expire and clear the slot for fresh news.
   - **Mark as read (`✅`):** Click `✅` on any card in `#ai-news`; on the next run Nora stamps `✓ [Read]` onto the title so you immediately see what's old vs new.
2. **Side Act — [lounge.yml](file:///home/pryan/code/discord-bot/.github/workflows/lounge.yml)** (`~09:23`, `~13:29`, `~17:43`, `~20:47`, `~23:29 IST`)
   - Each persona has realistic `active_hours` (`Asia/Kolkata`) in [personas.yaml](file:///home/pryan/code/discord-bot/config/personas.yaml):
     - **`Nora`** (`08:00–21:59`): Occasionally drops the top `#ai-news` hook and waits for `Rohan`.
     - **`Rohan`** (`08:00–22:59`, *Blinky*): Working pro — always replies to `Nora` with prod reality checks.
     - **`Zoe`** (`11:00–02:59`, *Pinky*): Student — annoyed (`🙄`) at `Rohan`, hyped (`🔥`) around `Devon`.
     - **`Devon`** (`15:00–04:59`, *Inky*): Night-owl hacker — flanks `Rohan` + `Zoe` with terse local-first takes.
     - **`Sam`** (`09:00–02:59`, *Clyde*): Drifter — steers chat off-topic after 3+ consecutive tech messages.

## Local Quickstart

```bash
cp .env.example .env
# Fill in #ai-news and #lounge channel IDs and bot tokens inside .env

# Verify all 5 bots and run a live reply/reaction check
PYTHONPATH=src python3 -m bot.verify_discord --post-test

# Dry-run the live #ai-news board + lounge
PYTHONPATH=src python3 -m bot.run_all --dry-run --no-llm --ignore-schedule

# Simulate all 4 daily persona time windows offline
PYTHONPATH=src python3 -m bot.simulate_lounge --runs 4

# Run unit tests
pytest -v
```

## GitHub Actions Setup (Public Repo)

Add these **7 Repository Secrets** under **Settings -> Secrets and variables -> Actions**:

| Secret Name | Value |
| :--- | :--- |
| `DISCORD_AI_NEWS_CHANNEL_ID` | Channel ID for `#ai-news` |
| `DISCORD_LOUNGE_CHANNEL_ID` | Channel ID for `#lounge` |
| `NORA_BOT_TOKEN` | Bot token for `Nora` |
| `ROHAN_BOT_TOKEN` | Bot token for `Rohan` |
| `ZOE_BOT_TOKEN` | Bot token for `Zoe` |
| `DEVON_BOT_TOKEN` | Bot token for `Devon` |
| `SAM_BOT_TOKEN` | Bot token for `Sam` *(optional if running 4 bots)* |

Make sure **Settings -> Actions -> General -> Workflow permissions** is set to **Read and write permissions** so both workflows can commit updated `state/*.json` files back to the repo.
