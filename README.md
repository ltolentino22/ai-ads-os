# ai-ads-os

AI Ads Operating System — Sprint Zero.

## What this is

Sprint zero of the platform: a Python CLI that connects to a real Meta Ads account, pulls a normalized snapshot, and runs a **Strategist Agent** (Claude Opus 4.7) that proposes ranked decisions like a senior media buyer — with rationale, supporting signals, risks, and alternatives.

No UI, no autopilot, no writes back to Meta yet. Read-only. Every snapshot and decision is logged to SQLite so we have a learning loop from day one.

## Quick start

```bash
cd /Users/luistolentino/Downloads/ai-ads-os
~/.local/bin/uv sync                  # install deps + create venv
cp .env.example .env                  # fill in your credentials
~/.local/bin/uv run ai-ads doctor     # verify everything works
~/.local/bin/uv run ai-ads decide     # pull snapshot + get decisions
```

See [docs/setup.md](docs/setup.md) for step-by-step Meta token setup.

## Commands

| Command | What it does |
|---|---|
| `ai-ads doctor` | Verify config + Anthropic + Meta credentials |
| `ai-ads scan` | Pull a fresh account snapshot, persist it, show summary |
| `ai-ads scan --output snap.json` | Same but also dump the full JSON snapshot |
| `ai-ads decide` | Snapshot + run Strategist Agent + show decision cards |
| `ai-ads decide --show-raw` | Also print the raw model output (for debugging) |
| `ai-ads log` | List recent decisions from episodic memory |

## Project layout

```
src/ai_ads/
  config.py           env-driven settings
  cli.py              typer CLI (scan / decide / log / doctor)
  core/
    models.py         pydantic vocabulary (AccountState, DecisionCard, ...)
    scoring.py        derived metrics + health score
  integrations/
    meta.py           Meta Marketing API client → AccountState
  agents/
    prompts.py        system prompts (versioned, treat like code)
    strategist.py     Strategist Agent (Claude Opus 4.7)
  memory/
    episodic.py       SQLite store: snapshots, reports, decisions, outcomes
```

## What's next (post sprint zero)

1. Write actions module — pause/scale/launch — gated by HITL
2. Outcome attribution worker — re-read metrics N hours after each decision
3. Bandit-based budget allocation
4. Multi-agent (Risk Officer veto, Creative Lead, Scaling Agent)
5. Move from SQLite to Postgres + Timescale
6. Temporal workflows for durable lifecycles
