# ai-ads-os

AI Ads Operating System. Multi-agent autonomous media buying for Meta and TikTok (TikTok pending).

## What this is

Python CLI + agent runtime that connects to a real Meta Ads account, runs a Strategist Agent (Claude Opus 4.7) over the live state, has a Risk Officer veto, and can execute approved actions back to Meta — with a closed learning loop via outcome attribution.

End of sprint one: end-to-end pipeline from **observe → decide → review → execute → measure → learn**.

## Quick start

```bash
cd /Users/luistolentino/Downloads/ai-ads-os
~/.local/bin/uv sync                  # install deps + create venv
cp .env.example .env                  # fill in your credentials
~/.local/bin/uv run ai-ads doctor     # verify everything works
~/.local/bin/uv run ai-ads decide     # pull snapshot + Strategist recommendations
```

See [docs/setup.md](docs/setup.md) for step-by-step Meta token setup.

## Operational flow

```
   ┌──────────┐    ┌───────────────┐    ┌────────────────┐
   │  scan    │ →  │   decide      │ →  │  actionable    │
   │ snapshot │    │  Strategist   │    │  list pending  │
   └──────────┘    └───────────────┘    └────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────┐
                       │  execute --id <ID> [--dry-run]      │
                       │  Risk Officer → HITL gate → Meta    │
                       └─────────────────────────────────────┘
                                                │
                                  24h later     ▼
                                  ┌─────────────────────┐
                                  │ attribute           │
                                  │ pull post-state,    │
                                  │ score reward        │
                                  └─────────────────────┘
                                                │
                                                ▼
                                  ┌─────────────────────┐
                                  │ outcomes (history)  │
                                  └─────────────────────┘
```

## Commands

| Command | What it does |
|---|---|
| `ai-ads doctor` | Verify config + Anthropic + Meta credentials |
| `ai-ads scan [--max-campaigns N] [--output snap.json]` | Pull a fresh account snapshot, persist it |
| `ai-ads decide [--show-raw]` | Snapshot + Strategist Agent → ranked DecisionCards |
| `ai-ads log [--limit N]` | List recent decisions from memory |
| `ai-ads actionable [--limit N]` | Decisions that are eligible to execute (no terminal exec yet) |
| `ai-ads execute --id <prefix> [--dry-run/--no-dry-run] [--approve]` | Risk review + execute one decision |
| `ai-ads attribute [--horizon-hours 24]` | Worker: re-measure outcomes for executed decisions |
| `ai-ads outcomes [--limit N]` | Recent measured rewards |

## Modes (`AI_ADS_MODE` in `.env`)

| Mode | Behavior |
|---|---|
| `read_only` | Strategist runs, Risk Officer runs, **no writes** ever happen. Safe default. |
| `suggest` | Writes only fire when a human passes `--approve` on `execute`. HITL per decision. |
| `autopilot` | Writes fire automatically for decisions whose `requires_human_approval == false` AND risk verdict is `approve`. Everything else still waits for a human. |

`--dry-run` (default on `execute`) is independent of mode — it never calls Meta even in autopilot.

## Safety architecture

Every write goes through one chokepoint: `core/executor.py`. Before any Meta call:

1. **Hard rules** (deterministic): single-step budget cap, min spend/conversions before scale, frequency floor for scale, target-exists check.
2. **LLM second look** (Claude Sonnet): nuanced judgement, can downgrade approve → escalate. Cannot veto silently — vetoes only come from hard rules.
3. **Mode gate**: read_only / suggest / autopilot logic.
4. **Idempotency**: `sha256(decision_id + action + target + params)` dedupes retries.

## Project layout

```
src/ai_ads/
  config.py                  env-driven settings + Mode enum
  cli.py                     typer CLI (8 commands)
  core/
    models.py                pydantic vocabulary
    scoring.py               derived metrics + health score
    executor.py              the only write chokepoint (sprint 1)
  integrations/
    meta.py                  Meta Marketing API → AccountState
    meta_writes.py           pause / unpause / update_budget (sprint 1)
  agents/
    prompts.py               versioned system prompts
    strategist.py            Strategist Agent (Claude Opus 4.7)
    risk_officer.py          Risk Officer: rules + LLM (sprint 1)
  workers/
    attribution.py           outcome attribution worker (sprint 1)
  memory/
    episodic.py              SQLite: snapshots, reports, decisions,
                             risk_reviews, executions, outcomes
```

## What's next (sprint 2 candidates)

- Multi-agent expansion: Creative Lead, Scaling Agent, Fatigue Detector
- Bandit-based budget allocation (Thompson sampling) instead of LLM-only
- TikTok Ads integration
- Cross-account pattern mining (k-anonymous)
- Migration to Postgres + TimescaleDB
- Temporal workflows for durable agent lifecycles
- First HTTP API + minimal Next.js cockpit
