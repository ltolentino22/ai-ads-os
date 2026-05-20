"""Strategist Agent v0.

Reads an AccountState, asks Claude for ranked DecisionCards, parses
back into typed models. No tool calls yet — pure reasoning over the
snapshot. Tool use (Meta MCP, memory lookup) comes in v1.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import structlog
from anthropic import Anthropic
from pydantic import ValidationError

from ..core.models import AccountState, DecisionCard, StrategistReport
from .prompts import STRATEGIST_SYSTEM

log = structlog.get_logger(__name__)


class StrategistAgent:
    def __init__(self, api_key: str, model: str = "claude-opus-4-7") -> None:
        self.client = Anthropic(api_key=api_key)
        self.model = model

    def run(self, state: AccountState) -> StrategistReport:
        user_msg = self._build_user_message(state)
        log.info(
            "strategist.run.start",
            account=state.account_id,
            campaigns=len(state.campaigns),
            model=self.model,
        )
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            system=STRATEGIST_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        decisions, summary = self._parse(text)
        log.info("strategist.run.done", decisions=len(decisions))
        return StrategistReport(
            generated_at=datetime.now(UTC),
            account_id=state.account_id,
            model=self.model,
            summary=summary,
            decisions=decisions,
            raw_model_output=text,
        )

    # ─── prompt construction ─────────────────────────────────────

    def _build_user_message(self, state: AccountState) -> str:
        compact = _compact_state(state)
        return (
            "Here is the current account snapshot. Analyze it and return the JSON "
            "object as specified.\n\n"
            f"```json\n{json.dumps(compact, indent=2, default=str)}\n```"
        )

    # ─── parsing ─────────────────────────────────────────────────

    def _parse(self, text: str) -> tuple[list[DecisionCard], str]:
        payload = _extract_json(text)
        if payload is None:
            log.warning("strategist.parse.no_json")
            return [], "Model produced no parseable JSON."

        summary = str(payload.get("summary", ""))
        decisions: list[DecisionCard] = []
        for i, raw in enumerate(payload.get("decisions", [])):
            try:
                decisions.append(DecisionCard.model_validate(raw))
            except ValidationError as e:
                log.warning("strategist.parse.invalid_decision", idx=i, err=str(e))
        return decisions, summary


# ─────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────


def _extract_json(text: str) -> dict[str, Any] | None:
    """Pluck the first balanced top-level JSON object from the response.

    Defensive: even though the system prompt forbids prose, models drift.
    """
    text = text.strip()
    if text.startswith("```"):
        # strip fence
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1 :]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # fallback: find first { ... } balanced
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _compact_state(state: AccountState) -> dict[str, Any]:
    """Reduce AccountState to a token-friendly view for the LLM.

    Drops zero-spend campaigns and rolls up insights into one line each.
    """
    return {
        "platform": state.platform.value,
        "account_id": state.account_id,
        "account_name": state.account_name,
        "currency": state.currency,
        "captured_at": state.captured_at.isoformat(),
        "health_score": state.health_score,
        "totals_7d": {
            "spend": state.total_spend_7d,
            "revenue": state.total_revenue_7d,
            "roas": (
                round(state.total_revenue_7d / state.total_spend_7d, 2)
                if state.total_spend_7d
                else None
            ),
        },
        "campaigns": [
            {
                "id": c.id,
                "name": c.name,
                "status": c.status.value,
                "objective": c.objective.value,
                "daily_budget": c.daily_budget,
                "bid_strategy": c.bid_strategy,
                "insights_7d": _insight_line(c.insights_7d),
                "insights_30d": _insight_line(c.insights_30d),
                "adsets": [
                    {
                        "id": a.id,
                        "name": a.name,
                        "status": a.status.value,
                        "daily_budget": a.daily_budget,
                        "optimization_goal": a.optimization_goal,
                        "targeting": a.targeting_summary,
                        "insights_7d": _insight_line(a.insights_7d),
                        "ads": [
                            {
                                "id": ad.id,
                                "name": ad.name,
                                "status": ad.status.value,
                                "insights_7d": _insight_line(ad.insights_7d),
                            }
                            for ad in a.ads
                        ],
                    }
                    for a in c.adsets
                ],
            }
            for c in state.campaigns
        ],
    }


def _insight_line(i: Any) -> dict[str, Any] | None:
    if i is None:
        return None
    return {
        "spend": round(i.spend, 2),
        "impr": i.impressions,
        "clicks": i.clicks,
        "purchases": i.purchases,
        "leads": i.leads,
        "revenue": round(i.revenue, 2),
        "freq": round(i.frequency, 2),
        "ctr": round(i.ctr, 4) if i.ctr else None,
        "cpm": round(i.cpm, 2) if i.cpm else None,
        "cpa": round(i.cpa, 2) if i.cpa else None,
        "roas": round(i.roas, 2) if i.roas else None,
        "hook_rate": round(i.hook_rate, 3) if i.hook_rate else None,
        "hold_rate": round(i.hold_rate, 3) if i.hold_rate else None,
    }
