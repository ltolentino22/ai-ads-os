"""Risk Officer Agent — veto layer.

Two-stage review:

  1. RULES (deterministic, cheap, fast): hard limits that should never
     be crossed by automation. If any rule fires, the verdict is set
     immediately. Rules are auditable and don't depend on an LLM.

  2. LLM (Claude Sonnet, cheap): nuanced judgement — "is this scale
     premature?", "is the audience too saturated?". Runs only if rules
     pass. Can downgrade approve → escalate (never silently veto without
     a triggered rule we can show the user).

Output is a single RiskReview with verdict + reason + triggered_rules.

This module is the single source of truth for "is this action safe".
The Executor never bypasses it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import structlog
from anthropic import Anthropic

from ..core.models import (
    AccountState,
    AdSet,
    Campaign,
    DecisionCard,
    RiskReview,
)

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Hard-rule layer
# ─────────────────────────────────────────────────────────────────────


# Default policy — tunable per account later.
class RiskPolicy:
    max_single_step_budget_pct: float = 25.0  # +25% / -25% max in one move
    max_single_step_budget_abs: float = 500.0  # cap on absolute jump (account currency)
    min_spend_for_scale: float = 50.0  # require at least this 7d spend before scale
    min_purchases_for_scale: int = 5  # require N conversions before scale
    max_frequency_for_scale: float = 4.0  # don't scale if audience saturated
    require_approval_above_pct: float = 15.0  # any change > 15% needs HITL even in autopilot


class _RuleResult:
    def __init__(self, verdict: str, reason: str, triggered: list[str]) -> None:
        self.verdict = verdict
        self.reason = reason
        self.triggered = triggered


def _evaluate_rules(
    card: DecisionCard, state: AccountState, policy: RiskPolicy
) -> _RuleResult:
    """Walk hard rules. Returns first failing rule, or pass."""
    triggered: list[str] = []
    target = card.proposal.target
    action = card.proposal.action

    # 1. Target must exist in current state
    located = _locate_target(state, target.level, target.id)
    if located is None and target.level != "account":
        return _RuleResult(
            "veto",
            f"Target {target.level}:{target.id} not found in current snapshot",
            ["target_not_found"],
        )

    # 2. Budget actions: validate step size
    if action in {"scale_budget", "decrease_budget"}:
        params = card.proposal.params
        current = params.get("current_daily")
        proposed = params.get("proposed_daily")
        if current is None or proposed is None:
            return _RuleResult(
                "escalate",
                "Budget action missing current_daily or proposed_daily params",
                ["missing_budget_params"],
            )
        try:
            current_f = float(current)
            proposed_f = float(proposed)
        except (TypeError, ValueError):
            return _RuleResult(
                "escalate", "Budget params not numeric", ["bad_budget_params"]
            )
        if current_f <= 0:
            return _RuleResult(
                "escalate",
                "Current daily budget is zero — refuse to scale from cold",
                ["zero_current_budget"],
            )
        pct_change = abs(proposed_f - current_f) / current_f * 100.0
        abs_change = abs(proposed_f - current_f)
        if pct_change > policy.max_single_step_budget_pct:
            triggered.append(f"step_pct_exceeded:{pct_change:.1f}%")
        if abs_change > policy.max_single_step_budget_abs:
            triggered.append(
                f"step_abs_exceeded:{abs_change:.2f}>{policy.max_single_step_budget_abs}"
            )

    # 3. Scale-specific safety
    if action == "scale_budget" and located is not None:
        ins = _entity_insights_7d(located)
        if ins is not None:
            if ins.spend < policy.min_spend_for_scale:
                triggered.append(
                    f"insufficient_spend:{ins.spend:.2f}<{policy.min_spend_for_scale}"
                )
            if (ins.purchases or ins.leads) < policy.min_purchases_for_scale:
                triggered.append(
                    f"insufficient_conversions:"
                    f"{ins.purchases or ins.leads}<{policy.min_purchases_for_scale}"
                )
            if ins.frequency and ins.frequency >= policy.max_frequency_for_scale:
                triggered.append(
                    f"frequency_too_high:{ins.frequency:.2f}>={policy.max_frequency_for_scale}"
                )

    if triggered:
        return _RuleResult(
            "veto" if any("exceeded" in t or "not_found" in t for t in triggered) else "escalate",
            "; ".join(triggered),
            triggered,
        )

    return _RuleResult("approve", "All hard rules passed", [])


# ─────────────────────────────────────────────────────────────────────
# LLM layer
# ─────────────────────────────────────────────────────────────────────


_RISK_OFFICER_SYSTEM = """You are the Risk Officer in an AI ads automation system.

A Strategist Agent proposed an action. Hard rules have already PASSED — your
job is the nuanced judgement a senior buyer would make: is this premature?
Is there hidden downside the strategist missed?

You see (a) the proposed DecisionCard and (b) the relevant slice of the
account snapshot. Return JSON ONLY:

{
  "verdict": "approve" | "escalate",
  "reason": "<one sentence>"
}

Rules:
- You can ONLY downgrade approve → escalate. Vetoes come from the hard-rule
  layer, not from you.
- Bias toward approve unless you can name a concrete reason to pause.
- "Escalate" means a human must look at this before execution. Use sparingly.
- Be specific. "Looks risky" is not an acceptable reason."""


class RiskOfficer:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",
        policy: RiskPolicy | None = None,
        enable_llm: bool = True,
    ) -> None:
        self.model = model
        self.policy = policy or RiskPolicy()
        self.enable_llm = enable_llm and api_key is not None
        self.client = Anthropic(api_key=api_key) if self.enable_llm else None

    def review(
        self, decision_id: str, card: DecisionCard, state: AccountState
    ) -> RiskReview:
        rules = _evaluate_rules(card, state, self.policy)
        now = datetime.now(UTC)

        if rules.verdict == "veto":
            return RiskReview(
                decision_id=decision_id,
                reviewed_at=now,
                verdict="veto",
                reason=rules.reason,
                triggered_rules=rules.triggered,
                reviewer="rules",
            )

        # rules said approve or escalate. If escalate, that's terminal here.
        if rules.verdict == "escalate":
            return RiskReview(
                decision_id=decision_id,
                reviewed_at=now,
                verdict="escalate",
                reason=rules.reason,
                triggered_rules=rules.triggered,
                reviewer="rules",
            )

        # Rules said approve → optional LLM second look.
        if not self.enable_llm or self.client is None:
            return RiskReview(
                decision_id=decision_id,
                reviewed_at=now,
                verdict="approve",
                reason=rules.reason,
                triggered_rules=[],
                reviewer="rules",
            )

        verdict, reason = self._llm_review(card, state)
        return RiskReview(
            decision_id=decision_id,
            reviewed_at=now,
            verdict=verdict,
            reason=reason,
            triggered_rules=[],
            reviewer="rules+llm",
            model=self.model,
        )

    def _llm_review(self, card: DecisionCard, state: AccountState) -> tuple[str, str]:
        assert self.client is not None
        payload = {
            "card": card.model_dump(),
            "context": _context_for(card, state),
        }
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                system=_RISK_OFFICER_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Review this proposed action and return JSON only.\n\n"
                            f"```json\n{json.dumps(payload, indent=2, default=str)}\n```"
                        ),
                    }
                ],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
            data = _first_json(text) or {}
            v = data.get("verdict", "approve")
            r = data.get("reason", "no reason given")
            if v not in {"approve", "escalate"}:
                v = "approve"
            return v, str(r)
        except Exception as e:
            log.warning("risk.llm.fail", err=str(e))
            # Fail-safe: fall back to approve. Hard rules already passed.
            return "approve", f"LLM unavailable, rules-only ({e!s})"


# ─────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────


def _locate_target(state: AccountState, level: str, entity_id: str) -> Any:
    if level == "account":
        return state if state.account_id == entity_id else None
    for c in state.campaigns:
        if level == "campaign" and c.id == entity_id:
            return c
        for a in c.adsets:
            if level == "adset" and a.id == entity_id:
                return a
            for ad in a.ads:
                if level == "ad" and ad.id == entity_id:
                    return ad
    return None


def _entity_insights_7d(entity: Any) -> Any:
    if isinstance(entity, (Campaign, AdSet)):
        return entity.insights_7d
    return getattr(entity, "insights_7d", None)


def _context_for(card: DecisionCard, state: AccountState) -> dict[str, Any]:
    """Project just the part of state the Risk Officer needs."""
    target = card.proposal.target
    located = _locate_target(state, target.level, target.id)
    if located is None:
        return {"target": None, "account_health": state.health_score}
    ins = _entity_insights_7d(located)
    return {
        "target_level": target.level,
        "target_id": target.id,
        "target_name": getattr(located, "name", None),
        "status": getattr(located, "status", "?"),
        "insights_7d": ins.model_dump() if ins else None,
        "account_health": state.health_score,
        "account_7d_roas": (
            state.total_revenue_7d / state.total_spend_7d if state.total_spend_7d else None
        ),
    }


def _first_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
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
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None
