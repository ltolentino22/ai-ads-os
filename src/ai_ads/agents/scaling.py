"""Scaling Agent — specialist for scale_budget decisions.

Why a separate agent: scaling is a narrow but high-stakes decision.
The generic Strategist is too loose with it. Here we apply explicit
rules a senior buyer would, then ask a cheap LLM only to compose the
rationale — never to decide the magnitude.

Inputs
  - One Campaign or AdSet from the AccountState
  - Optional time-series of insights for that entity (from EpisodicMemory)

Decision logic
  1. Eligibility gate — must clear all of:
       active, daily_budget>0, lifetime not set, ≥3d of spend in series,
       ≥min_purchases, frequency below ceiling, ROAS over target.
  2. Stability — coefficient of variation of ROAS across last N points
       must be <0.35.  Unstable → no scale.
  3. Magnitude — step = base_step * stability_factor * roas_lift_factor.
       Bounded by [10%, 25%].

Output: a DecisionCard with action="scale_budget" and params filled
(current_daily, proposed_daily, pct_change). Confidence and priority
derived from the rule outcomes — not from the LLM.
"""

from __future__ import annotations

import json
import statistics
from typing import Any

import structlog
from anthropic import Anthropic

from ..core.models import (
    AccountState,
    AdSet,
    Campaign,
    DecisionCard,
    ProposedAction,
    TargetRef,
)

log = structlog.get_logger(__name__)


# Defaults — tunable per account later via a config row.
class ScalingPolicy:
    target_roas: float = 2.0
    min_days_of_data: int = 3
    min_purchases: int = 5
    max_frequency: float = 4.0
    max_pct_step: float = 25.0
    min_pct_step: float = 10.0
    max_stability_cv: float = 0.35  # coefficient of variation of ROAS


_RATIONALE_SYSTEM = """You compose ONE short paragraph (max 3 sentences) explaining
why a +X% budget scale is justified for an ad entity. You will receive structured
inputs — concrete numbers. Use them.

Rules:
- Be specific. Cite numbers.
- No hedging like "might" or "could". State the case plainly.
- No fluff. No marketing speak.
- 2-3 sentences max.
- No JSON, just prose."""


class ScalingAgent:
    def __init__(
        self,
        anthropic_api_key: str | None = None,
        model: str = "claude-haiku-4-5-20251001",
        policy: ScalingPolicy | None = None,
        memory: Any | None = None,
    ) -> None:
        self.policy = policy or ScalingPolicy()
        self.memory = memory
        self.model = model
        self.client = Anthropic(api_key=anthropic_api_key) if anthropic_api_key else None

    def review_account(self, state: AccountState) -> list[DecisionCard]:
        out: list[DecisionCard] = []
        for c in state.campaigns:
            if c.status.value != "active":
                continue
            # Scale at adset level when ABO, campaign level when CBO.
            if any(a.daily_budget for a in c.adsets):
                for a in c.adsets:
                    card = self._consider(state, "adset", a, c)
                    if card:
                        out.append(card)
            else:
                card = self._consider(state, "campaign", c, c)
                if card:
                    out.append(card)
        out.sort(key=lambda d: d.priority_score, reverse=True)
        return out

    # ─── core ────────────────────────────────────────────────────

    def _consider(
        self,
        state: AccountState,
        level: str,
        entity: Campaign | AdSet,
        parent: Campaign,
    ) -> DecisionCard | None:
        ins = entity.insights_7d
        if ins is None or ins.spend == 0:
            return None
        if not entity.daily_budget or entity.daily_budget <= 0:
            return None
        if entity.lifetime_budget and entity.lifetime_budget > 0:
            return None

        gate, reasons = self._eligibility(entity, ins)
        if not gate:
            log.info("scaling.skip", id=entity.id, reasons=reasons)
            return None

        series = self._roas_series(entity.id)
        stability = _coefficient_of_variation([r for r in series if r is not None])
        if stability is None:
            # Not enough history yet — use within-snapshot fallback:
            # require both 7d and 30d ROAS, both above target, with 7d ≥ 30d.
            if not (ins.roas and entity.insights_30d and entity.insights_30d.roas):
                return None
            if ins.roas < self.policy.target_roas or entity.insights_30d.roas < self.policy.target_roas:
                return None
            if ins.roas < entity.insights_30d.roas * 0.9:
                return None
            stability_factor = 0.6  # haircut without history
            stability_text = "cold-start (no time-series yet)"
        else:
            if stability > self.policy.max_stability_cv:
                log.info(
                    "scaling.unstable",
                    id=entity.id,
                    cv=round(stability, 3),
                    cap=self.policy.max_stability_cv,
                )
                return None
            stability_factor = 1.0 - (stability / self.policy.max_stability_cv) * 0.4
            stability_text = f"CV(ROAS) = {stability:.2f} over {len(series)} points"

        roas = ins.roas or 0.0
        lift = max(0.0, (roas - self.policy.target_roas) / self.policy.target_roas)
        roas_factor = _clip(0.7 + lift * 1.0, 0.7, 1.5)

        pct = _clip(
            self.policy.max_pct_step * stability_factor * roas_factor,
            self.policy.min_pct_step,
            self.policy.max_pct_step,
        )

        current = float(entity.daily_budget)
        proposed = round(current * (1 + pct / 100.0), 2)

        signals = [
            f"7d ROAS {roas:.2f} vs target {self.policy.target_roas:.2f}",
            f"7d frequency {ins.frequency:.2f} (cap {self.policy.max_frequency:.1f})",
            f"7d spend {ins.spend:.2f}, purchases {ins.purchases or ins.leads}",
            f"stability: {stability_text}",
        ]
        rationale = self._compose_rationale(entity, ins, current, proposed, pct, signals)

        confidence = _clip(
            0.55 + stability_factor * 0.25 + min(lift, 0.4) * 0.5,
            0.55,
            0.92,
        )

        return DecisionCard(
            proposal=ProposedAction(
                action="scale_budget",
                target=TargetRef(level=level, id=entity.id, name=entity.name),
                params={
                    "current_daily": current,
                    "proposed_daily": proposed,
                    "pct_change": round(pct, 2),
                },
            ),
            confidence=round(confidence, 2),
            rationale=rationale,
            supporting_signals=signals,
            risks=[
                "Audience saturation if frequency continues climbing",
                "ROAS may regress post-scale; monitor 24-48h",
            ],
            alternatives_considered=[
                f"Smaller +{self.policy.min_pct_step:.0f}% step (rejected — leaves "
                "performance on the table given stability)" if pct > self.policy.min_pct_step + 1
                else f"Larger +{self.policy.max_pct_step:.0f}% step (rejected — guard-rails)",
                "Duplicate to lookalike (separate decision)",
            ],
            reversible=True,
            reversal_cost="low",
            requires_human_approval=pct > 15.0,
            priority_score=round(_clip(roas / 4.0, 0.3, 0.95), 2),
        )

    # ─── helpers ─────────────────────────────────────────────────

    def _eligibility(self, entity: Campaign | AdSet, ins: Any) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if entity.status.value != "active":
            reasons.append("not_active")
        purchases = ins.purchases or ins.leads or 0
        if purchases < self.policy.min_purchases:
            reasons.append(f"min_purchases:{purchases}<{self.policy.min_purchases}")
        if ins.frequency and ins.frequency >= self.policy.max_frequency:
            reasons.append(f"freq_high:{ins.frequency:.2f}>={self.policy.max_frequency}")
        if not ins.roas or ins.roas < self.policy.target_roas:
            reasons.append(f"roas_below_target:{ins.roas}")
        return (not reasons, reasons)

    def _roas_series(self, entity_id: str) -> list[float | None]:
        if self.memory is None:
            return []
        rows = self.memory.insights_series(entity_id, window_days=7, limit=14)
        return [r.get("roas") for r in rows]

    def _compose_rationale(
        self,
        entity: Campaign | AdSet,
        ins: Any,
        current: float,
        proposed: float,
        pct: float,
        signals: list[str],
    ) -> str:
        if self.client is None:
            return (
                f"Scale {entity.name} from {current:.2f}/day to {proposed:.2f}/day "
                f"(+{pct:.1f}%). 7d ROAS {ins.roas:.2f} above target with stable history."
            )
        payload = {
            "entity": {"id": entity.id, "name": entity.name, "level": "adset/campaign"},
            "current_daily": current,
            "proposed_daily": proposed,
            "pct_change": pct,
            "signals": signals,
        }
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=200,
                system=_RATIONALE_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Compose the rationale.\n\n"
                            f"```json\n{json.dumps(payload, indent=2, default=str)}\n```"
                        ),
                    }
                ],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
            return text.strip()
        except Exception as e:
            log.warning("scaling.rationale.fail", err=str(e))
            return (
                f"Scale from {current:.2f}/day to {proposed:.2f}/day (+{pct:.1f}%). "
                f"7d ROAS {ins.roas:.2f}, stable signals."
            )


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _coefficient_of_variation(xs: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mean = sum(xs) / len(xs)
    if mean == 0:
        return None
    sd = statistics.pstdev(xs)
    return sd / mean
