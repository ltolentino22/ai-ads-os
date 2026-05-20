"""Orchestrator — the multi-agent coordinator.

Replaces "run Strategist over everything". Cheaper, sharper, and a
better foundation for adding more specialists later.

Plan per tick:

  1. Fatigue Detector (heuristic, free) runs over all active ads.
  2. Scaling Agent (rules + cheap LLM) runs over active winners.
  3. Strategist (Opus) runs only on the residual: campaigns that aren't
     clearly winners, clearly fatigued, or clearly anything. This is
     where deep reasoning earns its cost.

All three emit DecisionCards. The Orchestrator dedupes (one card per
target+action), merges priority scores, and returns one combined report.

The Orchestrator never mutates anything. It only proposes — the
Executor + Risk Officer pipeline handles writes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import structlog
from pydantic import BaseModel, Field

from ..core.models import AccountState, DecisionCard, ProposedAction, TargetRef
from .bandit import BanditAllocator
from .fatigue import FatigueDetector, FatigueReport
from .scaling import ScalingAgent
from .strategist import StrategistAgent

log = structlog.get_logger(__name__)


class OrchestratorReport(BaseModel):
    generated_at: datetime
    account_id: str
    decisions: list[DecisionCard] = Field(default_factory=list)
    fatigue: FatigueReport | None = None
    notes: list[str] = Field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        anthropic_api_key: str,
        memory: Any | None = None,
        meta_client: Any | None = None,
        strategist_model: str = "claude-opus-4-7",
        scaling_model: str = "claude-haiku-4-5-20251001",
        run_strategist: bool = True,
        run_bandit: bool = True,
    ) -> None:
        self.memory = memory
        self.fatigue = FatigueDetector(memory=memory)
        self.scaling = ScalingAgent(
            anthropic_api_key=anthropic_api_key, model=scaling_model, memory=memory
        )
        self.bandit = (
            BanditAllocator(memory=memory, meta_client=meta_client)
            if run_bandit and memory is not None
            else None
        )
        self.strategist = (
            StrategistAgent(api_key=anthropic_api_key, model=strategist_model)
            if run_strategist
            else None
        )

    def tick(self, state: AccountState) -> OrchestratorReport:
        notes: list[str] = []
        decisions: list[DecisionCard] = []

        # 1. Fatigue
        fatigue_report = self.fatigue.score_account(state)
        for f in fatigue_report.findings:
            if f.bucket in {"prepare", "rotate"}:
                decisions.append(_fatigue_to_card(f))
        notes.append(
            f"fatigue: {len(fatigue_report.findings)} active ads scanned, "
            f"{len(fatigue_report.critical)} critical"
        )

        # 2. Bandit reallocation (intra-campaign, ABO only)
        if self.bandit is not None:
            bandit_cards = self.bandit.review_account(state)
            decisions.extend(bandit_cards)
            notes.append(f"bandit: {len(bandit_cards)} reallocations")
        else:
            notes.append("bandit: disabled")

        # 3. Scaling (campaign-level total)
        scaling_cards = self.scaling.review_account(state)
        decisions.extend(scaling_cards)
        notes.append(f"scaling: {len(scaling_cards)} scale candidates")

        # 4. Strategist (optional, residual)
        if self.strategist is not None and _strategist_warranted(state, decisions):
            report = self.strategist.run(state)
            decisions.extend(report.decisions)
            notes.append(f"strategist: {len(report.decisions)} additional decisions")
        else:
            notes.append("strategist: skipped (specialists covered the surface)")

        # 4. Dedupe + rank
        deduped = _dedupe(decisions)
        deduped.sort(key=lambda d: d.priority_score, reverse=True)

        log.info(
            "orchestrator.tick.done",
            account=state.account_id,
            decisions=len(deduped),
            fatigue_critical=len(fatigue_report.critical),
        )
        return OrchestratorReport(
            generated_at=state.captured_at,
            account_id=state.account_id,
            decisions=deduped,
            fatigue=fatigue_report,
            notes=notes,
        )


# ─────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────


def _fatigue_to_card(f: Any) -> DecisionCard:
    action = "pause" if f.bucket == "rotate" else "investigate"
    return DecisionCard(
        proposal=ProposedAction(
            action=action,  # type: ignore[arg-type]
            target=TargetRef(level="ad", id=f.entity_id, name=f.entity_name),
            params={},
        ),
        confidence=round(min(0.5 + f.score / 200.0, 0.92), 2),
        rationale=f.recommendation,
        supporting_signals=f.signals,
        risks=["Replacement creative may underperform initially"],
        alternatives_considered=["Keep running and accept declining ROAS"],
        reversible=True,
        reversal_cost="low",
        requires_human_approval=True,
        priority_score=round(min(f.score / 100.0, 0.95), 2),
    )


def _strategist_warranted(state: AccountState, existing: list[DecisionCard]) -> bool:
    """Skip the expensive Opus call when specialists already covered the surface."""
    if not state.campaigns:
        return False
    if not existing:
        return True  # nothing to act on — let Opus think
    # If we have >=2 decisions per active campaign on average, specialists are enough
    active = [c for c in state.campaigns if c.status.value == "active"]
    if not active:
        return False
    return len(existing) / len(active) < 1.5


def _dedupe(cards: list[DecisionCard]) -> list[DecisionCard]:
    """Keep highest-priority card per (target_id, action). Specialist
    cards generally win over Strategist on the same (target, action)
    because they include explicit signals."""
    best: dict[tuple[str, str], DecisionCard] = {}
    for c in cards:
        key = (c.proposal.target.id, c.proposal.action)
        existing = best.get(key)
        if existing is None or c.priority_score > existing.priority_score:
            best[key] = c
    return list(best.values())
