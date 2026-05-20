"""Action Executor — the only path from DecisionCard to Meta mutation.

Pipeline:

  DecisionCard ──► RiskOfficer.review ──► (veto?) ──► persist + stop
                                       └─► (escalate?) ──► persist + need HITL
                                       └─► (approve?) ──► HITL gate per mode
                                                          ──► MetaWrites call
                                                          ──► persist execution

Mode semantics (from .env AI_ADS_MODE):

  read_only   — never executes. Even approved decisions stay pending.
  suggest     — executes only if the human ran `ai-ads execute --id <X>`
                (manual approval per decision).
  autopilot   — executes decisions whose DecisionCard.requires_human_approval
                is False AND risk verdict is approve. Everything else still
                needs a human.

Idempotency: keyed on (decision_id, action_type, target_id, params-hash).
A second call with the same key returns the prior execution, never
double-calling Meta.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog

from ..agents.risk_officer import RiskOfficer
from ..config import Mode
from ..integrations.meta_writes import MetaWriteError, MetaWrites
from ..memory.episodic import EpisodicMemory
from .models import (
    AccountState,
    ActionExecution,
    DecisionCard,
    ExecutionStatus,
    RiskReview,
)

log = structlog.get_logger(__name__)


class Executor:
    def __init__(
        self,
        memory: EpisodicMemory,
        risk_officer: RiskOfficer,
        writes: MetaWrites,
        mode: Mode,
    ) -> None:
        self.memory = memory
        self.risk = risk_officer
        self.writes = writes
        self.mode = mode

    def execute(
        self,
        decision_id: str,
        card: DecisionCard,
        state: AccountState,
        human_approved: bool = False,
        dry_run: bool | None = None,
    ) -> ActionExecution:
        """Run the full pipeline for one decision.

        human_approved: set by the CLI when the operator explicitly approved.
        dry_run: override per call; otherwise inferred from mode.
        """
        # 1. Risk review (cached if rerun)
        review = self.memory.latest_risk_review(decision_id) or self.risk.review(
            decision_id, card, state
        )
        if review.decision_id == decision_id and self.memory.latest_risk_review(decision_id) is None:
            self.memory.save_risk_review(review)

        idem = _idempotency_key(decision_id, card)
        existing = self.memory.find_execution_by_idempotency(decision_id, idem)
        if existing and existing.status in _TERMINAL:
            log.info("executor.idempotent_hit", id=existing.id, status=existing.status)
            return existing

        # 2. Decide whether to actually call Meta
        status = self._gate(card, review, human_approved)
        ex = ActionExecution(
            id=existing.id if existing else _uuid(),
            decision_id=decision_id,
            created_at=existing.created_at if existing else datetime.now(UTC),
            status=status,
            idempotency_key=idem,
            mode=self.mode.value,
            pre_state_summary=_pre_state(card, state),
        )

        if status != "executing":
            ex.completed_at = datetime.now(UTC)
            self.memory.upsert_execution(ex)
            log.info(
                "executor.short_circuit",
                id=ex.id,
                status=status,
                verdict=review.verdict,
                reason=review.reason,
            )
            return ex

        # 3. Persist intent, then call platform
        self.memory.upsert_execution(ex)
        try:
            resp = self._dispatch(card, dry_run=bool(dry_run))
            ex.status = "succeeded"
            ex.platform_response = resp
            ex.completed_at = datetime.now(UTC)
        except MetaWriteError as e:
            ex.status = "failed"
            ex.error = str(e)
            ex.completed_at = datetime.now(UTC)
            log.error("executor.write_failed", id=ex.id, err=str(e))
        self.memory.upsert_execution(ex)
        return ex

    # ─── internals ───────────────────────────────────────────────

    def _gate(
        self, card: DecisionCard, review: RiskReview, human_approved: bool
    ) -> ExecutionStatus:
        if review.verdict == "veto":
            return "vetoed"
        if self.mode == Mode.READ_ONLY:
            return "pending_approval"
        if review.verdict == "escalate":
            return "pending_approval"
        # verdict is approve
        if self.mode == Mode.AUTOPILOT and not card.requires_human_approval:
            return "executing"
        if self.mode == Mode.SUGGEST and human_approved:
            return "executing"
        if self.mode == Mode.AUTOPILOT and card.requires_human_approval and not human_approved:
            return "pending_approval"
        if self.mode == Mode.SUGGEST and not human_approved:
            return "pending_approval"
        return "executing"

    def _dispatch(self, card: DecisionCard, dry_run: bool) -> dict[str, Any]:
        action = card.proposal.action
        target = card.proposal.target
        params = card.proposal.params

        if action == "pause":
            return self.writes.pause(target.level, target.id, dry_run=dry_run)
        if action == "unpause":
            return self.writes.unpause(target.level, target.id, dry_run=dry_run)
        if action in {"scale_budget", "decrease_budget"}:
            proposed = params.get("proposed_daily")
            if proposed is None:
                raise MetaWriteError("budget action missing proposed_daily")
            return self.writes.update_daily_budget(
                target.level, target.id, float(proposed), dry_run=dry_run
            )
        raise MetaWriteError(f"Executor: action '{action}' not implemented yet")


# ─────────────────────────────────────────────────────────────────────


_TERMINAL = {"succeeded", "failed", "rolled_back", "vetoed", "rejected", "skipped"}


def _uuid() -> str:
    return str(uuid.uuid4())


def _idempotency_key(decision_id: str, card: DecisionCard) -> str:
    payload = {
        "decision_id": decision_id,
        "action": card.proposal.action,
        "target": card.proposal.target.model_dump(),
        "params": card.proposal.params,
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def _pre_state(card: DecisionCard, state: AccountState) -> dict[str, Any]:
    """Capture a minimal pre-state snapshot for attribution later."""
    target = card.proposal.target
    found: Any = None
    for c in state.campaigns:
        if target.level == "campaign" and c.id == target.id:
            found = c
            break
        for a in c.adsets:
            if target.level == "adset" and a.id == target.id:
                found = a
                break
            for ad in a.ads:
                if target.level == "ad" and ad.id == target.id:
                    found = ad
                    break
        if found is not None:
            break

    out: dict[str, Any] = {
        "captured_at": state.captured_at.isoformat(),
        "target_level": target.level,
        "target_id": target.id,
        "account_roas_7d": (
            round(state.total_revenue_7d / state.total_spend_7d, 4)
            if state.total_spend_7d
            else None
        ),
    }
    if found is not None and getattr(found, "insights_7d", None):
        ins = found.insights_7d
        out.update(
            {
                "spend_7d": ins.spend,
                "purchases_7d": ins.purchases,
                "leads_7d": ins.leads,
                "revenue_7d": ins.revenue,
                "roas_7d": ins.roas,
                "ctr_7d": ins.ctr,
                "cpa_7d": ins.cpa,
                "frequency_7d": ins.frequency,
            }
        )
        out["daily_budget"] = getattr(found, "daily_budget", None)
        out["status"] = getattr(found, "status", "?").value if hasattr(
            getattr(found, "status", None), "value"
        ) else str(getattr(found, "status", "?"))
    return out
