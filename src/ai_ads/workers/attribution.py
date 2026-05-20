"""Outcome attribution worker — closes the learning loop.

For every successful ActionExecution older than the horizon, we:

  1. Read the pre_state_summary captured at execution time.
  2. Pull a fresh AccountState snapshot from Meta.
  3. Find the same target entity in the new snapshot.
  4. Compute deltas (spend, ROAS, CPA, frequency, …).
  5. Compose a composite reward in roughly [-1, +1].
  6. Persist as an Outcome row.

The reward is intentionally multi-factor so the policy doesn't learn to
chase one metric at the cost of another (e.g. ROAS↑ via audience burn).

This worker is idempotent: it only processes executions without an
existing outcome row, so re-running is safe.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import structlog

from ..core.models import AccountState, ActionExecution, Outcome
from ..integrations.meta import MetaClient
from ..memory.episodic import EpisodicMemory

log = structlog.get_logger(__name__)


# How long to wait before measuring impact. 24h is the minimum useful
# window for Meta — pixel attribution lag plus Meta's own optimization
# convergence makes earlier reads noise.
DEFAULT_HORIZON_HOURS = 24


class AttributionWorker:
    def __init__(
        self,
        memory: EpisodicMemory,
        meta: MetaClient,
        horizon_hours: int = DEFAULT_HORIZON_HOURS,
    ) -> None:
        self.memory = memory
        self.meta = meta
        self.horizon_hours = horizon_hours

    def run_once(self, max_executions: int = 25) -> list[Outcome]:
        pending = self.memory.executions_pending_attribution(
            horizon_hours=self.horizon_hours, limit=max_executions
        )
        if not pending:
            log.info("attribution.idle", horizon=self.horizon_hours)
            return []

        log.info("attribution.start", count=len(pending), horizon=self.horizon_hours)
        # one snapshot serves all executions in this run
        post_state = self.meta.snapshot(max_campaigns=50)

        outcomes: list[Outcome] = []
        for ex in pending:
            try:
                outcome = self._attribute(ex, post_state)
            except Exception as e:
                log.warning("attribution.entity_failed", execution=ex.id, err=str(e))
                continue
            self.memory.save_outcome(outcome)
            outcomes.append(outcome)
        log.info("attribution.done", produced=len(outcomes))
        return outcomes

    # ─── per-execution ───────────────────────────────────────────

    def _attribute(self, ex: ActionExecution, post_state: AccountState) -> Outcome:
        pre = ex.pre_state_summary
        target_level = pre.get("target_level")
        target_id = pre.get("target_id")

        post_ins = _find_insights(post_state, target_level, target_id) or {}
        pre_metrics = _pick(pre, _METRIC_KEYS)
        post_metrics = post_ins

        deltas = _deltas(pre_metrics, post_metrics)
        reward = _reward(deltas, pre_metrics, post_metrics)
        notes = _explain(deltas, reward)

        return Outcome(
            id=str(uuid.uuid4()),
            execution_id=ex.id,
            measured_at=datetime.now(UTC),
            horizon_hours=self.horizon_hours,
            pre_metrics={k: _to_float_or_none(v) for k, v in pre_metrics.items()},
            post_metrics={k: _to_float_or_none(v) for k, v in post_metrics.items()},
            deltas=deltas,
            reward=reward,
            notes=notes,
        )


# ─────────────────────────────────────────────────────────────────────
# helpers — kept pure for unit testing
# ─────────────────────────────────────────────────────────────────────


_METRIC_KEYS = [
    "spend_7d",
    "purchases_7d",
    "leads_7d",
    "revenue_7d",
    "roas_7d",
    "ctr_7d",
    "cpa_7d",
    "frequency_7d",
]


def _pick(d: dict[str, Any], keys: list[str]) -> dict[str, float | None]:
    return {k: _to_float_or_none(d.get(k)) for k in keys}


def _to_float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _find_insights(state: AccountState, level: str | None, entity_id: str | None) -> dict[str, float | None] | None:
    if level is None or entity_id is None:
        return None
    for c in state.campaigns:
        if level == "campaign" and c.id == entity_id and c.insights_7d:
            return _ins_to_dict(c.insights_7d)
        for a in c.adsets:
            if level == "adset" and a.id == entity_id and a.insights_7d:
                return _ins_to_dict(a.insights_7d)
            for ad in a.ads:
                if level == "ad" and ad.id == entity_id and ad.insights_7d:
                    return _ins_to_dict(ad.insights_7d)
    return None


def _ins_to_dict(ins: Any) -> dict[str, float | None]:
    return {
        "spend_7d": ins.spend,
        "purchases_7d": ins.purchases,
        "leads_7d": ins.leads,
        "revenue_7d": ins.revenue,
        "roas_7d": ins.roas,
        "ctr_7d": ins.ctr,
        "cpa_7d": ins.cpa,
        "frequency_7d": ins.frequency,
    }


def _deltas(pre: dict[str, float | None], post: dict[str, float | None]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in _METRIC_KEYS:
        a, b = pre.get(k), post.get(k)
        if a is None or b is None:
            out[k] = None
        else:
            out[k] = b - a
    return out


def _reward(
    deltas: dict[str, float | None],
    pre: dict[str, float | None],
    post: dict[str, float | None],
) -> float:
    """Composite reward in roughly [-1, +1].

    Heuristic v0 — meant to be replaced by a learned model once we have
    a few hundred outcome rows. Weighted blend of:
      +  ROAS delta (normalized by pre)
      +  Conversion velocity delta
      -  Frequency drift (penalty for burning audience)
      -  CPA inflation
    """
    components: list[float] = []
    weights: list[float] = []

    pre_roas = pre.get("roas_7d") or 0.0
    d_roas = deltas.get("roas_7d")
    if d_roas is not None and pre_roas > 0:
        components.append(_clip(d_roas / max(pre_roas, 0.5), -1.0, 1.0))
        weights.append(0.45)

    pre_purch = pre.get("purchases_7d") or 0.0
    d_purch = deltas.get("purchases_7d")
    if d_purch is not None and pre_purch > 0:
        components.append(_clip(d_purch / max(pre_purch, 1.0), -1.0, 1.0))
        weights.append(0.20)

    pre_freq = pre.get("frequency_7d") or 0.0
    d_freq = deltas.get("frequency_7d")
    if d_freq is not None and pre_freq > 0:
        # Increasing frequency past 2.5 is bad; below it, mild positive (more delivery).
        sign = -1.0 if pre_freq >= 2.5 else 0.3
        components.append(sign * _clip(d_freq / 2.0, -1.0, 1.0))
        weights.append(0.15)

    pre_cpa = pre.get("cpa_7d")
    d_cpa = deltas.get("cpa_7d")
    if pre_cpa and d_cpa is not None and pre_cpa > 0:
        components.append(_clip(-d_cpa / pre_cpa, -1.0, 1.0))
        weights.append(0.20)

    if not components:
        return 0.0
    total_w = sum(weights)
    return sum(c * w for c, w in zip(components, weights, strict=True)) / total_w


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _explain(deltas: dict[str, float | None], reward: float) -> str:
    bits: list[str] = []
    for k in ("roas_7d", "purchases_7d", "cpa_7d", "frequency_7d"):
        v = deltas.get(k)
        if v is None:
            continue
        sign = "+" if v >= 0 else ""
        bits.append(f"Δ{k}={sign}{v:.3f}")
    bits.append(f"reward={reward:+.3f}")
    return " ".join(bits)
