"""Fatigue Detector — heuristic specialist (no LLM).

For every active ad in the snapshot, compute a composite fatigue score
in [0, 100] and a recommendation. The Strategist doesn't need to burn
tokens on this — it's a deterministic ranking problem over time-series.

Composite score (weights tunable):

  40%  frequency       — saturation of audience exposure
  25%  CTR decay       — current 7d CTR vs trailing 30d CTR
  20%  CPM inflation   — current CPM vs trailing average
  15%  reach plateau   — week-over-week reach growth flattening

Threshold semantics:

   0-40   healthy
  40-65   monitor
  65-80   prepare replacement
   80+    rotate now

Output is a list of FatigueFinding objects. The Orchestrator (or a
human) decides what to do with them — typically translate >80 findings
into pause + swap_creative DecisionCards.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field

from ..core.models import AccountState

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────


FatigueLevel = Literal["healthy", "monitor", "prepare", "rotate"]


class FatigueFinding(BaseModel):
    level: Literal["ad", "adset", "campaign"]
    entity_id: str
    entity_name: str
    score: float = Field(ge=0.0, le=100.0)
    bucket: FatigueLevel
    components: dict[str, float] = Field(default_factory=dict)
    recommendation: str
    signals: list[str] = Field(default_factory=list)


class FatigueReport(BaseModel):
    generated_at: datetime
    account_id: str
    findings: list[FatigueFinding]

    @property
    def critical(self) -> list[FatigueFinding]:
        return [f for f in self.findings if f.bucket == "rotate"]


# ─────────────────────────────────────────────────────────────────────


_WEIGHTS = {
    "frequency": 0.40,
    "ctr_decay": 0.25,
    "cpm_inflation": 0.20,
    "reach_plateau": 0.15,
}

# Empirical anchor points — replaced with learned thresholds once we
# have outcome data. These match what a senior buyer would eyeball.
_FREQ_FLOOR = 1.5  # below this, frequency is fine
_FREQ_CEIL = 6.0  # at/above, full saturation


class FatigueDetector:
    """Scores fatigue per active ad. Time-series comes from the
    EpisodicMemory; if not provided, falls back to within-snapshot
    signals (7d vs 30d comparison)."""

    def __init__(self, memory: Any | None = None) -> None:
        self.memory = memory

    def score_account(self, state: AccountState) -> FatigueReport:
        findings: list[FatigueFinding] = []
        for c in state.campaigns:
            for a in c.adsets:
                for ad in a.ads:
                    if ad.status.value != "active":
                        continue
                    f = self._score_entity("ad", ad)
                    if f is not None:
                        findings.append(f)
        findings.sort(key=lambda f: f.score, reverse=True)
        log.info(
            "fatigue.report",
            account=state.account_id,
            count=len(findings),
            critical=sum(1 for f in findings if f.bucket == "rotate"),
        )
        return FatigueReport(
            generated_at=state.captured_at,
            account_id=state.account_id,
            findings=findings,
        )

    # ─── per-entity scoring ──────────────────────────────────────

    def _score_entity(self, level: str, entity: Any) -> FatigueFinding | None:
        ins7 = getattr(entity, "insights_7d", None)
        ins30 = getattr(entity, "insights_30d", None)
        if ins7 is None or ins7.impressions == 0:
            return None  # no signal, skip

        components: dict[str, float] = {}
        signals: list[str] = []

        # 1. frequency
        freq = ins7.frequency or 0.0
        freq_norm = _clip01((freq - _FREQ_FLOOR) / (_FREQ_CEIL - _FREQ_FLOOR))
        components["frequency"] = freq_norm * 100
        if freq >= 3.0:
            signals.append(f"frequency {freq:.2f} (high)")
        elif freq >= 2.0:
            signals.append(f"frequency {freq:.2f} (rising)")

        # 2. CTR decay — current 7d vs trailing 30d (the wider window
        #    smooths in older, healthier data so a drop means decay)
        ctr7 = ins7.ctr
        ctr30 = ins30.ctr if ins30 else None
        if ctr7 is not None and ctr30 and ctr30 > 0:
            decay = (ctr30 - ctr7) / ctr30  # positive = decay
            components["ctr_decay"] = _clip01(decay / 0.40) * 100  # 40% decay = full
            if decay > 0.15:
                signals.append(f"CTR -{decay * 100:.1f}% vs 30d ({ctr7:.4f} → from {ctr30:.4f})")
        else:
            components["ctr_decay"] = 0.0

        # 3. CPM inflation
        cpm7 = ins7.cpm
        cpm30 = ins30.cpm if ins30 else None
        if cpm7 and cpm30 and cpm30 > 0:
            inflation = (cpm7 - cpm30) / cpm30
            components["cpm_inflation"] = _clip01(inflation / 0.50) * 100
            if inflation > 0.20:
                signals.append(f"CPM +{inflation * 100:.1f}% vs 30d ({cpm7:.2f})")
        else:
            components["cpm_inflation"] = 0.0

        # 4. reach plateau — use time-series if available
        reach_plateau_score = 0.0
        if self.memory is not None:
            series = self.memory.insights_series(entity.id, window_days=7, limit=4)
            reach_plateau_score = _reach_plateau(series)
            if reach_plateau_score > 50:
                signals.append("reach plateau detected (week-over-week)")
        components["reach_plateau"] = reach_plateau_score

        score = sum(components[k] * w for k, w in _WEIGHTS.items())
        bucket = _bucket(score)
        rec = _recommendation(bucket, signals)

        return FatigueFinding(
            level=level,  # type: ignore[arg-type]
            entity_id=entity.id,
            entity_name=getattr(entity, "name", entity.id),
            score=round(score, 2),
            bucket=bucket,
            components={k: round(v, 2) for k, v in components.items()},
            recommendation=rec,
            signals=signals,
        )


# ─────────────────────────────────────────────────────────────────────
# helpers (pure)
# ─────────────────────────────────────────────────────────────────────


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _bucket(score: float) -> FatigueLevel:
    if score < 40:
        return "healthy"
    if score < 65:
        return "monitor"
    if score < 80:
        return "prepare"
    return "rotate"


def _recommendation(bucket: FatigueLevel, signals: list[str]) -> str:
    if bucket == "healthy":
        return "Keep running."
    if bucket == "monitor":
        return "Monitor daily — start drafting variants."
    if bucket == "prepare":
        return "Ship a fresh variant in the next 48h; prepare to rotate."
    return "Rotate now — pause and replace with a fresh creative."


def _reach_plateau(series: list[dict[str, Any]]) -> float:
    """Score 0-100 — how flat is week-over-week reach growth.

    Needs ≥2 snapshots. If reach is barely growing while spend keeps
    rolling, the audience is saturated.
    """
    if len(series) < 2:
        return 0.0
    # series is newest first
    reach_now = _safe_float(series[0].get("impressions"))  # use impressions as proxy
    reach_prev = _safe_float(series[1].get("impressions"))
    spend_now = _safe_float(series[0].get("spend"))
    spend_prev = _safe_float(series[1].get("spend"))
    if reach_now is None or reach_prev is None or spend_now is None or spend_prev is None:
        return 0.0
    if reach_prev == 0 or spend_prev == 0:
        return 0.0
    reach_growth = (reach_now - reach_prev) / reach_prev
    spend_growth = (spend_now - spend_prev) / spend_prev
    # Saturation: spend growing faster than reach
    if spend_growth <= 0:
        return 0.0
    ratio = reach_growth / spend_growth  # 1.0 = healthy, 0 or negative = saturated
    if ratio >= 0.8:
        return 0.0
    return _clip01((0.8 - ratio) / 0.8) * 100


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
