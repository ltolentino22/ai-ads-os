"""Derive metrics + health score from raw Insights.

Kept dumb-and-explicit — these are not ML, just arithmetic. The ML
scoring (creative winner predictor, fatigue curve, etc.) lives elsewhere.
"""

from __future__ import annotations

from .models import AccountState, AdSet, Campaign, Insights


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return num / den


def derive(ins: Insights) -> Insights:
    """Fill derived fields on an Insights in place and return it."""
    ins.ctr = _safe_div(ins.clicks, ins.impressions)
    ins.cpm = _safe_div(ins.spend * 1000.0, float(ins.impressions))
    ins.cpc = _safe_div(ins.spend, float(ins.clicks))
    ins.cpa = _safe_div(ins.spend, float(ins.purchases or ins.leads or 0))
    ins.roas = _safe_div(ins.revenue, ins.spend)
    ins.hook_rate = _safe_div(ins.video_views_3s, float(ins.impressions))
    ins.hold_rate = _safe_div(ins.video_p75_views, float(ins.video_views_3s))
    return ins


def derive_all(state: AccountState) -> AccountState:
    """Walk the whole tree and derive metrics at every level."""
    for c in state.campaigns:
        _derive_campaign(c)
    state.health_score = _health_score(state)
    return state


def _derive_campaign(c: Campaign) -> None:
    if c.insights_7d:
        derive(c.insights_7d)
    if c.insights_30d:
        derive(c.insights_30d)
    for a in c.adsets:
        _derive_adset(a)


def _derive_adset(a: AdSet) -> None:
    if a.insights_7d:
        derive(a.insights_7d)
    if a.insights_30d:
        derive(a.insights_30d)
    for ad in a.ads:
        if ad.insights_7d:
            derive(ad.insights_7d)
        if ad.insights_30d:
            derive(ad.insights_30d)


def _health_score(state: AccountState) -> float:
    """Compose a 0..100 score from account-level signals.

    Heuristic for now — replaced by ML model once we have outcome data.
    Weights chosen for legibility, not optimality.
    """
    score = 50.0
    if state.total_spend_7d > 0 and state.total_revenue_7d > 0:
        roas = state.total_revenue_7d / state.total_spend_7d
        score += min(30.0, (roas - 1.0) * 15.0)

    active = [c for c in state.campaigns if c.status.value == "active"]
    if active:
        with_spend = [c for c in active if c.insights_7d and c.insights_7d.spend > 0]
        if with_spend:
            score += 10.0
        if any(c.insights_7d and (c.insights_7d.frequency or 0) > 5 for c in with_spend):
            score -= 10.0

    return max(0.0, min(100.0, score))
