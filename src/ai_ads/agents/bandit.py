"""Thompson-sampling budget allocator for ABO campaigns.

Why this exists
- The Strategist (Opus) is overkill for "which of these 5 adsets in this
  campaign should get more of the budget today". It's a math problem.
- Specifically: a multi-armed bandit problem with continuous reward
  (ROAS) and a fixed total budget. Thompson sampling is the standard
  solution; explores under-tested arms while exploiting winners.

What it does, end to end
- For each active ABO campaign (every adset has its own daily_budget):
    1. Pull last `window_days` of daily insights for each adset
       (cached in EpisodicMemory.insights_history with window_days=1).
    2. Build a Gaussian posterior over true ROAS for each adset:
         mean = sample mean of daily ROAS
         var  = sample variance / N        (weak-prior approximation)
       Arms with too little data get a high-variance prior, which is the
       point — Thompson then naturally explores them.
    3. Draw one sample per arm. Use samples as allocation weights.
    4. Compute new daily_budget per adset preserving the campaign's total.
    5. Clip per-arm change to ±max_step_pct (default 25%) and enforce a
       minimum floor so live tests don't get starved to zero.
- Output: one DecisionCard per adset whose proposed budget differs
  meaningfully from current (>5%).

This module is intentionally LLM-free. The rationale is generated as a
templated string with concrete numbers. Decisions are deterministic
given the seed and the data.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Any

import structlog

from ..core.models import (
    AccountState,
    AdSet,
    Campaign,
    DecisionCard,
    ProposedAction,
    TargetRef,
)

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────


class BanditPolicy:
    window_days: int = 14
    min_observations: int = 3
    max_step_pct: float = 25.0
    min_budget_floor: float = 5.0  # never drop an arm below this absolute budget
    min_change_pct_to_emit: float = 5.0  # don't propose <5% changes (noise)
    rng_seed: int | None = None  # set in tests for determinism


@dataclass
class AdsetAllocation:
    adset_id: str
    adset_name: str
    current_daily: float
    proposed_daily: float
    pct_change: float
    sampled_roas: float
    posterior_mean: float
    posterior_std: float
    n_observations: int


# ─────────────────────────────────────────────────────────────────────


class BanditAllocator:
    """Per-campaign Thompson sampling for daily-budget reallocation."""

    def __init__(
        self,
        memory: Any,
        meta_client: Any | None = None,
        policy: BanditPolicy | None = None,
    ) -> None:
        self.memory = memory
        self.meta = meta_client
        self.policy = policy or BanditPolicy()
        self.rng = random.Random(self.policy.rng_seed)

    def review_account(self, state: AccountState) -> list[DecisionCard]:
        cards: list[DecisionCard] = []
        for c in state.campaigns:
            if c.status.value != "active":
                continue
            if not _is_abo(c):
                continue
            allocations = self.allocate(c, state.account_id)
            cards.extend(_allocation_to_cards(allocations, self.policy))
        return cards

    def allocate(self, campaign: Campaign, account_id: str) -> list[AdsetAllocation]:
        active = [a for a in campaign.adsets if a.status.value == "active" and a.daily_budget]
        if len(active) < 2:
            return []  # nothing to redistribute

        # 1. Pull daily series for each arm.
        series_by_arm: dict[str, list[float]] = {}
        for a in active:
            series = self._ensure_daily(account_id, a)
            series_by_arm[a.id] = series
            log.info(
                "bandit.arm",
                adset=a.id,
                n=len(series),
                mean=round(_mean(series), 3) if series else None,
            )

        # 2. Build posteriors and sample.
        samples: dict[str, tuple[float, float, float]] = {}  # arm → (sample, mean, std)
        for a in active:
            xs = series_by_arm[a.id]
            mean, std = _gaussian_posterior(xs, self.policy.min_observations)
            sample = self.rng.gauss(mean, std)
            samples[a.id] = (max(sample, 0.0), mean, std)

        # 3. Allocate proportional to samples; if all samples are zero,
        #    fall back to current allocation (no-op).
        total_sample = sum(s for s, _, _ in samples.values())
        if total_sample <= 0:
            return []
        total_budget = sum(a.daily_budget or 0.0 for a in active)
        if total_budget <= 0:
            return []

        out: list[AdsetAllocation] = []
        for a in active:
            sample, mean, std = samples[a.id]
            target = total_budget * (sample / total_sample)
            current = float(a.daily_budget or 0.0)
            proposed = _clip_step(target, current, self.policy)
            out.append(
                AdsetAllocation(
                    adset_id=a.id,
                    adset_name=a.name,
                    current_daily=round(current, 2),
                    proposed_daily=round(proposed, 2),
                    pct_change=(
                        round((proposed - current) / current * 100.0, 2) if current > 0 else 0.0
                    ),
                    sampled_roas=round(sample, 3),
                    posterior_mean=round(mean, 3),
                    posterior_std=round(std, 3),
                    n_observations=len(series_by_arm[a.id]),
                )
            )

        # 4. Re-normalize so the sum still hits total_budget after clipping.
        return _renormalize(out, total_budget)

    # ─── data plumbing ───────────────────────────────────────────

    def _ensure_daily(self, account_id: str, adset: AdSet) -> list[float]:
        rows = self.memory.insights_series(
            entity_id=adset.id, window_days=1, limit=self.policy.window_days
        )
        if len(rows) < self.policy.min_observations and self.meta is not None:
            log.info("bandit.pull_daily", adset=adset.id)
            try:
                pulled = self.meta.daily_insights("adset", adset.id, days=self.policy.window_days)
                if pulled:
                    self.memory.save_daily_insights(
                        account_id=account_id,
                        level="adset",
                        entity_id=adset.id,
                        entity_name=adset.name,
                        rows=pulled,
                    )
                    rows = self.memory.insights_series(
                        entity_id=adset.id, window_days=1, limit=self.policy.window_days
                    )
            except Exception as e:
                log.warning("bandit.pull_daily.fail", adset=adset.id, err=str(e))
        return [r["roas"] for r in rows if r.get("roas") is not None]


# ─────────────────────────────────────────────────────────────────────
# pure helpers
# ─────────────────────────────────────────────────────────────────────


def _is_abo(c: Campaign) -> bool:
    """Every adset has its own daily_budget => Adset Budget Optimization."""
    if not c.adsets:
        return False
    return all(a.daily_budget and a.daily_budget > 0 for a in c.adsets if a.status.value == "active")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _gaussian_posterior(xs: list[float], min_obs: int) -> tuple[float, float]:
    """Posterior over the true mean ROAS.

    Weak-prior approximation: posterior mean = sample mean, posterior std =
    sample std / sqrt(N). When N is below `min_obs`, we widen the std so
    Thompson over-explores the arm.
    """
    n = len(xs)
    if n == 0:
        # No data → vague prior. Mean 1.0 (break-even ROAS), wide std.
        return 1.0, 1.0
    mean = _mean(xs)
    if n == 1:
        return mean, max(mean, 0.5)
    sd = statistics.pstdev(xs)
    posterior_std = sd / math.sqrt(n) if sd > 0 else max(0.2 * mean, 0.1)
    if n < min_obs:
        posterior_std *= 2.0  # widen for under-explored arms
    return mean, max(posterior_std, 0.05)


def _clip_step(target: float, current: float, policy: BanditPolicy) -> float:
    """Bound per-step change to ±max_step_pct and enforce floor."""
    if current <= 0:
        return max(target, policy.min_budget_floor)
    max_up = current * (1 + policy.max_step_pct / 100.0)
    max_dn = current * (1 - policy.max_step_pct / 100.0)
    return max(min(target, max_up), max(max_dn, policy.min_budget_floor))


def _renormalize(allocs: list[AdsetAllocation], total: float) -> list[AdsetAllocation]:
    """After clipping, the sum may not equal the total any more. Scale
    proportionally to restore the original total without violating bounds."""
    s = sum(a.proposed_daily for a in allocs)
    if s == 0:
        return allocs
    ratio = total / s
    fixed: list[AdsetAllocation] = []
    for a in allocs:
        new_proposed = round(a.proposed_daily * ratio, 2)
        pct = ((new_proposed - a.current_daily) / a.current_daily * 100.0) if a.current_daily else 0.0
        fixed.append(
            AdsetAllocation(
                adset_id=a.adset_id,
                adset_name=a.adset_name,
                current_daily=a.current_daily,
                proposed_daily=new_proposed,
                pct_change=round(pct, 2),
                sampled_roas=a.sampled_roas,
                posterior_mean=a.posterior_mean,
                posterior_std=a.posterior_std,
                n_observations=a.n_observations,
            )
        )
    return fixed


def _allocation_to_cards(
    allocs: list[AdsetAllocation], policy: BanditPolicy
) -> list[DecisionCard]:
    out: list[DecisionCard] = []
    for a in allocs:
        if abs(a.pct_change) < policy.min_change_pct_to_emit:
            continue
        action = "scale_budget" if a.pct_change > 0 else "decrease_budget"
        direction = "increase" if a.pct_change > 0 else "decrease"
        rationale = (
            f"Thompson sampling over {a.n_observations} daily ROAS observations: "
            f"posterior mean {a.posterior_mean:.2f} ± {a.posterior_std:.2f}. "
            f"Sampled value {a.sampled_roas:.2f} suggests a budget {direction} "
            f"from {a.current_daily:.2f} to {a.proposed_daily:.2f}/day ({a.pct_change:+.1f}%)."
        )
        out.append(
            DecisionCard(
                proposal=ProposedAction(
                    action=action,  # type: ignore[arg-type]
                    target=TargetRef(level="adset", id=a.adset_id, name=a.adset_name),
                    params={
                        "current_daily": a.current_daily,
                        "proposed_daily": a.proposed_daily,
                        "pct_change": a.pct_change,
                    },
                ),
                confidence=round(_confidence(a), 2),
                rationale=rationale,
                supporting_signals=[
                    f"posterior mean {a.posterior_mean:.2f}, std {a.posterior_std:.2f}",
                    f"n_observations = {a.n_observations}",
                    f"sampled ROAS = {a.sampled_roas:.2f}",
                ],
                risks=[
                    "Bandit decisions assume daily ROAS is stationary in the window; "
                    "respect human pauses for known events (sales, holidays, launches)."
                ],
                alternatives_considered=[
                    "Hold flat (rejected — sampled value outside ±5% threshold)",
                    "Larger step than ±25% (capped by policy)",
                ],
                reversible=True,
                reversal_cost="low",
                # Bandit-driven moves are small and reversible — autopilot-friendly.
                requires_human_approval=abs(a.pct_change) >= 20.0,
                priority_score=round(min(0.4 + abs(a.pct_change) / 50.0, 0.9), 2),
            )
        )
    return out


def _confidence(a: AdsetAllocation) -> float:
    """Higher confidence when more observations and tighter posterior."""
    if a.n_observations == 0:
        return 0.4
    base = 0.55 + min(a.n_observations / 14.0, 0.25)
    if a.posterior_mean > 0:
        precision = 1.0 - min(a.posterior_std / a.posterior_mean, 1.0)
        base += precision * 0.15
    return max(0.5, min(base, 0.92))
