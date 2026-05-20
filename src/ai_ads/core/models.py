"""Pydantic models — the shared vocabulary of the system.

These types are the contract between integrations (Meta, TikTok), agents,
memory, and the CLI. Everything serializable, versioned via Pydantic.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────────────
# Ad-platform domain
# ─────────────────────────────────────────────────────────────────────


class Platform(StrEnum):
    META = "meta"
    TIKTOK = "tiktok"


class Objective(StrEnum):
    CONVERSIONS = "conversions"
    SALES = "sales"
    LEADS = "leads"
    TRAFFIC = "traffic"
    AWARENESS = "awareness"
    ENGAGEMENT = "engagement"
    UNKNOWN = "unknown"


class EntityStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    DELETED = "deleted"
    ARCHIVED = "archived"
    UNKNOWN = "unknown"


class Insights(BaseModel):
    """Normalized performance metrics for a date window.

    All currency values are in the account currency. Empty fields mean
    the platform did not report the metric (vs zero, which is reported).
    """

    window_days: int
    spend: float = 0.0
    impressions: int = 0
    clicks: int = 0
    reach: int = 0
    frequency: float = 0.0
    purchases: int = 0
    revenue: float = 0.0
    leads: int = 0
    video_views_3s: int = 0
    video_p25_views: int = 0
    video_p50_views: int = 0
    video_p75_views: int = 0
    video_p100_views: int = 0

    # Derived (filled by scoring layer)
    ctr: float | None = None
    cpm: float | None = None
    cpc: float | None = None
    cpa: float | None = None
    roas: float | None = None
    hook_rate: float | None = None  # 3s views / impressions
    hold_rate: float | None = None  # p75 / 3s views


class Ad(BaseModel):
    id: str
    name: str
    status: EntityStatus
    creative_id: str | None = None
    creative_thumbnail_url: str | None = None
    insights_7d: Insights | None = None
    insights_30d: Insights | None = None


class AdSet(BaseModel):
    id: str
    name: str
    status: EntityStatus
    daily_budget: float | None = None
    lifetime_budget: float | None = None
    optimization_goal: str | None = None
    bid_strategy: str | None = None
    targeting_summary: str | None = None
    ads: list[Ad] = Field(default_factory=list)
    insights_7d: Insights | None = None
    insights_30d: Insights | None = None


class Campaign(BaseModel):
    id: str
    name: str
    status: EntityStatus
    objective: Objective = Objective.UNKNOWN
    daily_budget: float | None = None
    lifetime_budget: float | None = None
    buying_type: str | None = None
    bid_strategy: str | None = None
    adsets: list[AdSet] = Field(default_factory=list)
    insights_7d: Insights | None = None
    insights_30d: Insights | None = None


class AccountState(BaseModel):
    """Single snapshot of an ad account — the input to every agent."""

    platform: Platform
    account_id: str
    account_name: str | None = None
    currency: str = "USD"
    timezone: str | None = None
    captured_at: datetime
    total_spend_7d: float = 0.0
    total_revenue_7d: float = 0.0
    health_score: float | None = None  # 0..100, computed in scoring layer
    campaigns: list[Campaign] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────
# Agent decision vocabulary
# ─────────────────────────────────────────────────────────────────────


ActionType = Literal[
    "scale_budget",
    "decrease_budget",
    "pause",
    "unpause",
    "duplicate_to_lookalike",
    "swap_creative",
    "kill",
    "launch_new_test",
    "no_action",
    "investigate",
]


class TargetRef(BaseModel):
    level: Literal["account", "campaign", "adset", "ad"]
    id: str
    name: str | None = None


class ProposedAction(BaseModel):
    action: ActionType
    target: TargetRef
    params: dict[str, str | int | float | bool] = Field(default_factory=dict)


class DecisionCard(BaseModel):
    """One ranked recommendation from a strategist agent.

    Designed to be human-legible. Every field maps to a section of the
    decision card UI we will eventually render.
    """

    proposal: ProposedAction
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    supporting_signals: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    alternatives_considered: list[str] = Field(default_factory=list)
    reversible: bool = True
    reversal_cost: Literal["low", "medium", "high"] = "low"
    requires_human_approval: bool = True
    priority_score: float = Field(ge=0.0, le=1.0, default=0.5)


class StrategistReport(BaseModel):
    """Aggregate output of one Strategist run."""

    generated_at: datetime
    account_id: str
    model: str
    summary: str
    decisions: list[DecisionCard]
    raw_model_output: str | None = None  # for debugging / replay
