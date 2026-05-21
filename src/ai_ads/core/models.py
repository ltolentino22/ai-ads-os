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


# ─────────────────────────────────────────────────────────────────────
# Execution pipeline (Risk Officer → Executor → Outcome)
# ─────────────────────────────────────────────────────────────────────


RiskVerdict = Literal["approve", "veto", "escalate"]


class RiskReview(BaseModel):
    """Risk Officer's verdict on a proposed DecisionCard."""

    decision_id: str
    reviewed_at: datetime
    verdict: RiskVerdict
    reason: str
    triggered_rules: list[str] = Field(default_factory=list)
    reviewer: Literal["rules", "llm", "rules+llm"] = "rules"
    model: str | None = None  # set when LLM was involved


ExecutionStatus = Literal[
    "pending_approval",
    "approved",
    "rejected",
    "vetoed",
    "executing",
    "succeeded",
    "failed",
    "rolled_back",
    "skipped",
]


class ActionExecution(BaseModel):
    """One attempted execution of a DecisionCard.

    Idempotency: (decision_id, idempotency_key) is unique. Re-running
    the executor with the same decision is a no-op once status is terminal.
    """

    id: str
    decision_id: str
    created_at: datetime
    status: ExecutionStatus
    idempotency_key: str
    mode: Literal["read_only", "suggest", "autopilot"]
    pre_state_summary: dict[str, float | int | str | None] = Field(default_factory=dict)
    post_state_summary: dict[str, float | int | str | None] | None = None
    platform_response: dict[str, str | int | float | bool | None] | None = None
    error: str | None = None
    completed_at: datetime | None = None


class Outcome(BaseModel):
    """Measured impact of an ActionExecution after a wait horizon.

    Reward shape is multi-factor: ROAS delta is the headline, but spend
    velocity and frequency drift also count so the agent doesn't learn
    to chase short-term ROAS at the cost of audience burn.
    """

    id: str
    execution_id: str
    measured_at: datetime
    horizon_hours: int
    pre_metrics: dict[str, float | None] = Field(default_factory=dict)
    post_metrics: dict[str, float | None] = Field(default_factory=dict)
    deltas: dict[str, float | None] = Field(default_factory=dict)
    reward: float | None = None  # composite, [-1, +1] roughly
    notes: str | None = None


# ─────────────────────────────────────────────────────────────────────
# Creative vocabulary (Creative Lead Agent)
# ─────────────────────────────────────────────────────────────────────


class BrandProfile(BaseModel):
    """Persistent brand memory — what the Creative Lead reads before generating."""

    account_id: str
    brand_name: str
    product_name: str
    product_description: str = ""
    product_url: str | None = None
    target_audience: str = ""
    value_proposition: str = ""
    price_point: str | None = None
    voice_tone: str = ""  # e.g. "direct, no-fluff, founder-led, slightly irreverent"
    do_say: list[str] = Field(default_factory=list)
    never_say: list[str] = Field(default_factory=list)
    winning_themes: list[str] = Field(default_factory=list)  # what's worked historically
    updated_at: datetime


BriefKind = Literal["hook", "copy", "angle", "ugc"]


class Hook(BaseModel):
    """First 1-3 seconds of an ad — text or spoken opener."""

    text: str
    pattern: str  # e.g. "callout-question", "founder-confession", "before-after"
    target_audience_hint: str | None = None


class Copy(BaseModel):
    """Meta primary text. Keep punchy — most readers skim."""

    primary_text: str  # main body, ~90-125 chars sweet spot
    headline: str | None = None
    description: str | None = None
    cta: str | None = None


class Angle(BaseModel):
    """Full strategic concept: problem → agitation → solution → CTA.

    An angle is a *theme* that may spawn dozens of hooks/copies/UGCs.
    """

    name: str  # short slug, e.g. "founder-story-quality"
    one_liner: str
    target_audience: str
    problem: str
    agitation: str
    solution: str
    proof_points: list[str] = Field(default_factory=list)
    cta: str
    suggested_formats: list[str] = Field(default_factory=list)  # e.g. "UGC", "static carousel"


class UGCScene(BaseModel):
    start_seconds: float
    end_seconds: float
    on_camera: str  # what the presenter says
    on_screen_text: str | None = None
    visual_notes: str  # B-roll / camera direction
    audio_notes: str | None = None  # sfx, music cue


class UGCScript(BaseModel):
    """Timed UGC script with on-camera dialogue and B-roll cues.

    Designed to hand to a creator or shoot in-house.
    """

    name: str
    angle_name: str | None = None
    duration_seconds: int  # target length, e.g. 30 / 45 / 60
    scenes: list[UGCScene]
    captions_style: str = "Bold sans, ~28-32pt, center-bottom, animated word reveal"


class CreativeBrief(BaseModel):
    """Wrapper around one piece of generated creative output.

    `ad_copy` is named to avoid shadowing BaseModel.copy.
    """

    id: str
    account_id: str
    generated_at: datetime
    kind: BriefKind
    model: str
    seed_prompt: str  # what the operator asked for
    hook: Hook | None = None
    ad_copy: Copy | None = None
    angle: Angle | None = None
    ugc_script: UGCScript | None = None
    parent_brief_id: str | None = None  # if generated as a riff on another brief
    raw_model_output: str | None = None


# ─────────────────────────────────────────────────────────────────────
# Launch pipeline (Launch Agent)
# ─────────────────────────────────────────────────────────────────────


LaunchStatus = Literal[
    "draft",          # planned, not yet sent to Meta
    "executing",      # Meta calls in flight
    "drafted",        # ad created on Meta in PAUSED state
    "failed",         # Meta rejected, see error
    "shot_package",   # UGC handoff only; no Meta ad created
]


class AdCreativePayload(BaseModel):
    """Exact shape of a Meta ad creative we intend to create.

    Two creative formats supported in sprint five:

      1. link_ad   — uses an external URL; Meta pulls the OG image and
                     headline if no image_hash is supplied. Simplest.
      2. image_ad  — requires image_hash from a prior upload to the
                     ad account image library.

    Both share the same primary_text / headline / description / CTA
    surface; only the visual source differs.
    """

    format: Literal["link_ad", "image_ad"] = "link_ad"
    name: str  # internal creative name, not shown to users
    primary_text: str
    headline: str | None = None
    description: str | None = None
    cta: str | None = None  # Meta CTA enum, e.g. SHOP_NOW
    link_url: str  # destination URL (DTC product page, landing page, etc.)
    image_hash: str | None = None  # required if format=image_ad
    page_id: str | None = None  # Facebook Page identity for the ad
    instagram_actor_id: str | None = None  # optional IG identity


class LaunchPlan(BaseModel):
    """The full plan before any Meta mutation.

    The plan is the *intent*; once executed, Meta returns
    `meta_creative_id` and `meta_ad_id` and the status moves to drafted.
    """

    id: str
    account_id: str
    generated_at: datetime
    status: LaunchStatus = "draft"
    # Source briefs (provenance)
    angle_brief_id: str | None = None
    copy_brief_id: str | None = None
    ugc_brief_id: str | None = None
    # Target
    target_adset_id: str | None = None  # not required for shot_package
    target_adset_name: str | None = None
    # Plan content
    creative: AdCreativePayload | None = None
    ad_name: str | None = None
    # UGC shot package (filled when status=shot_package)
    shot_package_markdown: str | None = None
    # Execution result
    meta_creative_id: str | None = None
    meta_ad_id: str | None = None
    executed_at: datetime | None = None
    error: str | None = None
