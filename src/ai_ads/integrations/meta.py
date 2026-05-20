"""Meta Ads integration — read-only snapshot of an ad account.

Uses the official facebook_business SDK. Only the API surface we need.

Scope of this module:
- Authenticate with a long-lived system user token.
- Walk: account → campaigns → adsets → ads.
- Pull insights at every level for 7d and 30d windows.
- Map raw API objects into our normalized AccountState.

Write actions (pause/scale/launch) live in a separate module so we can
keep this one safely callable in read_only mode.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import structlog
from facebook_business.adobjects.ad import Ad as FbAd
from facebook_business.adobjects.adaccount import AdAccount
from facebook_business.adobjects.adset import AdSet as FbAdSet
from facebook_business.adobjects.campaign import Campaign as FbCampaign
from facebook_business.api import FacebookAdsApi
from tenacity import retry, stop_after_attempt, wait_exponential

from ..core.models import (
    AccountState,
    Ad,
    AdSet,
    Campaign,
    EntityStatus,
    Insights,
    Objective,
    Platform,
)

log = structlog.get_logger(__name__)


# Fields we ask Meta for at each level. Keep tight — every field
# is a row in the response and counts toward rate limits.
_CAMPAIGN_FIELDS = [
    "id",
    "name",
    "status",
    "objective",
    "daily_budget",
    "lifetime_budget",
    "buying_type",
    "bid_strategy",
]
_ADSET_FIELDS = [
    "id",
    "name",
    "status",
    "daily_budget",
    "lifetime_budget",
    "optimization_goal",
    "bid_strategy",
    "targeting",
]
_AD_FIELDS = [
    "id",
    "name",
    "status",
    "creative",
]
_INSIGHTS_FIELDS = [
    "spend",
    "impressions",
    "clicks",
    "reach",
    "frequency",
    "actions",
    "action_values",
    "video_p25_watched_actions",
    "video_p50_watched_actions",
    "video_p75_watched_actions",
    "video_p100_watched_actions",
    "video_3_sec_watched_actions",
]

_OBJECTIVE_MAP = {
    "OUTCOME_SALES": Objective.SALES,
    "OUTCOME_LEADS": Objective.LEADS,
    "OUTCOME_TRAFFIC": Objective.TRAFFIC,
    "OUTCOME_AWARENESS": Objective.AWARENESS,
    "OUTCOME_ENGAGEMENT": Objective.ENGAGEMENT,
    "CONVERSIONS": Objective.CONVERSIONS,
}


class MetaClient:
    """Thin wrapper over facebook_business with our normalization on top."""

    def __init__(
        self,
        access_token: str,
        ad_account_id: str,
        app_id: str | None = None,
        app_secret: str | None = None,
    ) -> None:
        if not ad_account_id.startswith("act_"):
            raise ValueError("META_AD_ACCOUNT_ID must start with 'act_'")
        FacebookAdsApi.init(
            access_token=access_token,
            app_id=app_id,
            app_secret=app_secret,
            api_version="v21.0",
        )
        self.ad_account_id = ad_account_id
        self.account = AdAccount(ad_account_id)

    # ─── public ──────────────────────────────────────────────────

    def snapshot(self, max_campaigns: int = 50) -> AccountState:
        """Pull a full normalized snapshot of the account.

        max_campaigns guards against accidentally hammering huge accounts
        on the first run. Override per call in the CLI.
        """
        log.info("meta.snapshot.start", account=self.ad_account_id, max_campaigns=max_campaigns)
        meta_info = self._account_info()

        campaigns: list[Campaign] = []
        for fb_c in self._list_campaigns(limit=max_campaigns):
            campaigns.append(self._build_campaign(fb_c))

        ins_7d = self._account_insights(window=7)
        # 30d window is fetched per-campaign; account-level rollup not needed yet.

        state = AccountState(
            platform=Platform.META,
            account_id=self.ad_account_id,
            account_name=meta_info.get("name"),
            currency=meta_info.get("currency", "USD"),
            timezone=meta_info.get("timezone_name"),
            captured_at=datetime.now(UTC),
            total_spend_7d=ins_7d.spend if ins_7d else 0.0,
            total_revenue_7d=ins_7d.revenue if ins_7d else 0.0,
            campaigns=campaigns,
        )
        log.info("meta.snapshot.done", campaigns=len(campaigns))
        return state

    # ─── account / campaign / adset / ad walkers ─────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _account_info(self) -> dict[str, Any]:
        acc = self.account.api_get(fields=["name", "currency", "timezone_name"])
        return dict(acc)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _list_campaigns(self, limit: int) -> list[FbCampaign]:
        cursor = self.account.get_campaigns(fields=_CAMPAIGN_FIELDS, params={"limit": limit})
        return list(cursor)

    def _build_campaign(self, fb_c: FbCampaign) -> Campaign:
        cid = fb_c["id"]
        objective_raw = fb_c.get("objective")
        c = Campaign(
            id=cid,
            name=fb_c.get("name", "(unnamed)"),
            status=_to_status(fb_c.get("status")),
            objective=_OBJECTIVE_MAP.get(objective_raw, Objective.UNKNOWN),
            daily_budget=_micros(fb_c.get("daily_budget")),
            lifetime_budget=_micros(fb_c.get("lifetime_budget")),
            buying_type=fb_c.get("buying_type"),
            bid_strategy=fb_c.get("bid_strategy"),
            insights_7d=self._entity_insights(fb_c, window=7),
            insights_30d=self._entity_insights(fb_c, window=30),
        )
        for fb_as in self._list_adsets(cid):
            c.adsets.append(self._build_adset(fb_as))
        return c

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _list_adsets(self, campaign_id: str) -> list[FbAdSet]:
        cursor = FbCampaign(campaign_id).get_ad_sets(fields=_ADSET_FIELDS, params={"limit": 50})
        return list(cursor)

    def _build_adset(self, fb_as: FbAdSet) -> AdSet:
        asid = fb_as["id"]
        a = AdSet(
            id=asid,
            name=fb_as.get("name", "(unnamed)"),
            status=_to_status(fb_as.get("status")),
            daily_budget=_micros(fb_as.get("daily_budget")),
            lifetime_budget=_micros(fb_as.get("lifetime_budget")),
            optimization_goal=fb_as.get("optimization_goal"),
            bid_strategy=fb_as.get("bid_strategy"),
            targeting_summary=_summarize_targeting(fb_as.get("targeting")),
            insights_7d=self._entity_insights(fb_as, window=7),
            insights_30d=self._entity_insights(fb_as, window=30),
        )
        for fb_ad in self._list_ads(asid):
            a.ads.append(self._build_ad(fb_ad))
        return a

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _list_ads(self, adset_id: str) -> list[FbAd]:
        cursor = FbAdSet(adset_id).get_ads(fields=_AD_FIELDS, params={"limit": 50})
        return list(cursor)

    def _build_ad(self, fb_ad: FbAd) -> Ad:
        creative = fb_ad.get("creative") or {}
        return Ad(
            id=fb_ad["id"],
            name=fb_ad.get("name", "(unnamed)"),
            status=_to_status(fb_ad.get("status")),
            creative_id=creative.get("id") if isinstance(creative, dict) else None,
            insights_7d=self._entity_insights(fb_ad, window=7),
            insights_30d=self._entity_insights(fb_ad, window=30),
        )

    # ─── insights helpers ────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _entity_insights(self, entity: Any, window: int) -> Insights | None:
        try:
            rows = entity.get_insights(
                fields=_INSIGHTS_FIELDS,
                params={"date_preset": _date_preset(window)},
            )
        except Exception as e:  # API surfaces many error shapes
            log.warning("meta.insights.fail", entity=entity.get("id"), window=window, err=str(e))
            return None
        rows = list(rows)
        if not rows:
            return Insights(window_days=window)
        return _row_to_insights(dict(rows[0]), window)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _account_insights(self, window: int) -> Insights | None:
        try:
            rows = self.account.get_insights(
                fields=_INSIGHTS_FIELDS,
                params={"date_preset": _date_preset(window)},
            )
        except Exception as e:
            log.warning("meta.account_insights.fail", window=window, err=str(e))
            return None
        rows = list(rows)
        if not rows:
            return Insights(window_days=window)
        return _row_to_insights(dict(rows[0]), window)

    # ─── daily insights (for the Bandit allocator) ───────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def daily_insights(
        self, level: str, entity_id: str, days: int = 14
    ) -> list[tuple[str, Insights]]:
        """Per-day insights for one entity over the last `days` days.

        Returns a list of (date_iso, Insights) sorted newest first.
        Empty list on error or no spend in the window.
        """
        entity = _resolve_entity(level, entity_id)
        try:
            rows = entity.get_insights(
                fields=_INSIGHTS_FIELDS,
                params={"date_preset": _date_preset_days(days), "time_increment": 1},
            )
        except Exception as e:
            log.warning(
                "meta.daily_insights.fail",
                level=level,
                id=entity_id,
                days=days,
                err=str(e),
            )
            return []
        out: list[tuple[str, Insights]] = []
        for r in rows:
            d = dict(r)
            date_iso = d.get("date_start", "")
            out.append((date_iso, _row_to_insights(d, window=1)))
        out.sort(key=lambda t: t[0], reverse=True)
        return out


# ─────────────────────────────────────────────────────────────────────
# helpers (module-level, pure)
# ─────────────────────────────────────────────────────────────────────


def _to_status(raw: Any) -> EntityStatus:
    if not raw:
        return EntityStatus.UNKNOWN
    s = str(raw).upper()
    if s == "ACTIVE":
        return EntityStatus.ACTIVE
    if s == "PAUSED":
        return EntityStatus.PAUSED
    if s in {"DELETED", "ARCHIVED"}:
        return EntityStatus(s.lower())
    return EntityStatus.UNKNOWN


def _micros(v: Any) -> float | None:
    """Meta returns budgets in account-currency minor units (cents)."""
    if v is None:
        return None
    try:
        return float(v) / 100.0
    except (TypeError, ValueError):
        return None


def _date_preset(window: int) -> str:
    return {7: "last_7d", 30: "last_30d"}.get(window, "last_7d")


def _date_preset_days(days: int) -> str:
    """Map a desired day window to the nearest Meta date_preset.

    Meta's daily preset surface is coarse — we pick the smallest preset
    that covers at least `days` days, then trim client-side.
    """
    if days <= 7:
        return "last_7d"
    if days <= 14:
        return "last_14d"
    if days <= 30:
        return "last_30d"
    return "last_90d"


def _resolve_entity(level: str, entity_id: str) -> Any:
    """Build a facebook_business entity object for daily-insights calls."""
    if level == "campaign":
        return FbCampaign(entity_id)
    if level == "adset":
        return FbAdSet(entity_id)
    if level == "ad":
        return FbAd(entity_id)
    raise ValueError(f"daily_insights: unsupported level {level!r}")


def _summarize_targeting(t: Any) -> str | None:
    if not t:
        return None
    if not isinstance(t, dict):
        return None
    parts: list[str] = []
    if "age_min" in t or "age_max" in t:
        parts.append(f"age {t.get('age_min', '?')}-{t.get('age_max', '?')}")
    if "genders" in t:
        parts.append(f"genders {t['genders']}")
    if "geo_locations" in t:
        countries = t["geo_locations"].get("countries") if isinstance(t["geo_locations"], dict) else None
        if countries:
            parts.append(f"geo {','.join(countries)}")
    if "custom_audiences" in t:
        parts.append(f"{len(t['custom_audiences'])} custom audiences")
    if "interests" in t:
        parts.append(f"{len(t['interests'])} interests")
    return " | ".join(parts) if parts else None


def _action_count(actions: Any, action_type: str) -> int:
    if not actions:
        return 0
    for a in actions:
        if a.get("action_type") == action_type:
            try:
                return int(float(a.get("value", 0)))
            except (TypeError, ValueError):
                return 0
    return 0


def _action_value(values: Any, action_type: str) -> float:
    if not values:
        return 0.0
    for a in values:
        if a.get("action_type") == action_type:
            try:
                return float(a.get("value", 0))
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def _row_to_insights(row: dict[str, Any], window: int) -> Insights:
    actions = row.get("actions") or []
    action_values = row.get("action_values") or []

    purchases = _action_count(actions, "purchase") or _action_count(
        actions, "offsite_conversion.fb_pixel_purchase"
    )
    leads = _action_count(actions, "lead") or _action_count(
        actions, "offsite_conversion.fb_pixel_lead"
    )
    revenue = _action_value(action_values, "purchase") or _action_value(
        action_values, "offsite_conversion.fb_pixel_purchase"
    )

    return Insights(
        window_days=window,
        spend=float(row.get("spend", 0) or 0),
        impressions=int(float(row.get("impressions", 0) or 0)),
        clicks=int(float(row.get("clicks", 0) or 0)),
        reach=int(float(row.get("reach", 0) or 0)),
        frequency=float(row.get("frequency", 0) or 0),
        purchases=purchases,
        revenue=revenue,
        leads=leads,
        video_views_3s=_action_count(row.get("video_3_sec_watched_actions"), "video_view"),
        video_p25_views=_action_count(row.get("video_p25_watched_actions"), "video_view"),
        video_p50_views=_action_count(row.get("video_p50_watched_actions"), "video_view"),
        video_p75_views=_action_count(row.get("video_p75_watched_actions"), "video_view"),
        video_p100_views=_action_count(row.get("video_p100_watched_actions"), "video_view"),
    )
