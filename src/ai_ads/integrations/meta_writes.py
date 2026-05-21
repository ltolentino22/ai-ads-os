"""Meta Ads write actions — the only place we mutate state on Meta.

Design rules (non-negotiable):

1. Only the safest, reversible actions live here today:
     - pause / unpause
     - update_budget (campaign or adset daily budget)
   Duplicate / launch / creative swap come later with bigger guard-rails.

2. Every action takes a `dry_run` flag. The CLI defaults to dry_run=True
   for any new mode the user hasn't earned yet.

3. Every action is idempotent at the platform call layer — Meta's API
   itself rejects no-op transitions, and our Executor dedupes upstream
   via (decision_id, idempotency_key).

4. Budget values are in account currency *whole units* (e.g. dollars).
   Meta wants minor units (cents). Conversion happens here, exactly once.

5. We fetch the *current* value first, so the returned dict captures
   the actual before/after — needed by the attribution worker.
"""

from __future__ import annotations

from typing import Any

import structlog
from facebook_business.adobjects.adaccount import AdAccount
from facebook_business.adobjects.adset import AdSet as FbAdSet
from facebook_business.adobjects.campaign import Campaign as FbCampaign
from tenacity import retry, stop_after_attempt, wait_exponential

from ..core.models import AdCreativePayload

log = structlog.get_logger(__name__)


# The Meta classes we know how to mutate. The Executor will refuse to
# touch anything outside this set.
_BUDGET_LEVELS = {"campaign", "adset"}
_STATUS_LEVELS = {"campaign", "adset", "ad"}


class MetaWriteError(RuntimeError):
    """Raised when a Meta write call fails after retries."""


class MetaWrites:
    """Stateless wrapper. FacebookAdsApi must already be initialized
    (the read client does this in its __init__)."""

    # ─── status: pause / unpause ─────────────────────────────────

    def pause(
        self, level: str, entity_id: str, dry_run: bool = False
    ) -> dict[str, Any]:
        return self._set_status(level, entity_id, "PAUSED", dry_run)

    def unpause(
        self, level: str, entity_id: str, dry_run: bool = False
    ) -> dict[str, Any]:
        return self._set_status(level, entity_id, "ACTIVE", dry_run)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _set_status(
        self, level: str, entity_id: str, status: str, dry_run: bool
    ) -> dict[str, Any]:
        if level not in _STATUS_LEVELS:
            raise MetaWriteError(f"Cannot set status on level={level}")

        entity = _resolve(level, entity_id)
        before = entity.api_get(fields=["status"])
        before_status = before.get("status")

        if before_status == status:
            log.info("meta.write.status.noop", level=level, id=entity_id, status=status)
            return {"changed": False, "before": before_status, "after": status}

        if dry_run:
            log.info(
                "meta.write.status.dryrun",
                level=level,
                id=entity_id,
                from_=before_status,
                to=status,
            )
            return {"changed": False, "dry_run": True, "before": before_status, "after": status}

        try:
            entity.api_update(params={"status": status})
        except Exception as e:
            raise MetaWriteError(f"set_status({level}, {entity_id}, {status}) failed: {e}") from e

        log.info("meta.write.status.ok", level=level, id=entity_id, status=status)
        return {"changed": True, "before": before_status, "after": status}

    # ─── budget ──────────────────────────────────────────────────

    def update_daily_budget(
        self,
        level: str,
        entity_id: str,
        new_daily_units: float,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if level not in _BUDGET_LEVELS:
            raise MetaWriteError(f"Cannot set daily_budget on level={level}")
        if new_daily_units <= 0:
            raise MetaWriteError("new_daily_units must be > 0")

        entity = _resolve(level, entity_id)
        before = entity.api_get(fields=["daily_budget", "lifetime_budget"])
        before_daily_minor = before.get("daily_budget")
        before_daily_units = (
            float(before_daily_minor) / 100.0 if before_daily_minor is not None else None
        )
        before_lifetime = before.get("lifetime_budget")

        if before_lifetime:
            raise MetaWriteError(
                f"{level} {entity_id} uses lifetime_budget; daily updates unsupported here"
            )

        if before_daily_units is not None and abs(before_daily_units - new_daily_units) < 0.01:
            return {
                "changed": False,
                "before_daily_units": before_daily_units,
                "after_daily_units": new_daily_units,
            }

        new_minor = round(new_daily_units * 100)
        if dry_run:
            log.info(
                "meta.write.budget.dryrun",
                level=level,
                id=entity_id,
                from_=before_daily_units,
                to=new_daily_units,
            )
            return {
                "changed": False,
                "dry_run": True,
                "before_daily_units": before_daily_units,
                "after_daily_units": new_daily_units,
            }

        try:
            entity.api_update(params={"daily_budget": new_minor})
        except Exception as e:
            raise MetaWriteError(
                f"update_daily_budget({level}, {entity_id}, {new_daily_units}) failed: {e}"
            ) from e

        log.info(
            "meta.write.budget.ok",
            level=level,
            id=entity_id,
            from_=before_daily_units,
            to=new_daily_units,
        )
        return {
            "changed": True,
            "before_daily_units": before_daily_units,
            "after_daily_units": new_daily_units,
        }

    # ─── launch: create creative + ad (always PAUSED) ────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def create_link_ad_creative(
        self, ad_account_id: str, payload: AdCreativePayload, dry_run: bool = False
    ) -> dict[str, Any]:
        """Create an Ad Creative for a link ad. Returns {creative_id, dry_run}.

        Link ads don't need an uploaded image_hash — Meta uses the URL's
        OG metadata. Image ads (format=image_ad) require image_hash and
        are not supported in this sprint.
        """
        if payload.format != "link_ad":
            raise MetaWriteError(
                f"create_link_ad_creative only supports format='link_ad', got {payload.format!r}"
            )
        if not payload.page_id:
            raise MetaWriteError("page_id required to create an ad creative")

        params: dict[str, Any] = {
            "name": payload.name,
            "object_story_spec": {
                "page_id": payload.page_id,
                "link_data": {
                    "link": payload.link_url,
                    "message": payload.primary_text,
                    "name": payload.headline or "",
                    "description": payload.description or "",
                    "call_to_action": {
                        "type": payload.cta or "LEARN_MORE",
                        "value": {"link": payload.link_url},
                    },
                },
            },
        }
        if payload.instagram_actor_id:
            params["object_story_spec"]["instagram_actor_id"] = payload.instagram_actor_id

        if dry_run:
            log.info("meta.write.creative.dryrun", name=payload.name)
            return {"creative_id": None, "dry_run": True, "params": params}

        account = AdAccount(ad_account_id)
        try:
            created = account.create_ad_creative(params=params)
        except Exception as e:
            raise MetaWriteError(f"create_link_ad_creative failed: {e}") from e
        cid = created.get("id") if hasattr(created, "get") else None
        log.info("meta.write.creative.ok", creative_id=cid)
        return {"creative_id": cid, "dry_run": False}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def create_paused_ad(
        self,
        ad_account_id: str,
        adset_id: str,
        ad_name: str,
        creative_id: str,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Create an Ad in PAUSED state. Always PAUSED — sprint five
        never launches anything live without explicit human action."""
        params: dict[str, Any] = {
            "name": ad_name,
            "adset_id": adset_id,
            "creative": {"creative_id": creative_id},
            "status": "PAUSED",
        }
        if dry_run:
            log.info("meta.write.ad.dryrun", name=ad_name, adset=adset_id)
            return {"ad_id": None, "dry_run": True, "params": params}
        account = AdAccount(ad_account_id)
        try:
            created = account.create_ad(params=params)
        except Exception as e:
            raise MetaWriteError(f"create_paused_ad failed: {e}") from e
        ad_id = created.get("id") if hasattr(created, "get") else None
        log.info("meta.write.ad.ok", ad_id=ad_id, adset=adset_id)
        return {"ad_id": ad_id, "dry_run": False}


# ─────────────────────────────────────────────────────────────────────


def _resolve(level: str, entity_id: str) -> Any:
    if level == "campaign":
        return FbCampaign(entity_id)
    if level == "adset":
        return FbAdSet(entity_id)
    if level == "ad":
        from facebook_business.adobjects.ad import Ad as FbAd
        return FbAd(entity_id)
    raise MetaWriteError(f"unknown level: {level}")
