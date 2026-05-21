"""Launch Agent — turn approved creative briefs into Meta ad drafts.

Two operating modes:

  1. plan_from_angle(angle_brief_id, ...) → LaunchPlan
     Synthesizes an AdCreativePayload from an Angle (and optionally a Copy
     brief). Lands in status="draft". Nothing is mutated on Meta yet —
     the operator reviews, then calls execute().

  2. shot_package(ugc_brief_id) → LaunchPlan (status="shot_package")
     UGC scripts can't be auto-shot. We produce a creator-ready handoff
     in markdown: shot list, on-camera lines, B-roll, captions, length.
     No Meta call — the human or UGC vendor takes it from here.

Execution is deliberately separated from planning so dry-runs are free.
The executor (called from CLI) takes a LaunchPlan and calls MetaWrites.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from anthropic import Anthropic

from ..core.models import (
    AdCreativePayload,
    Angle,
    BrandProfile,
    Copy,
    CreativeBrief,
    LaunchPlan,
    UGCScript,
)

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────


_COPY_PICKER_SYSTEM = """You are picking the best Meta primary text for an
ad campaign given a strategic Angle. You receive:
- the Angle (problem, agitation, solution, proof points, CTA)
- a list of existing Copy options (may be empty)
- the brand profile

Pick ONE copy that best fits the angle, OR write a fresh one if the existing
ones don't match. Return ONLY this JSON, no prose:

{
  "primary_text": "<≤125 chars, punchy>",
  "headline": "<≤40 chars>",
  "description": "<≤30 chars or null>",
  "cta": "<one of: SHOP_NOW, LEARN_MORE, SIGN_UP, GET_OFFER, BOOK_NOW, ORDER_NOW>",
  "rationale": "<one short sentence on why this fits the angle>"
}"""


class LaunchAgent:
    def __init__(self, api_key: str, memory: Any) -> None:
        self.client = Anthropic(api_key=api_key)
        self.memory = memory

    # ─── plan from angle (+ optional copy) ───────────────────────

    def plan_from_angle(
        self,
        account_id: str,
        angle_brief_id: str,
        target_adset_id: str,
        target_adset_name: str | None,
        link_url: str,
        page_id: str | None = None,
        instagram_actor_id: str | None = None,
        copy_brief_id: str | None = None,
    ) -> LaunchPlan:
        angle_brief = self.memory.get_creative_brief(angle_brief_id)
        if not angle_brief or not angle_brief.angle:
            raise ValueError(f"angle brief {angle_brief_id!r} not found or not an angle")

        copy_brief: CreativeBrief | None = None
        if copy_brief_id:
            copy_brief = self.memory.get_creative_brief(copy_brief_id)
            if not copy_brief or not copy_brief.ad_copy:
                raise ValueError(
                    f"copy brief {copy_brief_id!r} not found or not a copy brief"
                )

        profile = self.memory.get_brand_profile(account_id)
        if profile is None:
            raise ValueError("brand profile required — run `ai-ads brand init` first")

        chosen_copy, used_copy_brief_id = self._pick_copy(
            profile, angle_brief.angle, copy_brief
        )

        ad_name = _ad_name(profile, angle_brief.angle, chosen_copy)
        creative = AdCreativePayload(
            format="link_ad",
            name=ad_name,
            primary_text=chosen_copy.primary_text,
            headline=chosen_copy.headline,
            description=chosen_copy.description,
            cta=chosen_copy.cta or "LEARN_MORE",
            link_url=link_url,
            page_id=page_id,
            instagram_actor_id=instagram_actor_id,
        )

        plan = LaunchPlan(
            id=str(uuid.uuid4()),
            account_id=account_id,
            generated_at=datetime.now(UTC),
            status="draft",
            angle_brief_id=angle_brief_id,
            copy_brief_id=used_copy_brief_id,
            target_adset_id=target_adset_id,
            target_adset_name=target_adset_name,
            creative=creative,
            ad_name=ad_name,
        )
        self.memory.save_launch_plan(plan)
        log.info(
            "launch.plan.draft",
            id=plan.id,
            angle=angle_brief_id,
            copy_source="existing" if used_copy_brief_id else "generated",
        )
        return plan

    def _pick_copy(
        self,
        profile: BrandProfile,
        angle: Angle,
        copy_brief: CreativeBrief | None,
    ) -> tuple[Copy, str | None]:
        """If an explicit copy_brief was provided, use it.

        Otherwise pull recent copy briefs and let the model pick or write
        one. We never silently use a misaligned existing copy.
        """
        if copy_brief and copy_brief.ad_copy:
            return copy_brief.ad_copy, copy_brief.id

        existing = [
            c.ad_copy.model_dump()
            for c in self.memory.recent_creative_briefs(profile.account_id, kind="copy", limit=10)
            if c.ad_copy
        ]
        payload = {
            "angle": angle.model_dump(),
            "existing_copy_options": existing,
            "brand": {
                "brand_name": profile.brand_name,
                "voice_tone": profile.voice_tone,
                "do_say": profile.do_say,
                "never_say": profile.never_say,
            },
        }
        try:
            resp = self.client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                system=_COPY_PICKER_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Pick or write the copy. Return ONLY the JSON object.\n\n"
                            f"```json\n{json.dumps(payload, indent=2, default=str)}\n```"
                        ),
                    }
                ],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
            data = _first_json(text) or {}
            chosen = Copy(
                primary_text=str(data.get("primary_text", "")).strip()[:125] or angle.one_liner,
                headline=_truncate(data.get("headline"), 40),
                description=_truncate(data.get("description"), 30),
                cta=str(data.get("cta", "LEARN_MORE")).upper(),
            )
            return chosen, None
        except Exception as e:
            log.warning("launch.pick_copy.fail", err=str(e))
            return _fallback_copy(angle), None

    # ─── shot package for UGC ────────────────────────────────────

    def shot_package(self, account_id: str, ugc_brief_id: str) -> LaunchPlan:
        brief = self.memory.get_creative_brief(ugc_brief_id)
        if not brief or not brief.ugc_script:
            raise ValueError(f"ugc brief {ugc_brief_id!r} not found or not a UGC script")
        profile = self.memory.get_brand_profile(account_id)
        if profile is None:
            raise ValueError("brand profile required")

        markdown = _render_shot_package(profile, brief.ugc_script)
        plan = LaunchPlan(
            id=str(uuid.uuid4()),
            account_id=account_id,
            generated_at=datetime.now(UTC),
            status="shot_package",
            ugc_brief_id=ugc_brief_id,
            shot_package_markdown=markdown,
        )
        self.memory.save_launch_plan(plan)
        log.info("launch.shot_package", id=plan.id, ugc=ugc_brief_id)
        return plan


# ─────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────


def _ad_name(profile: BrandProfile, angle: Angle, copy: Copy) -> str:
    base = f"{profile.brand_name[:20]}_{angle.name}_{copy.cta or 'NA'}"
    return base.replace(" ", "_")[:64]


def _truncate(v: Any, limit: int) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s[:limit] if s else None


def _fallback_copy(angle: Angle) -> Copy:
    return Copy(
        primary_text=angle.one_liner[:125],
        headline=angle.solution[:40],
        description=None,
        cta="LEARN_MORE",
    )


def _first_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1 :]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _render_shot_package(profile: BrandProfile, ugc: UGCScript) -> str:
    """Produce a creator-ready markdown handoff."""
    lines = [
        f"# UGC Shot Package · {ugc.name}",
        "",
        f"- **Brand**: {profile.brand_name}",
        f"- **Product**: {profile.product_name}",
        f"- **Target duration**: {ugc.duration_seconds}s",
        f"- **Angle**: {ugc.angle_name or '—'}",
        f"- **Voice/tone**: {profile.voice_tone or '—'}",
        "",
        "## Brand guardrails",
        "",
        f"- **Do say**: {', '.join(profile.do_say) or '—'}",
        f"- **Never say**: {', '.join(profile.never_say) or '—'}",
        "",
        "## Captions style",
        "",
        f"{ugc.captions_style}",
        "",
        "## Shot list",
        "",
    ]
    for i, sc in enumerate(ugc.scenes, 1):
        lines.append(f"### Scene {i} · {sc.start_seconds:.1f}s - {sc.end_seconds:.1f}s")
        lines.append("")
        lines.append(f"**On-camera**: \"{sc.on_camera}\"")
        if sc.on_screen_text:
            lines.append("")
            lines.append(f"**On-screen text**: {sc.on_screen_text}")
        lines.append("")
        lines.append(f"**Visual / B-roll**: {sc.visual_notes}")
        if sc.audio_notes:
            lines.append("")
            lines.append(f"**Audio**: {sc.audio_notes}")
        lines.append("")
    lines.append("## Delivery")
    lines.append("")
    lines.append("- Vertical 9:16, 1080x1920, 30fps minimum.")
    lines.append("- Native phone audio is fine — clarity over polish.")
    lines.append("- Send raw clips per scene plus an edited assembly.")
    return "\n".join(lines)
