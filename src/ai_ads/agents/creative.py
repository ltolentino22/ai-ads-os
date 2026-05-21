"""Creative Lead Agent — generates hooks, copies, angles, UGC scripts.

The Creative Lead is the only agent that produces *content* rather than
*decisions*. It reads the BrandProfile + recent winning themes, and emits
typed CreativeBrief objects.

Model routing
- Opus 4.7   → angles, UGC scripts (deep creative reasoning, longer outputs)
- Haiku 4.5  → hook and copy variations (high-volume, cheap, fast)

Strictness
- Output is always a JSON object matching one of the four brief schemas.
- Parsing tolerates fenced code blocks and prose around the JSON, but
  malformed payloads are dropped with a warning rather than guessed.
- The Agent NEVER mutates Meta. Briefs are content for a human (or a
  future launch agent) to pick up.

Riff vs cold start
- Pass `parent_brief_id` to base a new generation on an existing brief.
  The parent's structured fields are included in the prompt as inspiration
  without locking the model into rewording the same idea.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from anthropic import Anthropic
from pydantic import ValidationError

from ..core.models import (
    Angle,
    BrandProfile,
    BriefKind,
    Copy,
    CreativeBrief,
    Hook,
    UGCScene,
    UGCScript,
)

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────


_SYSTEM_HOOK = """You write Meta/TikTok ad HOOKS — the first 1-3 seconds.

Goal: stop the scroll. A hook is short (≤ 12 words), specific, and creates
a curiosity gap, pattern interrupt, or undeniable claim. No hashtags, no
emojis unless the brand explicitly uses them.

Return ONLY this JSON, no prose:

{
  "items": [
    {"text": "<hook>", "pattern": "<short label>", "target_audience_hint": "<who>"}
  ]
}

Patterns to consider: callout-question, founder-confession, before-after,
unbelievable-stat, problem-statement, contrarian-take, social-proof-quote,
demo-first-frame."""


_SYSTEM_COPY = """You write Meta primary-text COPY for performance ads.

Format target:
- primary_text: ≤ 125 chars, punchy, ends with an implicit reason to click.
- headline: ≤ 40 chars.
- description: optional, ≤ 30 chars.
- cta: one of [SHOP_NOW, LEARN_MORE, SIGN_UP, GET_OFFER, BOOK_NOW, ORDER_NOW].

Return ONLY this JSON, no prose:

{
  "items": [
    {
      "primary_text": "...",
      "headline": "...",
      "description": "...",
      "cta": "..."
    }
  ]
}"""


_SYSTEM_ANGLE = """You design strategic ad ANGLES — full concepts a buyer
can hand to a creator. An angle is a theme, not a single ad.

Each angle has:
- name (kebab-case slug)
- one_liner (≤ 18 words, the pitch in one breath)
- target_audience (specific, with psychographic + need)
- problem (concrete pain, in customer's words)
- agitation (what happens if unsolved)
- solution (the product as the answer)
- proof_points (≥ 2: stats, mechanism, testimonial-shaped facts)
- cta (verbal CTA, not a button label)
- suggested_formats (e.g. ["UGC", "founder-on-camera", "before/after carousel"])

Return ONLY this JSON, no prose:

{ "items": [ <Angle>, ... ] }"""


_SYSTEM_UGC = """You write timed UGC SCRIPTS for short-form Meta/TikTok ads.

A UGC script:
- duration_seconds: 15, 30, 45, or 60.
- scenes: list with start/end timestamps, on-camera dialogue, on-screen text,
  visual_notes (B-roll, camera direction), and audio_notes.
- The first 3 seconds must be a hook (no warmup, no greeting).
- Include at least one social-proof or proof-point beat.
- End with a clear CTA scene.

Return ONLY this JSON, no prose:

{
  "items": [
    {
      "name": "<slug>",
      "angle_name": "<slug or null>",
      "duration_seconds": 30,
      "scenes": [
        {
          "start_seconds": 0.0, "end_seconds": 3.0,
          "on_camera": "...",
          "on_screen_text": "...",
          "visual_notes": "...",
          "audio_notes": "..."
        }
      ],
      "captions_style": "..."
    }
  ]
}"""


_MODEL_BY_KIND: dict[BriefKind, tuple[str, str]] = {
    "hook": ("claude-haiku-4-5-20251001", _SYSTEM_HOOK),
    "copy": ("claude-haiku-4-5-20251001", _SYSTEM_COPY),
    "angle": ("claude-opus-4-7", _SYSTEM_ANGLE),
    "ugc": ("claude-opus-4-7", _SYSTEM_UGC),
}


# ─────────────────────────────────────────────────────────────────────


class CreativeLead:
    def __init__(self, api_key: str, memory: Any) -> None:
        self.client = Anthropic(api_key=api_key)
        self.memory = memory

    def generate(
        self,
        account_id: str,
        kind: BriefKind,
        seed_prompt: str,
        n: int = 5,
        parent_brief_id: str | None = None,
        model_override: str | None = None,
    ) -> list[CreativeBrief]:
        profile = self.memory.get_brand_profile(account_id)
        if profile is None:
            raise ValueError(
                f"No brand profile for {account_id}. Run `ai-ads brand init` first."
            )
        parent = (
            self.memory.get_creative_brief(parent_brief_id)
            if parent_brief_id
            else None
        )
        recent_winners = _summarize_recent_briefs(
            self.memory.recent_creative_briefs(account_id, kind=kind, limit=10)
        )

        default_model, system = _MODEL_BY_KIND[kind]
        model = model_override or default_model
        user_payload = _build_user_payload(profile, kind, seed_prompt, n, parent, recent_winners)

        log.info(
            "creative.generate.start",
            account=account_id,
            kind=kind,
            n=n,
            model=model,
            parent=parent_brief_id,
        )
        resp = self.client.messages.create(
            model=model,
            max_tokens=4096 if kind in {"angle", "ugc"} else 1024,
            system=system,
            messages=[{"role": "user", "content": user_payload}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        items = _extract_items(text)

        out: list[CreativeBrief] = []
        for raw in items:
            brief = _wrap(raw, kind, account_id, model, seed_prompt, parent_brief_id, text)
            if brief is None:
                continue
            self.memory.save_creative_brief(brief)
            out.append(brief)
        log.info("creative.generate.done", kind=kind, count=len(out))
        return out


# ─────────────────────────────────────────────────────────────────────
# prompt construction + parsing
# ─────────────────────────────────────────────────────────────────────


def _build_user_payload(
    profile: BrandProfile,
    kind: BriefKind,
    seed_prompt: str,
    n: int,
    parent: CreativeBrief | None,
    recent_winners: list[dict[str, Any]],
) -> str:
    payload = {
        "task": f"Generate {n} {kind}(s) following the system schema.",
        "brand": {
            "brand_name": profile.brand_name,
            "product_name": profile.product_name,
            "product_description": profile.product_description,
            "product_url": profile.product_url,
            "target_audience": profile.target_audience,
            "value_proposition": profile.value_proposition,
            "price_point": profile.price_point,
            "voice_tone": profile.voice_tone,
            "do_say": profile.do_say,
            "never_say": profile.never_say,
            "winning_themes": profile.winning_themes,
        },
        "seed_prompt": seed_prompt,
        "parent_brief": _brief_summary(parent) if parent else None,
        "recent_briefs_for_inspiration": recent_winners,
        "n": n,
    }
    return (
        "Generate the requested creative output. Return ONLY the JSON object specified "
        "by the system prompt.\n\n"
        f"```json\n{json.dumps(payload, indent=2, default=str)}\n```"
    )


def _brief_summary(b: CreativeBrief) -> dict[str, Any]:
    if b.hook:
        return {"kind": "hook", "text": b.hook.text, "pattern": b.hook.pattern}
    if b.ad_copy:
        return {
            "kind": "copy",
            "primary_text": b.ad_copy.primary_text,
            "headline": b.ad_copy.headline,
        }
    if b.angle:
        return {
            "kind": "angle",
            "name": b.angle.name,
            "one_liner": b.angle.one_liner,
            "problem": b.angle.problem,
            "solution": b.angle.solution,
        }
    if b.ugc_script:
        return {
            "kind": "ugc",
            "name": b.ugc_script.name,
            "duration_seconds": b.ugc_script.duration_seconds,
            "first_scene_on_camera": (
                b.ugc_script.scenes[0].on_camera if b.ugc_script.scenes else None
            ),
        }
    return {"kind": b.kind}


def _summarize_recent_briefs(briefs: list[CreativeBrief]) -> list[dict[str, Any]]:
    return [_brief_summary(b) for b in briefs[:10]]


def _extract_items(text: str) -> list[dict[str, Any]]:
    payload = _first_json(text)
    if payload is None:
        log.warning("creative.parse.no_json", sample=text[:200])
        return []
    items = payload.get("items")
    if not isinstance(items, list):
        log.warning("creative.parse.no_items_array")
        return []
    return [i for i in items if isinstance(i, dict)]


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


def _wrap(
    raw: dict[str, Any],
    kind: BriefKind,
    account_id: str,
    model: str,
    seed_prompt: str,
    parent_brief_id: str | None,
    raw_text: str,
) -> CreativeBrief | None:
    try:
        if kind == "hook":
            payload = Hook.model_validate(raw)
            brief = CreativeBrief(
                id=str(uuid.uuid4()),
                account_id=account_id,
                generated_at=datetime.now(UTC),
                kind=kind,
                model=model,
                seed_prompt=seed_prompt,
                hook=payload,
                parent_brief_id=parent_brief_id,
                raw_model_output=raw_text,
            )
        elif kind == "copy":
            payload = Copy.model_validate(raw)
            brief = CreativeBrief(
                id=str(uuid.uuid4()),
                account_id=account_id,
                generated_at=datetime.now(UTC),
                kind=kind,
                model=model,
                seed_prompt=seed_prompt,
                ad_copy=payload,
                parent_brief_id=parent_brief_id,
                raw_model_output=raw_text,
            )
        elif kind == "angle":
            payload = Angle.model_validate(raw)
            brief = CreativeBrief(
                id=str(uuid.uuid4()),
                account_id=account_id,
                generated_at=datetime.now(UTC),
                kind=kind,
                model=model,
                seed_prompt=seed_prompt,
                angle=payload,
                parent_brief_id=parent_brief_id,
                raw_model_output=raw_text,
            )
        elif kind == "ugc":
            scenes = [UGCScene.model_validate(s) for s in raw.get("scenes", [])]
            payload = UGCScript.model_validate({**raw, "scenes": scenes})
            brief = CreativeBrief(
                id=str(uuid.uuid4()),
                account_id=account_id,
                generated_at=datetime.now(UTC),
                kind=kind,
                model=model,
                seed_prompt=seed_prompt,
                ugc_script=payload,
                parent_brief_id=parent_brief_id,
                raw_model_output=raw_text,
            )
        else:
            return None
        return brief
    except ValidationError as e:
        log.warning("creative.validate.fail", kind=kind, err=str(e))
        return None
