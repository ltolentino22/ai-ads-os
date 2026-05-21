"""Episodic memory — every snapshot, decision and (eventually) outcome.

SQLite for now so the project runs with zero infra. Schema designed to
lift cleanly to Postgres later: stable surrogate IDs, JSON payloads,
timestamps in UTC, no SQLite-specific types.

Three tables form the learning loop:

  snapshots   one row per AccountState pulled from a platform
  decisions   one row per DecisionCard emitted by an agent
  outcomes    measured impact of a decision, filled by a worker that
              re-reads metrics N hours later (not in sprint zero yet)
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..core.models import (
    AccountState,
    ActionExecution,
    BrandProfile,
    CreativeBrief,
    DecisionCard,
    LaunchPlan,
    Outcome,
    RiskReview,
    StrategistReport,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    id          TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    platform    TEXT NOT NULL,
    account_id  TEXT NOT NULL,
    state_json  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_account_time
    ON snapshots(account_id, captured_at DESC);

CREATE TABLE IF NOT EXISTS reports (
    id           TEXT PRIMARY KEY,
    generated_at TEXT NOT NULL,
    account_id   TEXT NOT NULL,
    snapshot_id  TEXT NOT NULL,
    model        TEXT NOT NULL,
    summary      TEXT NOT NULL,
    raw_output   TEXT,
    FOREIGN KEY (snapshot_id) REFERENCES snapshots(id)
);
CREATE INDEX IF NOT EXISTS idx_reports_account_time
    ON reports(account_id, generated_at DESC);

CREATE TABLE IF NOT EXISTS decisions (
    id             TEXT PRIMARY KEY,
    report_id      TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    action_type    TEXT NOT NULL,
    target_level   TEXT NOT NULL,
    target_id      TEXT NOT NULL,
    target_name    TEXT,
    confidence     REAL NOT NULL,
    priority_score REAL NOT NULL,
    requires_human BOOLEAN NOT NULL,
    executed       BOOLEAN NOT NULL DEFAULT 0,
    card_json      TEXT NOT NULL,
    FOREIGN KEY (report_id) REFERENCES reports(id)
);
CREATE INDEX IF NOT EXISTS idx_decisions_report
    ON decisions(report_id);
CREATE INDEX IF NOT EXISTS idx_decisions_target
    ON decisions(target_id, created_at DESC);

CREATE TABLE IF NOT EXISTS risk_reviews (
    id              TEXT PRIMARY KEY,
    decision_id     TEXT NOT NULL,
    reviewed_at     TEXT NOT NULL,
    verdict         TEXT NOT NULL,
    reason          TEXT NOT NULL,
    reviewer        TEXT NOT NULL,
    model           TEXT,
    triggered_rules TEXT NOT NULL,
    FOREIGN KEY (decision_id) REFERENCES decisions(id)
);
CREATE INDEX IF NOT EXISTS idx_risk_reviews_decision
    ON risk_reviews(decision_id);

CREATE TABLE IF NOT EXISTS executions (
    id               TEXT PRIMARY KEY,
    decision_id      TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    completed_at     TEXT,
    status           TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL,
    mode             TEXT NOT NULL,
    pre_state_json   TEXT,
    post_state_json  TEXT,
    response_json    TEXT,
    error            TEXT,
    UNIQUE (decision_id, idempotency_key),
    FOREIGN KEY (decision_id) REFERENCES decisions(id)
);
CREATE INDEX IF NOT EXISTS idx_executions_decision
    ON executions(decision_id);
CREATE INDEX IF NOT EXISTS idx_executions_status_time
    ON executions(status, created_at DESC);

CREATE TABLE IF NOT EXISTS outcomes (
    id             TEXT PRIMARY KEY,
    execution_id   TEXT NOT NULL,
    measured_at    TEXT NOT NULL,
    horizon_hours  INTEGER NOT NULL,
    pre_metrics    TEXT NOT NULL,
    post_metrics   TEXT NOT NULL,
    deltas         TEXT NOT NULL,
    reward         REAL,
    notes          TEXT,
    FOREIGN KEY (execution_id) REFERENCES executions(id)
);
CREATE INDEX IF NOT EXISTS idx_outcomes_execution
    ON outcomes(execution_id);

CREATE TABLE IF NOT EXISTS brand_profiles (
    account_id   TEXT PRIMARY KEY,
    updated_at   TEXT NOT NULL,
    profile_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS creative_briefs (
    id              TEXT PRIMARY KEY,
    account_id      TEXT NOT NULL,
    generated_at    TEXT NOT NULL,
    kind            TEXT NOT NULL,
    model           TEXT NOT NULL,
    seed_prompt     TEXT NOT NULL,
    parent_brief_id TEXT,
    brief_json      TEXT NOT NULL,
    raw_output      TEXT
);
CREATE INDEX IF NOT EXISTS idx_briefs_account_time
    ON creative_briefs(account_id, generated_at DESC);
CREATE INDEX IF NOT EXISTS idx_briefs_kind
    ON creative_briefs(account_id, kind, generated_at DESC);

CREATE TABLE IF NOT EXISTS launch_plans (
    id              TEXT PRIMARY KEY,
    account_id      TEXT NOT NULL,
    generated_at    TEXT NOT NULL,
    status          TEXT NOT NULL,
    angle_brief_id  TEXT,
    copy_brief_id   TEXT,
    ugc_brief_id    TEXT,
    target_adset_id TEXT,
    meta_creative_id TEXT,
    meta_ad_id      TEXT,
    executed_at     TEXT,
    plan_json       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_launch_account_time
    ON launch_plans(account_id, generated_at DESC);
CREATE INDEX IF NOT EXISTS idx_launch_status
    ON launch_plans(account_id, status, generated_at DESC);

-- Per-entity time-series of insights. One row per (entity, window, scan).
-- Foundation for fatigue detection and scaling stability checks.
CREATE TABLE IF NOT EXISTS insights_history (
    id           TEXT PRIMARY KEY,
    snapshot_id  TEXT NOT NULL,
    captured_at  TEXT NOT NULL,
    account_id   TEXT NOT NULL,
    level        TEXT NOT NULL,
    entity_id    TEXT NOT NULL,
    entity_name  TEXT,
    status       TEXT,
    window_days  INTEGER NOT NULL,
    spend        REAL,
    impressions  INTEGER,
    clicks       INTEGER,
    purchases    INTEGER,
    leads        INTEGER,
    revenue      REAL,
    frequency    REAL,
    ctr          REAL,
    cpm          REAL,
    cpa          REAL,
    roas         REAL,
    hook_rate    REAL,
    hold_rate    REAL,
    FOREIGN KEY (snapshot_id) REFERENCES snapshots(id)
);
CREATE INDEX IF NOT EXISTS idx_insights_entity_time
    ON insights_history(entity_id, window_days, captured_at DESC);
CREATE INDEX IF NOT EXISTS idx_insights_account_time
    ON insights_history(account_id, captured_at DESC);
"""


class EpisodicMemory:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ─── writes ──────────────────────────────────────────────────

    def save_snapshot(self, state: AccountState) -> str:
        sid = _uuid()
        with self._conn() as c:
            c.execute(
                "INSERT INTO snapshots (id, captured_at, platform, account_id, state_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    sid,
                    state.captured_at.isoformat(),
                    state.platform.value,
                    state.account_id,
                    state.model_dump_json(),
                ),
            )
            for row in _explode_to_history_rows(sid, state):
                c.execute(
                    "INSERT INTO insights_history (id, snapshot_id, captured_at, account_id, "
                    "level, entity_id, entity_name, status, window_days, spend, impressions, "
                    "clicks, purchases, leads, revenue, frequency, ctr, cpm, cpa, roas, "
                    "hook_rate, hold_rate) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    row,
                )
        return sid

    def insights_series(
        self, entity_id: str, window_days: int = 7, limit: int = 30
    ) -> list[dict[str, Any]]:
        """Time-series for a single entity, newest first."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT captured_at, spend, impressions, clicks, purchases, leads, revenue, "
                "frequency, ctr, cpm, cpa, roas, hook_rate, hold_rate, status "
                "FROM insights_history WHERE entity_id = ? AND window_days = ? "
                "ORDER BY captured_at DESC LIMIT ?",
                (entity_id, window_days, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_daily_insights(
        self,
        account_id: str,
        level: str,
        entity_id: str,
        entity_name: str | None,
        rows: list[tuple[str, Any]],
    ) -> int:
        """Persist daily Insights rows (window_days=1) for one entity.

        Idempotent on (entity_id, window_days=1, captured_at) via DELETE-
        before-INSERT for the rows we have. Cheaper than UPSERT here and
        keeps the schema unchanged.
        """
        if not rows:
            return 0
        sentinel_id = f"daily-sentinel-{account_id}"
        with self._conn() as c:
            # Ensure a sentinel snapshot row exists to satisfy the FK.
            c.execute(
                "INSERT OR IGNORE INTO snapshots (id, captured_at, platform, account_id, "
                "state_json) VALUES (?, ?, ?, ?, ?)",
                (sentinel_id, "1970-01-01T00:00:00+00:00", "meta", account_id, "{}"),
            )
            dates = [r[0] for r in rows]
            qmarks = ",".join("?" for _ in dates)
            c.execute(
                f"DELETE FROM insights_history WHERE entity_id = ? AND window_days = 1 "
                f"AND captured_at IN ({qmarks})",
                (entity_id, *dates),
            )
            for date_iso, ins in rows:
                c.execute(
                    "INSERT INTO insights_history (id, snapshot_id, captured_at, account_id, "
                    "level, entity_id, entity_name, status, window_days, spend, impressions, "
                    "clicks, purchases, leads, revenue, frequency, ctr, cpm, cpa, roas, "
                    "hook_rate, hold_rate) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _uuid(),
                        sentinel_id,
                        date_iso,
                        account_id,
                        level,
                        entity_id,
                        entity_name,
                        None,
                        1,
                        ins.spend,
                        ins.impressions,
                        ins.clicks,
                        ins.purchases,
                        ins.leads,
                        ins.revenue,
                        ins.frequency,
                        ins.ctr,
                        ins.cpm,
                        ins.cpa,
                        ins.roas,
                        ins.hook_rate,
                        ins.hold_rate,
                    ),
                )
        return len(rows)

    def save_report(self, snapshot_id: str, report: StrategistReport) -> str:
        rid = _uuid()
        with self._conn() as c:
            c.execute(
                "INSERT INTO reports (id, generated_at, account_id, snapshot_id, model, "
                "summary, raw_output) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    rid,
                    report.generated_at.isoformat(),
                    report.account_id,
                    snapshot_id,
                    report.model,
                    report.summary,
                    report.raw_model_output,
                ),
            )
            for d in report.decisions:
                c.execute(
                    "INSERT INTO decisions (id, report_id, created_at, action_type, "
                    "target_level, target_id, target_name, confidence, priority_score, "
                    "requires_human, card_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _uuid(),
                        rid,
                        report.generated_at.isoformat(),
                        d.proposal.action,
                        d.proposal.target.level,
                        d.proposal.target.id,
                        d.proposal.target.name,
                        d.confidence,
                        d.priority_score,
                        int(d.requires_human_approval),
                        d.model_dump_json(),
                    ),
                )
        return rid

    # ─── reads ───────────────────────────────────────────────────

    def recent_reports(self, account_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, generated_at, model, summary FROM reports "
                "WHERE account_id = ? ORDER BY generated_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def recent_decisions(self, account_id: str, limit: int = 50) -> list[DecisionCard]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT d.card_json FROM decisions d "
                "JOIN reports r ON r.id = d.report_id "
                "WHERE r.account_id = ? "
                "ORDER BY d.created_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [DecisionCard.model_validate_json(r["card_json"]) for r in rows]

    # ─── decisions with IDs (for execute / approve flow) ─────────

    def list_actionable_decisions(
        self, account_id: str, limit: int = 50
    ) -> list[tuple[str, DecisionCard]]:
        """Decisions that have no terminal execution yet, newest first.

        Returns (decision_row_id, card) tuples so callers can act on them.
        """
        with self._conn() as c:
            rows = c.execute(
                "SELECT d.id, d.card_json FROM decisions d "
                "JOIN reports r ON r.id = d.report_id "
                "LEFT JOIN executions e ON e.decision_id = d.id "
                "  AND e.status IN ('succeeded','rolled_back','rejected','vetoed','skipped','failed') "
                "WHERE r.account_id = ? AND e.id IS NULL "
                "  AND d.action_type NOT IN ('no_action','investigate') "
                "ORDER BY d.priority_score DESC, d.created_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [(r["id"], DecisionCard.model_validate_json(r["card_json"])) for r in rows]

    def get_decision(self, decision_id: str) -> DecisionCard | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT card_json FROM decisions WHERE id = ?", (decision_id,)
            ).fetchone()
        return DecisionCard.model_validate_json(row["card_json"]) if row else None

    # ─── risk reviews ────────────────────────────────────────────

    def save_risk_review(self, review: RiskReview) -> str:
        rid = _uuid()
        with self._conn() as c:
            c.execute(
                "INSERT INTO risk_reviews (id, decision_id, reviewed_at, verdict, reason, "
                "reviewer, model, triggered_rules) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rid,
                    review.decision_id,
                    review.reviewed_at.isoformat(),
                    review.verdict,
                    review.reason,
                    review.reviewer,
                    review.model,
                    json.dumps(review.triggered_rules),
                ),
            )
        return rid

    def latest_risk_review(self, decision_id: str) -> RiskReview | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT decision_id, reviewed_at, verdict, reason, reviewer, model, "
                "triggered_rules FROM risk_reviews WHERE decision_id = ? "
                "ORDER BY reviewed_at DESC LIMIT 1",
                (decision_id,),
            ).fetchone()
        if not row:
            return None
        return RiskReview(
            decision_id=row["decision_id"],
            reviewed_at=datetime.fromisoformat(row["reviewed_at"]),
            verdict=row["verdict"],
            reason=row["reason"],
            reviewer=row["reviewer"],
            model=row["model"],
            triggered_rules=json.loads(row["triggered_rules"]),
        )

    # ─── executions ──────────────────────────────────────────────

    def upsert_execution(self, ex: ActionExecution) -> str:
        with self._conn() as c:
            c.execute(
                "INSERT INTO executions (id, decision_id, created_at, completed_at, "
                "status, idempotency_key, mode, pre_state_json, post_state_json, "
                "response_json, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "  status=excluded.status, "
                "  completed_at=excluded.completed_at, "
                "  post_state_json=excluded.post_state_json, "
                "  response_json=excluded.response_json, "
                "  error=excluded.error",
                (
                    ex.id,
                    ex.decision_id,
                    ex.created_at.isoformat(),
                    ex.completed_at.isoformat() if ex.completed_at else None,
                    ex.status,
                    ex.idempotency_key,
                    ex.mode,
                    json.dumps(ex.pre_state_summary, default=str),
                    json.dumps(ex.post_state_summary, default=str) if ex.post_state_summary else None,
                    json.dumps(ex.platform_response, default=str) if ex.platform_response else None,
                    ex.error,
                ),
            )
        return ex.id

    def get_execution(self, execution_id: str) -> ActionExecution | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM executions WHERE id = ?", (execution_id,)
            ).fetchone()
        if not row:
            return None
        return _row_to_execution(row)

    def executions_pending_attribution(
        self, horizon_hours: int, limit: int = 50
    ) -> list[ActionExecution]:
        """Successful executions older than horizon with no outcome yet."""
        cutoff = (utcnow() - _timedelta_hours(horizon_hours)).isoformat()
        with self._conn() as c:
            rows = c.execute(
                "SELECT e.* FROM executions e "
                "LEFT JOIN outcomes o ON o.execution_id = e.id "
                "WHERE e.status = 'succeeded' AND e.completed_at <= ? "
                "  AND o.id IS NULL "
                "ORDER BY e.completed_at ASC LIMIT ?",
                (cutoff, limit),
            ).fetchall()
        return [_row_to_execution(r) for r in rows]

    def find_execution_by_idempotency(
        self, decision_id: str, idempotency_key: str
    ) -> ActionExecution | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM executions WHERE decision_id = ? AND idempotency_key = ?",
                (decision_id, idempotency_key),
            ).fetchone()
        return _row_to_execution(row) if row else None

    # ─── outcomes ────────────────────────────────────────────────

    def save_outcome(self, outcome: Outcome) -> str:
        with self._conn() as c:
            c.execute(
                "INSERT INTO outcomes (id, execution_id, measured_at, horizon_hours, "
                "pre_metrics, post_metrics, deltas, reward, notes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    outcome.id,
                    outcome.execution_id,
                    outcome.measured_at.isoformat(),
                    outcome.horizon_hours,
                    json.dumps(outcome.pre_metrics),
                    json.dumps(outcome.post_metrics),
                    json.dumps(outcome.deltas),
                    outcome.reward,
                    outcome.notes,
                ),
            )
        return outcome.id

    def recent_outcomes(self, account_id: str, limit: int = 20) -> list[Outcome]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT o.* FROM outcomes o "
                "JOIN executions e ON e.id = o.execution_id "
                "JOIN decisions d ON d.id = e.decision_id "
                "JOIN reports r ON r.id = d.report_id "
                "WHERE r.account_id = ? "
                "ORDER BY o.measured_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [_row_to_outcome(r) for r in rows]

    # ─── brand profile ───────────────────────────────────────────

    def upsert_brand_profile(self, profile: BrandProfile) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO brand_profiles (account_id, updated_at, profile_json) "
                "VALUES (?, ?, ?) ON CONFLICT(account_id) DO UPDATE SET "
                "updated_at = excluded.updated_at, profile_json = excluded.profile_json",
                (
                    profile.account_id,
                    profile.updated_at.isoformat(),
                    profile.model_dump_json(),
                ),
            )

    def get_brand_profile(self, account_id: str) -> BrandProfile | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT profile_json FROM brand_profiles WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        return BrandProfile.model_validate_json(row["profile_json"]) if row else None

    # ─── creative briefs ─────────────────────────────────────────

    def save_creative_brief(self, brief: CreativeBrief) -> str:
        with self._conn() as c:
            c.execute(
                "INSERT INTO creative_briefs (id, account_id, generated_at, kind, model, "
                "seed_prompt, parent_brief_id, brief_json, raw_output) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    brief.id,
                    brief.account_id,
                    brief.generated_at.isoformat(),
                    brief.kind,
                    brief.model,
                    brief.seed_prompt,
                    brief.parent_brief_id,
                    brief.model_dump_json(),
                    brief.raw_model_output,
                ),
            )
        return brief.id

    def recent_creative_briefs(
        self, account_id: str, kind: str | None = None, limit: int = 30
    ) -> list[CreativeBrief]:
        with self._conn() as c:
            if kind:
                rows = c.execute(
                    "SELECT brief_json FROM creative_briefs WHERE account_id = ? AND kind = ? "
                    "ORDER BY generated_at DESC LIMIT ?",
                    (account_id, kind, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT brief_json FROM creative_briefs WHERE account_id = ? "
                    "ORDER BY generated_at DESC LIMIT ?",
                    (account_id, limit),
                ).fetchall()
        return [CreativeBrief.model_validate_json(r["brief_json"]) for r in rows]

    def get_creative_brief(self, brief_id: str) -> CreativeBrief | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT brief_json FROM creative_briefs WHERE id = ?", (brief_id,)
            ).fetchone()
        return CreativeBrief.model_validate_json(row["brief_json"]) if row else None

    # ─── launch plans ────────────────────────────────────────────

    def save_launch_plan(self, plan: LaunchPlan) -> str:
        with self._conn() as c:
            c.execute(
                "INSERT INTO launch_plans (id, account_id, generated_at, status, "
                "angle_brief_id, copy_brief_id, ugc_brief_id, target_adset_id, "
                "meta_creative_id, meta_ad_id, executed_at, plan_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "  status=excluded.status, "
                "  meta_creative_id=excluded.meta_creative_id, "
                "  meta_ad_id=excluded.meta_ad_id, "
                "  executed_at=excluded.executed_at, "
                "  plan_json=excluded.plan_json",
                (
                    plan.id,
                    plan.account_id,
                    plan.generated_at.isoformat(),
                    plan.status,
                    plan.angle_brief_id,
                    plan.copy_brief_id,
                    plan.ugc_brief_id,
                    plan.target_adset_id,
                    plan.meta_creative_id,
                    plan.meta_ad_id,
                    plan.executed_at.isoformat() if plan.executed_at else None,
                    plan.model_dump_json(),
                ),
            )
        return plan.id

    def get_launch_plan(self, plan_id: str) -> LaunchPlan | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT plan_json FROM launch_plans WHERE id = ?", (plan_id,)
            ).fetchone()
        return LaunchPlan.model_validate_json(row["plan_json"]) if row else None

    def recent_launch_plans(
        self, account_id: str, status: str | None = None, limit: int = 30
    ) -> list[LaunchPlan]:
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT plan_json FROM launch_plans WHERE account_id = ? AND status = ? "
                    "ORDER BY generated_at DESC LIMIT ?",
                    (account_id, status, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT plan_json FROM launch_plans WHERE account_id = ? "
                    "ORDER BY generated_at DESC LIMIT ?",
                    (account_id, limit),
                ).fetchall()
        return [LaunchPlan.model_validate_json(r["plan_json"]) for r in rows]

    # ─── snapshot recall (used by attribution) ───────────────────

    def latest_snapshot(self, account_id: str) -> AccountState | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT state_json FROM snapshots WHERE account_id = ? "
                "ORDER BY captured_at DESC LIMIT 1",
                (account_id,),
            ).fetchone()
        return AccountState.model_validate_json(row["state_json"]) if row else None


def _uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(UTC)


def _timedelta_hours(h: int) -> timedelta:
    return timedelta(hours=h)


def _explode_to_history_rows(snapshot_id: str, state: AccountState) -> list[tuple[Any, ...]]:
    """Flatten every (entity, window) pair into a row for insights_history."""
    out: list[tuple[Any, ...]] = []
    captured = state.captured_at.isoformat()
    for c in state.campaigns:
        for window, ins in (("7", c.insights_7d), ("30", c.insights_30d)):
            if ins is None:
                continue
            out.append(_history_row(
                snapshot_id, captured, state.account_id,
                "campaign", c.id, c.name, c.status.value, int(window), ins,
            ))
        for a in c.adsets:
            for window, ins in (("7", a.insights_7d), ("30", a.insights_30d)):
                if ins is None:
                    continue
                out.append(_history_row(
                    snapshot_id, captured, state.account_id,
                    "adset", a.id, a.name, a.status.value, int(window), ins,
                ))
            for ad in a.ads:
                for window, ins in (("7", ad.insights_7d), ("30", ad.insights_30d)):
                    if ins is None:
                        continue
                    out.append(_history_row(
                        snapshot_id, captured, state.account_id,
                        "ad", ad.id, ad.name, ad.status.value, int(window), ins,
                    ))
    return out


def _history_row(
    snapshot_id: str,
    captured: str,
    account_id: str,
    level: str,
    entity_id: str,
    entity_name: str,
    status: str,
    window_days: int,
    ins: Any,
) -> tuple[Any, ...]:
    return (
        _uuid(),
        snapshot_id,
        captured,
        account_id,
        level,
        entity_id,
        entity_name,
        status,
        window_days,
        ins.spend,
        ins.impressions,
        ins.clicks,
        ins.purchases,
        ins.leads,
        ins.revenue,
        ins.frequency,
        ins.ctr,
        ins.cpm,
        ins.cpa,
        ins.roas,
        ins.hook_rate,
        ins.hold_rate,
    )


def _row_to_execution(row: Any) -> ActionExecution:
    return ActionExecution(
        id=row["id"],
        decision_id=row["decision_id"],
        created_at=datetime.fromisoformat(row["created_at"]),
        completed_at=(
            datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None
        ),
        status=row["status"],
        idempotency_key=row["idempotency_key"],
        mode=row["mode"],
        pre_state_summary=json.loads(row["pre_state_json"]) if row["pre_state_json"] else {},
        post_state_summary=(
            json.loads(row["post_state_json"]) if row["post_state_json"] else None
        ),
        platform_response=(
            json.loads(row["response_json"]) if row["response_json"] else None
        ),
        error=row["error"],
    )


def _row_to_outcome(row: Any) -> Outcome:
    return Outcome(
        id=row["id"],
        execution_id=row["execution_id"],
        measured_at=datetime.fromisoformat(row["measured_at"]),
        horizon_hours=row["horizon_hours"],
        pre_metrics=json.loads(row["pre_metrics"]),
        post_metrics=json.loads(row["post_metrics"]),
        deltas=json.loads(row["deltas"]),
        reward=row["reward"],
        notes=row["notes"],
    )


# small convenience for json columns elsewhere
def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)
