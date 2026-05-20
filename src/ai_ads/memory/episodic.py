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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.models import AccountState, DecisionCard, StrategistReport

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

CREATE TABLE IF NOT EXISTS outcomes (
    id            TEXT PRIMARY KEY,
    decision_id   TEXT NOT NULL,
    measured_at   TEXT NOT NULL,
    horizon_hours INTEGER NOT NULL,
    reward        REAL,
    delta_json    TEXT NOT NULL,
    FOREIGN KEY (decision_id) REFERENCES decisions(id)
);
CREATE INDEX IF NOT EXISTS idx_outcomes_decision
    ON outcomes(decision_id);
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
        return sid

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


def _uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(UTC)


# small convenience for json columns elsewhere
def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)
