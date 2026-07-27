"""Bounded, evidence-driven repair state for optimization runs."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import sqlite3
from typing import Any

from .db import get_db


REPAIR_TYPES = frozenset({"schema", "binding", "semantic", "iis", "runtime"})


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def evidence_signature(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RepairPolicy:
    budgets: dict[str, int] = field(
        default_factory=lambda: {
            "schema": 1,
            "binding": 1,
            "semantic": 1,
            "iis": 1,
            "runtime": 1,
        }
    )

    def budget_for(self, repair_type: str) -> int:
        return max(0, int(self.budgets.get(repair_type, 0)))


class RepairController:
    """Allow a repair only when its type has budget and evidence is new."""

    def __init__(
        self,
        *,
        problem_id: int,
        topic_id: int,
        policy: RepairPolicy | None = None,
    ) -> None:
        self.problem_id = int(problem_id)
        self.topic_id = int(topic_id)
        self.policy = policy or RepairPolicy()

    def begin(
        self,
        repair_type: str,
        trigger: Any,
        *,
        input_artifact_id: int | None = None,
    ) -> int | None:
        normalized = str(repair_type or "").strip().lower()
        if normalized not in REPAIR_TYPES:
            raise ValueError(f"Unknown repair type: {normalized}")
        budget = self.policy.budget_for(normalized)
        if budget <= 0:
            return None
        signature = evidence_signature(trigger)
        with get_db() as conn:
            count = int(
                conn.execute(
                    "SELECT COUNT(*) AS count FROM RepairAttempt WHERE problem_id = ? AND repair_type = ?",
                    (self.problem_id, normalized),
                ).fetchone()["count"]
            )
            if count >= budget:
                return None
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO RepairAttempt (
                        problem_id, topic_id, repair_type, attempt_no,
                        trigger_signature, trigger_json, input_artifact_id,
                        status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running')
                    """,
                    (
                        self.problem_id,
                        self.topic_id,
                        normalized,
                        count + 1,
                        signature,
                        _json(trigger),
                        input_artifact_id,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                # Duplicate evidence is a normal stop condition. Re-raise only
                # unrelated database errors.
                if "UNIQUE constraint failed" in str(exc):
                    return None
                raise
            return int(cursor.lastrowid)

    def complete(
        self,
        attempt_id: int,
        *,
        status: str,
        evidence: Any,
        output_artifact_id: int | None = None,
    ) -> bool:
        with get_db() as conn:
            row = conn.execute(
                "SELECT trigger_signature FROM RepairAttempt WHERE id = ? AND problem_id = ?",
                (int(attempt_id), self.problem_id),
            ).fetchone()
            if not row:
                return False
            output_signature = evidence_signature(evidence)
            delta = {
                "trigger_signature": row["trigger_signature"],
                "output_signature": output_signature,
                "new_evidence": output_signature != row["trigger_signature"],
                "evidence": evidence,
            }
            cursor = conn.execute(
                """
                UPDATE RepairAttempt
                SET status = ?, output_artifact_id = ?, evidence_delta_json = ?,
                    completed_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (status, output_artifact_id, _json(delta), int(attempt_id)),
            )
            return cursor.rowcount > 0


def list_repair_attempts(problem_id: int) -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM RepairAttempt WHERE problem_id = ? ORDER BY id ASC",
            (int(problem_id),),
        ).fetchall()
    return [dict(row) for row in rows]
