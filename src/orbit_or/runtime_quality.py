"""Quality metrics for the explicit single-problem solve state machine."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from typing import Any, Iterable

from . import db
from .solve_runtime import TERMINAL_STATUSES


DEFAULT_QUALITY_THRESHOLDS = {
    "application_terminal_rate": 1.0,
    "provider_segment_terminal_rate": 1.0,
    "provider_final_content_rate": 0.95,
    "structured_parse_rate": 0.90,
}


def _safe_json(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(str(raw or "{}"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def build_runtime_quality_report(
    run_ids: Iterable[int] | None = None,
    *,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    selected_ids = sorted({int(value) for value in run_ids or []})
    params: list[Any] = []
    where = ""
    if selected_ids:
        placeholders = ",".join("?" for _ in selected_ids)
        where = f"WHERE id IN ({placeholders})"
        params.extend(selected_ids)

    with db.get_db() as conn:
        runs = [
            dict(row)
            for row in conn.execute(
                f"SELECT * FROM SolveRun {where} ORDER BY id ASC", params
            ).fetchall()
        ]
        events_by_run: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if runs:
            ids = [int(run["id"]) for run in runs]
            placeholders = ",".join("?" for _ in ids)
            rows = conn.execute(
                f"SELECT * FROM SolveEvent WHERE solve_run_id IN ({placeholders}) ORDER BY id ASC",
                ids,
            ).fetchall()
            for row in rows:
                events_by_run[int(row["solve_run_id"])].append(dict(row))

    case_rows: list[dict[str, Any]] = []
    segment_terminal: list[bool] = []
    for run in runs:
        events = events_by_run[int(run["id"])]
        event_types = [str(event.get("event_type") or "") for event in events]
        provider_segments = [
            _safe_json(event.get("metadata_json"))
            for event in events
            if event.get("event_type") in {"provider_completed", "provider_incomplete"}
        ]
        segment_terminal.extend(
            bool(segment.get("terminal_event_received"))
            for segment in provider_segments
        )
        provider_attempted = "request_started" in event_types
        final_content = any(
            bool(
                segment.get(
                    "usable_final_content",
                    segment.get("final_content_received"),
                )
            )
            for segment in provider_segments
        )
        parsed = "structured_output_parsed" in event_types
        compiled = "artifact_compiled" in event_types
        semantic_accepted = "artifact_validated" in event_types
        solver_started = "solver_started" in event_types or (
            run.get("execution_mode") == "deterministic_template"
            and str(run.get("status")) in TERMINAL_STATUSES
        )
        solver_accepted = solver_started and str(run.get("status")) in {
            "solved_verified",
            "solved_with_warnings",
            "solver_infeasible",
            "solver_unbounded",
        }
        case_rows.append(
            {
                "run_id": int(run["id"]),
                "topic_id": int(run["topic_id"]),
                "status": run.get("status"),
                "execution_mode": run.get("execution_mode"),
                "application_terminal": bool(run.get("completed_at"))
                and str(run.get("status")) in TERMINAL_STATUSES,
                "provider_attempted": provider_attempted,
                "provider_segments": len(provider_segments),
                "provider_terminal": bool(provider_segments)
                and all(
                    bool(segment.get("terminal_event_received"))
                    for segment in provider_segments
                ),
                "final_content": final_content,
                "structured_parsed": parsed,
                "artifact_compiled": compiled,
                "semantic_accepted": semantic_accepted,
                "solver_started": solver_started,
                "solver_accepted": solver_accepted,
            }
        )

    provider_cases = [row for row in case_rows if row["provider_attempted"]]
    final_cases = [row for row in provider_cases if row["final_content"]]
    parsed_cases = [row for row in final_cases if row["structured_parsed"]]
    compiled_cases = [row for row in parsed_cases if row["artifact_compiled"]]
    solver_cases = [row for row in case_rows if row["solver_started"]]
    metric_counts = {
        "application_terminal": [
            sum(row["application_terminal"] for row in case_rows),
            len(case_rows),
        ],
        "provider_segment_terminal": [sum(segment_terminal), len(segment_terminal)],
        "provider_final_content": [
            sum(row["final_content"] for row in provider_cases),
            len(provider_cases),
        ],
        "structured_parse": [
            sum(row["structured_parsed"] for row in final_cases),
            len(final_cases),
        ],
        "artifact_compile": [
            sum(row["artifact_compiled"] for row in parsed_cases),
            len(parsed_cases),
        ],
        "semantic_acceptance": [
            sum(row["semantic_accepted"] for row in compiled_cases),
            len(compiled_cases),
        ],
        "solver_acceptance": [
            sum(row["solver_accepted"] for row in solver_cases),
            len(solver_cases),
        ],
    }
    metrics = {
        name: {
            "numerator": numerator,
            "denominator": denominator,
            "rate": _rate(numerator, denominator),
        }
        for name, (numerator, denominator) in metric_counts.items()
    }
    resolved_thresholds = {
        **DEFAULT_QUALITY_THRESHOLDS,
        **(thresholds or {}),
    }
    metric_names = {
        "application_terminal_rate": "application_terminal",
        "provider_segment_terminal_rate": "provider_segment_terminal",
        "provider_final_content_rate": "provider_final_content",
        "structured_parse_rate": "structured_parse",
    }
    gates = {}
    for gate_name, threshold in resolved_thresholds.items():
        metric = metrics[metric_names[gate_name]]
        eligible = metric["denominator"] > 0
        gates[gate_name] = {
            "threshold": threshold,
            "rate": metric["rate"],
            "eligible": eligible,
            "passed": eligible and float(metric["rate"] or 0.0) >= threshold,
        }

    provider_gate_names = [
        "provider_segment_terminal_rate",
        "provider_final_content_rate",
        "structured_parse_rate",
    ]
    provider_applicable = bool(provider_cases)
    return {
        "schema": "orbit.runtime_quality.v1",
        "run_count": len(runs),
        "provider_case_count": len(provider_cases),
        "status_counts": dict(Counter(str(run.get("status")) for run in runs)),
        "metrics": metrics,
        "gates": gates,
        "application_ready": gates["application_terminal_rate"]["passed"],
        "provider_applicable": provider_applicable,
        "provider_ready": (
            all(gates[name]["passed"] for name in provider_gate_names)
            if provider_applicable
            else None
        ),
        "cases": case_rows,
    }
