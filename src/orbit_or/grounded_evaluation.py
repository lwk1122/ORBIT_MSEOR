"""Metrics for data-grounded OR models beyond objective-value accuracy."""

from __future__ import annotations

import math
from typing import Any, Iterable


def _names(rows: Iterable[dict[str, Any]], key: str) -> set[str]:
    return {
        str(row.get(key) or row.get("name") or "").strip()
        for row in rows
        if str(row.get(key) or row.get("name") or "").strip()
    }


def _prf(predicted: set[str], expected: set[str]) -> dict[str, float | int]:
    true_positive = len(predicted & expected)
    precision = true_positive / len(predicted) if predicted else (1.0 if not expected else 0.0)
    recall = true_positive / len(expected) if expected else (1.0 if not predicted else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "predicted": len(predicted),
        "expected": len(expected),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _term_coefficients(model: dict[str, Any]) -> dict[str, float]:
    coefficients: dict[str, float] = {}
    objective = model.get("objective") or {}
    for term in objective.get("terms") or []:
        if not isinstance(term, dict):
            continue
        variable = str(term.get("variable") or "")
        subscripts = ",".join(map(str, term.get("subscripts") or []))
        coefficient = term.get("coefficient", 0.0)
        if isinstance(coefficient, (int, float)) and not isinstance(coefficient, bool):
            coefficients[f"objective:{variable}[{subscripts}]"] = float(coefficient)
    for constraint in model.get("constraints") or []:
        if not isinstance(constraint, dict):
            continue
        name = str(constraint.get("name") or "constraint")
        for term in constraint.get("terms") or []:
            if not isinstance(term, dict):
                continue
            variable = str(term.get("variable") or "")
            subscripts = ",".join(map(str, term.get("subscripts") or []))
            coefficient = term.get("coefficient", 0.0)
            if isinstance(coefficient, (int, float)) and not isinstance(coefficient, bool):
                coefficients[f"constraint:{name}:{variable}[{subscripts}]"] = float(coefficient)
    return coefficients


def component_alignment_metrics(
    predicted_ir: dict[str, Any],
    expected_ir: dict[str, Any],
    *,
    tolerance: float = 1e-8,
) -> dict[str, Any]:
    predicted_variables = _names(predicted_ir.get("variables") or [], "symbol")
    expected_variables = _names(expected_ir.get("variables") or [], "symbol")
    predicted_constraints = _names(predicted_ir.get("constraints") or [], "name")
    expected_constraints = _names(expected_ir.get("constraints") or [], "name")
    predicted_coefficients = _term_coefficients(predicted_ir)
    expected_coefficients = _term_coefficients(expected_ir)
    shared = sorted(set(predicted_coefficients) & set(expected_coefficients))
    errors = [abs(predicted_coefficients[key] - expected_coefficients[key]) for key in shared]
    exact = sum(error <= tolerance for error in errors)
    predicted_sense = str((predicted_ir.get("objective") or {}).get("sense") or "").casefold()
    expected_sense = str((expected_ir.get("objective") or {}).get("sense") or "").casefold()
    return {
        "variables": _prf(predicted_variables, expected_variables),
        "constraints": _prf(predicted_constraints, expected_constraints),
        "objective_sense_correct": predicted_sense == expected_sense,
        "coefficients": {
            "shared": len(shared),
            "predicted": len(predicted_coefficients),
            "expected": len(expected_coefficients),
            "exact_rate": round(exact / len(errors), 6) if errors else 1.0,
            "mean_absolute_error": round(sum(errors) / len(errors), 9) if errors else 0.0,
            "max_absolute_error": round(max(errors), 9) if errors else 0.0,
        },
    }


def binding_alignment_metrics(
    predicted: Iterable[dict[str, Any]],
    expected: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    def signature(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            row.get("parameter_name"),
            row.get("asset") or row.get("asset_name"),
            tuple(row.get("key_fields") or []),
            row.get("value_field"),
            row.get("expression"),
            row.get("unit"),
        )

    return _prf({str(signature(row)) for row in predicted}, {str(signature(row)) for row in expected})


def aggregate_grounded_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    items = list(rows)
    if not items:
        return {
            "cases": 0,
            "binding_accuracy": None,
            "acceptance_pass_rate": None,
            "silent_wrong_count": 0,
            "mean_latency_s": None,
            "mean_tokens": None,
            "mean_repair_count": None,
        }

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 6) if values else None

    binding_scores = [float(row["binding_correct"]) for row in items if row.get("binding_correct") is not None]
    accepted = [float(bool(row.get("acceptance_passed"))) for row in items]
    latencies = [float(row["latency_s"]) for row in items if row.get("latency_s") is not None]
    tokens = [float(row["tokens"]) for row in items if row.get("tokens") is not None]
    repairs = [float(row.get("repair_count") or 0) for row in items]
    costs = [float(row["cost"]) for row in items if row.get("cost") is not None]
    silent_wrong = sum(
        1
        for row in items
        if row.get("reported_success") and row.get("gold_correct") is False
    )
    return {
        "cases": len(items),
        "binding_accuracy": mean(binding_scores),
        "acceptance_pass_rate": mean(accepted),
        "silent_wrong_count": silent_wrong,
        "silent_wrong_rate": round(silent_wrong / len(items), 6),
        "mean_latency_s": mean(latencies),
        "mean_tokens": mean(tokens),
        "mean_repair_count": mean(repairs),
        "mean_cost": mean(costs),
        "finite_metric_inputs": all(
            math.isfinite(value)
            for values in (binding_scores, accepted, latencies, tokens, repairs, costs)
            for value in values
        ),
    }
