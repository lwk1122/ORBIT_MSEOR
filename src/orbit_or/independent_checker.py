"""Direct indexed-IR checker that does not parse the compiled LP artifact."""

from __future__ import annotations

import math
from typing import Any

from .optimization import (
    _indexed_add_coeffs,
    _indexed_alias_sets,
    _indexed_expression,
    _indexed_index_set_names,
    _indexed_iter_contexts,
    _indexed_normalize_variable_indices,
    _indexed_scalar_name,
    _indexed_set_values,
)


def check_indexed_ir_solution(
    indexed_ir: dict[str, Any],
    *,
    variable_values: dict[str, Any],
    objective_value: float | None,
    tolerance: float = 1e-7,
) -> dict[str, Any]:
    """Recompute objective and constraints directly from materialized typed IR."""
    try:
        values = {str(name): float(value) for name, value in variable_values.items()}
        sets = {
            str(name): _indexed_set_values(raw)
            for name, raw in (indexed_ir.get("sets") or {}).items()
        }
        parameters = dict(indexed_ir.get("parameters") or {})
        aliases = _indexed_alias_sets(indexed_ir)
        declarations = {
            str(item.get("symbol") or item.get("name")): _indexed_normalize_variable_indices(
                item,
                sets=sets,
                aliases=aliases,
            )
            for item in indexed_ir.get("variables") or []
            if isinstance(item, dict) and (item.get("symbol") or item.get("name"))
        }
        objective = indexed_ir.get("objective") or {}
        objective_coefficients, objective_constant = _indexed_expression(
            objective,
            sets=sets,
            parameters=parameters,
            variables=declarations,
            context={},
        )
        required_variables = set(objective_coefficients)
        recomputed_objective = objective_constant + sum(
            coefficient * values.get(name, 0.0)
            for name, coefficient in objective_coefficients.items()
        )
        objective_gap = (
            abs(recomputed_objective - float(objective_value))
            if objective_value is not None
            else math.inf
        )

        constraint_rows: list[dict[str, Any]] = []
        for constraint in indexed_ir.get("constraints") or []:
            if not isinstance(constraint, dict):
                raise ValueError("Indexed checker received a non-object constraint")
            for_each = {
                str(key): str(value)
                for key, value in dict(constraint.get("for_each") or {}).items()
            }
            contexts = (
                _indexed_iter_contexts(
                    for_each,
                    sets=sets,
                    base_context={},
                    where=constraint.get("where"),
                )
                if for_each
                else [{}]
            )
            for context in contexts:
                lhs_expression = (
                    {"terms": constraint.get("terms") or []}
                    if constraint.get("terms") is not None
                    else constraint.get("lhs")
                    if isinstance(constraint.get("lhs"), dict)
                    else {"terms": constraint.get("lhs") or []}
                )
                left_coefficients, left_constant = _indexed_expression(
                    lhs_expression,
                    sets=sets,
                    parameters=parameters,
                    variables=declarations,
                    context=context,
                )
                right_coefficients, right_constant = _indexed_expression(
                    constraint.get("rhs", 0.0),
                    sets=sets,
                    parameters=parameters,
                    variables=declarations,
                    context=context,
                )
                coefficients = dict(left_coefficients)
                _indexed_add_coeffs(
                    coefficients,
                    {name: -value for name, value in right_coefficients.items()},
                )
                required_variables.update(coefficients)
                lhs = left_constant - right_constant + sum(
                    coefficient * values.get(name, 0.0)
                    for name, coefficient in coefficients.items()
                )
                sense = str(
                    constraint.get("sense")
                    or constraint.get("operator")
                    or "<="
                )
                violation = (
                    max(0.0, lhs)
                    if sense == "<="
                    else max(0.0, -lhs)
                    if sense == ">="
                    else abs(lhs)
                )
                suffix = [context[key] for key in for_each if key in context]
                constraint_rows.append(
                    {
                        "name": _indexed_scalar_name(
                            str(constraint.get("name") or "c"), suffix
                        ),
                        "sense": sense,
                        "normalized_lhs": lhs,
                        "violation": violation,
                    }
                )

        declared_variables: dict[str, str] = {}
        for symbol, declaration in declarations.items():
            index_sets = _indexed_index_set_names(
                declaration.get("indices") or declaration.get("indexes") or []
            )
            contexts = [{}]
            for set_name in index_sets:
                contexts = [
                    {**context, set_name: item}
                    for context in contexts
                    for item in sets.get(set_name, [])
                ]
            for context in contexts:
                scalar = _indexed_scalar_name(
                    symbol, [context[name] for name in index_sets]
                )
                declared_variables[scalar] = str(
                    declaration.get("domain") or "continuous"
                ).casefold()
        missing_variables = sorted(required_variables - set(values))
        domain_violations: dict[str, str] = {}
        for name, domain in declared_variables.items():
            value = values.get(name)
            if value is None:
                continue
            if "free" not in domain and value < -tolerance:
                domain_violations[name] = "negative_nonfree_value"
            elif any(token in domain for token in ("integer", "binary", "bool")) and abs(value - round(value)) > tolerance:
                domain_violations[name] = "integrality_violation"
            elif any(token in domain for token in ("binary", "bool")) and round(value) not in {0, 1}:
                domain_violations[name] = "binary_domain_violation"

        max_violation = max(
            [float(row["violation"]) for row in constraint_rows] or [0.0]
        )
        passed = (
            not missing_variables
            and not domain_violations
            and objective_gap <= tolerance
            and max_violation <= tolerance
        )
        return {
            "status": "passed" if passed else "failed",
            "checker_type": "indexed_ir_simulator",
            "objective_value": recomputed_objective,
            "objective_gap": objective_gap,
            "max_violation": max_violation,
            "missing_variables": missing_variables,
            "domain_violations": domain_violations,
            "constraints": constraint_rows[:500],
        }
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        return {
            "status": "failed",
            "checker_type": "indexed_ir_simulator",
            "objective_value": None,
            "objective_gap": None,
            "max_violation": None,
            "message": f"{type(exc).__name__}: {exc}",
        }

