"""Model contracts, deterministic acceptance checks, and lifecycle records."""

from __future__ import annotations

import hashlib
import difflib
import json
import math
import re
from typing import Any

from . import api
from .db import get_db
from .problem_profile import profile_or_problem_text


DEFAULT_TOLERANCE = 1e-7
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_OBJECTIVE_MAX_RE = re.compile(r"\b(?:maximize|maximise|maximum|maximization|profit|revenue)\b", re.IGNORECASE)
_OBJECTIVE_MIN_RE = re.compile(r"\b(?:minimize|minimise|minimum|minimization|cost|time|distance|waste)\b", re.IGNORECASE)
_CONSTRAINT_RE = re.compile(
    r"(?:<=|>=|=|≤|≥|\bat\s+least\b|\bat\s+most\b|\bno\s+more\s+than\b|"
    r"\bno\s+less\s+than\b|\bmust\b|\brequire[sd]?\b|\bcapacity\b|\bdemand\b|"
    r"\bcannot\b|\bonly\s+if\b|\bsubject\s+to\b)",
    re.IGNORECASE,
)
_DOMAIN_RE = re.compile(r"\b(binary|integer|integral|nonnegative|non-negative|continuous|free)\b", re.IGNORECASE)
_INDEXED_RE = re.compile(r"\b(?:for\s+each|each|every|for\s+all|per\s+(?:period|day|week|month|scenario))\b", re.IGNORECASE)
_UNIT_RE = re.compile(
    r"(?<![A-Za-z_])(?:\d+(?:\.\d*)?|\.\d+)\s*"
    r"(kg|kilograms?|g|grams?|tons?|tonnes?|units?|items?|hours?|minutes?|"
    r"days?|weeks?|months?|years?|km|kilometers?|miles?|usd|dollars?|yuan|rmb|%)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "each", "for", "from",
    "in", "is", "it", "must", "of", "on", "or", "should", "than", "that",
    "the", "to", "with",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _canonical(value: Any) -> str:
    return " ".join(str(value or "").casefold().replace("≤", "<=").replace("≥", ">=").split())


def _source_fragments(text: str) -> list[str]:
    fragments: list[str] = []
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped or re.fullmatch(r"\|?[-:| ]+\|?", stripped):
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            continue
        for fragment in re.split(r"(?<=[.!?;])\s+|\n+", stripped):
            cleaned = fragment.strip(" -\t")
            if cleaned:
                fragments.append(cleaned)
    return fragments


def _sense(text: str) -> str | None:
    canonical = _canonical(text)
    if ">=" in canonical or re.search(r"\b(?:at least|no less than)\b", canonical):
        return ">="
    if "<=" in canonical or re.search(r"\b(?:at most|no more than)\b", canonical):
        return "<="
    if re.search(r"(?<![<>!])=(?!=)", canonical):
        return "="
    return None


def _keywords(text: str) -> list[str]:
    return sorted(
        {
            word.casefold()
            for word in _WORD_RE.findall(text)
            if len(word) >= 4 and word.casefold() not in _STOPWORDS
        }
    )[:16]


def build_requirement_ledger(source_text: str) -> list[dict[str, Any]]:
    """Extract only high-observability requirements from the submitted text."""
    requirements: list[dict[str, Any]] = []
    text = str(source_text or "")
    max_match = _OBJECTIVE_MAX_RE.search(text)
    min_match = _OBJECTIVE_MIN_RE.search(text)
    if max_match and not min_match:
        objective_sense = "maximize"
    elif min_match and not max_match:
        objective_sense = "minimize"
    else:
        objective_sense = None
    if objective_sense:
        requirements.append(
            {
                "requirement_key": "objective:sense",
                "requirement_type": "objective",
                "natural_text": f"Objective sense must be {objective_sense}.",
                "expected": {"sense": objective_sense},
                "confidence": 0.98,
            }
        )

    constraint_index = 0
    domain_index = 0
    for fragment in _source_fragments(text):
        if _CONSTRAINT_RE.search(fragment):
            constraint_index += 1
            numbers = [float(value) for value in _NUMBER_RE.findall(fragment)]
            explicit_sense = _sense(fragment)
            comparator_count = len(
                re.findall(
                    r"<=|>=|=|≤|≥|\bat\s+least\b|\bat\s+most\b|"
                    r"\bno\s+more\s+than\b|\bno\s+less\s+than\b",
                    fragment,
                    re.IGNORECASE,
                )
            )
            # Only a short, single-comparator statement is safe enough to be
            # a blocking contract. Compound prose remains visible as a warning.
            confidence = (
                0.96
                if explicit_sense
                and comparator_count == 1
                and 1 <= len(numbers) <= 2
                and len(fragment) <= 240
                else 0.78
                if explicit_sense and numbers
                else 0.68
            )
            requirements.append(
                {
                    "requirement_key": f"constraint:{constraint_index}:{hashlib.sha256(fragment.encode()).hexdigest()[:10]}",
                    "requirement_type": "constraint",
                    "natural_text": fragment,
                    "expected": {
                        "sense": explicit_sense,
                        "numbers": numbers,
                        "keywords": _keywords(fragment),
                        "indexed": bool(_INDEXED_RE.search(fragment)),
                        "units": sorted(
                            {match.casefold() for match in _UNIT_RE.findall(fragment)}
                        ),
                    },
                    "confidence": confidence,
                }
            )
        domains = sorted({match.casefold() for match in _DOMAIN_RE.findall(fragment)})
        if domains:
            domain_index += 1
            requirements.append(
                {
                    "requirement_key": f"domain:{domain_index}:{hashlib.sha256(fragment.encode()).hexdigest()[:10]}",
                    "requirement_type": "domain",
                    "natural_text": fragment,
                    "expected": {"domains": domains, "keywords": _keywords(fragment)},
                    "confidence": 0.82,
                }
            )
    return requirements


def persist_requirement_ledger(
    *,
    problem_id: int,
    topic_id: int,
    source_text: str,
    source_refs: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    requirements = build_requirement_ledger(source_text)
    persisted: list[dict[str, Any]] = []
    with get_db() as conn:
        for requirement in requirements:
            conn.execute(
                """
                INSERT OR IGNORE INTO ModelRequirement (
                    problem_id, topic_id, requirement_key, requirement_type,
                    natural_text, expected_json, source_refs_json, confidence,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')
                """,
                (
                    problem_id,
                    topic_id,
                    requirement["requirement_key"],
                    requirement["requirement_type"],
                    requirement["natural_text"],
                    _json(requirement["expected"]),
                    _json(list(source_refs)),
                    float(requirement["confidence"]),
                ),
            )
            row = conn.execute(
                "SELECT * FROM ModelRequirement WHERE problem_id = ? AND requirement_key = ?",
                (problem_id, requirement["requirement_key"]),
            ).fetchone()
            if row:
                persisted.append(dict(row))
    return persisted


def get_requirements(problem_id: int) -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM ModelRequirement WHERE problem_id = ? ORDER BY id ASC",
            (problem_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _parse_expected(requirement: dict[str, Any]) -> dict[str, Any]:
    direct = requirement.get("expected")
    if isinstance(direct, dict):
        return direct
    try:
        value = json.loads(str(requirement.get("expected_json") or "{}"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _constraint_match(
    expected: dict[str, Any],
    constraints: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, float]:
    expected_numbers = [float(value) for value in expected.get("numbers") or []]
    expected_keywords = set(expected.get("keywords") or [])
    expected_sense = expected.get("sense")
    best: dict[str, Any] | None = None
    best_score = 0.0
    for constraint in constraints:
        serialized = _canonical(_json(constraint))
        candidate_numbers = [float(value) for value in _NUMBER_RE.findall(serialized)]
        number_hits = sum(
            1
            for expected_value in expected_numbers
            if any(math.isclose(expected_value, candidate, rel_tol=1e-9, abs_tol=1e-9) for candidate in candidate_numbers)
        )
        candidate_keywords = set(_keywords(serialized))
        keyword_hits = len(expected_keywords & candidate_keywords)
        sense = str(constraint.get("sense") or constraint.get("operator") or "")
        sense_score = 1.0 if not expected_sense or sense == expected_sense else 0.0
        number_score = number_hits / len(expected_numbers) if expected_numbers else 0.5
        keyword_score = keyword_hits / len(expected_keywords) if expected_keywords else 0.5
        score = 0.5 * number_score + 0.3 * keyword_score + 0.2 * sense_score
        if score > best_score:
            best_score = score
            best = constraint
    return best, best_score


def _parameter_references(value: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(value, dict):
        if value.get("parameter"):
            names.add(str(value["parameter"]))
        for child in value.values():
            names.update(_parameter_references(child))
    elif isinstance(value, list):
        for child in value:
            names.update(_parameter_references(child))
    return names


def _component_trace(
    component: dict[str, Any] | None,
    *,
    component_type: str,
    binding_report: dict[str, Any],
) -> dict[str, Any]:
    component = component or {}
    parameters = sorted(_parameter_references(component))
    binding_by_parameter = {
        str(row.get("parameter_name")): row
        for row in binding_report.get("records") or []
    }
    data_sources = sorted(
        {
            ref
            for name in parameters
            for ref in (binding_by_parameter.get(name) or {}).get("source_refs") or []
        }
    )
    name = str(component.get("name") or component_type)
    return {
        "ir_component": f"{component_type}:{name}",
        "parameters": parameters,
        "data_sources": data_sources,
        "solver_references": (
            [f"row_prefix:{name}"]
            if component_type == "constraint"
            else ["objective_row", "columns:decision_variables"]
            if component_type == "objective"
            else ["columns:decision_variables"]
        ),
    }


def evaluate_model_diff(
    *,
    indexed_ir: dict[str, Any],
    requirements: list[dict[str, Any]],
    binding_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    objective = indexed_ir.get("objective") or {}
    constraints = [item for item in indexed_ir.get("constraints") or [] if isinstance(item, dict)]
    variables = [item for item in indexed_ir.get("variables") or [] if isinstance(item, dict)]
    binding_report = binding_report or {"status": "valid", "issues": [], "records": []}
    matched_constraint_names: set[str] = set()
    for requirement in requirements:
        expected = _parse_expected(requirement)
        requirement_type = str(requirement.get("requirement_type") or "")
        confidence = float(requirement.get("confidence") or 0.0)
        component_key: str | None = None
        differences: dict[str, Any] = {}
        if requirement_type == "objective":
            actual = str(objective.get("sense") or objective.get("direction") or "").casefold()
            wanted = str(expected.get("sense") or "").casefold()
            if actual == wanted:
                status, severity = "matched", "info"
            else:
                status, severity = "conflict", "error"
                differences = {"expected": wanted, "actual": actual}
            component_key = "objective"
            differences["trace"] = _component_trace(
                objective,
                component_type="objective",
                binding_report=binding_report,
            )
        elif requirement_type == "constraint":
            match, score = _constraint_match(expected, constraints)
            component_key = str((match or {}).get("name") or "") or None
            if component_key:
                matched_constraint_names.add(component_key)
            serialized_match = _canonical(_json(match or {}))
            actual_numbers = [float(value) for value in _NUMBER_RE.findall(serialized_match)]
            missing_numbers = [
                value
                for value in expected.get("numbers") or []
                if not any(
                    math.isclose(float(value), actual, rel_tol=1e-9, abs_tol=1e-9)
                    for actual in actual_numbers
                )
            ]
            actual_sense = str((match or {}).get("sense") or (match or {}).get("operator") or "")
            expected_sense = str(expected.get("sense") or "")
            index_mismatch = bool(expected.get("indexed")) and not bool((match or {}).get("for_each"))
            differences = {
                "match_score": round(score, 3),
                "expected": expected,
                "actual_sense": actual_sense,
                "missing_numbers": missing_numbers,
                "index_mismatch": index_mismatch,
                "trace": _component_trace(
                    match,
                    component_type="constraint",
                    binding_report=binding_report,
                ),
            }
            if match is not None and expected_sense and actual_sense != expected_sense:
                status = "conflict"
                severity = "error" if confidence >= 0.95 else "warning"
                differences["difference_type"] = "constraint_sense"
            elif match is not None and missing_numbers:
                status = "conflict"
                severity = "error" if confidence >= 0.95 else "warning"
                differences["difference_type"] = "coefficient_or_rhs"
            elif score >= 0.72:
                status, severity = "matched", "info"
                if index_mismatch:
                    status, severity = "partial", "warning"
                    differences["difference_type"] = "index_scope"
            elif score >= 0.45:
                status, severity = "partial", "warning"
            else:
                status = "missing"
                severity = "error" if confidence >= 0.85 else "warning"
        elif requirement_type == "domain":
            declared = " ".join(str(item.get("domain") or "") for item in variables).casefold()
            missing = [domain for domain in expected.get("domains") or [] if domain not in declared]
            differences = {"expected_domains": expected.get("domains") or [], "missing": missing}
            if not missing:
                status, severity = "matched", "info"
            else:
                status, severity = "partial", "warning"
            differences["trace"] = {
                "ir_component": "variables:*",
                "data_sources": [],
                "solver_references": ["columns:decision_variables"],
            }
        else:
            status, severity = "not_evaluated", "warning"
        rows.append(
            {
                "requirement_id": requirement.get("id"),
                "requirement_key": requirement.get("requirement_key"),
                "component_key": component_key,
                "match_status": status,
                "severity": severity,
                "differences": differences,
                "source_refs_json": requirement.get("source_refs_json"),
            }
        )

    for issue in binding_report.get("issues") or []:
        rows.append(
            {
                "requirement_id": None,
                "requirement_key": "data_binding",
                "component_key": None,
                "match_status": "conflict",
                "severity": str(issue.get("severity") or "error"),
                "differences": issue,
                "source_refs_json": None,
            }
        )
    variable_symbols = [str(item.get("symbol") or "") for item in variables]
    duplicate_variables = sorted(
        {symbol for symbol in variable_symbols if symbol and variable_symbols.count(symbol) > 1}
    )
    referenced_variables = {
        str(term.get("variable") or "")
        for component in [objective, *constraints]
        for term in component.get("terms") or []
        if isinstance(term, dict) and term.get("variable")
    }
    undefined_variables = sorted(referenced_variables - set(variable_symbols))
    if duplicate_variables or undefined_variables:
        rows.append(
            {
                "requirement_id": None,
                "requirement_key": "model_structure:variables",
                "component_key": None,
                "match_status": "conflict",
                "severity": "error",
                "differences": {
                    "difference_type": "variable_structure",
                    "duplicate_variables": duplicate_variables,
                    "undefined_variables": undefined_variables,
                    "trace": {"solver_references": ["columns:decision_variables"]},
                },
                "source_refs_json": None,
            }
        )
    error_count = sum(1 for row in rows if row["severity"] == "error" and row["match_status"] != "matched")
    warning_count = sum(1 for row in rows if row["severity"] == "warning" and row["match_status"] != "matched")
    evaluated = [row for row in rows if row["match_status"] != "not_evaluated"]
    matched = sum(1 for row in evaluated if row["match_status"] == "matched")
    return {
        "status": "invalid" if error_count else "valid",
        "rows": rows,
        "summary": {
            "requirements": len(requirements),
            "evaluated": len(evaluated),
            "matched": matched,
            "coverage": round(matched / len(evaluated), 4) if evaluated else 1.0,
            "errors": error_count,
            "warnings": warning_count,
            "binding_status": binding_report.get("status") or "unknown",
            "declared_variables": len(variable_symbols),
            "declared_constraints": len(constraints),
            "unmapped_constraints": sorted(
                str(item.get("name") or "")
                for item in constraints
                if str(item.get("name") or "") not in matched_constraint_names
            ),
        },
    }


def evaluate_template_model_diff(
    *,
    requirements: list[dict[str, Any]],
    template_id: str,
    confidence: float,
) -> dict[str, Any]:
    """Record requirement coverage delegated to a high-confidence parser template."""
    rows = [
        {
            "requirement_id": requirement.get("id"),
            "requirement_key": requirement.get("requirement_key"),
            "component_key": template_id,
            "match_status": "template_guardrail",
            "severity": "info" if confidence >= 0.8 else "warning",
            "differences": {
                "validator": "deterministic_template",
                "template_id": template_id,
                "confidence": confidence,
            },
            "source_refs_json": requirement.get("source_refs_json"),
        }
        for requirement in requirements
    ]
    return {
        "status": "valid" if confidence >= 0.8 else "invalid",
        "rows": rows,
        "summary": {
            "requirements": len(requirements),
            "evaluated": len(requirements),
            "matched": len(requirements) if confidence >= 0.8 else 0,
            "coverage": 1.0 if confidence >= 0.8 else 0.0,
            "errors": 0 if confidence >= 0.8 else 1,
            "warnings": 0,
            "binding_status": "not_applicable",
        },
    }


def persist_model_diff(
    *,
    problem_id: int,
    topic_id: int,
    model_ir_id: int | None,
    report: dict[str, Any],
) -> list[int]:
    ids: list[int] = []
    with get_db() as conn:
        for row in report.get("rows") or []:
            cursor = conn.execute(
                """
                INSERT INTO ModelDiff (
                    problem_id, topic_id, model_ir_id, requirement_id,
                    component_key, match_status, severity, differences_json,
                    source_refs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    problem_id,
                    topic_id,
                    model_ir_id,
                    row.get("requirement_id"),
                    row.get("component_key"),
                    row.get("match_status"),
                    row.get("severity"),
                    _json(row.get("differences") or {}),
                    row.get("source_refs_json"),
                ),
            )
            ids.append(int(cursor.lastrowid))
    return ids


def _constraint_violation(constraint: dict[str, Any], values: dict[str, float]) -> float:
    lhs = sum(float(coefficient) * float(values.get(variable, 0.0)) for variable, coefficient in (constraint.get("coeffs") or {}).items())
    rhs = float(constraint.get("rhs") or 0.0)
    operator = constraint.get("operator")
    if operator == "<=":
        return max(0.0, lhs - rhs)
    if operator == ">=":
        return max(0.0, rhs - lhs)
    return abs(lhs - rhs)


def run_lp_acceptance_tests(
    *,
    parsed: Any,
    objective_value: float | None,
    variable_values: dict[str, Any],
    model_diff: dict[str, Any] | None = None,
    binding_report: dict[str, Any] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    values = {str(key): float(value) for key, value in variable_values.items()}
    tests: list[dict[str, Any]] = []
    missing_variables = [name for name in parsed.variables if name not in values]
    tests.append(
        {
            "test_key": "solution:variables_complete",
            "test_type": "solution_completeness",
            "severity": "error",
            "status": "passed" if not missing_variables else "failed",
            "definition": {"variables": list(parsed.variables)},
            "observed": {"missing": missing_variables},
            "message": "All model variables have returned values." if not missing_variables else f"Missing solution variables: {missing_variables}",
            "tolerance": tolerance,
        }
    )
    recomputed = sum(float(coefficient) * values.get(variable, 0.0) for variable, coefficient in zip(parsed.variables, parsed.objective))
    objective_gap = abs(recomputed - float(objective_value)) if objective_value is not None else math.inf
    tests.append(
        {
            "test_key": "solution:objective_recomputed",
            "test_type": "objective_recomputation",
            "severity": "error",
            "status": "passed" if objective_gap <= tolerance else "failed",
            "definition": {"direction": parsed.direction},
            "observed": {"reported": objective_value, "recomputed": recomputed, "absolute_gap": objective_gap},
            "message": "Objective value was independently recomputed from the decision vector.",
            "tolerance": tolerance,
        }
    )
    violations = [_constraint_violation(constraint, values) for constraint in parsed.constraints]
    max_constraint_violation = max(violations, default=0.0)
    tests.append(
        {
            "test_key": "solution:constraints",
            "test_type": "constraint_feasibility",
            "severity": "error",
            "status": "passed" if max_constraint_violation <= tolerance else "failed",
            "definition": {"constraint_count": len(parsed.constraints)},
            "observed": {"max_violation": max_constraint_violation, "violations": violations[:100]},
            "message": "All scalarized constraints satisfy the acceptance tolerance.",
            "tolerance": tolerance,
        }
    )
    bound_violations: dict[str, float] = {}
    integrality_violations: dict[str, float] = {}
    for index, variable in enumerate(parsed.variables):
        value = values.get(variable, 0.0)
        lower, upper = parsed.bounds[index]
        violation = 0.0
        if lower is not None:
            violation = max(violation, float(lower) - value)
        if upper is not None:
            violation = max(violation, value - float(upper))
        if violation > tolerance:
            bound_violations[variable] = violation
        if parsed.integrality[index]:
            gap = abs(value - round(value))
            if gap > tolerance:
                integrality_violations[variable] = gap
    tests.extend(
        [
            {
                "test_key": "solution:bounds",
                "test_type": "bound_feasibility",
                "severity": "error",
                "status": "passed" if not bound_violations else "failed",
                "definition": {},
                "observed": {"violations": bound_violations},
                "message": "Variable bounds were checked independently.",
                "tolerance": tolerance,
            },
            {
                "test_key": "solution:integrality",
                "test_type": "integrality",
                "severity": "error",
                "status": "passed" if not integrality_violations else "failed",
                "definition": {},
                "observed": {"violations": integrality_violations},
                "message": "Integer and binary values satisfy integrality tolerance.",
                "tolerance": tolerance,
            },
        ]
    )
    for key, report, test_type in (
        ("model:model_diff", model_diff or {"status": "valid"}, "semantic_contract"),
        ("data:binding", binding_report or {"status": "valid"}, "data_binding"),
    ):
        tests.append(
            {
                "test_key": key,
                "test_type": test_type,
                "severity": "error",
                "status": "passed" if report.get("status") == "valid" else "failed",
                "definition": {},
                "observed": report.get("summary") or {"status": report.get("status")},
                "message": f"{test_type} gate status: {report.get('status') or 'unknown'}.",
                "tolerance": tolerance,
            }
        )
    failed = [test for test in tests if test["severity"] == "error" and test["status"] != "passed"]
    return {
        "status": "passed" if not failed else "failed",
        "tests": tests,
        "summary": {
            "total": len(tests),
            "passed": sum(1 for test in tests if test["status"] == "passed"),
            "failed": len(failed),
            "max_constraint_violation": max_constraint_violation,
            "objective_gap": objective_gap,
        },
    }


def run_template_acceptance_tests(
    *,
    status: str,
    objective_value: Any,
    variable_values: dict[str, Any],
    confidence: float,
) -> dict[str, Any]:
    checks = [
        {
            "test_key": "template:optimal_status",
            "test_type": "template_status",
            "severity": "error",
            "status": "passed" if status == "optimal" else "failed",
            "definition": {"expected": "optimal"},
            "observed": {"status": status},
            "message": "Deterministic template returned an optimal terminal status.",
            "tolerance": 0.0,
        },
        {
            "test_key": "template:finite_objective",
            "test_type": "objective_recomputation",
            "severity": "error",
            "status": "passed" if isinstance(objective_value, (int, float)) and math.isfinite(float(objective_value)) else "failed",
            "definition": {},
            "observed": {"objective_value": objective_value},
            "message": "Template objective is finite.",
            "tolerance": DEFAULT_TOLERANCE,
        },
        {
            "test_key": "template:confidence",
            "test_type": "routing_confidence",
            "severity": "error",
            "status": "passed" if confidence >= 0.8 else "failed",
            "definition": {"minimum": 0.8},
            "observed": {"confidence": confidence, "variable_count": len(variable_values)},
            "message": "Template route meets the high-confidence threshold.",
            "tolerance": 0.0,
        },
    ]
    failed = [test for test in checks if test["status"] != "passed"]
    return {
        "status": "passed" if not failed else "failed",
        "tests": checks,
        "summary": {"total": len(checks), "passed": len(checks) - len(failed), "failed": len(failed)},
    }


def persist_acceptance_report(
    *,
    problem_id: int,
    topic_id: int,
    artifact_id: int | None,
    solver_run_id: int | None,
    report: dict[str, Any],
) -> list[int]:
    run_ids: list[int] = []
    with get_db() as conn:
        for test in report.get("tests") or []:
            conn.execute(
                """
                INSERT OR IGNORE INTO AcceptanceTest (
                    problem_id, topic_id, artifact_id, test_key, test_type,
                    definition_json, severity, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'deterministic')
                """,
                (
                    problem_id,
                    topic_id,
                    artifact_id,
                    test["test_key"],
                    test["test_type"],
                    _json(test.get("definition") or {}),
                    test.get("severity") or "error",
                ),
            )
            row = conn.execute(
                """
                SELECT id FROM AcceptanceTest
                WHERE problem_id = ? AND artifact_id IS ? AND test_key = ?
                """,
                (problem_id, artifact_id, test["test_key"]),
            ).fetchone()
            if not row:
                continue
            cursor = conn.execute(
                """
                INSERT INTO AcceptanceTestRun (
                    acceptance_test_id, solver_run_id, status, observed_json,
                    message, tolerance
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(row["id"]),
                    solver_run_id,
                    test["status"],
                    _json(test.get("observed") or {}),
                    test.get("message"),
                    test.get("tolerance"),
                ),
            )
            run_ids.append(int(cursor.lastrowid))
    return run_ids


def persist_independent_check(
    *,
    problem_id: int,
    topic_id: int,
    artifact_id: int | None,
    solver_run_id: int | None,
    checker_type: str,
    status: str,
    objective_value: float | None,
    max_violation: float | None,
    details: dict[str, Any],
) -> int:
    with get_db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO IndependentCheck (
                problem_id, topic_id, artifact_id, solver_run_id, checker_type,
                status, objective_value, max_violation, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                problem_id,
                topic_id,
                artifact_id,
                solver_run_id,
                checker_type,
                status,
                objective_value,
                max_violation,
                _json(details),
            ),
        )
        return int(cursor.lastrowid)


def create_model_revision(
    *,
    topic_id: int,
    request_text: str,
    action: str = "build",
    parent_topic_id: int | None = None,
    data_asset_ids: list[int] | None = None,
) -> int:
    with get_db() as conn:
        parent = None
        if parent_topic_id is not None:
            parent = conn.execute(
                "SELECT * FROM ModelRevision WHERE topic_id = ? ORDER BY id DESC LIMIT 1",
                (parent_topic_id,),
            ).fetchone()
        revision_no = int(parent["revision_no"]) + 1 if parent else 1
        cursor = conn.execute(
            """
            INSERT INTO ModelRevision (
                topic_id, parent_topic_id, parent_revision_id, revision_no,
                action, request_text, data_asset_ids_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'created')
            """,
            (
                topic_id,
                parent_topic_id,
                int(parent["id"]) if parent else None,
                revision_no,
                action,
                request_text,
                _json(data_asset_ids or []),
            ),
        )
        return int(cursor.lastrowid)


def finalize_model_revision(
    *,
    topic_id: int,
    problem_id: int | None,
    model_ir_id: int | None,
    artifact_id: int | None,
    solver_run_id: int | None,
    status: str,
    change_summary: dict[str, Any] | None = None,
) -> None:
    with get_db() as conn:
        conn.execute(
            """
            UPDATE ModelRevision
            SET problem_id = ?, model_ir_id = ?, artifact_id = ?, solver_run_id = ?,
                status = ?, change_summary_json = ?
            WHERE id = (SELECT id FROM ModelRevision WHERE topic_id = ? ORDER BY id DESC LIMIT 1)
            """,
            (
                problem_id,
                model_ir_id,
                artifact_id,
                solver_run_id,
                status,
                _json(change_summary or {}),
                topic_id,
            ),
        )


def get_lifecycle_snapshot(topic_id: int) -> dict[str, Any]:
    with get_db() as conn:
        current = conn.execute(
            "SELECT * FROM ModelRevision WHERE topic_id = ? ORDER BY id DESC LIMIT 1",
            (topic_id,),
        ).fetchone()
        if not current:
            return {"current": None, "history": []}
        history = [dict(current)]
        parent_revision_id = current["parent_revision_id"]
        while parent_revision_id is not None:
            parent = conn.execute(
                "SELECT * FROM ModelRevision WHERE id = ?",
                (int(parent_revision_id),),
            ).fetchone()
            if not parent:
                break
            history.append(dict(parent))
            parent_revision_id = parent["parent_revision_id"]
    history.reverse()
    return {"current": dict(current), "history": history}


def get_revision_comparison(topic_id: int) -> dict[str, Any]:
    lifecycle = get_lifecycle_snapshot(topic_id)
    current = lifecycle.get("current")
    if not current or not current.get("parent_revision_id"):
        return {
            "available": False,
            "revision_no": (current or {}).get("revision_no"),
            "artifact_diff": [],
            "objective_delta": None,
            "data_changes": {},
        }
    with get_db() as conn:
        parent = conn.execute(
            "SELECT * FROM ModelRevision WHERE id = ?",
            (int(current["parent_revision_id"]),),
        ).fetchone()
        current_artifact = conn.execute(
            "SELECT content FROM OptimizationArtifact WHERE id = ?",
            (current.get("artifact_id"),),
        ).fetchone() if current.get("artifact_id") else None
        parent_artifact = conn.execute(
            "SELECT content FROM OptimizationArtifact WHERE id = ?",
            (parent["artifact_id"],),
        ).fetchone() if parent and parent["artifact_id"] else None
        current_run = conn.execute(
            "SELECT objective_value, variable_values_json, status FROM SolverRun WHERE id = ?",
            (current.get("solver_run_id"),),
        ).fetchone() if current.get("solver_run_id") else None
        parent_run = conn.execute(
            "SELECT objective_value, variable_values_json, status FROM SolverRun WHERE id = ?",
            (parent["solver_run_id"],),
        ).fetchone() if parent and parent["solver_run_id"] else None
        current_assets = conn.execute(
            "SELECT source_name, source_hash, row_count FROM DataAsset WHERE topic_id = ? ORDER BY source_name",
            (int(current["topic_id"]),),
        ).fetchall()
        parent_assets = conn.execute(
            "SELECT source_name, source_hash, row_count FROM DataAsset WHERE topic_id = ? ORDER BY source_name",
            (int(parent["topic_id"]),),
        ).fetchall() if parent else []

    old_content = str(parent_artifact["content"] if parent_artifact else "")
    new_content = str(current_artifact["content"] if current_artifact else "")
    artifact_diff = list(
        difflib.unified_diff(
            old_content.splitlines(),
            new_content.splitlines(),
            fromfile=f"revision_{int(current['revision_no']) - 1}",
            tofile=f"revision_{current['revision_no']}",
            lineterm="",
        )
    )[:500]
    old_objective = parent_run["objective_value"] if parent_run else None
    new_objective = current_run["objective_value"] if current_run else None
    objective_delta = (
        float(new_objective) - float(old_objective)
        if old_objective is not None and new_objective is not None
        else None
    )
    old_assets = {row["source_name"]: dict(row) for row in parent_assets}
    new_assets = {row["source_name"]: dict(row) for row in current_assets}
    return {
        "available": True,
        "parent_topic_id": int(parent["topic_id"]) if parent else None,
        "revision_no": int(current["revision_no"]),
        "artifact_diff": artifact_diff,
        "objective_delta": objective_delta,
        "previous_solution": dict(parent_run) if parent_run else None,
        "current_solution": dict(current_run) if current_run else None,
        "data_changes": {
            "added": sorted(set(new_assets) - set(old_assets)),
            "removed": sorted(set(old_assets) - set(new_assets)),
            "changed": sorted(
                name
                for name in set(old_assets) & set(new_assets)
                if old_assets[name]["source_hash"] != new_assets[name]["source_hash"]
            ),
        },
    }


def get_assurance_snapshot(problem_id: int) -> dict[str, Any]:
    with get_db() as conn:
        requirements = conn.execute(
            "SELECT * FROM ModelRequirement WHERE problem_id = ? ORDER BY id ASC",
            (problem_id,),
        ).fetchall()
        diffs = conn.execute(
            "SELECT * FROM ModelDiff WHERE problem_id = ? ORDER BY id ASC",
            (problem_id,),
        ).fetchall()
        tests = conn.execute(
            """
            SELECT AcceptanceTest.*, AcceptanceTestRun.id AS run_id,
                   AcceptanceTestRun.solver_run_id, AcceptanceTestRun.status AS run_status,
                   AcceptanceTestRun.observed_json, AcceptanceTestRun.message,
                   AcceptanceTestRun.tolerance
            FROM AcceptanceTest
            LEFT JOIN AcceptanceTestRun
              ON AcceptanceTestRun.id = (
                SELECT id FROM AcceptanceTestRun latest
                WHERE latest.acceptance_test_id = AcceptanceTest.id
                ORDER BY id DESC LIMIT 1
              )
            WHERE AcceptanceTest.problem_id = ?
            ORDER BY AcceptanceTest.id ASC
            """,
            (problem_id,),
        ).fetchall()
        independent = conn.execute(
            "SELECT * FROM IndependentCheck WHERE problem_id = ? ORDER BY id DESC",
            (problem_id,),
        ).fetchall()
    diff_rows = [dict(row) for row in diffs]
    acceptance_rows = [dict(row) for row in tests]
    return {
        "requirements": [dict(row) for row in requirements],
        "model_diff": diff_rows,
        "model_diff_summary": {
            "total": len(diff_rows),
            "errors": sum(1 for row in diff_rows if row.get("severity") == "error" and row.get("match_status") != "matched"),
            "warnings": sum(1 for row in diff_rows if row.get("severity") == "warning" and row.get("match_status") != "matched"),
            "matched": sum(1 for row in diff_rows if row.get("match_status") == "matched"),
        },
        "acceptance_tests": acceptance_rows,
        "acceptance_summary": {
            "total": len(acceptance_rows),
            "passed": sum(1 for row in acceptance_rows if row.get("run_status") == "passed"),
            "failed": sum(1 for row in acceptance_rows if row.get("run_status") == "failed"),
        },
        "independent_checks": [dict(row) for row in independent],
    }


def _experience_structure(indexed_ir: dict[str, Any]) -> dict[str, Any]:
    return {
        "sets": sorted((indexed_ir.get("sets") or {}).keys()),
        "parameters": sorted((indexed_ir.get("parameters") or {}).keys()),
        "variable_domains": sorted(
            {
                str(item.get("domain") or "continuous").casefold()
                for item in indexed_ir.get("variables") or []
                if isinstance(item, dict)
            }
        ),
        "objective_sense": str((indexed_ir.get("objective") or {}).get("sense") or ""),
        "constraint_senses": sorted(
            str(item.get("sense") or "")
            for item in indexed_ir.get("constraints") or []
            if isinstance(item, dict)
        ),
        "binding_patterns": sorted(
            str(name)
            for name, value in (indexed_ir.get("parameters") or {}).items()
            if isinstance(value, dict) and (value.get("binding") or value.get("derived"))
        ),
    }


def create_modeling_experience_candidate(
    *,
    topic_id: int,
    problem_text: str,
    indexed_ir: dict[str, Any],
    validation_summary: dict[str, Any],
    source_refs: list[str] | tuple[str, ...] = (),
) -> int:
    family = str(profile_or_problem_text(problem_text=problem_text).get("problem_family_hint") or "unknown")
    structure = _experience_structure(indexed_ir)
    structure_key = hashlib.sha256(_json(structure).encode("utf-8")).hexdigest()[:24]
    return api.upsert_modeling_experience(
        topic_id=topic_id,
        family=family,
        structure_key=structure_key,
        content=_json(structure),
        applies_when_json=_json({"family": family}),
        rejects_when_json=_json({"requires_validation": True}),
        source_refs_json=_json(list(source_refs)),
        status="candidate",
        validation_summary_json=_json(validation_summary),
        experience_type="validated_structure_candidate",
        component_type="model",
        solver_diagnostic=str(
            (validation_summary.get("independent_solver") or {}).get(
                "observed_status"
            )
            or "optimal"
        ),
    )


def create_failure_experience_candidate(
    *,
    topic_id: int,
    problem_text: str,
    failure_type: str,
    details: dict[str, Any] | None = None,
    source_refs: list[str] | tuple[str, ...] = (),
) -> int:
    """Store a de-identified failure signature; never inject it before review."""
    family = str(
        profile_or_problem_text(problem_text=problem_text).get(
            "problem_family_hint"
        )
        or "unknown"
    )
    details = details or {}
    issue_types = sorted(
        {
            str(item.get("issue_type") or item.get("diagnostic_type") or "")
            for item in details.get("issues") or []
            if isinstance(item, dict)
        }
    )
    signature_payload = {
        "failure_type": failure_type,
        "issue_types": issue_types,
        "solver_status": details.get("solver_status") or details.get("status"),
        "binding_status": (details.get("binding") or {}).get("status"),
        "model_diff_errors": (details.get("model_diff") or {}).get("errors"),
    }
    failure_signature = hashlib.sha256(
        _json(signature_payload).encode("utf-8")
    ).hexdigest()[:24]
    return api.upsert_modeling_experience(
        topic_id=topic_id,
        family=family,
        structure_key=f"failure:{failure_signature}",
        content=_json(signature_payload),
        applies_when_json=_json(
            {"family": family, "failure_signature": failure_signature}
        ),
        rejects_when_json=_json({"requires_manual_review": True}),
        source_refs_json=_json(list(source_refs)),
        status="candidate",
        validation_summary_json=_json(
            {"failure_type": failure_type, "details_sha256": hashlib.sha256(_json(details).encode()).hexdigest()}
        ),
        experience_type="failure_pattern",
        component_type=(
            "binding"
            if "binding" in failure_type
            else "constraint"
            if "semantic" in failure_type or "infeasible" in failure_type
            else "runtime"
        ),
        failure_signature=failure_signature,
        solver_diagnostic=str(
            details.get("solver_status") or details.get("status") or failure_type
        ),
    )


def review_modeling_experience(
    experience_id: int,
    *,
    accepted: bool,
    reviewer: str,
    note: str,
) -> bool:
    with get_db() as conn:
        cursor = conn.execute(
            """
            UPDATE ModelingExperience
            SET status = ?, reviewed_by = ?, review_note = ?,
                reviewed_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            ("validated" if accepted else "rejected", reviewer, note, experience_id),
        )
        return cursor.rowcount > 0


def reviewed_experience_context(problem_text: str, *, limit: int = 3) -> list[dict[str, Any]]:
    family = str(profile_or_problem_text(problem_text=problem_text).get("problem_family_hint") or "unknown")
    rows = api.list_modeling_experiences(family=family, status="validated", limit=limit)
    return [
        {
            "family": row.get("family"),
            "structure_key": row.get("structure_key"),
            "experience_type": row.get("experience_type"),
            "component_type": row.get("component_type"),
            "failure_signature": row.get("failure_signature"),
            "solver_diagnostic": row.get("solver_diagnostic"),
            "content": row.get("content"),
            "applies_when": row.get("applies_when_json"),
            "rejects_when": row.get("rejects_when_json"),
        }
        for row in rows
    ]
