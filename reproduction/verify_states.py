"""Recompute Tables 3B and 4B, Section 6.3 and Figures 3c and 4."""
import csv
import math
from collections import Counter
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O to enable the checks.")


def cases(name, n=1208):
    with (Path(__file__).parent / "data" / (name + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {r["case_id"]: r for r in rows}
    assert len(indexed) == len(rows) == n, name
    return indexed


def classify(row, model, ref, failures):
    status = row[model + "_status"]
    explicit = {"infeasible", "solver_infeasible", "unbounded", "solver_unbounded"}
    if status == "optimal":
        value = float(row[model + "_objective"])
        assert math.isfinite(value)
    usable = status == "optimal" or status in explicit
    if ref["reference_status"] == "optimal":
        target = float(ref["reference_value"])
        match = status == "optimal" and abs(value - target) <= max(1e-4, .05 * abs(target))
    else:
        assert ref["reference_status"] == "no_solution_reported"
        match = status in explicit or status == "no_solution_reported"
    assert str(match) == row[model + "_correct"]
    if not match:
        failure = "nonanswer" if not usable else (
            "objective" if status == ref["reference_status"] else "status")
        failures[failure] += 1
    return usable, match


pred = cases("template_cases")
refs = cases("reference_and_replay")
routes = cases("route_replay")
pool = cases("direct_pool", 1003)
assert refs.keys() == routes.keys() == pred.keys()
failures = {"direct": Counter(), "orbit": Counter()}
by_state = {s: Counter() for s in ("S", "C", "U", "All")}
for key, row in pred.items():
    route = routes[key]
    orbit, o = classify(row, "orbit", refs[key], failures["orbit"])
    direct, d = classify(row, "direct", refs[key], failures["direct"])
    assert int(route["reportable"]) == orbit and (key in pool) == direct, key
    for name in (route["state"], "All"):
        by_state[name].update(cases=1, orbit_answers=orbit, direct_answers=direct,
                              orbit_matches=o, direct_matches=d, net=o-d,
                              both=o and d, neither=not o and not d,
                              orbit_only=o and not d, direct_only=d and not o)

print("State | Cases | Answers O D | Matches O D | Net | Both Neither O-only D-only")
for state, expected in (
    ("S", (909, 909, 758, 854, 689, 165, 684, 50, 170, 5)),
    ("C", (283, 236, 236, 171, 171, 0, 171, 112, 0, 0)),
    ("U", (16, 0, 9, 0, 4, -4, 0, 12, 0, 4)),
    ("All", (1208, 1145, 1003, 1025, 864, 161, 855, 174, 170, 9)),
):
    counts = tuple(by_state[state].values())
    assert counts == expected, (state, counts)
    print(state, *counts)

assert failures["direct"] == {"objective": 146, "status": 4, "nonanswer": 194}
assert failures["orbit"] == {"objective": 110, "status": 10, "nonanswer": 63}
print("Section 6.3", failures)

for model, expected in [("direct", (853, 11, 122, 35, 37, 0)),
                        ("orbit", (1025, 0, 35, 5, 9, 14))]:
    counts = Counter(r[model + "_status"] for r in pred.values())
    usable_matches = by_state["All"][model + "_matches"] - counts["no_solution_reported"]
    result = (usable_matches, counts["no_solution_reported"], counts["no_code"],
              counts["parse_error"], counts["unknown"], counts["no_solver_run"])
    assert result == expected
    print("Reportability", model, result)

for kind, expected in [("full_id", (559, 374, 525)), ("short", (350, 315, 329))]:
    subset = [pred[k] for k, r in routes.items() if r["state"] == "S" and r["reference_format"] == kind]
    result = (len(subset), sum(r["direct_correct"] == "True" for r in subset),
              sum(r["orbit_correct"] == "True" for r in subset))
    assert result == expected
    print("Figure 4b", kind, result)

audit = cases("fallback_audit", 50)
outcomes, features = Counter(), Counter()
for key, row in audit.items():
    assert routes[key]["state"] == "C" and routes[key]["split"] == "MAMO:easy_lp"
    status = pred[key]["orbit_status"]
    if status == "optimal":
        assert refs[key]["reference_status"] == "optimal"
        outcomes["match" if pred[key]["orbit_correct"] == "True" else "objective"] += 1
    else:
        assert status in {"no_code", "parse_error", "unknown"}
        outcomes["unknown" if status == "unknown" else "code_or_parse"] += 1
    for field, flag in row.items():
        if field != "case_id":
            assert flag in {"0", "1"}
            features[field] += int(flag)
assert outcomes == {"match": 30, "objective": 10, "code_or_parse": 8, "unknown": 2}
assert features == {"contextualized_word_problem": 50, "natural_language_inequalities": 49,
                    "monetary_or_large_unit_scale": 47, "integer_or_whole_number_requirement": 46}
status_count = Counter(pred[k]["orbit_status"] for k in audit)
assert status_count == {"optimal": 40, "no_code": 6, "parse_error": 2, "unknown": 2}
print("Figure 3c", dict(outcomes), dict(features))

templates = [r for r in pred.values() if r["source"] == "deterministic_template_solver"]
others = [r for r in pred.values() if r["source"] == "locked_direct_baseline_completion"]
assert (len(templates), len(others)) == (349, 859)
matches = (sum(r["selector_correct"] == "True" for r in templates),
           sum(r["orbit_correct"] == "True" for r in others))
assert matches == (331, 708) and sum(matches) == 1039
print("Post hoc template/ORBIT count", sum(matches), "of", len(pred))
