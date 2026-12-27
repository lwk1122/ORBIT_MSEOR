"""Replay each recorded route for Tables 3 and 8 and check the examples in Figure 5."""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def rows(name):
    with (Path(__file__).parent / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cases(name):
    data = rows(name)
    by_id = {r["case_id"]: r for r in data}
    assert len(data) == len(by_id) == 1208
    return by_id


def run_group(label):
    if "orlm_correct_unknown" in label:
        return "monitoring"
    if "repair_cases" in label:
        return "repair"
    return "case" if re.search(r"_case\d+", label) else "remaining"


def eligible(split, status, reason, direct_status):
    return (split == "MAMO:easy_lp" and status in {"unknown", "no_solver_run", "timeout"}
            and reason == "deterministic_uncovered" and bool(direct_status))


def reportable(status, value):
    if status == "optimal":
        return bool(value) and math.isfinite(float(value))
    return status in {"solver_infeasible", "infeasible", "solver_unbounded", "unbounded"}


def check_table(name, keys, totals):
    data = rows(name)
    assert len(data) == len(totals)
    assert {tuple(r[k] for k in keys) for r in data} == set(totals)
    for row in data:
        key = tuple(row[k] for k in keys)
        expected = totals[key]
        assert set(row) == set(keys) | set(expected)
        for field, value in expected.items():
            assert float(row[field]) == value, (name, key, field)


routes = cases("route_replay.csv")
answers = cases("template_cases.csv")
assert routes.keys() == answers.keys()
splits, paths, subsets = (defaultdict(Counter) for _ in range(3))
labels = defaultdict(set)
flags, unresolved, fallback = Counter(), Counter(), Counter()
overlap = replaced = 0
for key, r in routes.items():
    t = answers[key]
    split = r["split"]
    assert split == key.rsplit(":", 1)[0] == t["dataset"] + ":" + t["split"], key
    tag = run_group(r["run_label"])
    assert tag == r["inferred_group"], key
    labels[tag].add(r["run_label"])
    special = tag != "remaining"
    mode = r["workflow_mode"]
    assert mode in {"modeling_fast", "modeling_reviewed", ""}, key
    s, reviewed = bool(mode), mode == "modeling_reviewed"
    assert r["reviewed"] == str(int(reviewed)), key
    refs = set(r["component_refs"].split())
    if s:
        assert refs == {key} or (refs and refs <= {"D1", "C1", "P1", "PS1"}), key
        assert r["reference_format"] == ("full_id" if refs == {key} else "short"), key
        flags[r["deterministic_only"]] += 1
    else:
        assert not (refs or r["reference_format"] or r["deterministic_only"]), key

    primary = r["primary_status"], r["primary_objective"]
    fast = r["fast_status"], r["fast_objective"]
    final = r["final_status"], r["final_objective"]
    direct = t["direct_status"], t["direct_objective"]
    assert direct[0] and final == (t["orbit_status"], t["orbit_objective"]), key
    c = not s and eligible(split, primary[0], r["primary_reason"], direct[0])
    u = not (s or c)
    assert r["state"] == ("S" if s else "C" if c else "U"), key
    assert r["fallback_used"] == str(int(c)), key
    assert final == (direct if c else primary), key
    assert reportable(*primary) == s, key
    if c:
        fallback[final[0]] += 1
    if u:
        assert not r["primary_reason"] and split != "MAMO:easy_lp", key
        unresolved[split, primary[0]] += 1
    answered = reportable(*final)
    assert r["reportable"] == str(int(answered)), key

    gap = eligible(split, fast[0], r["fast_reason"], direct[0])
    assert r["fast_fallback_eligible"] == str(int(gap)) and gap == (reviewed or c), key
    if gap:
        assert fast == ("unknown", "") and r["fast_correct"] == "0", key
    if not reviewed:
        assert fast == primary and r["fast_reason"] == r["primary_reason"], key
    assert (direct if gap else fast) == final, key
    orbit_hit, direct_hit = t["orbit_correct"] == "True", t["direct_correct"] == "True"
    assert (str(int(direct_hit)) if gap else r["fast_correct"]) == str(int(orbit_hit)), key
    assert answered or not orbit_hit, key
    overlap += reviewed and special
    replaced += direct_hit if special else orbit_hit

    for name in ("All", split):
        splits[name,].update(n=1, S=s, C=c, U=u, fast_S=s and not reviewed, added_reviewed=reviewed,
                             C_reportable=c and answered, no_answer=not answered, reportable=answered,
                             S_case_id_ref=refs == {key}, S_short_ref=s and refs != {key}, outside_S=not s,
                             S_matching=s and orbit_hit, orbit=orbit_hit, direct=direct_hit,
                             selector=t["selector_correct"] == "True")
        for group in ([tag, "combined_other"] if special else [tag]):
            paths[name, group].update(n=1, S=s, S_match=s and orbit_hit, direct_on_S=s and direct_hit,
                                      all_match=orbit_hit, all_direct=direct_hit)
    for group, include in [("fast_gap_423", gap), ("reviewed_140", reviewed), ("fallback_283", c),
                           ("exclude_other_193", not special), ("exclude_reviewed_140", not reviewed),
                           ("exclude_both", not special and not reviewed)]:
        if include:
            subsets[group,].update(n=1, supported=s, supported_matches=s and orbit_hit,
                                   direct=direct_hit, orbit=orbit_hit, selector=t["selector_correct"] == "True",
                                   template_hits=t["source"] == "deterministic_template_solver",
                                   selector_legacy_numeric=t["selector_numeric"] == "True")

pairs = {r["group"]: r for r in rows("paired_stats.csv") if (r["challenger"], r["baseline"]) == ("orbit", "direct")}
for (name,), m in splits.items():
    pair = pairs["all" if name == "All" else name]
    net = m["orbit"] - m["direct"]
    m.update(net=net, delta_pp=100 * net / m["n"], S_coverage_pct=100 * m["S"] / m["n"],
             S_risk_pct=100 * (m["S"] - m["S_matching"]) / m["S"],
             reportable_risk_pct=100 * (m["reportable"] - m["orbit"]) / m["reportable"],
             low=float(pair["ci95_low_pp"]), high=float(pair["ci95_high_pp"]), p=float(pair["mcnemar_exact_p"]))
    print(name, "S/C/U", m["S"], m["C"], m["U"], "reportable", m["reportable"],
          "full ID/short/outside S", m["S_case_id_ref"], m["S_short_ref"], m["outside_S"])
check_table("split_metrics.csv", ("split",), splits)
check_table("provenance_proxy.csv", ("split", "inferred_group"), paths)
check_table("sensitivity_groups.csv", ("group",), subsets)

assert flags == {"1": 327, "0": 140, "": 442}
assert unresolved == {("MAMO:complex_lp", "no_solver_run"): 14, ("IndustryOR:test", "unknown"): 2}
assert fallback == {"optimal": 235, "infeasible": 1, "no_code": 35, "parse_error": 5, "unknown": 7}
assert splits["All",]["C_reportable"] == 236 and splits["All",]["no_answer"] == 63
assert subsets["fast_gap_423",]["n"] == 423 and subsets["reviewed_140",]["n"] == 140
assert subsets["fallback_283",]["n"] == 283 and paths["All", "combined_other"]["n"] == 193
assert paths["All", "monitoring"]["all_direct"] == paths["All", "monitoring"]["n"] == 89
assert len(labels["monitoring"]) == 6
assert overlap == 120 and subsets["exclude_both",]["n"] == 995 and replaced == 991
print("Fast replay agrees for all", len(routes), "cases. Monitoring records 89 across 6 labels.")
print("Overlap", overlap, "outside both groups", subsets["exclude_both",]["n"], "replacement matches", replaced)


def staffing(case, point):
    """Return original feasibility, revised feasibility, cost and a lower bound."""
    if case == "MAMO:easy_lp:104":
        x, y = point["x"], point["y"]
        ok = min(x, y) >= 0 and x + y >= 10 and x % 1 == y % 1 == 0
        return ok, ok and 2*x + y <= 20, 50*x + 30*y, 30*10
    assert case == "MAMO:easy_lp:368"
    a, b, c, d = (point[f"p{i}"] for i in range(1, 5))
    ok = (0 <= a <= 10 and 0 <= b <= 15 and 0 <= c <= 12 and 0 <= d <= 8
          and a+b <= 20 and b+c >= 10 and c-d <= 5 and 2*a+3*b-d >= 15)
    return ok, ok and all(v % 1 == 0 for v in point.values()), 1000*(a+2*b+3*c+4*d), 2000*10


examples = rows("semantic_examples.csv")
assert {r["case_id"] for r in examples} == {"MAMO:easy_lp:104", "MAMO:easy_lp:368"}
for r in examples:
    case = r["case_id"]
    assert staffing(case, json.loads(r["witness"]))[:2] == (True, False)
    for form in ("original", "revised"):
        old, new, cost, bound = staffing(case, json.loads(r[form + "_solution"]))
        assert old and new and cost == bound == float(r["reference"]) == float(r["archived_objective"])
        assert cost == float(r[form + "_objective"]) and r[form + "_status"] == "optimal"
    print(case, "witness excluded, common minimum", cost)
