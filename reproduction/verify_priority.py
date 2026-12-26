"""Verify Table 9 and sensitivity to run history and agreement thresholds from the archived Direct answers."""
import math
import random
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
import numpy as np

import verify_selection as base

TOLERANCES = {
    "absolute_1e-4": (1e-4, 0),
    "replay": (1e-6, 1e-9),
    "exact": (0, 0),
    "symmetric_1pct": (1e-4, 0.01),
    "symmetric_5pct": (1e-4, 0.05),
}


def by_case(name):
    rows = base.read(name)
    indexed = {r["case_id"]: r for r in rows}
    assert len(rows) == len(indexed) == 1208, name
    return indexed


def check_table(name, computed):
    for i, (row, saved) in enumerate(zip(computed, base.read(name), strict=True), 2):
        assert list(row) == list(saved), (name, i, "columns")
        for key, value in row.items():
            if isinstance(value, str):
                assert value == saved[key], (name, i, key)
            else:
                assert abs(value - float(saved[key])) < 1e-9, (name, i, key)
    print(name, len(computed), "rows verified")


def scenarios(pool, routes, answers):
    ids = {r["case_id"] for r in pool}
    special = {k for k, r in routes.items() if r["inferred_group"] != "remaining"}
    reviewed = {k for k, r in routes.items() if r["reviewed"] == "1"}
    union = special | reviewed
    subsets = (special, reviewed, special & reviewed, union)
    assert tuple(map(len, subsets)) == (193, 140, 120, 213)
    assert tuple(len(g & ids) for g in subsets) == (164, 140, 120, 184)
    assert all(routes[k]["state"] == "S" for k in union & ids)
    assert sum(int(r["mismatch"]) for r in pool if r["case_id"] in union) == 5
    assert Counter(routes[k]["state"] for k in ids) == {"S": 758, "C": 236, "U": 9}

    fast_support = matches = 0
    for key, route in routes.items():
        a = answers[key]
        gap = route["fast_fallback_eligible"] == "1"
        assert gap == (key in reviewed or route["state"] == "C")
        if gap:
            result = a["direct_status"], a["direct_objective"], a["direct_correct"] == "True"
        else:
            result = route["fast_status"], route["fast_objective"], route["fast_correct"] == "1"
        assert result == (a["orbit_status"], a["orbit_objective"], a["orbit_correct"] == "True"), key
        fast_support += route["state"] == "S" and not gap
        matches += result[2]
    assert (fast_support, fast_support + len(reviewed), matches) == (769, 909, 1025)
    assert all(routes[k]["reportable"] == ("0" if routes[k]["state"] == "U" else "1") for k in ids)

    def withhold(group):
        return [dict(r, support="0") if r["case_id"] in group else r for r in pool]

    masked = withhold(union)
    reduced = [r for r in pool if r["case_id"] not in union]
    assert [r for r in masked if r["support"] == "1"] == [r for r in reduced if r["support"] == "1"]
    return dict(archive=pool, withhold_reviewed=withhold(reviewed),
                withhold_union=masked, exclude_union=reduced)


def selection(pools):
    ids = [r["case_id"] for r in pools["archive"]]
    assert len(ids) == 1003 and ids == sorted(set(ids))
    random.Random(base.SEED).shuffle(ids)
    tie = {key: i for i, key in enumerate(ids)}
    results = []
    for label, rows in pools.items():
        splits = defaultdict(list)
        for r in rows:
            splits[r["split"]].append(r)
        for group, strata in [("all", [rows]), ("matched_by_split", splits.values())]:
            m = base.compare(group, "archive", strata, tie)
            m["scenario"] = label
            results.append(m)
    assert [(m["n"], m["k"], m["pool_errors"], m["s_errors"], m["latency_errors"])
            for m in results[::2]] == [(1003, 758, 150, 80, 104), (1003, 618, 150, 80, 77),
                                       (1003, 574, 150, 75, 75), (819, 574, 145, 75, 91)]
    for m, expected in zip(results[4:6], [(1.89, -0.04, 3.84, 0, -3.16, 2.52),
                                         (2.40, 0.99, 3.81, 0, -1.88, 2.09)], strict=True):
        assert m["scenario"] == "withhold_union"
        assert tuple(round(m[f"{rule}_minus_s{end}_pp"], 2) for rule in ("random", "latency")
                     for end in ("", "_low", "_high")) == expected
    return results


def classify(r, answer, atol, rtol):
    if r["support"] == "0":
        return "no_support"
    if answer["direct_status"] != answer["orbit_status"]:
        return "disagree"
    assert answer["direct_status"] == "optimal"
    d, o = float(answer["direct_objective"]), float(answer["orbit_objective"])
    return "agree" if math.isclose(d, o, abs_tol=atol, rel_tol=rtol) else "disagree"


def group_counts(label, tol, group, rows):
    n = len(rows)
    misses = sum(int(r["mismatch"]) for r in rows)
    counts = dict(scenario=label, tolerance=tol, group=group, n=n, direct_misses=misses,
                  direct_miss_pct=100 * misses / n)
    if group == "no_support":
        return dict(**counts, orbit_misses="", both_match="", orbit_only_match="",
                    direct_only_match="", neither_matches="")
    assert all(r["support"] == "1" for r in rows)
    joint = Counter((int(r["mismatch"]), int(r["orbit_mismatch"])) for r in rows)
    return dict(**counts, orbit_misses=joint[0, 1] + joint[1, 1], both_match=joint[0, 0],
                orbit_only_match=joint[1, 0], direct_only_match=joint[0, 1], neither_matches=joint[1, 1])


def review(pools, routes, answers):
    groups, totals, cases = [], [], {}
    for r in pools["archive"]:
        key = r["case_id"]
        route = routes[key]
        cases[key] = dict(case_id=key, state=route["state"], special=int(route["inferred_group"] != "remaining"),
                          reviewed=r["reviewed"], direct_mismatch=r["mismatch"],
                          supported_orbit_mismatch=r["orbit_mismatch"] if r["support"] == "1" else "")
    for label, rows in pools.items():
        for tol, (atol, rtol) in TOLERANCES.items():
            by_group = defaultdict(list)
            for r in rows:
                key = r["case_id"]
                group = classify(r, answers[key], atol, rtol)
                by_group[group].append(r)
                if label == "archive":
                    cases[key][tol] = group
                elif tol == "absolute_1e-4":
                    cases[key][label] = group
            agree, disagree, unsupported = [
                group_counts(label, tol, group, by_group[group]) for group in ("agree", "disagree", "no_support")]
            groups.extend([agree, disagree, unsupported])
            n, k = len(rows), unsupported["n"] + disagree["n"]
            covered = unsupported["direct_misses"] + disagree["direct_misses"]
            misses = covered + agree["direct_misses"]
            expected = unsupported["direct_misses"] + disagree["n"] * (
                misses - unsupported["direct_misses"]) / (n - unsupported["n"])
            totals.append(dict(scenario=label, tolerance=tol, pool=n, prioritized=k, workload_pct=100 * k / n,
                               direct_misses=misses, covered=covered, capture_pct=100 * covered / misses,
                               yield_pct=100 * covered / k, random_expected_misses=k * misses / n,
                               no_support_then_random_expected_misses=expected))
    for case in cases.values():
        case.setdefault("exclude_union", "excluded")
    assert [(g["n"], g["direct_misses"], g["orbit_misses"]) for g in groups[:3]] == [
        (664, 27, 27), (94, 53, 7), (245, 70, "")]
    assert [(g["both_match"], g["orbit_only_match"], g["direct_only_match"], g["neither_matches"])
            for g in groups[:2]] == [(637, 0, 0, 27), (37, 50, 4, 3)]
    assert [(t["pool"], t["prioritized"], t["covered"], t["direct_misses"]) for t in totals
            if t["tolerance"] == "absolute_1e-4"] == [
                (1003, 339, 123, 150), (1003, 479, 123, 150), (1003, 516, 123, 150), (819, 332, 118, 145)]
    assert [(t["prioritized"], t["covered"]) for t in totals if t["scenario"] == "archive"] == [
        (339, 123), (349, 123), (370, 123), (324, 123), (300, 121)]
    assert round(totals[0]["random_expected_misses"], 2) == 50.70
    assert round(totals[0]["no_support_then_random_expected_misses"], 2) == 79.92
    affected = [c for c in cases.values() if c["exclude_union"] == "excluded"]
    assert Counter(c["absolute_1e-4"] for c in affected) == {"agree": 177, "disagree": 7}
    assert all(c["withhold_union"] == "no_support" for c in affected)
    assert all(c["direct_mismatch"] == "0" for c in affected if c["absolute_1e-4"] == "agree")
    return groups, totals, list(cases.values())


def intervals(cases, estimates):
    selected = np.array([c["absolute_1e-4"] != "agree" for c in cases])
    missed = np.array([int(c["direct_mismatch"]) for c in cases])
    rng = np.random.Generator(np.random.PCG64(base.SEED))
    draws = np.empty((base.REPS, 3))
    for start in range(0, base.REPS, 200):
        sample = rng.integers(len(cases), size=(200, len(cases)))
        count = selected[sample].sum(axis=1)
        captured = (selected * missed)[sample].sum(axis=1)
        draws[start:start + 200] = np.column_stack(
            (count / len(cases), captured / missed[sample].sum(axis=1), captured / count))
    low, high = np.percentile(100 * draws, [2.5, 97.5], axis=0)
    assert list(low.round(2)) == [30.81, 75.52, 31.14] and list(high.round(2)) == [36.69, 87.92, 41.50]
    return [dict(metric=key, estimate=estimates[key], low=low[i], high=high[i])
            for i, key in enumerate(("workload_pct", "capture_pct", "yield_pct"))]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    assert (base.SEED, base.REPS) == (3865922, 20_000)
    pool = base.read("direct_pool.csv")
    base.check_pool(pool)
    routes = by_case("route_replay.csv")
    answers = by_case("template_cases.csv")
    pools = scenarios(pool, routes, answers)
    check_table("union_selection.csv", selection(pools))
    groups, totals, cases = review(pools, routes, answers)
    check_table("priority_cases.csv", cases)
    check_table("review_groups.csv", groups)
    check_table("review_sensitivity.csv", totals)
    check_table("review_intervals.csv", intervals(cases, totals[0]))
