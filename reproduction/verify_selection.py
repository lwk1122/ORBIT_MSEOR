"""Recompute selection risks and paired intervals from the accompanying CSV files."""
import csv
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEED, REPS = 3865922, 20_000
EASY = "MAMO:easy_lp"


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(group, scenario, strata, tie):
    """Resample within each stratum and pool retained counts before division."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.zeros((REPS, 4))
    n = k = pool_errors = s_errors = latency_errors = overlap = 0
    expected = 0.0
    for rows in strata:
        m = len(rows)
        s = np.array([int(r["support"]) for r in rows])
        if scenario != "archive":
            s *= np.array([1 - int(r["reviewed"]) for r in rows])
        e = np.array([int(r["mismatch"]) for r in rows])
        order = np.lexsort(([tie[r["case_id"]] for r in rows], [float(r["runtime_s"]) for r in rows]))
        rank = np.argsort(order)
        quota = s.sum()
        fast = order[:quota]
        n += m
        k += quota
        pool_errors += e.sum()
        s_errors += s @ e
        latency_errors += e[fast].sum()
        overlap += s[fast].sum()
        expected += quota * e.mean()

        for start in range(0, REPS, 200):
            sample = rng.integers(m, size=(200, m))
            q = s[sample].sum(axis=1)
            ranked = np.sort(rank[sample], axis=1)
            keep = np.arange(m) < q[:, None]
            fastest = (e[order][ranked] * keep).sum(axis=1)
            uniform = q * e[sample].mean(axis=1)
            draws[start:start + 200] += np.column_stack((q, (s * e)[sample].sum(axis=1), uniform, fastest))

    result = dict(group=group, scenario=scenario, n=n, k=k, pool_errors=pool_errors,
                  s_errors=s_errors, latency_errors=latency_errors, overlap_s=overlap,
                  s_risk_pct=100 * s_errors / k, expected_random_risk_pct=100 * expected / k,
                  latency_risk_pct=100 * latency_errors / k)
    for col, name, errors in [(2, "random", expected), (3, "latency", latency_errors)]:
        delta = 100 * (draws[:, col] - draws[:, 1]) / draws[:, 0]
        key = name + "_minus_s"
        result[key + "_pp"] = 100 * (errors - s_errors) / k
        result[key + "_low_pp"], result[key + "_high_pp"] = np.percentile(delta, [2.5, 97.5])
    return result


def summaries(pool):
    ids = [r["case_id"] for r in pool]
    assert ids == sorted(set(ids)) and len(ids) == 1003
    random.Random(SEED).shuffle(ids)
    tie = {key: i for i, key in enumerate(ids)}
    splits = {}
    for r in pool:
        splits.setdefault(r["split"], []).append(r)
    easy = splits[EASY]
    for group, strata in [("all", [pool]), ("matched_by_split", splits.values()), ("easylp", [easy])]:
        for scenario in ("archive", "withhold_reviewed_support"):
            yield compare(group, scenario, strata, tie)
    other = compare("without_easylp", "archive", [v for k, v in splits.items() if k != EASY], tie)
    assert (other["n"], other["k"], other["pool_errors"], other["s_errors"]) == (422, 413, 68, 63)
    gap, lo, hi = (other["random_minus_s" + key] for key in ("_pp", "_low_pp", "_high_pp"))
    assert (round(gap, 2), round(lo, 2), round(hi, 2)) == (0.56, -0.14, 1.37)
    print(f"Outside EasyLP, split quotas, random minus support: {gap:.2f} pp [{lo:.2f}, {hi:.2f}]")
    reduced = [r for r in easy if not int(r["reviewed"])]
    yield compare("easylp", "exclude_reviewed_cases", [reduced], tie)
    complex_lp = compare("complexlp", "archive", [splits["MAMO:complex_lp"]], tie)
    assert (complex_lp["n"], complex_lp["k"], complex_lp["s_errors"], complex_lp["latency_errors"]) == (128, 119, 33, 35)
    assert [round(complex_lp["random_minus_s_" + end + "_pp"], 2) for end in ("low", "high")] == [-0.47, 4.75]


def check_pool(pool):
    cases = {r["case_id"]: r for r in read("template_cases.csv")}
    routes = {r["case_id"]: r for r in read("route_replay.csv")}
    assert len(cases) == 1208 and cases.keys() == routes.keys()
    eligible = {key for key, r in cases.items() if r["direct_status"] in ("infeasible", "unbounded")
                or (r["direct_status"] == "optimal" and math.isfinite(float(r["direct_objective"])))}
    assert eligible == {r["case_id"] for r in pool}
    matches = {key for key, r in cases.items() if r["direct_correct"] == "True"}
    support = {key for key, r in routes.items() if r["state"] == "S"}
    reported = {key for key, r in routes.items() if r["reportable"] == "1"}
    misses = {key for key, r in cases.items() if r["orbit_correct"] == "False"}
    assert support <= reported
    assert (len(support), len(support & misses), len(reported), len(reported & misses)) == (909, 55, 1145, 120)
    for rule, chosen in [("Support", support), ("All reportable", reported)]:
        print(f"ORBIT {rule} coverage {100 * len(chosen) / len(cases):.2f}%"
              f" and risk {100 * len(chosen & misses) / len(chosen):.2f}%")
    by_split = [{k for k in reported if k.startswith(split + ":")} for split in sorted({r["split"] for r in pool})]
    expected = sum(len(g & support) * len(g & misses) / len(g) for g in by_split)
    assert round(100 * expected / len(support), 2) == 10.37
    assert (len(matches), len(matches & eligible), len(matches - eligible)) == (864, 853, 11)
    assert matches - eligible <= support
    assert all(cases[key]["direct_status"] == "no_solution_reported" for key in matches - eligible)
    kept = eligible & support
    assert (len(kept), len(kept - matches), len(kept & misses)) == (758, 80, 34)
    assert (len(kept - matches - misses), len(kept & matches & misses), len((kept & misses) - matches)) == (50, 4, 30)
    assert len(eligible - kept) == 245 and sum(key.startswith(EASY + ":") for key in eligible - kept) == 236
    for r in pool:
        key = r["case_id"]
        case = cases[key]
        assert r["split"] == case["dataset"] + ":" + case["split"]
        assert 0 <= float(r["runtime_s"]) < math.inf
        assert int(r["mismatch"]) == (key not in matches) and int(r["orbit_mismatch"]) == (key in misses)
        assert int(r["support"]) == (key in support) and r["reviewed"] == routes[key]["reviewed"]
    reviewed = {key for key, r in routes.items() if r["reviewed"] == "1"}
    assert len(reviewed) == 140 and reviewed <= kept & matches
    print("Direct matches 864 overall and 853 reportable. EasyLP accounts for 236 of 245 exclusions.")
    print("On 758 supported proposals Direct missed 80 and ORBIT missed 34. Both missed 30.")


def check_qwen(pool):
    def counts(rows):
        return Counter((r["support"], r["reviewed"], r["mismatch"]) for r in rows)

    rows = read("qwen_cases.csv")
    assert counts(rows) == counts(r for r in pool if r["split"] == EASY)
    rows.sort(key=lambda r: (-int(r["score"] or -1), int(r["tie_rank"])))
    assert sum(int(r["reviewed"]) for r in rows[:205]) == 51
    reduced = [r for r in rows if r["reviewed"] == "0"]
    assert [sum(int(r["mismatch"]) for r in chosen)
            for chosen in (rows[:345], rows[:205], reduced[:205])] == [40, 24, 32]
    print("Qwen top 205 includes 51 reviewed cases. Excluding all 140 changes mismatches from 24 to 32.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    pool = read("direct_pool.csv")
    check_pool(pool)
    check_qwen(pool)
    for actual, target in zip(summaries(pool), read("selection_summary.csv"), strict=True):
        assert actual.keys() == target.keys()
        for key, value in actual.items():
            if isinstance(value, str):
                assert value == target[key]
            else:
                assert abs(value - float(target[key])) < 1e-9, (actual["group"], actual["scenario"], key)
        print(actual["group"], actual["scenario"], "retained", actual["k"], "of", actual["n"],
              "support and fastest mismatches", actual["s_errors"], actual["latency_errors"])
