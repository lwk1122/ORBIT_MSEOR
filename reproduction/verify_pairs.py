"""Recompute paired comparisons from case-level scores using NumPy."""
import csv
from collections import Counter
from math import comb, isclose
from pathlib import Path
import numpy as np


def read(name):
    with (Path(__file__).parent / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


cases = read("template_cases.csv")
assert len(cases) == len({r["case_id"] for r in cases}) == 1208
def paired_statistics(n, wins, losses):
    d = wins + losses
    p = min(1., 2 * sum(comb(d, i) for i in range(min(wins, losses)+1)) / 2**d)
    rng = np.random.Generator(np.random.PCG64(3865922))
    draws = rng.multinomial(n, [wins/n, losses/n, (n-d)/n], 20000)
    lo, hi = np.quantile((draws[:, 0] - draws[:, 1])*100/n, [.025, .975])
    return p, lo, hi


for record in read("paired_stats.csv"):
    group, a, b = (record[k] for k in ("group", "challenger", "baseline"))
    sample = [r for r in cases if group in ("all", r["dataset"] + ":" + r["split"])]
    n = len(sample)
    counts = Counter((r[a+"_correct"], r[b+"_correct"]) for r in sample)
    wins, losses = counts["True", "False"], counts["False", "True"]
    assert n == int(record["n"]) == wins + losses + counts["True", "True"] + counts["False", "False"]
    for field, value in [("challenger_only", wins), ("baseline_only", losses),
                         ("both_correct", counts["True", "True"]), ("both_wrong", counts["False", "False"]),
                         ("challenger_correct", counts["True", "True"] + wins),
                         ("baseline_correct", counts["True", "True"] + losses)]:
        assert int(record[field]) == value
    p, lo, hi = paired_statistics(n, wins, losses)
    for field, value in [("delta_pp", 100*(wins-losses)/n), ("mcnemar_exact_p", p),
                         ("ci95_low_pp", lo), ("ci95_high_pp", hi)]:
        assert isclose(float(record[field]), value, rel_tol=1e-10), (group, field)
    print(group, a, "vs", b, wins, losses, f"95% interval [{lo:.2f}, {hi:.2f}], p = {p:.3g}")


states = {r["case_id"]: r["state"] for r in read("route_replay.csv")}
subset = [r for r in cases if r["dataset"] + ":" + r["split"] in ("NL4OPT:test", "MAMO:easy_lp")]
for name, sample, expected, interval in [
    ("NL4Opt and EasyLP", subset, (897, 763, 717), (3.57, 6.80)),
    ("Without fallback", cases, (1208, 854, 864), (-3.89, 2.24)),
    ("Numerical reading of EasyLP 410", cases, (1208, 962, 864), (6.62, 9.69)),
]:
    direct = np.array([r["direct_correct"] == "True" for r in sample])
    challenger = np.array([r["orbit_correct"] == "True" for r in sample])
    if name == "Without fallback":
        challenger &= np.array([states[r["case_id"]] == "S" for r in sample])
    elif name == "Numerical reading of EasyLP 410":
        challenger = np.array([r["selector_numeric"] == "True" for r in sample])
        assert all(r["direct_numeric"] == r["direct_correct"] for r in sample)
    assert (len(sample), challenger.sum(), direct.sum()) == expected
    wins = int((challenger & ~direct).sum())
    losses = int((direct & ~challenger).sum())
    p, lo, hi = paired_statistics(len(sample), wins, losses)
    assert (round(lo, 2), round(hi, 2)) == interval
    if name == "Without fallback":
        assert round(p, 3) == 0.631
    print(name, wins, losses, f"95% interval [{lo:.2f}, {hi:.2f}], p = {p:.3g}")
