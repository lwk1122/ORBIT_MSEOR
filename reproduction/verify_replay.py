"""Check the five formulation changes in the exploratory AI assessment using the standard library.

The models below transcribe the archived constraints and the stated changes.
Feasible solutions attaining independent bounds certify the zero-gap objectives.
For default objectives we check attainability only. This does not reproduce the
solver's search, authenticate the private links or judge the problem wording.
"""
import csv
import json
from fractions import Fraction as F
from math import ceil
from pathlib import Path


def rows(name):
    with (Path(__file__).resolve().parent / "data" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def exact(value):
    value = F(value)
    result = value.limit_denominator(10000)
    assert abs(result - value) <= F(1, 10**8)
    return result


def point(text):
    return json.loads(text, parse_float=exact)


def evaluate(case, p, changed):
    """Return feasibility and objective. Both transport models allow at most two modes."""
    nonnegative = min(p.values()) >= 0
    integers = all(v % 1 == 0 for v in p.values())
    if case == "MAMO:easy_lp:58":
        x, y = p["x"], p["y"]
        ok = nonnegative and integers and x+y <= 2000 and x >= 500 and 2*x-y >= 1000
        return ok and (not changed or (x <= 1500 and y <= 1000)), 2*x+3*y
    if case == "MAMO:easy_lp:630":
        a,b,c,d = (p[f"x{i}"] for i in range(1,5))
        ok = nonnegative and integers and a+b <= 40 and c+d <= 30 and a-c >= 10 and b-d >= 5
        caps = max(a,b) <= 20 and max(c,d) <= 15
        return ok and (not changed or caps), 5000*a+6000*b+7000*c+8000*d
    if case == "MAMO:complex_lp:179":
        x = [p[f"x_{i}"] for i in range(1,8)]
        demand = [2,4,4,3,1,2,3]
        covered = all(sum(x[t-j] for j in range(5)) >= d for t,d in enumerate(demand))
        return nonnegative and covered and (changed or integers), sum(x)
    if case == "IndustryOR:test:39":
        modes = ["large_truck","motorcycle","small_truck"]
        x = [p["x_"+m] for m in modes]
        y = [p["y_"+m] for m in modes]
        linked = all(b in (0,1) and b <= a <= 50*b for a,b in zip(x,y))
        a,b,c = x
        ok = integers and linked and sum(y) <= 2 and sum(x) <= 20 and 50*a+10*b+20*c >= 300
        return ok and (not changed or b <= 8), 100*a+40*b+70*c
    assert case == "IndustryOR:test:47"
    a,b,w = p["area_corn"], p["area_soybean"], p["area_wheat"]
    j,d = p["count_chickens"], p["count_dairy_cows"]
    u,v = p["external_labor_aw"], p["external_labor_ss"]
    ok = (nonnegative and j % 1 == d % 1 == 0 and j <= 3000 and d <= 32
          and 2*(a+b+w)+3*d <= 200 and 3*j+400*d <= 15000
          and 350*a+200*b+100*w+6*j+1000*d+10*u == 35000
          and 750*a+500*b+400*w+3*j+500*d+10*v == 40000)
    income = 300*a+175*b+120*w+2*j+400*d+F(18,10)*u+F(21,10)*v
    return ok and (not changed or u % 1 == v % 1 == 0), income


def farm_upper_bounds():
    high_cows = 22650 - F(785,7)*22
    low_cows = 18940 + 62*20
    peak = 18940 + 62*21
    cost = min(F(19*3,10), F(244*3,260))
    loss = F(106,100)
    for j in range(3001):
        base = F(70,3) - F(46,100)*j
        loss = min(loss, F(28,1000)*j + cost*(ceil(base)-base))
    return max(low_cows, high_cows, peak), max(low_cows, high_cows, peak-loss)


examples = {
    "MAMO:easy_lp:58": ("AI09", 1000, (2*500,)*2),
    "MAMO:easy_lp:630": ("AI37", 80000, (5000*10+6000*5,)*2),
    "MAMO:complex_lp:179": ("AI46", 4, (4,4)),
    "IndustryOR:test:39": ("AI13", 600, (2*300,)*2),
    "IndustryOR:test:47": ("AI20", F("20241.8"), farm_upper_bounds()),
}
ratings = {r["record"]: r for r in rows("ai_paired.csv")}
archive = {r["case_id"]: r for r in rows("template_cases.csv")}
checks = rows("ai_replay.csv")
assert len(checks) == 5 and {r["case"] for r in checks} == examples.keys()
for row in checks:
    case = row["case"]
    record, reference, bounds = examples[case]
    assert row["record"] == record and row["selection_reason"].strip()
    rating = ratings[record]
    assert rating["split"] == case.rsplit(":",1)[0] and rating["reference_match"] == "1"
    assert rating["A_overall"] == rating["B_overall"] == "0"
    assert exact(row["reference"]) == reference and archive[case]["orbit_correct"] == "True"
    assert exact(archive[case]["orbit_objective"]) == bounds[0]
    witness = point(row["witness"])
    original_accepts = case != "MAMO:complex_lp:179"
    for changed, version in ((False, "original"), (True, "changed")):
        accepted, _ = evaluate(case, witness, changed)
        assert str(accepted) == row[version+"_accepts_witness"]
        assert accepted == (not original_accepts if changed else original_accepts)
        solution = point(row[version+"_solution"])
        feasible, value = evaluate(case, solution, changed)
        assert feasible and value == exact(row[version+"_objective"]) == bounds[changed]
        assert abs(value-reference) <= reference/20
        if case == "IndustryOR:test:47" and changed:
            solution = dict(area_corn=F(2554,65), area_soybean=0, area_wheat=F(1,13),
                            count_chickens=0, count_dairy_cows=21, external_labor_aw=24, external_labor_ss=0)
        feasible, default = evaluate(case, solution, changed)
        assert feasible and default == exact(row[version+"_default_objective"])
    print(case, record, "witness feasibility changed, optima", *map(float, bounds))
