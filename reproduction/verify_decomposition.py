"""Offline checks of reportability, selective risk, review priorities and rental intervals."""
import csv
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path

if not __debug__:
    raise SystemExit("Run with assertions enabled.")


def load(name):
    with (Path(__file__).parent / "data" / (name + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {row["case_id"]: row for row in rows}
    assert len(rows) == len(indexed)
    return indexed


def usable(row, key):
    status = row[key + "_status"].removeprefix("solver_")
    return status in {"infeasible", "unbounded"} or (
        status == "optimal" and math.isfinite(float(row[key + "_objective"])))


def matches(model, relative):
    hits = set()
    for k, row in predictions.items():
        status = row[model + "_status"].removeprefix("solver_")
        if references[k]["reference_status"] == "optimal":
            target = float(references[k]["reference_value"])
            ok = status == "optimal" and abs(float(row[model + "_objective"]) - target) <= max(
                1e-4, relative * abs(target))
        else:
            assert references[k]["reference_status"] == "no_solution_reported"
            ok = status in {"no_solution_reported", "infeasible", "unbounded"}
        if relative == .05:
            assert str(ok) == row[model + "_correct"]
        if ok:
            hits.add(k)
    return hits


predictions = load("template_cases")
references = load("reference_and_replay")
routes = load("route_replay")
priority = load("priority_cases")
ids = set(predictions)
assert ids == references.keys() == routes.keys() and len(ids) == 1208

direct = {k for k in ids if usable(predictions[k], "direct")}
orbit = {k for k in ids if usable(predictions[k], "orbit")}
support = {k for k in ids if routes[k]["state"] == "S"}
primary = {k for k in ids if usable(routes[k], "primary")}
assert support == primary and len(support) == 909
assert direct == priority.keys() and len(direct) == 1003 and len(orbit) == 1145
print("Primary reportability and support coincide:", len(support), "yes,", len(ids - support), "no")
both = direct & orbit
kept = direct & support
copied = both - kept
agree = {k for k in kept
         if predictions[k]["direct_status"] == predictions[k]["orbit_status"] == "optimal"
         and abs(float(predictions[k]["direct_objective"]) - float(predictions[k]["orbit_objective"])) <= 1e-4}
assert agree == {k for k in direct if priority[k]["absolute_1e-4"] == "agree"}
disagree = kept - agree
assert copied == {k for k in direct if routes[k]["state"] == "C"}
assert all(predictions[k]["direct_" + field] == predictions[k]["orbit_" + field]
           for k in copied for field in ("status", "objective"))
assert (len(disagree), len(copied), len(agree)) == (94, 236, 664)

d, o = matches("direct", .05), matches("orbit", .05)
print("Availability | n | Direct matches | ORBIT matches | net")
for label, g, expected in [
    ("Both", both, (994, 849, 895)), ("ORBIT only", orbit - direct, (151, 11, 130)),
    ("Direct only", direct - orbit, (9, 4, 0)), ("Neither", ids - direct - orbit, (54, 0, 0)),
    ("All", ids, (1208, 864, 1025))]:
    counts = (len(g), len(g & d), len(g & o))
    assert counts == expected
    print(label, *counts, counts[2] - counts[1])
gain = len(o - direct) - len(d - direct)
print(f"Without reportable Direct answer: {gain}/{len(o)-len(d)} net matches ({gain/(len(o)-len(d)):.2%})")

def contribution(group):
    selected = group & kept
    expected = Fraction(len(selected) * len(group - d), len(group))
    return (expected - len(selected - d)) / len(kept)


pooled = contribution(direct)
excluded = direct - kept
assert pooled == Fraction(len(excluded), len(direct)) * (
    Fraction(len(excluded - d), len(excluded)) - Fraction(len(kept - d), len(kept)))
parts = {split: contribution({k for k in direct if routes[k]["split"] == split})
         for split in sorted({r["split"] for r in routes.values()})}
stratified = sum(parts.values())
share = parts["MAMO:easy_lp"] / stratified
assert round(float(pooled) * 100, 3) == 4.401
assert round(float(stratified) * 100, 3) == 4.488
assert round(float(share) * 100, 2) == 93.16
for split, part in parts.items():
    print(split, f"{float(part)*100:.4f} pp")
print(f"Pooled {float(pooled)*100:.4f} pp, split quotas {float(stratified)*100:.4f} pp, EasyLP {float(share):.2%}")

for rel, expected in [(.05, [(53, 7), (65, 65), (27, 27)]),
                      (.01, [(72, 10), (67, 67), (41, 41)]),
                      (0., [(85, 14), (68, 68), (47, 47)])]:
    dx, ox = matches("direct", rel), matches("orbit", rel)
    counts = [(len(g - dx), len(g - ox)) for g in (disagree, copied, agree)]
    assert counts == expected
    print(f"{rel:.0%} relative tolerance, floor 1e-4. Direct/ORBIT misses, disagreement, copy, agreement:", counts)
for name, hits in [("Direct", d), ("ORBIT", o)]:
    print(name, "flagged / total mismatches among 994:", len((disagree | copied) - hits), "/", len(both - hits))

hybrid_hits = (kept & o) | (excluded & d)
queue = disagree | excluded
assert (len(hybrid_hits), len(direct - hybrid_hits), len(queue - hybrid_hits)) == (899, 104, 77)
print(f"Hypothetical substitution on all 1,003: {len(hybrid_hits)} matches, "
      f"{len(queue - hybrid_hits)}/{len(direct - hybrid_hits)} mismatches flagged "
      f"({len(queue - hybrid_hits)/len(direct - hybrid_hits):.2%})")

added = {k for k in kept if routes[k]["reviewed"] == "1"}
special = {k for k in kept if routes[k]["inferred_group"] != "remaining"}
for name, mask, expected in [("absolute_1e-4", set(), 82.00),
                             ("withhold_reviewed", added, 65.03),
                             ("withhold_union", added | special, 61.37)]:
    first = disagree - mask
    remaining = excluded | mask
    assert first == {k for k in direct if priority[k][name] == "disagree"}
    assert remaining == {k for k in direct if priority[k][name] == "no_support"}
    slots = 339 - len(first)
    assert 0 <= slots <= len(remaining)
    count = len(first - d) + slots * len(remaining - d) / len(remaining)
    share = count / len(direct - d)
    assert round(100 * share, 2) == expected
    print(name, f"expected Direct mismatches covered at 339 slots: {count:.2f} ({share:.2%})")
print(f"Uniform sampling: {339*len(direct-d)/len(direct):.2f} ({339/len(direct):.2%})")

demand = [0, 15, 10, 20, 12, 0]
changes = [b-a for a, b in zip(demand, demand[1:])]
assert sum(changes) == 0
assert all(sum(part) != 0 for n in range(1, 5) for part in combinations(changes, n))
print("IndustryOR 49: exact demand requires at least four start-duration pairs even for continuous rentals.")
