"""Check the path denominators, fixed-answer subsets, review queue and worked examples."""
import argparse
import hashlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from verify_solver_archive import records, table

if not __debug__:
    raise SystemExit("Use Python with assertions enabled.")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, help="Also compare inputs with a local ORBIT snapshot.")
project = parser.parse_args().project
here = Path(__file__).resolve().parent
data = here / "data"
refs = table(data / "reference_and_replay.csv")
routes = table(data / "route_replay.csv")
pred = table(data / "template_cases.csv")
primary = table(data / "primary_paths.csv")
assert len(refs) == 1208 and refs.keys() == routes.keys() == pred.keys()

available = {k for k, r in refs.items() if r["final_path_sha256"]}
missing = refs.keys() - available
remaining = {k for k, r in routes.items() if r["inferred_group"] == "remaining"}
support = {k for k, r in routes.items() if r["state"] == "S"}
assert missing == primary.keys() == {k for k in routes if routes[k]["state"] == "C"}
assert len(missing) == 283 and missing <= remaining
for k in missing:
    assert primary[k]["primary_path_sha256"] == refs[k]["fast_path_sha256"]
    assert float(refs[k]["fallback_seconds"]) == float(refs[k]["direct_seconds"])
print(len(missing), "fallback paths match fast paths and copied times match Direct")
for group, expected in [(refs.keys() - remaining, (193, 193)), (remaining, (716, 1015)),
                        (remaining & available, (716, 732))]:
    n, d = len(group & support), len(group)
    assert (n, d) == expected
    print(f"Table 8 support {n}/{d} ({n/d:.2%})")

pool = table(data / "direct_pool.csv")
priority = table(data / "priority_cases.csv")
assert pool.keys() == priority.keys() and len(pool) == 1003
agree = set()
for k in pool.keys() & support:
    p = pred[k]
    if p["orbit_status"] == p["direct_status"]:
        assert p["direct_status"] == "optimal"
        if abs(float(p["direct_objective"]) - float(p["orbit_objective"])) <= 1e-4:
            agree.add(k)
assert agree == {k for k, r in priority.items() if r["absolute_1e-4"] == "agree"}
flags = pool.keys() - agree
states = Counter(routes[k]["state"] for k in flags)
assert states == {"C": 236, "U": 9, "S": 94}
print("Table 9 flagged cases by state", dict(sorted(states.items())))
examples = table(data / "semantic_examples.csv")
assert set(examples) == {"MAMO:easy_lp:104", "MAMO:easy_lp:368"}
for k, example in examples.items():
    assert k in agree
    value = float(refs[k]["reference_value"])
    assert float(pred[k]["direct_objective"]) == float(pred[k]["orbit_objective"]) == value
    assert value == float(example["archived_objective"]) == float(example["revised_objective"])
    print("Figure 5", k, "unflagged, common value", value)

missed = {k for k in pool if pred[k]["direct_correct"] == "False"}
outside = {k for k in pool if routes[k]["split"] != "MAMO:easy_lp"}
for group, expected in [(outside, (68, 422)), (outside & support, (63, 413)), (outside - support, (5, 9))]:
    n, d = len(group & missed), len(group)
    assert (n, d) == expected
    print(f"Outside EasyLP, Direct mismatches {n}/{d} ({n/d:.2%})")
shared = missed & agree
assert len(shared) == 27 and all(pred[k]["orbit_correct"] == "False" for k in shared)
by_split = Counter(routes[k]["split"] for k in shared)
assert by_split == {"MAMO:complex_lp": 14, "NL4OPT:test": 12, "MAMO:easy_lp": 1}
print("Unflagged mismatches", dict(sorted(by_split.items())))

costs = json.loads((data / "tour_costs.json").read_bytes())
models = table(here / "solver_replay/case_results.csv")
assert costs.keys() == {k for k, r in models.items() if r["model_language"] == "tsp_json"}
lower, beyond = set(), set()
for k, c in costs.items():
    cities = tuple(c)
    assert all(set(c[i]) == set(c) - {i} for i in cities)
    cycles = ((cities[0], *tail, cities[0]) for tail in permutations(cities[1:]))
    tour = min(sum(c[i][j] for i, j in zip(path, path[1:])) for path in cycles)
    assignment = min(sum(c[i][j] for i, j in zip(cities, p)) for p in permutations(cities)
                     if all(i != j for i, j in zip(cities, p)))
    ref = float(refs[k]["reference_value"])
    assert assignment <= tour == float(pred[k]["orbit_objective"])
    if assignment == ref < tour:
        lower.add(k)
        if tour - ref > max(1e-4, .05 * abs(ref)):
            beyond.add(k)
    if k in shared:
        assert k in beyond and tour == float(pred[k]["direct_objective"])
        print(k, "common tour cost", tour, "assignment and reference", assignment)
assert (len(costs), len(lower), len(beyond), len(shared & costs.keys())) == (41, 34, 28, 11)
print("Tours, lower assignment references, beyond tolerance, unflagged", len(costs),
      len(lower), len(beyond), len(shared & costs.keys()))

def allocations(units, months):
    if months == 1:
        yield (units,)
    else:
        for first in range(units + 1):
            for rest in allocations(units - first, months - 1):
                yield (first, *rest)


def plans(left, lengths, pairs, cost):
    if not left:
        yield cost, pairs, 2 <= len(lengths) <= 3 and not {1, 4} <= lengths
        return
    for row in allocations(left[0], len(left)):
        rest = tuple(left[j] - sum(row[j:]) for j in range(1, len(left)))
        if any(x < 0 for x in rest):
            continue
        new = {j for j, x in enumerate(row, 1) if x}
        rent = sum(x * rate for x, rate in zip(row, (4000, 7500, 10500, 13000)))
        yield from plans(rest, lengths | new, pairs + len(new), cost + rent)


warehouse = "IndustryOR:test:49"
all_plans = list(plans((15, 10, 20, 12), set(), 0, 0))
feasible = [cost for cost, pairs, allowed in all_plans if allowed]
fewest = min(pairs for cost, pairs, allowed in all_plans)
best = min(feasible)
assert (len(feasible), best, feasible.count(best), fewest) == (10958, 208000, 3, 4)
assert best == float(pred[warehouse]["orbit_objective"]) == float(refs[warehouse]["reference_value"])
print("IndustryOR 49 feasible plans, optimum, minimizers, minimum pairs before length restrictions",
      len(feasible), best, feasible.count(best), fewest)

if project:
    root = project / "records"
    final = json.loads((root / "orbit/predictions.json").read_bytes())["predictions"]
    assert final.keys() == refs.keys()
    for k, r in final.items():
        path = r.get("archive_path")
        assert bool(path) == (k in available)
        if path:
            assert hashlib.sha256(path.encode()).hexdigest() == refs[k]["final_path_sha256"]
            assert path.split("/archive/")[0].split("/")[-1] == routes[k]["run_label"]
        else:
            assert r["runtime_s"] == float(refs[k]["fallback_seconds"])
    seen = set()
    for _, record in records(root / "orbit"):
        k = record["case_id"]
        if k in costs:
            model = json.loads(record["artifacts"][0]["content"])
            assert set(map(str, model["cities"])) == costs[k].keys() and model["costs"] == costs[k]
            seen.add(k)
        if k == warehouse:
            values = record["solver_runs"][0]["variable_values_json"]
            assert {i: v for i, v in values.items() if v and i.startswith("x_")} == {
                "x_start_1_len_1": 5, "x_start_1_len_3": 10, "x_start_3_len_2": 10, "x_start_4_len_1": 2}
            seen.add(k)
    assert seen == costs.keys() | {warehouse}
    print("Verified final paths, fallback times, tour costs and warehouse rentals against the supplied project")
    for name, target, field in [("no_solver_validation_proxy", primary, "primary_path_sha256"),
                                ("no_role_review", refs, "fast_path_sha256")]:
        source = root / "diagnostic_variants" / (name + "_predictions.json")
        if not source.is_file():
            print(name, "absent from this snapshot. Checked paired path digests only.")
            continue
        rows = json.loads(source.read_bytes())["predictions"]
        for k in missing:
            path = rows[k]["archive_path"]
            assert path.split("/archive/")[0].split("/")[-1] == routes[k]["run_label"]
            assert hashlib.sha256(path.encode()).hexdigest() == target[k][field]
        print(name, "verified fallback run labels and path digests")
