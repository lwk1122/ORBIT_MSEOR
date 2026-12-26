"""Check the supplied replay table. With --project, also solve the archived models."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "solver_replay"
OUTPUT_ONLY = "IndustryOR:test:17"
OPTIMIZATION_SHA256 = "d980ba39bc9f9886c2cde6e73787685ce66f1e1825dea1655a0075eac34c7737"
RELEASE_SHA256 = "effdd9010bed821faac4a7725f7af2676e0d9619c1dad57ef706c5c76816502b"
LANGUAGES = {
    "scipy_milp": "lp", "scipy_linprog": "lp", "exact_tsp_enumeration": "tsp_json",
    "exact_bombing_success_enumeration": "bombing_success_json",
}
RESIDUALS = ("max_bound_violation", "max_integrality_violation", "max_constraint_violation")
ABS_TOL = 1e-6
REL_TOL = 1e-9


def close(a, b):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=ABS_TOL, rel_tol=REL_TOL)


def lp_replay(content, run, optimization):
    model = optimization.parse_lp_artifact(content)
    solve = {"scipy_milp": optimization._milp_solver_payload,
             "scipy_linprog": optimization._linprog_solver_payload}
    backend = run["solver_backend"]
    if backend == "scipy_linprog" and any(model.integrality):
        raise ValueError("Continuous backend would relax integer variables")
    fresh = solve[backend](model)
    row = {"replay_status": fresh["status"], "replay_objective": fresh["objective_value"]}
    values = run["variable_values_json"]
    if run["status"] == "solver_infeasible":
        row["no_primal_fields_ok"] = not values and run["objective_value"] is None
        return row

    if set(values) != set(model.variables) or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Archived variables missing, unexpected or nonfinite")
    bounds = integrality = violation = 0.0
    for name, (lo, hi), integer in zip(model.variables, model.bounds, model.integrality):
        x = values[name]
        if lo is not None:
            bounds = max(bounds, lo - x)
        if hi is not None:
            bounds = max(bounds, x - hi)
        if integer:
            integrality = max(integrality, abs(x - round(x)))
    for c in model.constraints:
        lhs = math.fsum(k * values[name] for name, k in c["coeffs"].items())
        d = lhs - c["rhs"]
        violation = max(violation, {"<=": d, ">=": -d, "=": abs(d)}[c["operator"]])
    row.update(
        max_bound_violation=bounds, max_integrality_violation=integrality,
        max_constraint_violation=violation,
        assignment_feasible=max(bounds, integrality, violation) <= ABS_TOL,
        assignment_objective=math.fsum(k * values[v] for v, k in zip(model.variables, model.objective)),
    )
    return row


def tsp_replay(content, run):
    model = json.loads(content)
    if model["schema"] != "orbit_tsp.v1" or model["objective"] != "minimize_total_tour_cost":
        raise ValueError("Unexpected TSP model")
    first, *rest = model["cities"]
    costs = model["costs"]

    def cost(path):
        return math.fsum(costs[str(i)][str(j)] for i, j in itertools.pairwise(path))

    optimum = min(cost((first, *perm, first)) for perm in itertools.permutations(rest))
    values = run["variable_values_json"]
    tour = values["tour"]
    feasible = (
        tour[0] == tour[-1]
        and sorted(tour[:-1]) == sorted(model["cities"])
        and values["arcs"] == {f"x_{i}_{j}": 1 for i, j in itertools.pairwise(tour)}
    )
    return {
        "replay_status": "optimal", "replay_objective": optimum,
        "assignment_feasible": feasible, "assignment_objective": cost(tour) if feasible else None,
    }


def verify(record, prediction, optimization):
    artifact, = record["artifacts"]
    run, = record["solver_runs"]
    saved = record["evaluation"]["prediction"]
    language = artifact["model_language"]
    row = {
        "case_id": record["case_id"], "model_language": language, "backend": run["solver_backend"],
        "archived_status": run["status"],
        "output_fields_match": all(
            run[key] == saved[key] == prediction[key] for key in ("status", "objective_value")
        ),
        "archive_links_match": (
            run["id"] == saved["solver_run_id"] and run["artifact_id"] == artifact["id"]
            and run["solver_backend"] == saved["solver_backend"]
        ),
        "replayed": language in {"lp", "tsp_json"},
    }
    if record["case_id"] == OUTPUT_ONLY:
        return row
    content = artifact["content"]
    row["content_hash_ok"] = hashlib.sha256(content.encode()).hexdigest() == artifact["content_hash"]
    row["archived_objective"] = run["objective_value"]
    row.update(lp_replay(content, run, optimization) if language == "lp" else tsp_replay(content, run))
    row["status_match"] = row["replay_status"] == run["status"]
    if run["status"] == "optimal":
        row["objective_match"] = row["replay_objective"] is not None and close(
            row["replay_objective"], run["objective_value"]
        )
        row["assignment_objective_match"] = row["assignment_objective"] is not None and close(
            row["assignment_objective"], run["objective_value"]
        )
        row["assignment_ok"] = row["assignment_feasible"] and row["assignment_objective_match"]
        row["replay_match"] = row["status_match"] and row["objective_match"]
    else:
        row["replay_match"] = row["status_match"] and row["replay_objective"] is None
    return row


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["case_id"]: r for r in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate case ID in {path.name}")
    return by_id


def check_recorded_results():
    routes = table(HERE / "data/route_replay.csv")
    supported = {k: r for k, r in routes.items() if r["state"] == "S"}
    results = table(RESULTS / "case_results.csv")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert len(routes) == 1208 and len(results) == summary["records"] == 909
    assert results.keys() == supported.keys()
    checked, statuses, backends = Counter(), Counter(), Counter()
    maxima = dict.fromkeys(RESIDUALS, 0.0)
    for case, r in results.items():
        route = supported[case]
        replayed = case != OUTPUT_ONLY
        status = route["final_status"]
        assert r["archived_status"] == status and r["replayed"] == str(replayed), case
        backends[r["backend"]] += 1
        language = LANGUAGES[r["backend"]]
        assert r["model_language"] == language and (language in {"lp", "tsp_json"}) == replayed, case
        checks = ["output_fields_match", "archive_links_match"]
        if replayed:
            assert r["replay_status"] == status and r["archived_objective"] == route["final_objective"], case
            statuses[status] += 1
            checks.extend(["content_hash_ok", "status_match", "replay_match"])
            if status == "optimal":
                checks.extend(["objective_match", "assignment_feasible",
                               "assignment_objective_match", "assignment_ok"])
                for key in ("replay_objective", "assignment_objective"):
                    assert close(float(r[key]), float(r["archived_objective"])), (case, key)
            else:
                assert status == "solver_infeasible" and not r["archived_objective"], case
                checks.append("no_primal_fields_ok")
        else:
            assert not r["replay_status"] and not r["archived_objective"], case
        if not replayed or status != "optimal":
            assert not r["replay_objective"] and not r["assignment_objective"], case
        for key in RESIDUALS:
            if language == "lp" and status == "optimal":
                value = float(r[key])
                assert 0 <= value <= ABS_TOL, (case, key)
                maxima[key] = max(maxima[key], value)
            else:
                assert not r[key], (case, key)
        flags = {k: v for k, v in r.items() if v and k.endswith(("_match", "_ok", "_feasible"))}
        assert flags == dict.fromkeys(checks, "True"), case
        checked.update(checks)
    assert summary["checks"] == {k: {"checked": n, "passed": n} for k, n in checked.items()}
    assert summary["replayed"] == sum(statuses.values()) == 908
    assert summary["replay_status_counts"] == statuses == {"optimal": 893, "solver_infeasible": 15}
    assert summary["backend_counts"] == backends and summary["max_lp_violations"] == maxima
    assert summary["output_only_ids"] == [OUTPUT_ONLY] and summary["failed_ids"] == []
    assert summary["tolerances"]["bounds_integrality_constraints_abs"] == ABS_TOL
    assert summary["tolerances"]["objective"] == "abs(a-b) <= max(1e-6, 1e-9 * max(abs(a), abs(b)))"
    assert summary["versions"] == {"python": "3.11.4", "scipy": "1.17.1", "numpy": "2.4.4"}
    print("Verified the 909 supplied rows and summary against the supported cases in route_replay.csv.")
    return results, supported


def records(root):
    directory = root / "artifact_archives"
    if directory.is_dir():
        for path in directory.glob("*.json"):
            yield "artifact_archives/" + path.name, json.loads(path.read_bytes())
    else:
        with zipfile.ZipFile(root / "artifact_archives.zip") as archive:
            for entry in archive.infolist():
                if entry.filename.endswith(".json"):
                    yield entry.filename, json.loads(archive.read(entry))


def replay(project, results, supported):
    import numpy
    import scipy

    source = project / "src/orbit_or/optimization.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() not in (OPTIMIZATION_SHA256, RELEASE_SHA256):
        print("Warning: optimization.py differs from both the release and snapshot 2e7e007.", file=sys.stderr)
    sys.path.insert(0, str(project / "src"))
    from orbit_or import optimization

    assert Path(optimization.__file__).resolve() == source.resolve()
    print(f"Python {sys.version.split()[0]}, NumPy {numpy.__version__}, SciPy {scipy.__version__}")
    root = project / "records/orbit"
    predictions = json.loads((root / "predictions.json").read_bytes())["predictions"]
    index = table(root / "artifact_archive_index.csv")
    assert index.keys() == results.keys()
    for name, record in records(root):
        case = record["case_id"]
        entry = index.pop(case)
        assert entry["archive_path"] == "records/orbit/" + name, case
        assert entry["source_archive_sha256"] == record["source_archive_sha256"], case
        route = supported[case]
        assert record["workflow_mode"] == route["workflow_mode"], case
        assert entry["orbit_status"] == route["final_status"], case
        assert entry["orbit_objective"] == route["final_objective"], case
        objective = float(route["final_objective"]) if route["final_objective"] else None
        assert predictions[case]["objective_value"] == objective, case
        fresh = verify(record, predictions[case], optimization)
        assert entry["solver_statuses"] == fresh["archived_status"], case
        assert entry["solver_backends"] == fresh["backend"], case
        assert entry["artifact_languages"] == fresh["model_language"], case
        for key, saved in results[case].items():
            if key == "replay_objective" and saved:
                assert fresh["objective_match"], (case, key)
            else:
                assert saved == ("" if fresh.get(key) is None else str(fresh[key])), (case, key)
    assert not index, f"Missing archive records: {sorted(index)}"
    print("Verified all 909 outputs and links. Replayed 908 models (893 optimal, 15 infeasible).")
    print(f"{OUTPUT_ONLY} had output and link checks only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="ORBIT_MSEOR project root")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled (omit -O and -OO).")
    results, supported = check_recorded_results()
    if args.project:
        replay(args.project.resolve(), results, supported)
    else:
        print("The supplied rows record 893 optimal and 15 infeasible replays.")
        print(f"{OUTPUT_ONLY} has output and link checks only.")
        print("No models solved in this check. To replay the public snapshot, run")
        print("python3 -B verify_solver_archive.py --project /path/to/ORBIT_MSEOR")


if __name__ == "__main__":
    main()
