# Replay of archived solver models

Run both commands from the package root containing `verify_solver_archive.py` with Python assertions enabled. The verifier reads the files in place. It makes no network requests and leaves the supplied results unchanged.

## Check the supplied results

```sh
python3 -B verify_solver_archive.py
```

This check uses only the Python standard library. It joins [case_results.csv](case_results.csv) to the 909 supported cases in [route_replay.csv](../data/route_replay.csv) by `case_id`. It checks the stored statuses, available objectives, applicable flags and numerical tolerances, then recomputes the counts and maximum violations in [summary.json](summary.json). Empty cells denote inapplicable checks or unavailable values. This step does not read the original models or run a solver.

## Repeat the solves

Use this checkout or the [original ORBIT snapshot](https://github.com/lwk1122/ORBIT_MSEOR/tree/2e7e007e97d32b423d71efc761d2f953fc4bed5a). Replace the example path with the directory containing `src` and `records`. The recorded environment used Python 3.11.4, NumPy 2.4.4 and SciPy 1.17.1.

```sh
python3 -B verify_solver_archive.py --project /path/to/ORBIT_MSEOR
```

The verifier imports `src/orbit_or/optimization.py` directly from this checkout and warns if its SHA-256 differs from both versions. It reads `predictions.json`, `artifact_archive_index.csv` and `artifact_archives.zip` under `records/orbit`. If an extracted `records/orbit/artifact_archives/` directory exists, the verifier uses its JSON files instead. The batch generator, model weights, API credentials and benchmark prompts are unnecessary.

For all 909 cases the verifier checks the output fields and the links between predictions, solver runs, artifacts and the index. **IndustryOR:test:17** receives only these checks. Its replay and assignment fields are blank. The other 908 cases receive an artifact content hash check and a fresh solve.

| Models | Method | Optimal | Infeasible |
| --- | --- | ---: | ---: |
| 729 mixed-integer backend calls | ORBIT parser and SciPy `milp` with HiGHS | 715 | 14 |
| 138 continuous backend calls | ORBIT parser and SciPy `linprog` with HiGHS | 137 | 1 |
| 41 traveling salesman models | Enumerate directed tours with one fixed start | 41 | 0 |
| 908 total | | 893 | 15 |

For all 893 optima the verifier checks the stored assignment and its objective. Linear model checks allow absolute violations up to `1e-6` for bounds, integrality and constraints. Tour checks cover the city sequence, return to the start and selected arcs. Each replayed or assignment objective `a` must satisfy `abs(a-b) <= max(1e-6, 1e-9 * max(abs(a), abs(b)))` against the archived objective `b`. For the 15 infeasible models the verifier checks the status and absence of a saved objective and assignment.

## Reader compatibility

The archived ORBIT parser reads the stored linear programs before SciPy invokes HiGHS. Loading the same text directly with the native HiGHS 1.12.0 LP reader is a different check. We observed two differences in a separate compatibility test on temporary copies.

- In NL4Opt 231 the native reader rejected a row name beginning with a digit. Prefixing such names with a letter allowed the model to load with an optimal objective of 60.
- In NL4Opt 69 the native reader retained an extra variable `x_i` from the bounds section. It has zero objective coefficient and appears in no constraint. Extending the stored assignment with zero for this variable satisfies its bounds and leaves the objective unchanged at approximately 36.6667.

The default replay uses the archived parser and unmodified inputs for both cases. Neither adjustment is part of the 908 solves.

Success means all applicable checks passed and the process exited with code zero. The linear solves reuse the original solver backend. Replay tests computational consistency of the stored models. It cannot establish whether they faithfully represent the source problems or match the benchmark references. [verify_replay.py](../verify_replay.py) separately checks five formulation changes from the additional AI review.
