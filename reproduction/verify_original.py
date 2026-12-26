"""Check aggregate arithmetic in the original ORBIT manuscript (Table 7).

Run with Python 3.8+ using python3 verify_original.py. The CSV transcribes
pre-adjudication counts and reported agreement. Blank cells are inapplicable.
A and B denote the two rating columns. Neither identities nor case-level
records can be verified from these summaries. No new ratings are used.
"""
import csv
from math import sqrt
from pathlib import Path
from statistics import NormalDist


def report(label, k, n):
    """Two-sided 95% Wilson interval without continuity correction."""
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    center = (k + z**2 / 2) / (n + z**2)
    half = z * sqrt(k * (1 - p) + z**2 / 4) / (n + z**2)
    print(f"{label}  {k}/{n} ({p:.2%}), Wilson 95% CI [{center-half:.2%}, {center+half:.2%}]")


here = Path(__file__).resolve().parent
path = here / "original_audit.csv"
if not path.exists():
    path = here / "data" / path.name
with path.open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
data = {(r["measure"], r["group"]): r for r in rows}
if len(data) != len(rows) or len(rows) != 16:
    raise ValueError("Expected 16 distinct summary rows")

text = data["agreement", "overall"]
n = int(text["n"])
ratings = {}
print("Original manuscript aggregates. Full scores by rating column")
for dimension in ("objective", "variables_domains", "constraints", "coefficients_units",
                  "overall", "solver_consistency"):
    top = 1 if dimension == "solver_consistency" else 2
    for rater in ("A", "B"):
        row = data[dimension, rater]
        counts = [int(row[f"score_{i}"]) for i in range(top + 1)]
        if min(counts) < 0 or sum(counts) != n:
            raise ValueError(f"Inconsistent counts for {dimension} {rater}")
        ratings[dimension, rater] = counts
        print(f"{dimension:20} {rater}  {counts[top]}/{n} ({counts[top]/n:.2%})")

match, mismatch, total = (data["reference", g] for g in ("matching", "mismatching", "all"))
for field in ("neither_zero", "either_zero", "n"):
    if int(match[field]) + int(mismatch[field]) != int(total[field]):
        raise ValueError(f"Reference totals disagree for {field}")
for row in (match, mismatch, total):
    if int(row["neither_zero"]) + int(row["either_zero"]) != int(row["n"]):
        raise ValueError("Reference group counts disagree")

a, b = ratings["overall", "A"], ratings["overall", "B"]
if a[1] or a[2] != int(text["both_two"]) or b[2] < a[2]:
    raise ValueError("Overall scores conflict with the reported joint twos")
matrix = [[b[0], b[1], b[2] - a[2]], [0, 0, 0], [0, 0, a[2]]]
both = matrix[0][0]
if int(total["n"]) != n or a[0] + b[0] - both != int(total["either_zero"]):
    raise ValueError("The reference table conflicts with the overall ratings")
if int(mismatch["either_zero"]):
    raise ValueError("Joint zeros cannot all be assigned to the matching group")

cells = [(i, j) for i in range(3) for j in range(3)]
observed = sum(abs(i - j) * matrix[i][j] for i, j in cells)
expected = sum(abs(i - j) * a[i] * b[j] for i, j in cells) / n
kappa = 1 - observed / expected
exact = sum(matrix[i][i] for i in range(3))
if exact != int(text["exact"]) or round(kappa, 3) != float(text["linear_kappa"]):
    raise ValueError("Agreement differs from the manuscript")
print("Implied overall counts (A rows, B columns, order 0/1/2)", matrix)
print(f"Exact agreement {exact}/{n} ({exact/n:.2%}), linearly weighted Cohen's kappa {kappa:.8f}")
print("Descriptive intervals for the reviewed sample only")
report("Matching, either overall score zero", int(match["either_zero"]), int(match["n"]))
report("Matching, both overall scores zero", both, int(match["n"]))
report("Mismatching, either overall score zero", int(mismatch["either_zero"]), int(mismatch["n"]))
