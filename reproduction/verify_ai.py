"""Recompute the AI comparison from de-identified case-level ratings. Standard library only."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

data = Path(__file__).resolve().parent/"data"
with (data/"ai_paired.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
report = json.loads((data/"ai_summary.json").read_text())
assert len(rows) == len({r["record"] for r in rows}) == report["n_total"] == 48
assert Counter(r["split"] for r in rows) == {s: 12 for s in report["by_split"]}
assert all(r["reference_match"] in ("0","1") for r in rows)
raw = [tuple(int(r[k]) if r[k] else None for k in ("A_overall","B_overall")) for r in rows]
pairs = [p for p in raw if None not in p]
assert len(pairs)==report["n"] and len(rows)-len(pairs)==report["incomplete_pairs"]
for split,counts in report["by_split"].items():
    group = [(int(r["reference_match"]),p) for r,p in zip(rows,raw) if r["split"]==split]
    rated = [(match,p) for match,p in group if None not in p]
    assert counts == dict(n=len(group), paired=len(rated),
                          matches=sum(match for match,_ in group),
                          paired_matches=sum(match for match,_ in rated),
                          either=sum(min(p)==0 for _,p in rated),
                          both=sum(max(p)==0 for _,p in rated)), split
    print(split, "matches", counts["matches"], "paired matches", counts["paired_matches"])
totals = Counter()
for counts in report["by_split"].values():
    totals.update(counts)
assert totals["matches"]==report["matches"]==report["match_both_bounds"]["n"]==46
assert totals["paired_matches"]==report["paired_matches"]==report["match_both"]["n"]==43
assert totals["either"]==report["either_zero"] and totals["both"]==report["both_zero"]
print("Reference matches", report["matches"], "of", len(rows),
      "and", report["paired_matches"], "of", len(pairs), "complete pairs")
assert [sum(p[j] is None for p in raw) for j in range(2)]==report["missing_overall"]
assert [[pairs.count((i,j)) for j in range(3)] for i in range(3)] == report["overall_by_score_012"]
assert sum(a==b for a,b in pairs)==report["exact"]
observed = sum(abs(a-b) for a,b in pairs)
expected = sum(abs(a-b) for a,_ in pairs for _,b in pairs)/len(pairs)
if expected:
    assert math.isclose(report["kappa_linear"],1-observed/expected,abs_tol=1e-12)
else:
    assert report["kappa_linear"] is None
for field,counts in report["dimensions_counts_ascending"].items():
    for session,values in zip("AB",counts):
        levels=Counter(int(r[f"{session}_{field}"]) for r in rows if r[f"{session}_{field}"])
        assert [levels[i] for i in range(len(values))]==values and sum(values)==sum(levels.values())
for label,truth in [("match","1"),("mismatch","0")]:
    observations=[p for p,r in zip(raw,rows) if r["reference_match"]==truth]
    group=[p for p in observations if None not in p]
    n=len(group)
    for rule,criterion in [("either",min),("both",max)]:
        k=sum(criterion(p)==0 for p in group)
        m=report[f"{label}_{rule}"]
        assert k==m["flagged"] and n==m["n"]
        if n:
            z=NormalDist().inv_cdf(.975)
            center=(k+z**2/2)/(n+z**2)
            margin=z*math.sqrt(k*(1-k/n)+z**2/4)/(n+z**2)
            assert math.isclose(m["rate"],k/n,abs_tol=1e-12)
            assert all(abs(x-y)<1e-12 for x,y in zip(m["wilson_95"],[center-margin,center+margin]))
        bounds=report[f"{label}_{rule}_bounds"]
        possible=[{criterion(a,b)==0 for a in ([0,1,2] if x is None else [x])
                   for b in ([0,1,2] if y is None else [y])} for x,y in observations]
        assert [len(observations),sum(False not in p for p in possible),sum(True in p for p in possible)]==[
            bounds["n"],bounds["minimum"],bounds["maximum"]]
        print(label,rule,k,n)
print("Verified paired scores, dimensions, agreement, kappa and intervals.")
