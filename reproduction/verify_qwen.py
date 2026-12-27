"""Reproduce Figure 2c's Qwen comparison from the accompanying anonymized rows."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE/"data"
CASES = DATA/"qwen_cases.csv"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(rows, summary, expected):
    s, e, tie, score = (np.array([int(r[field]) if r[field] else -1 for r in rows])
                        for field in ("support","mismatch","tie_rank","score"))
    k, n = int(s.sum()),len(rows)
    assert (n,k,e.sum(),e@s)==(*expected,82,17)
    order = np.lexsort((tie,-score))
    keep = order[:k]
    boundary = score[keep[-1]]
    m = int(sum(score==boundary))
    take = int(sum(score[keep]==boundary))
    diff = 100*(e[keep].sum()-e@s)/k
    stats = dict(n=n,k=k,s_errors=e@s,direct_errors=e.sum(),overlap_s=s[keep].sum(),
                 s_risk_pct=100*(e@s)/k,confidence_errors=e[keep].sum(),
                 confidence_risk_pct=100*e[keep].mean(),confidence_minus_s_pp=diff,
                 valid=sum(score>=0),at_cutoff=m,included_at_cutoff=take,
                 tied_valid_cases=sum(c for c in np.bincount(score[score>=0]) if c>1),
                 failures_selected=sum(score[keep]<0),random_expected_risk_pct=100*e.mean())
    assert (str(boundary) if boundary>=0 else "failed")==summary["cutoff"]
    rng = np.random.default_rng(3865922)
    samples=[]
    for _ in range(100):
        count = np.zeros((200,n),dtype=int)
        np.add.at(count,(np.arange(200)[:,None],rng.integers(n,size=count.shape)),1)
        quota = count@s
        prefix = np.minimum(count[:,order].cumsum(axis=1),quota[:,None])
        selection = np.diff(prefix,axis=1,prepend=0)
        samples.extend(100*((selection@e[order])-(count@(s*e)))/quota)
    stats["confidence_minus_s_low_pp"],stats["confidence_minus_s_high_pp"]=np.percentile(samples,[2.5,97.5])
    for key,v in stats.items():
        assert abs(v-float(summary[key]))<1e-9,(key,v,summary[key])
    print(summary["group"],int(stats["confidence_errors"]),"/",k,"minus S (pp)",round(diff,3))
    if summary["group"]=="easylp":
        assert stats["valid"] == 581 and np.unique(score).size == 30
        ties=json.loads((DATA/"qwen_ties.json").read_text())
        base=e[score>boundary].sum()
        bad=e[score==boundary].sum()
        assert ties["errors_at_cutoff"]==bad and ties["overlap_errors"]==s[keep]@e[keep]
        for rule, extra in (("uniform",take*bad/m),("maximum",min(take,bad)),("minimum",max(0,take-(m-bad)))):
            result=ties["cutoff_tie_sensitivity"][rule]
            assert abs(base+extra-result["errors"])<1e-9
            assert abs(100*(base+extra)/k-result["risk_pct"])<1e-9


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    run=json.loads((HERE/"protocol/qwen_run.json").read_text())
    assert hashlib.sha256(CASES.read_bytes()).hexdigest()==run["sha256"][CASES.name]
    rows=read(CASES)
    assert len(rows)==len({r["tie_rank"] for r in rows})==581
    assert [int(r["row"]) for r in rows]==list(range(1,582))
    assert all(r["score"] in set(map(str,range(101))) if r["response_state"]=="valid" else not r["score"] for r in rows)
    assert all(r["support"]=="1" and r["mismatch"]=="0" for r in rows if r["reviewed"]=="1")
    masked=[dict(r,support="0") if r["reviewed"]=="1" else r for r in rows]
    reduced=[r for r in masked if r["reviewed"]=="0"]
    main,withheld,excluded=read(DATA/"qwen_summary.csv")
    verify(rows,main,(581,345))
    verify(masked,withheld,(581,205))
    verify(reduced,excluded,(441,205))
    print("Verified retained risks, paired intervals and sensitivity to ties.")
