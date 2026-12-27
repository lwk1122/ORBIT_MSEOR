"""Recompute review rates by split and tolerance and check shared paths and fallback timings (standard library)."""
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, median, quantiles

if not __debug__:
    raise SystemExit("Use Python with assertions enabled")


def read(name, count):
    with (Path(__file__).parent / 'data' / (name + '.csv')).open(newline='') as f:
        rows = list(csv.DictReader(f))
    cases = {r['case_id']: r for r in rows}
    assert len(cases) == len(rows) == count
    return cases


refs = read('reference_and_replay', 1208)
pred = read('template_cases', 1208)
routes = read('route_replay', 1208)
pool = read('direct_pool', 1003)
priority = read('priority_cases', 1003)
assert refs.keys() == pred.keys() == routes.keys()
assert pool.keys() == priority.keys() < refs.keys()
shared = Counter()
fallback = 0
for k, r in refs.items():
    state = routes[k]['state']
    assert len(r['fast_path_sha256']) == 64
    assert math.isfinite(float(r['direct_seconds']))
    if k in pool:
        assert float(r['direct_seconds']) == float(pool[k]['runtime_s'])
    if state == 'C':
        assert not r['final_path_sha256']
        assert float(r['direct_seconds']) == float(r['fallback_seconds'])
        fallback += 1
    else:
        assert len(r['final_path_sha256']) == 64 and not r['fallback_seconds']
        same = r['fast_path_sha256'] == r['final_path_sha256']
        assert same == (routes[k]['reviewed'] == '0')
        if same:
            shared[state] += 1
assert shared == {'S': 769, 'U': 16} and fallback == 283
print('Shared record paths', dict(shared), 'equal fallback and Direct times', fallback)

with (Path(__file__).parent / 'data/runtime_summary.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
expected = {(method, split) for method in ('direct_minimax_recorded', 'orbit_full_direct_fallback')
            for split in {r['split'] for r in routes.values()} | {''}}
for row in rows:
    split = (row['dataset'] + ':' + row['split']) if row['split'] else ''
    expected.remove((row['method'], split))
    times = [float(r['direct_seconds']) for k, r in refs.items() if not split or routes[k]['split'] == split]
    assert len(times) == int(row['case_count']) == int(row['runtime_count'])
    stats = [float(row[key]) for key in ('avg_runtime_s', 'p50_runtime_s', 'p95_runtime_s')]
    if row['method'] == 'direct_minimax_recorded':
        calculated = [fmean(times), median(times), quantiles(times, n=100, method='inclusive')[94]]
        assert all(math.isclose(a, b) for a, b in zip(stats, calculated))
    mean, mid, high = stats
    print(row['method'], split or 'all', f'mean {mean:.2f}s, median {mid:.2f}s, p95 {high:.2f}s,',
          'historical call proxy', round(float(row['avg_provider_call_proxy']), 2))
assert not expected


def matched(k, model, rel):
    ref, case = refs[k], pred[k]
    status = case[model + '_status']
    if ref['reference_status'] == 'no_solution_reported':
        assert not ref['reference_value']
        return status in {'infeasible', 'solver_infeasible', 'unbounded',
                          'solver_unbounded', 'no_solution_reported'}
    assert ref['reference_status'] == 'optimal'
    v = float(ref['reference_value'])
    return status == 'optimal' and abs(float(case[model + '_objective']) - v) <= max(1e-4, rel * abs(v))


queue = set()
for k in pool:
    a = pred[k]
    if routes[k]['state'] != 'S' or a['direct_status'] != a['orbit_status']:
        queue.add(k)
    else:
        assert a['direct_status'] == 'optimal'
        if abs(float(a['direct_objective']) - float(a['orbit_objective'])) > 1e-4:
            queue.add(k)
assert queue == {k for k, r in priority.items() if r['absolute_1e-4'] != 'agree'}
assert len(queue) == 339

models = ('direct', 'orbit', 'selector')
for k, case in pred.items():
    for model in models:
        assert matched(k, model, .05) == (case[model + '_correct'] == 'True'), (k, model)
missed = {k for k in pool if not matched(k, 'direct', .05)}
for name, expected in [
    ('NL4OPT:test', (229, 24, 10, 22)),
    ('MAMO:easy_lp', (581, 253, 81, 82)),
    ('MAMO:complex_lp', (128, 50, 24, 38)),
    ('IndustryOR:test', (65, 12, 8, 8)),
    ('Without EasyLP', (422, 86, 42, 68)),
    ('All', (1003, 339, 123, 150)),
]:
    if name == 'Without EasyLP':
        ids = {k for k in pool if pool[k]['split'] != 'MAMO:easy_lp'}
    else:
        ids = {k for k in pool if name in ('All', pool[k]['split'])}
    n, q, h, m = len(ids), len(ids & queue), len(ids & queue & missed), len(ids & missed)
    assert (n, q, h, m) == expected
    print(f'Review of {name}: {q}/{n} ({q/n:.2%}), {h}/{m} ({h/m:.2%}), queue risk {h/q:.2%}')

for rel, expected in [(.05, (864, 1025, 963, 123, 150)),
                      (.01, (828, 998, 943, 145, 186)),
                      (0., (806, 980, 920, 161, 208))]:
    totals = [sum(matched(k, m, rel) for k in pred) for m in models]
    misses = {k for k in pool if not matched(k, 'direct', rel)}
    h, m = len(queue & misses), len(misses)
    assert (*totals, h, m) == expected
    print(f'Reference relative tolerance {rel:.0%}: Direct {totals[0]}, ORBIT {totals[1]}, {h}/{m} ({h/m:.2%})')
