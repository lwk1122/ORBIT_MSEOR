# Selection and review of fixed Direct answers

Run `python3 -B verify_priority.py` from the extracted reproduction package with Python 3.11 and NumPy (tested with 2.4.4). The script checks Table 9 and the review sensitivity analyses offline. It reads the supplied CSV files and compares every row and field of the five derived tables with a fresh calculation.

## Cases and provenance

Join [Direct answers](../data/direct_pool.csv), [routes](../data/route_replay.csv) and [predictions](../data/template_cases.csv) by `case_id`. Keep the 1,003 reportable Direct answers in the order of the Direct file. Each mismatch flag retains the original benchmark score throughout.

Special runs have an `inferred_group` of `case`, `monitoring` or `repair`. The `reviewed` flag identifies automated additions in reviewed mode. Across all 1,208 problems the two sets contain 193 and 140 cases, with 120 in both. Their union contains 213 cases. In the Direct pool the corresponding counts are 164, 140, 120 and 184. All 184 had support, and 179 of their Direct answers matched the reference.

| Scenario | Treatment | Pool | Supported |
|---|---|---:|---:|
| `archive` | Use the archived evidence | 1,003 | 758 |
| `withhold_reviewed` | Mask support for the 140 additions | 1,003 | 618 |
| `withhold_union` | Mask support for all 184 cases in the union | 1,003 | 574 |
| `exclude_union` | Remove those 184 cases from every rule's candidate pool | 819 | 574 |

The last two scenarios retain the same 574 supported answers. Exclusion changes the comparison pool. Neither operation can recover the historical process that determined which runs entered the archive.

## Selection at matched counts

[Selection results](../data/union_selection.csv) compare equal retention counts across rules. The script passes each scenario's support flags to `verify_selection.compare` unchanged. The quota equals the number with support, either across the pool (`all`) or within each split (`matched_by_split`). The fastest rule ranks Direct runtimes in ascending order. One shuffle of the original sorted case identifiers with Python seed 3865922 breaks ties in every scenario. The random rule uses each quota times the corresponding pool mismatch rate as its expected count. Split counts are summed before division. Risk differences subtract the support rule's risk from the comparator's risk in percentage points before rounding.

## Review groups and agreement thresholds

The post hoc rule prioritizes Direct answers with either no support or a disagreement. The [case mapping](../data/priority_cases.csv) records the original state, provenance flags and scores. Of the 245 answers without support, 236 have a copied fallback (C) and nine have no reportable ORBIT answer (U). Both enter `no_support` before any comparison. The `supported_orbit_mismatch` column applies only to archived supported cases (S). [Group counts](../data/review_groups.csv) leave ORBIT and joint outcomes blank wherever support is unavailable, including after masking.

Among supported cases, different statuses imply disagreement. All same-status pairs here report optima. For objective values `d` and `o`, agreement requires `abs(d - o) <= max(a, b * max(abs(d), abs(o)))`. Group assignment uses no reference score.

| Archived group column | Absolute tolerance a | Relative tolerance b |
|---|---:|---:|
| `absolute_1e-4` (primary) | 0.0001 | 0 |
| `replay` | 0.000001 | 0.000000001 |
| `exact` | 0 | 0 |
| `symmetric_1pct` | 0.0001 | 0.01 |
| `symmetric_5pct` | 0.0001 | 0.05 |

The last three case columns apply the primary tolerance under the alternative provenance scenarios. For any other tolerance apply the same masks or exclusions to the corresponding archived column. [Sensitivity results](../data/review_sensitivity.csv) cover all combinations. Masking the union adds 177 Direct matches to the queue. The other seven cases already qualified through disagreement.

With the archived primary rule, 339 of 1,003 answers enter the queue (`workload_pct`). It contains 123 of the 150 Direct mismatches (`capture_pct`), or 123 of the 339 queued answers (`yield_pct`). Uniform selection of 339 would cover an expected 339 × 150 / 1,003 = 50.70 mismatches. Including all 245 unsupported answers and sampling 94 supported answers uniformly gives 70 + 94 × 80 / 758 = 79.92. These comparisons hold case counts fixed. They do not measure reviewer time or successful corrections.

## Fixed review budget for Direct

Run `python3 -B verify_decomposition.py` to check the expected number of Direct mismatches covered with 339 review slots. First select all supported disagreements. Fill the remaining slots uniformly without replacement from cases without support. The latter group includes copied results, cases with no ORBIT answer and cases whose support has been withheld. The expected count equals the mismatches in the first group plus the remaining slots multiplied by the mismatch fraction in the second group. The denominator for mismatch coverage remains 150 in each scenario.

| Evidence available | Disagreement, misses / size | No support, misses / size | Expected count | Expected coverage |
|---|---:|---:|---:|---:|
| As archived | 53/94 | 70/245 | 123.00 | 82.00% |
| Withhold 140 additions | 53/94 | 70/385 | 97.55 | 65.03% |
| Withhold the union | 48/87 | 75/429 | 92.06 | 61.37% |

## Review when both workflows return answers

The 994 cases common to the two workflows include 94 supported disagreements, 236 copied answers and 664 supported agreements. These groups remain fixed across the three reference tolerances. The 9 unresolved ORBIT cases with reportable Direct answers are outside this comparison. For a user adopting Direct, the disagreement group has the largest mismatch fraction. For a user adopting the archived ORBIT answer, the copied group has the largest. This post hoc comparison assumes similar review costs, chances of correction and losses per mismatch. All 236 copies are from EasyLP. There was no prospective test of a review policy.

For a separate check, the script constructs a hypothetical policy on all 1,003 Direct answers. Use the ORBIT answer for the 758 cases with support and Direct for the other 245. This also supplies answers to the nine problems unresolved by ORBIT, of which four match. The policy yields 899 matches and 104 mismatches. The same 339 flags cover 77 of these 104 mismatches (74.04%). Table 9 compares the actual returns on the 994 common cases.

## Paired intervals

Each comparison of selection rules starts a fresh NumPy PCG64 generator with seed 3865922. Each of 20,000 replicates resamples cases with replacement, globally or within splits in order of first appearance, and recomputes quotas and rankings.

The [review intervals](../data/review_intervals.csv) use a separate set of 20,000 pooled resamples with the same seed and the fixed archived primary rule. Each resample keeps the priority flag and Direct outcome together and recomputes all three ratios. The 2.5th and 97.5th percentiles describe variation under independent case resampling conditional on this archive. They omit uncertainty from related problem families and historical run selection.
