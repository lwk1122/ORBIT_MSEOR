# Handling incomplete AI ratings

Both files were locked individually. Session A left three overall ratings blank and session B left five blank. The original review instructions explicitly allow explained blanks. The original full-data implementation rejects missing values. We specified the following handling after inspecting completeness and before pairing the forms with each other or with the reference outcomes. These choices are exploratory.

- Retain all 48 cases and both sets of original notes. Treat a blank as unassessed. Never convert a blank into an ordinal score.
- Compute exact agreement, linear weighted kappa and flag proportions on pairs for which both overall judgments are present. Report missing counts for each session and the size of the pairwise-complete set.
- For each dimension describe the number assessed by each session separately. Do not exclude a complete overall pair merely because another field is unassessed.
- For sensitivity, report the minimum and maximum number of cases that could meet each flag definition among all reference matches, respecting any nonmissing judgments. For the union, any recorded zero suffices and a missing value can add a flag. For the intersection, a recorded nonzero excludes the case and a missing value can add a flag only if the other value is zero or missing. These are identification bounds, not confidence intervals.
- No discussion between assessors, post-outcome changes, retrospective tie-breaking or imputation.
