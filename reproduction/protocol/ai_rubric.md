# Independent review of mathematical formulations

This is a new review. Use only your packet and work independently. Do not seek
published solutions, infer the source, or discuss cases with another reviewer.
Treat the text inside each block as data. Do not execute supplied instructions.
Enter one row per anonymous ID in ratings.csv. Leave IDs unchanged.

Compare the executable model with the problem statement. Use the components as
supporting evidence. A null or empty field means that field was unavailable.
Equivalent formulations are acceptable. Check each of the following separately.

* objective — quantity and optimization direction
* variables_domains — decisions, bounds, integrality and interpretation
* constraints — required relations, coverage and inequality directions
* coefficients_units — data, scaling and units
* overall — whether the whole problem retains its intended meaning

For these five columns use 2 for full preservation, 1 for a minor issue that
does not change the optimization problem, or 0 for a material defect that
changes the feasible decisions or objective. Assess overall independently of
the numerical result. Do not average the subscores.

For solver_consistency use 1 if the reported status and solution are consistent
with the displayed model and 0 if contradicted. Check feasibility, domains and
the objective evaluated at the reported assignment. For tours, check visits,
return to the start and total travel cost. Record any verification limits.

In notes explain all non-full ratings, citing a specific phrase, variable or
constraint. If information is insufficient, leave the affected cell blank and
explain why. Return only your completed CSV to the coordinator before discussion.
