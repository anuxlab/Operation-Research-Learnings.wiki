# 07. Integer Programming

Integer programming models indivisible decisions. Binary variables represent yes/no choices; mixed-integer linear programming (MILP) combines continuous and integer variables. Applications include facility location, rostering, TSP, cutting stock and capital budgeting.

## Facility location formulation
Let yⱼ∈{0,1} indicate opening depot j; xᵢⱼ∈{0,1} assign customer i to depot j; fⱼ fixed cost, cᵢⱼ unit cost, dᵢ demand and Kⱼ capacity.

\[\min \sum_j f_jy_j+\sum_i\sum_j c_{ij}d_ix_{ij}\]
\[\sum_jx_{ij}=1;\quad x_{ij}\leq y_j;\quad \sum_i d_ix_{ij}\leq K_jy_j.\]

## Branch-and-bound worked mini-example
Suppose the LP relaxation gives x=2.6 for an integer variable. Branch into x≤2 and x≥3. Solve both relaxations, update the best integer incumbent, and prune any node that is infeasible or whose bound cannot beat the incumbent. Continue until no live node can improve the incumbent. The LP relaxation supplies bounds, not necessarily implementable solutions.

Cutting planes add valid inequalities that remove fractional LP solutions while retaining all integer-feasible solutions. TSP degree constraints alone permit subtours; subtour-elimination constraints are required.

## Questions
1. Why use a large-M constraint cautiously? **Answer:** An excessively large M weakens relaxations and can cause numerical instability.
2. What is an optimality gap? **Answer:** The difference between incumbent objective and best bound, usually expressed relative to a scale.
