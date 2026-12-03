# 04. Simplex, Duality and Sensitivity

For primal max \(c^Tx\), \(Ax\leq b,x\geq0\), the dual is min \(b^Ty\), \(A^Ty\geq c,y\geq0\). Weak duality gives a bound; strong duality states equal optimal values when both have finite optima. Complementary slackness links primal slack to dual variables and dual slack to primal variables.

## Dual formulation exercise
Primal: maximise 3x₁+5x₂ subject to x₁≤4, 2x₂≤12, 3x₁+2x₂≤18, x≥0.

| Step | Operation | Result |
|---|---|---|
| 1 | Assign dual variables | y₁,y₂,y₃≥0 |
| 2 | RHS becomes dual objective | minimise W=4y₁+12y₂+18y₃ |
| 3 | Primal column 1 | y₁+3y₃≥3 |
| 4 | Primal column 2 | 2y₂+2y₃≥5 |
| 5 | Interpret | y values are marginal resource values locally |

## Sensitivity numerical
An optimal model has value ₹12,000. A resource has shadow price ₹150 per unit and allowable RHS increase 20 units. Increasing availability by 8 units is within range: estimated objective change =150×8=₹1,200; new value ≈₹13,200. This estimate is valid only while the reported basis/range assumptions remain valid.

Dual simplex maintains dual feasibility while restoring primal feasibility; it is useful after certain RHS changes. Revised simplex stores/updates basis information rather than the full tableau and is more practical for sparse large LPs.

## Questions
1. What is a shadow price? **Answer:** The local marginal change in optimal objective per unit change in a constraint RHS.
2. Why is sensitivity range important? **Answer:** Outside it, the optimal basis may change and the local estimate may no longer hold.
