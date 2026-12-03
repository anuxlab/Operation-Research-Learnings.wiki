# 03. Linear Programming

An LP optimises a linear function subject to linear constraints: \(\max c^Tx\) subject to \(Ax\leq b, x\geq0\). Core assumptions are proportionality, additivity, divisibility and certainty. The feasible region is a convex polyhedron; when a finite optimum exists, an optimal extreme point exists.

## Forms and geometry
Standard form commonly uses equalities and nonnegative variables; inequalities can be converted using slack/surplus variables. Artificial variables may be needed to start Phase I. A basic feasible solution (BFS) corresponds to a suitable basis; geometrically, BFSs correspond to extreme points under standard-form assumptions.

## Classroom numerical: graphical LP
Maximise Z=5x+4y subject to 6x+4y≤24, x+2y≤6, x,y≥0.

| Step | Calculation | Result |
|---|---|---|
| 1 | First constraint intercepts | (4,0), (0,6) |
| 2 | Second constraint intercepts | (6,0), (0,3) |
| 3 | Intersection | 6x+4y=24; x+2y=6 |
| 4 | Substitute x=6−2y | 36−12y+4y=24 ⇒ y=1.5, x=3 |
| 5 | Feasible vertices | (0,0),(4,0),(3,1.5),(0,3) |
| 6 | Evaluate objective | 0,20,21,12 |
| 7 | Optimum | x=3,y=1.5; Z=21 |

## Simplex overview
Simplex moves between adjacent BFSs. Choose an entering variable using reduced costs, choose a leaving variable with the minimum ratio test, pivot, and repeat. Degeneracy occurs when a basic variable is zero; cycling is possible in theory, and Bland's rule is one anti-cycling rule. Two-phase simplex minimises artificial variables in Phase I, then optimises the original objective in Phase II. Big-M penalises artificial variables but can create numerical scaling problems.

## Questions
1. What does an unbounded LP mean? **Answer:** The objective can improve without limit while remaining feasible.
2. Why are integer restrictions not ordinary LP constraints? **Answer:** They restrict variables to discrete values and make the feasible set non-convex in general.
