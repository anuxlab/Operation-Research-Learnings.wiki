# 13. Nonlinear Optimisation

NLP has nonlinear objectives and/or constraints. Gradient-based methods include steepest descent, Newton, quasi-Newton, conjugate gradient and trust-region methods. Constrained methods include Lagrange multipliers, sequential quadratic programming and interior-point methods.

## Quadratic numerical
Minimise \(f(x,y)=(x−3)^2+2(y−2)^2+5\).

| Step | Calculation | Result |
|---|---|---|
| 1 | Partial derivative x | 2(x−3) |
| 2 | Partial derivative y | 4(y−2) |
| 3 | Set gradient zero | x=3,y=2 |
| 4 | Hessian | diag(2,4) |
| 5 | Eigenvalues | 2 and 4, positive |
| 6 | Objective value | f(3,2)=5 |

The Hessian is positive definite, so this stationary point is the unique global minimiser. KKT conditions comprise stationarity, primal feasibility, dual feasibility and complementary slackness. They are necessary under suitable constraint qualifications and sufficient for convex problems under standard assumptions.

## Questions
1. Does every local minimum equal the global minimum? **Answer:** No; convexity is a key condition ensuring global optimality from local optimality.
2. What does a Lagrange multiplier represent? **Answer:** A marginal value associated with a constraint, under regularity and local sensitivity interpretation.
