# 03 — Duality, Complementary Slackness and Sensitivity

## 3.1 Constructing the dual

For the primal maximization problem

$$
\begin{aligned}
\max\quad &c^\mathsf{T}x\\
\text{s.t.}\quad &Ax\leq b,\\
&x\geq0,
\end{aligned}
$$

the dual is

$$
\begin{aligned}
\min\quad &b^\mathsf{T}y\\
\text{s.t.}\quad &A^\mathsf{T}y\geq c,\\
&y\geq0.
\end{aligned}
$$

Each primal constraint corresponds to a dual variable; each primal variable corresponds to a dual constraint. Matrix dimensions transpose.

### Sign and direction guide

For a primal maximization model:
- primal constraint \(\leq\) generally gives \(y_i\geq0\);
- primal constraint \(\geq\) generally gives \(y_i\leq0\);
- equality gives unrestricted \(y_i\);
- primal variable \(x_j\geq0\) gives dual constraint \(\geq\);
- unrestricted \(x_j\) gives dual equality.

These rules reverse appropriately for a primal minimization model.

## 3.2 Economic interpretation

A dual variable is often interpreted as a marginal value or shadow price of a resource. If \(y_i=₹40\) per labour hour, then within the allowable sensitivity range, one additional labour hour improves the optimal objective by approximately ₹40.

A shadow price is not automatically a market price. It is conditional on the model, current basis, and parameter range.

## 3.3 Fundamental duality theorems

**Weak duality.** For any primal-feasible \(x\) and dual-feasible \(y\),

$$
c^\mathsf{T}x\leq b^\mathsf{T}y.
$$

Thus any dual-feasible point gives an upper bound on a primal maximization problem.

**Strong duality.** If either problem has a finite optimal solution, then both have optimal solutions and their objective values are equal:

$$
z_P^*=z_D^*.
$$

**Infeasibility/unboundedness relationship.** If the primal is unbounded in a feasible improving direction, the dual cannot be feasible. If one problem has a finite optimum, the other does too. Infeasibility of one side alone does not always imply unboundedness of the other; status combinations must be interpreted carefully.

### Weak duality proof sketch

From \(Ax\leq b\), \(y\geq0\) gives \(y^\mathsf{T}Ax\leq y^\mathsf{T}b\). From \(A^\mathsf{T}y\geq c\), \(x\geq0\) gives \(x^\mathsf{T}A^\mathsf{T}y\geq c^\mathsf{T}x\). Since the middle terms are equal, \(c^\mathsf{T}x\leq b^\mathsf{T}y\).

## 3.4 Complementary slackness

For the primal/dual pair above, optimal feasible \(x,y\) satisfy

$$
y_i\left(b_i-a_i^\mathsf{T}x\right)=0\quad\forall i,
$$

$$
x_j\left((A^\mathsf{T}y)_j-c_j\right)=0\quad\forall j.
$$

Interpretation:
- a resource constraint with positive slack has zero shadow price;
- a positive dual price implies its primal resource constraint is tight;
- a positive primal variable implies its corresponding dual constraint is tight.

Complementary slackness is necessary and sufficient for optimality when primal and dual feasibility both hold.

## 3.5 Worked dual example

Primal:

$$
\begin{aligned}
\max\quad &3x_1+2x_2\\
\text{s.t.}\quad &x_1+x_2\leq4,\\
&2x_1+x_2\leq5,\\
&x_1,x_2\geq0.
\end{aligned}
$$

Dual:

$$
\begin{aligned}
\min\quad &4y_1+5y_2\\
\text{s.t.}\quad &y_1+2y_2\geq3,\\
&y_1+y_2\geq2,\\
&y_1,y_2\geq0.
\end{aligned}
$$

At the primal intersection \(x_1=1,x_2=3\), objective \(9\). Both resource constraints are tight. Solving the dual equalities gives \(y_1=1,\ y_2=1\), dual objective \(9\). Equal feasible objectives certify optimality.

## 3.6 Dual simplex algorithm

Dual simplex maintains dual feasibility while repairing primal infeasibility. It is useful when a change to RHS values makes the current basic solution infeasible but reduced-cost optimality remains.

High-level outline:
1. select a row with a negative basic RHS (under the chosen tableau convention);
2. choose an entering variable using the dual ratio rule to preserve dual feasibility;
3. pivot;
4. repeat until all RHS values are feasible;
5. the resulting basis is primal and dual feasible, hence optimal.

## 3.7 Sensitivity analysis

Sensitivity analysis asks how the optimal solution changes when model data change.

- **RHS sensitivity:** capacity or demand changes; shadow prices indicate local objective change.
- **Objective coefficient sensitivity:** how much a profit/cost coefficient may vary before the current basis changes.
- **Range of feasibility/optimality:** solver-reported intervals are basis-specific.
- **Scenario analysis:** compare discrete alternatives.
- **Parametric analysis:** study the solution as a parameter varies.

For a small RHS change \(\Delta b\), if the basis remains optimal and feasible,

$$
\Delta z^*=y^{*\mathsf{T}}\Delta b.
$$

This is a local relation, not a guarantee for arbitrary changes.

## Questions and solutions

**Q1. State weak duality.**  
**Answer:** Every primal-feasible maximization value is no greater than every dual-feasible minimization value.

**Q2. A primal constraint has slack 5 at optimum. What is its dual variable?**  
**Solution:** Complementary slackness implies its dual variable is zero.

**Q3. If a resource shadow price is ₹12/hour, estimate the value of 3 additional hours.**  
**Solution:** \(12\times3=₹36\), provided the RHS change stays within the allowable range and the same basis remains valid.

**Q4. Why is duality useful beyond solving a second model?**  
**Answer:** It provides bounds, economic interpretations, optimality certificates, sensitivity information, and alternative computational routes.

**Q5. Verify the worked example's optimality.**  
**Solution:** \(x=(1,3)\) is primal feasible with value 9; \(y=(1,1)\) is dual feasible with value 9. Weak duality forces both to be optimal.
