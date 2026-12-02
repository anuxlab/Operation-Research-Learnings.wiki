# 04 — Applications of Linear Programming

## 4.1 Transportation model

A transportation problem ships a homogeneous commodity from \(m\) sources to \(n\) destinations at minimum cost.

Let \(x_{ij}\) be the quantity shipped from source \(i\) to destination \(j\), \(c_{ij}\) its unit cost, \(s_i\) supply and \(d_j\) demand.

$$
\min \sum_{i=1}^{m}\sum_{j=1}^{n}c_{ij}x_{ij}
$$

subject to

$$
\sum_j x_{ij}\leq s_i,\quad
\sum_i x_{ij}=d_j,\quad x_{ij}\geq0.
$$

For a balanced problem, total supply equals total demand and supply constraints are equalities. If unbalanced, add a dummy source/destination with an explicitly justified cost.

**Example.** Supplies are 20 and 30; demands are 10, 15, 25. Costs are

| | D1 | D2 | D3 |
|---|---:|---:|---:|
| S1 | 2 | 4 | 5 |
| S2 | 3 | 1 | 2 |

One optimal plan is S1→D1:10, S1→D3:10, S2→D2:15, S2→D3:15. Cost \(=10(2)+10(5)+15(1)+15(2)=85\). (This plan is feasible; use a transportation solver or MODI potentials to certify optimality for a particular instance.)

## 4.2 Assignment model

Assign \(n\) agents to \(n\) tasks, one per task and one per agent.

$$
\min\sum_i\sum_j c_{ij}x_{ij}
$$

$$
\sum_jx_{ij}=1\ \forall i,\qquad
\sum_ix_{ij}=1\ \forall j,\qquad x_{ij}\in\{0,1\}.
$$

The Hungarian algorithm solves the square assignment problem in polynomial time. The LP relaxation has integral extreme points because the bipartite assignment constraint matrix is totally unimodular.

## 4.3 LP with bounded variables

A variable may have lower and upper bounds:

$$
\ell_j\leq x_j\leq u_j.
$$

A bound can represent machine capacity, contractual limits, production minimums, or policy restrictions. Solvers often handle bounds directly; they need not always be expanded into ordinary rows.

## 4.4 Industrial applications and decision support systems

| Sector | Decision | Typical model |
|---|---|---|
| Manufacturing | product mix, blending, lot sizing | LP/MILP |
| Logistics | flows, vehicle routes, facility location | network LP/MILP |
| Energy | unit commitment, economic dispatch | LP/MILP/NLP |
| Healthcare | staff rosters, beds, theatre allocation | MILP/queueing |
| Finance | portfolio allocation under limits | LP/QP |
| Telecom | bandwidth and routing | network optimization |
| Agriculture | crop mix and irrigation | LP/stochastic LP |

A Decision Support System (DSS) combines data, models, user interaction, and decision workflows. A model is only one component: data lineage, scenario comparison, explainability, approval, and monitoring matter too.

## 4.5 Game theory: two-person zero-sum games

In a zero-sum game, one player's gain is the other's loss. A payoff matrix \(A\) records payoff to the row player.

- **Maximin:** row player maximizes the minimum payoff.
- **Minimax:** column player minimizes the maximum payoff.
- **Saddle point:** maximin equals minimax; a pure-strategy equilibrium exists.
- If no saddle point exists, mixed strategies may be required.

For a \(2\times2\) payoff matrix, mixed strategies can be found by making the opponent indifferent between their pure actions.

Example:

$$
A=\begin{bmatrix}3&1\\0&2\end{bmatrix}.
$$

Let row play row 1 with probability \(p\). Expected payoff against column 1 is \(3p\); against column 2 it is \(p+2(1-p)=2-p\). Indifference gives \(3p=2-p\), so \(p=1/2\), game value \(3/2\). Column's probability \(q\) of column 1 satisfies \(3q+1(1-q)=0q+2(1-q)\), so \(q=1/4\).

## Questions and solutions

**Q1. When is a transportation model balanced?**  
**Answer:** When total supply equals total demand.

**Q2. What does \(x_{ij}\in\{0,1\}\) mean in assignment?**  
**Answer:** Agent \(i\) is either assigned to task \(j\) or not.

**Q3. For payoff matrix \(\begin{bmatrix}4&1\\2&3\end{bmatrix}\), find whether a saddle point exists.**  
**Solution:** Row minima are 1 and 2, so maximin=2. Column maxima are 4 and 3, so minimax=3. Since 2≠3, no pure saddle point.

**Q4. Why can an LP assignment relaxation yield integer solutions?**  
**Answer:** The assignment matrix is totally unimodular and the RHS is integral, so its extreme points are integral.
