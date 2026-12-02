# 07 — Integer Programming and Network Models

## 7.1 Why integer variables?

Linear programming permits fractional decisions. But one cannot open 2.4 facilities, hire 3.7 people, or select 0.2 of a machine. Integer programming (IP) imposes integrality:

$$
\min c^\mathsf{T}x\quad\text{s.t. }Ax\leq b,\quad x\in\mathbb Z^n.
$$

A mixed-integer linear program (MILP) has both integer and continuous variables. Binary variables \(y\in\{0,1\}\) model yes/no decisions.

## 7.2 Common formulation patterns

**Fixed-charge activation:** \(x\leq Uy,\ y\in\{0,1\}\). If \(y=0\), activity \(x\) is zero; if \(y=1\), it may be positive up to valid bound \(U\).

**Either-or:** use binary variables and carefully derived big-M constraints or indicator constraints.

**Facility location:** \(x_{ij}\) assigns demand \(i\) to facility \(j\); \(y_j\) opens facility \(j\).

$$
\min \sum_j f_jy_j+\sum_i\sum_j c_{ij}x_{ij}
$$

subject to assignment and linking constraints \(x_{ij}\leq y_j\).

## 7.3 Branch and bound

The LP relaxation gives a bound. Branching partitions the integer-feasible region, e.g. if \(x_k=2.4\), create \(x_k\leq2\) and \(x_k\geq3\). Nodes are pruned if infeasible, bounded by the incumbent, or integral.

```mermaid
flowchart TD
 R[Solve LP relaxation] --> I{Integer solution?}
 I -- Yes --> U[Update incumbent]
 I -- No --> B[Choose fractional variable]
 B --> L[Branch x <= floor value]
 B --> H[Branch x >= ceil value]
 L --> S1[Solve child relaxation]
 H --> S2[Solve child relaxation]
 S1 --> P[Prune or branch]
 S2 --> P
 P --> T{Open nodes remain?}
 T -- Yes --> B
 T -- No --> O[Optimality gap certificate]
```

The quality of branching, node selection, cuts, presolve, and bounds determines practical performance.

## 7.4 Cutting planes

A cutting plane is a valid inequality that removes fractional LP solutions without excluding any feasible integer solution. Gomory cuts are derived from tableau rows; modern solvers use many families including cover, clique, flow-cover, and mixed-integer rounding cuts.

The LP relaxation is progressively tightened. Poorly chosen cuts can increase numerical difficulty, so solvers manage cut selection.

## 7.5 Traveling Salesperson Problem (TSP)

Given nodes \(V\), edge costs \(c_{ij}\), find a minimum-cost Hamiltonian tour.

Binary variable \(x_{ij}\) indicates whether directed arc \(i\to j\) is used.

$$
\min\sum_{i\ne j}c_{ij}x_{ij}
$$

with one incoming and one outgoing arc per node. Degree constraints alone permit disconnected subtours; subtour elimination constraints are essential. One form for every nonempty proper subset \(S\subset V\):

$$
\sum_{i\in S}\sum_{j\notin S}x_{ij}\geq1.
$$

There are exponentially many such constraints; branch-and-cut adds violated cuts as needed.

## 7.6 Cutting stock and material optimization

Given stock length \(L\), item lengths \(\ell_i\), demands \(d_i\), and feasible cutting patterns \(p\), let \(x_p\) be the number of times pattern \(p\) is used.

$$
\min \sum_p x_p
$$

subject to

$$
\sum_p a_{ip}x_p\geq d_i,\quad x_p\in\mathbb Z_{\geq0}.
$$

Column generation can generate useful patterns dynamically rather than enumerate every pattern upfront.

## 7.7 Minimum-cost network flow

For directed network \(G=(V,E)\), arc flow \(x_{ij}\), cost \(c_{ij}\), capacity \(u_{ij}\), node supply \(b_i\):

$$
\min\sum_{(i,j)\in E}c_{ij}x_{ij}
$$

subject to flow conservation

$$
\sum_jx_{ij}-\sum_jx_{ji}=b_i,\qquad 0\leq x_{ij}\leq u_{ij}.
$$

For integral supplies/capacities, network flow LPs have integral optimal extreme points due to total unimodularity.

## Questions and solutions

**Q1. What is the LP relaxation of an IP?**  
**Answer:** Replace integrality restrictions by continuous domains while retaining the linear constraints and bounds.

**Q2. A branch variable has LP value 4.6. Write the two branches.**  
**Solution:** \(x\leq4\) and \(x\geq5\).

**Q3. Why are degree constraints insufficient for TSP?**  
**Answer:** They allow multiple disjoint cycles (subtours) instead of one connected tour through every node.

**Q4. Formulate a fixed-charge production decision.**  
**Solution:** Let \(x\) be production and \(y\) activation. Add \(0\leq x\leq Uy,\ y\in\{0,1\}\); include fixed cost \(Fy\) in the objective.

**Q5. What does an optimality gap communicate?**  
**Answer:** The relative difference between the incumbent feasible solution and a valid bound; it quantifies how far the solver can certify the solution is from optimal.
