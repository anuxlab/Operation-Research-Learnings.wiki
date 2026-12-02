# 02 — Linear Programming

## 2.1 Definition and assumptions

A linear program (LP) optimizes a linear objective subject to linear constraints. Its classical assumptions are:
- **Proportionality:** contribution per unit is constant.
- **Additivity:** total contribution is the sum of individual contributions.
- **Divisibility:** variables may take fractional values unless restricted.
- **Certainty:** coefficients are known and fixed.
- **Non-negativity:** variables often represent non-negative activity levels.

General matrix form:

$$
\begin{aligned}
\max\quad & c^\mathsf{T}x\\
\text{s.t.}\quad & Ax\leq b,\\
&x\geq0.
\end{aligned}
$$

Here \(A\in\mathbb R^{m\times n}\), \(x\in\mathbb R^n\), \(b\in\mathbb R^m\), and \(c\in\mathbb R^n\).

## 2.2 Modelling examples

**Diet:** minimize food cost while meeting nutrient minima and maxima.  
**Production:** maximize contribution subject to labour, machine, and material capacity.  
**Blending:** meet quality specifications at minimum ingredient cost.  
**Workforce planning:** meet coverage requirements with shift and skill constraints.

A coefficient should have a clear unit. For example, if \(x_j\) is units produced per week, then \(a_{ij}\) should be units of resource \(i\) per product unit and \(b_i\) should be resource units per week.

## 2.3 Standard and canonical forms

Terminology varies by textbook. One common convention:

- **Equality standard form:** \(Ax=b,\ x\geq0\).
- **Canonical max form:** maximize \(c^\mathsf{T}x\), \(Ax\leq b,\ x\geq0\).

Transformations:
- \(a^\mathsf{T}x\leq b\): add slack \(s\geq0\), so \(a^\mathsf{T}x+s=b\).
- \(a^\mathsf{T}x\geq b\): subtract surplus \(s\geq0\), so \(a^\mathsf{T}x-s=b\); a starting artificial variable may be needed.
- \(a^\mathsf{T}x=b\): equality already.
- If \(x_j\) is unrestricted, write \(x_j=x_j^+-x_j^-\), with both parts non-negative.
- If RHS is negative, multiply the row by \(-1\) and reverse the inequality.

## 2.4 Row operations and pivoting

Simplex uses elementary row operations to preserve the solution set of a system:
1. interchange two rows;
2. multiply a row by a nonzero scalar;
3. add a multiple of one row to another.

A pivot chooses an entering column and leaving row. Divide the pivot row by the pivot element, then eliminate the entering-column coefficient from all other rows. The new basis represents an adjacent basic solution.

## 2.5 Convexity, polyhedra and extreme points

A set \(S\) is convex if for any \(x,y\in S\) and \(\theta\in[0,1]\),

$$
\theta x+(1-\theta)y\in S.
$$

An intersection of finitely many linear half-spaces and hyperplanes is a polyhedron. If bounded, it is a polytope.

An extreme point (vertex) cannot be written as a strict convex combination of two distinct feasible points. In an LP, a basic feasible solution (BFS) is obtained by selecting a basis of columns, solving for basic variables, and setting nonbasic variables to zero.

For \(Ax=b\), with rank \(m\), choose \(m\) linearly independent columns \(B\). Then \(x_B=B^{-1}b\), \(x_N=0\). If \(x_B\geq0\), this is a BFS. Degeneracy occurs when one or more basic variables equal zero.

**Fundamental geometric fact:** if an LP has a finite optimum and its feasible region is nonempty, at least one optimal extreme point exists. There may be multiple optima along an edge or face.

![LP feasible region](images/lp-feasible-region.png)

## 2.6 Graphical method

For two decision variables:
1. plot each constraint boundary;
2. identify the feasible half-plane;
3. shade the intersection;
4. find corner points;
5. evaluate the objective at every corner.

Worked example:

$$
\max z=3x_1+5x_2
$$
subject to
$$
x_1\leq4,\quad 2x_2\leq12,\quad 3x_1+2x_2\leq18,\quad x_1,x_2\geq0.
$$

Corner points include \((0,0),(4,0),(4,3),(2,6),(0,6)\). Objective values are \(0,12,27,36,30\). Hence optimum is \((2,6)\) with \(z=36\).

## 2.7 Simplex method

Simplex walks between adjacent BFSs while improving the objective.

For a maximization problem in a feasible tableau:
- choose an eligible entering variable with improving reduced cost;
- use the minimum-ratio test \(b_i/a_{ij}\) over \(a_{ij}>0\);
- pivot;
- stop when no improving reduced cost remains.

The exact sign convention for reduced costs depends on tableau layout. Always state the convention being used.

```mermaid
flowchart TD
 A[Convert model to equality form] --> B[Find initial BFS]
 B --> C[Compute reduced costs]
 C --> D{Any improving variable?}
 D -- No --> E[Optimal BFS]
 D -- Yes --> F[Choose entering variable]
 F --> G[Minimum ratio test]
 G --> H{Leaving row exists?}
 H -- No --> I[Unbounded in improving direction]
 H -- Yes --> J[Pivot]
 J --> C
```

## 2.8 Two-phase and Big-M methods

When no obvious initial BFS exists, artificial variables can create one.

**Two-phase method**
- Phase I: minimize the sum of artificial variables. If its optimum is positive, the original LP is infeasible.
- Phase II: remove artificial variables where possible and optimize the original objective from the feasible basis.

**Big-M method:** penalize artificial variables by a very large coefficient \(M\) in the objective. It is conceptually compact but numerical implementations can be unstable if \(M\) is poorly scaled. Two-phase is often safer computationally.

## 2.9 Degeneracy and cycling

A BFS is degenerate if a basic variable is zero. A pivot may then fail to improve the objective even though the basis changes. In rare cases, naive pivot rules can cycle. Bland's rule (choose the smallest-index eligible entering variable and smallest-index eligible leaving variable among ties) prevents cycling in exact arithmetic.

## 2.10 Revised simplex

Rather than storing and updating the full tableau, revised simplex works with the basis matrix \(B\):
- solve \(Bx_B=b\);
- solve \(B^\mathsf{T}y=c_B\) for dual multipliers;
- compute reduced costs \(\bar c_j=c_j-a_j^\mathsf{T}y\);
- select an entering column;
- solve \(Bd=a_j\) for the direction;
- perform the ratio test and update the basis.

It is more memory-efficient and suited to sparse large-scale LPs; modern solvers use advanced variants, presolve, scaling, and factorization updates.

## Questions and solutions

**Q1. Convert \(2x_1+3x_2\leq12\) to equality form.**  
**Solution:** \(2x_1+3x_2+s_1=12,\ s_1\geq0\).

**Q2. Is the set \(\{x:Ax\leq b\}\) convex?**  
**Solution:** Yes. Each linear inequality defines a convex half-space, and an intersection of convex sets is convex.

**Q3. Solve graphically: maximize \(2x+3y\), subject to \(x+y\leq4,\ x\leq2,\ y\leq3,\ x,y\geq0\).**  
**Solution:** Corners are \((0,0),(2,0),(2,2),(1,3),(0,3)\). Objective values are \(0,4,10,11,9\). Optimum \((1,3)\), value \(11\).

**Q4. What does a positive Phase-I optimum mean?**  
**Solution:** No feasible solution to the original constraints exists, because artificial variables cannot all be driven to zero.

**Q5. Why use revised simplex?**  
**Solution:** It avoids repeatedly storing the full tableau and exploits sparse matrix factorization, which is important for large LPs.
