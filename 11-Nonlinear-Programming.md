# 11 — Nonlinear Programming

## 11.1 Formulation and classes

A nonlinear program (NLP) has a nonlinear objective and/or nonlinear constraints:

$$
\begin{aligned}
\min_x\quad & f(x)\\
\text{s.t.}\quad &g_i(x)\leq0,\ i=1,\ldots,m,\\
&h_j(x)=0,\ j=1,\ldots,p.
\end{aligned}
$$

An NLP may be convex or non-convex. Convexity is important because local optimality conditions can become global guarantees.

## 11.2 Unconstrained optimality

For differentiable \(f:\mathbb R^n\to\mathbb R\), a local minimizer \(x^*\) in the interior must satisfy

$$
\nabla f(x^*)=0.
$$

If \(f\) is twice differentiable, a necessary second-order condition is \(\nabla^2f(x^*)\succeq0\). A sufficient condition for a strict local minimum is positive definiteness of the Hessian at a stationary point.

For convex differentiable \(f\), \(\nabla f(x^*)=0\) is sufficient for global optimality.

## 11.3 Gradient and steepest descent

Steepest descent iterates

$$
x_{k+1}=x_k-\alpha_k\nabla f(x_k),
$$

where \(\alpha_k>0\) is selected by fixed step size, exact line search, or backtracking. The negative gradient is the direction of steepest local decrease under Euclidean norm.

It can converge slowly near narrow curved valleys because successive gradients may be nearly orthogonal.

## 11.4 Conjugate directions and conjugate gradient

For a positive-definite quadratic

$$
f(x)=\frac12x^\mathsf{T}Qx-b^\mathsf{T}x,
$$

directions \(d_i,d_j\) are \(Q\)-conjugate if \(d_i^\mathsf{T}Qd_j=0\). Conjugate-gradient methods exploit this structure and, in exact arithmetic, solve an \(n\)-dimensional positive-definite quadratic in at most \(n\) iterations (subject to exact arithmetic and no breakdown). Practical floating-point performance differs.

## 11.5 Lagrange multipliers

For equality-constrained optimization

$$
\min f(x)\quad\text{s.t. }h(x)=0,
$$

define Lagrangian

$$
\mathcal L(x,\lambda)=f(x)+\lambda^\mathsf{T}h(x).
$$

At a regular local optimum, first-order stationarity requires

$$
\nabla_x\mathcal L(x^*,\lambda^*)=0,\quad h(x^*)=0.
$$

**Example:** minimize \(x^2+y^2\) subject to \(x+y=10\). Lagrangian \(x^2+y^2+\lambda(x+y-10)\). Stationarity gives \(2x+\lambda=0,\ 2y+\lambda=0\), so \(x=y=5\). Minimum value 50.

## 11.6 Karush–Kuhn–Tucker (KKT) conditions

For minimization with \(g_i(x)\leq0\) and \(h_j(x)=0\), define

$$
\mathcal L=f(x)+\sum_i\mu_i g_i(x)+\sum_j\lambda_jh_j(x).
$$

Under suitable constraint qualifications, a local optimum satisfies:

1. **Stationarity:** \(\nabla_x\mathcal L=0\).
2. **Primal feasibility:** \(g_i(x)\leq0,\ h_j(x)=0\).
3. **Dual feasibility:** \(\mu_i\geq0\).
4. **Complementary slackness:** \(\mu_i g_i(x)=0\).

For convex \(f\), convex inequalities, and affine equalities, KKT conditions are sufficient for global optimality; with an appropriate constraint qualification, they are also necessary.

## 11.7 Necessary vs sufficient conditions

- First-order stationarity alone is generally necessary, not sufficient.
- A second-order condition can distinguish minima, maxima, and saddle points.
- Convexity makes first-order/KKT certificates globally meaningful.
- Non-convex problems may have multiple local minima, saddle points, and difficult global optimization landscapes.

![Optimization landscape](images/optimization-landscape.png)

## Questions and solutions

**Q1. Find the stationary point of \(f(x)=x^2-6x+13\).**  
**Solution:** \(f'(x)=2x-6=0\Rightarrow x=3\). Since \(f''(x)=2>0\), it is a strict global minimum; value 4.

**Q2. Minimize \(x^2+y^2\) subject to \(x+y=8\).**  
**Solution:** Symmetry/Lagrange equations give \(x=y=4\), objective 32.

**Q3. What does complementary slackness mean in KKT?**  
**Answer:** A constraint that is strictly inactive has zero multiplier; a positive multiplier can occur only for an active constraint.

**Q4. When are KKT conditions sufficient for global optimality?**  
**Answer:** Under convexity: convex objective, convex inequality constraints, affine equalities, and KKT feasibility/stationarity conditions.

**Q5. Why can steepest descent zig-zag?**  
**Answer:** In ill-conditioned problems, level sets are elongated; the negative gradient may repeatedly point across the narrow valley rather than along it.
