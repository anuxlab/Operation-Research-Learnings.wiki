# Chapter 13 — Nonlinear Optimisation

> **Level:** Undergraduate → postgraduate theory and practice  
> **Syllabus coverage:** Unit 11 — nonlinear programming: unconstrained optimisation (steepest descent, Newton, conjugate directions), constrained optimisation (Lagrange multipliers, Karush–Kuhn–Tucker conditions), necessary and sufficient conditions.  
> **Prerequisites:** [Chapter 3](Ch03-Linear-Programming) (convex sets, feasible region), [Chapter 4](Ch04-Simplex-Duality-Sensitivity) (duality, shadow prices), multivariable calculus, linear algebra (eigenvalues)  
> **Runnable code:** `code/nlp_tools.py` (exact-fraction step tables, KKT case enumeration), `code/ch13_examples.py`, `code/ch13_experiment.py`, `code/handwritten_cards.py` · **Figures:** `build/build_ch13.py`

**Contents** — [1 Introduction](#1-introduction) · [2 Real-world applications](#2-real-world-applications) · [3 Visual explanation](#3-visual-explanation) · [4 Mathematical formulation](#4-mathematical-formulation) · [5 Worked numerical examples](#5-worked-numerical-examples) · [6 Computational implementation](#6-computational-implementation) · [7 Interpretation](#7-interpretation) · [8 Limitations](#8-limitations) · [9 Practice problems with solutions](#9-practice-problems) · [10 References](#10-references)

---

## 1. Introduction

Chapters 3–7 lived on straight lines: linear objectives, linear constraints, optimal solutions at corners.
Real objectives are usually **curved**.
The risk of a portfolio grows with the *square* of the weights, the energy stored in a spring grows with the square of its stretch, the likelihood of a statistical model is a product of exponentials, and the cost of a chemical reactor falls and then rises with temperature.

When the objective or a constraint is nonlinear, the comfortable facts of linear programming disappear:

* the optimum can lie in the **interior** of the feasible region — there is no "corner theorem";
* there may be several **local** optima that are not global;
* there is no finite list of bases to walk through, so algorithms are **iterative** and only converge in the limit (although some, like conjugate gradients, finish in a fixed number of steps on quadratics).

What survives is a beautiful substitute for the simplex tableau: **calculus**.
At an optimum the gradient must vanish (unconstrained), or must be balanced by the gradients of the constraints (**Lagrange**, **KKT**).
The balancing weights are the **multipliers** — exactly the shadow prices of Chapter 4, now valid for curved models.

This chapter answers three questions:

1. **When is a point optimal?** — first- and second-order conditions, convexity (§4.1–4.2).
2. **How do we find it without constraints?** — steepest descent, Newton, conjugate gradients (§4.3–4.6).
3. **How do we handle constraints?** — Lagrange multipliers, KKT conditions, penalty and barrier methods (§4.7–4.9).

## 2. Real-world applications

| Domain | Decision | Nonlinear model |
|---|---|---|
| Finance | Split money among funds | Minimise portfolio **variance** $`w^\top\Sigma w`$ subject to a return target (Example 13.8) |
| Structural engineering | Displacements of a loaded structure | Minimise **potential energy** $`\tfrac12x^\top Kx-f^\top x`$ — a quadratic; large systems are solved by conjugate gradients (Example 13.4) |
| Machine learning | Fit a model to data | Minimise a **loss** (logistic, squared error); gradient methods and L-BFGS |
| Statistics | Estimate parameters | Maximum likelihood, nonlinear least squares |
| Economics | Spend a budget | Maximise **utility** $`u(x)`$ s.t. $`p^\top x=B`$; the multiplier is the marginal utility of money (P13.6) |
| Chemical engineering | Equilibrium composition | Minimise **Gibbs energy** subject to mass balances |
| Power systems | Dispatch generators on an AC grid | Nonconvex power-flow constraints; interior-point methods |
| Telecom | Share bandwidth fairly | Maximise $`\sum\ln x_i`$ subject to link capacities |

## 3. Visual explanation

### 3.1 Choosing a method

```mermaid
flowchart TD
    A([min f of x]) --> B{Any constraints?}
    B -- no --> C{Is the Hessian available<br/>and cheap?}
    C -- yes, small n --> D[Newton<br/>quadratic convergence]
    C -- no --> E{Very large n?}
    E -- yes --> F[Conjugate gradients<br/>or L-BFGS]
    E -- no --> G[BFGS<br/>superlinear, gradients only]
    B -- only equalities --> H[Lagrange multipliers:<br/>solve grad f = sum lambda grad h]
    B -- inequalities --> I{Convex problem?}
    I -- yes --> J[KKT conditions are<br/>necessary AND sufficient]
    I -- no --> K[KKT gives candidates only:<br/>check second order, try several starts]
    J --> L[Active-set, SQP or interior-point solver]
    K --> L
```

### 3.2 Solving KKT by hand: the case procedure

```mermaid
flowchart TD
    A([List the m inequality constraints]) --> B[Pick an active set W<br/>constraints assumed tight]
    B --> C[Solve grad f + sum mu_i grad g_i = 0<br/>with g_i = 0 for i in W]
    C --> D{Feasible?<br/>g_j ≤ 0 for j not in W}
    D -- no --> N[Reject this W]
    D -- yes --> E{All mu_i ≥ 0 ?}
    E -- no --> N
    E -- yes --> F([KKT point found])
    N --> B
```

### 3.3 Figures of the chapter

![Convexity](images/fig13_convexity.png)  
*Figure 13.1 — The Hessian decides the local shape: bowl (minimum), saddle, flat valley. Generated by `build/build_ch13.py`.*

![Stationary](images/fig13_stationary.png)  
*Figure 13.2 — Example 13.1: a function with one local minimum and one saddle point.*

![Steepest descent](images/fig13_sd_zigzag.png)  
*Figure 13.3 — Example 13.2: steepest descent turns at right angles (left); the rate depends only on the condition number κ (middle, right).*

![Newton](images/fig13_newton.png)  
*Figure 13.4 — Example 13.3: Newton's method is quadratically fast when the Hessian at the optimum is positive definite, but only linearly fast when it is singular.*

![CG](images/fig13_cg.png)  
*Figure 13.5 — Example 13.4: conjugate gradients solves an $`n`$-variable quadratic in $`n`$ steps.*

![Lagrange](images/fig13_lagrange.png)  
*Figure 13.6 — Example 13.5: at a constrained optimum the objective's gradient is parallel to the constraint's gradient; the multiplier is the slope of $`f^*(b)`$.*

![KKT](images/fig13_kkt.png)  
*Figure 13.7 — Example 13.6: $`-\nabla f`$ points along the normal of the one active constraint (KKT).*

![Penalty](images/fig13_penalty.png)  
*Figure 13.8 — Example 13.7: penalty iterates approach the optimum from outside, barrier iterates from inside.*

![Portfolio](images/fig13_portfolio.png)  
*Figure 13.9 — Example 13.8: the efficient frontier and how the optimal weights change as constraints become active.*

---

## 4. Mathematical formulation

### 4.1 Problem, notation and convexity

The general **nonlinear program (NLP)**:

```math
\begin{aligned}
\min_{x\in\mathbb R^n}\ & f(x)\\
\text{s.t. }& g_i(x)\le0,\quad i=1,\dots,m\\
& h_j(x)=0,\quad j=1,\dots,p
\end{aligned}
```

* The **gradient** $`\nabla f(x)=\big(\partial f/\partial x_1,\dots,\partial f/\partial x_n\big)^\top`$ points in the direction of steepest *increase*.
* The **Hessian** $`\nabla^2f(x)`$ is the symmetric matrix of second derivatives, $`[\nabla^2f]_{ij}=\partial^2f/\partial x_i\partial x_j`$.
* **Taylor's formula:** for a small step $`d`$,

```math
f(x+d)=f(x)+\nabla f(x)^\top d+\tfrac12\,d^\top\nabla^2f(x)\,d+o(\lVert d\rVert^2)
```

* $`x^*`$ is a **local minimum** if $`f(x^*)\le f(x)`$ for all feasible $`x`$ near $`x^*`$, and a **global minimum** if for all feasible $`x`$.

**Convexity.** A set $`S`$ is convex if the segment between any two of its points stays in $`S`$. A function $`f`$ is **convex** if

```math
f\big(\lambda x+(1-\lambda)y\big)\le\lambda f(x)+(1-\lambda)f(y)\qquad\forall x,y,\ \lambda\in[0,1]
```

(the chord lies above the graph). For differentiable $`f`$ this is equivalent to $`f(y)\ge f(x)+\nabla f(x)^\top(y-x)`$ (the tangent lies below the graph), and for twice-differentiable $`f`$ to

```math
\nabla^2f(x)\ \text{positive semidefinite for every }x
```

A symmetric matrix $`H`$ is **positive definite** ($`H\succ0`$) iff all its eigenvalues are $`>0`$, iff all its **leading principal minors** are $`>0`$ (Sylvester's criterion). It is **indefinite** if it has eigenvalues of both signs.

A **convex NLP** has convex $`f`$ and $`g_i`$ and *affine* $`h_j`$. Its great property: **every local minimum is global** (Chapter 3's LP is the special case with linear $`f`$).

### 4.2 Unconstrained optimality conditions

**Theorem 1 (first-order necessary condition).** If $`x^*`$ is a local minimum of a differentiable $`f`$, then $`\nabla f(x^*)=0`$.

*Proof (line by line).*

1. Fix any direction $`d`$ and let $`\varphi(t)=f(x^*+td)`$ for $`t\ge0`$.
2. Because $`x^*`$ is a local minimum, $`\varphi(t)\ge\varphi(0)`$ for small $`t>0`$, so $`\varphi'(0)\ge0`$.
3. By the chain rule $`\varphi'(0)=\nabla f(x^*)^\top d`$, so $`\nabla f(x^*)^\top d\ge0`$.
4. Apply the same argument to $`-d`$: $`-\nabla f(x^*)^\top d\ge0`$.
5. Hence $`\nabla f(x^*)^\top d=0`$ for every $`d`$; taking $`d=\nabla f(x^*)`$ gives $`\lVert\nabla f(x^*)\rVert^2=0`$. ∎

Points with $`\nabla f=0`$ are **stationary**; they may be minima, maxima or saddle points. The Hessian decides:

**Theorem 2 (second-order conditions).**

* *Necessary:* if $`x^*`$ is a local minimum, then $`\nabla^2f(x^*)\succeq0`$.
* *Sufficient:* if $`\nabla f(x^*)=0`$ and $`\nabla^2f(x^*)\succ0`$, then $`x^*`$ is a strict local minimum.

*Proof of the sufficient part.*

1. With $`\nabla f(x^*)=0`$, Taylor gives $`f(x^*+d)-f(x^*)=\tfrac12d^\top Hd+o(\lVert d\rVert^2)`$, $`H=\nabla^2f(x^*)`$.
2. If $`\lambda_{\min}>0`$ is the smallest eigenvalue, $`d^\top Hd\ge\lambda_{\min}\lVert d\rVert^2`$.
3. So $`f(x^*+d)-f(x^*)\ge\tfrac12\lambda_{\min}\lVert d\rVert^2+o(\lVert d\rVert^2)>0`$ for all small $`d\ne0`$. ∎

| $`\nabla f=0`$ and $`\nabla^2f`$ is… | Conclusion |
|---|---|
| positive definite | strict local minimum |
| negative definite | strict local maximum |
| indefinite | **saddle point** (neither) |
| semidefinite (a zero eigenvalue) | inconclusive — look at higher-order terms |

**Theorem 3 (convex case).** If $`f`$ is convex and differentiable and $`\nabla f(x^*)=0`$, then $`x^*`$ is a **global** minimum.

*Proof.* By the tangent inequality, $`f(y)\ge f(x^*)+\nabla f(x^*)^\top(y-x^*)=f(x^*)`$ for every $`y`$. ∎

### 4.3 Descent methods and line search

Almost all algorithms have the same skeleton:

```math
x_{k+1}=x_k+\alpha_kd_k,\qquad\nabla f(x_k)^\top d_k<0\ \ (\text{a descent direction})
```

* The **direction** $`d_k`$ is where the methods differ (§4.4–4.6).
* The **step length** $`\alpha_k>0`$ comes from a **line search**: minimise $`\varphi(\alpha)=f(x_k+\alpha d_k)`$ exactly (possible in closed form for quadratics), or accept any $`\alpha`$ that gives enough decrease.
* **Armijo (sufficient-decrease) condition:** accept $`\alpha`$ if

```math
f(x_k+\alpha d_k)\le f(x_k)+c_1\,\alpha\,\nabla f(x_k)^\top d_k,\qquad c_1\approx10^{-4}
```

  *Backtracking:* start with $`\alpha=1`$ and multiply by $`\rho=\tfrac12`$ until the test holds.
* **Stopping rule:** $`\lVert\nabla f(x_k)\rVert\le\varepsilon`$.

### 4.4 Steepest descent

Among all unit directions $`d`$, the slope $`\nabla f^\top d`$ is smallest (most negative) for $`d=-\nabla f/\lVert\nabla f\rVert`$ (Cauchy–Schwarz). So take $`d_k=-\nabla f(x_k)`$.

**Quadratic objective** $`f(x)=\tfrac12x^\top Qx-b^\top x`$, $`Q\succ0`$ (the model for everything that follows). The gradient is $`g=Qx-b`$ and the minimiser solves $`Qx^*=b`$.

*Exact step length (line by line).*

1. $`\varphi(\alpha)=f(x-\alpha g)`$ has derivative $`\varphi'(\alpha)=-g^\top\nabla f(x-\alpha g)`$.
2. Since $`\nabla f(x-\alpha g)=Q(x-\alpha g)-b=g-\alpha Qg`$, we get $`\varphi'(\alpha)=-g^\top g+\alpha\,g^\top Qg`$.
3. Setting it to zero:

```math
\alpha=\frac{g^\top g}{g^\top Qg}
```

**Zig-zag.** With this step the new gradient satisfies $`g_{k+1}=g_k-\alpha_kQg_k`$, so

```math
g_k^\top g_{k+1}=g_k^\top g_k-\alpha_k\,g_k^\top Qg_k=0
```

Successive gradients (and therefore successive steps) are **perpendicular** — the path turns at right angles (Figure 13.3).

**Rate.** With $`\kappa=\lambda_{\max}(Q)/\lambda_{\min}(Q)`$ (the **condition number**), the classical result (Kantorovich; see Luenberger & Ye) is

```math
f(x_{k+1})-f^*\ \le\ \Big(\frac{\kappa-1}{\kappa+1}\Big)^2\big(f(x_k)-f^*\big)
```

Convergence is **linear**, and it is slow when $`\kappa`$ is large (long thin valleys). Example 13.2 reaches this bound with equality.

### 4.5 Newton's method and quasi-Newton methods

Replace $`f`$ near $`x_k`$ by its quadratic model $`m(d)=f_k+g_k^\top d+\tfrac12d^\top H_kd`$ and minimise it. Setting $`\nabla m(d)=g_k+H_kd=0`$:

```math
d_k=-H_k^{-1}g_k,\qquad x_{k+1}=x_k-\big[\nabla^2f(x_k)\big]^{-1}\nabla f(x_k)
```

(one variable: $`x_{k+1}=x_k-f'(x_k)/f''(x_k)`$).

* **On a quadratic** $`g=Hx-b`$, so $`x_1=x_0-H^{-1}(Hx_0-b)=H^{-1}b=x^*`$: **one step** (P13.4).
* **Local quadratic convergence:** if $`\nabla^2f(x^*)\succ0`$ and the Hessian is Lipschitz, then $`\lVert x_{k+1}-x^*\rVert\le C\lVert x_k-x^*\rVert^2`$ — the number of correct digits roughly doubles each step (Example 13.3a).
* **Weak points:** the Hessian costs $`O(n^2)`$ to form and $`O(n^3)`$ to solve; far from $`x^*`$ it may be indefinite, so $`d_k`$ need not descend (cure: line search, adding $`\tau I`$, trust regions); if $`\nabla^2f(x^*)`$ is singular the quadratic rate is lost (Example 13.3b).
* **Quasi-Newton (BFGS).** Build an approximation $`B_k\approx\nabla^2f`$ from gradient differences $`s_k=x_{k+1}-x_k`$, $`y_k=\nabla f_{k+1}-\nabla f_k`$ so that the **secant condition** $`B_{k+1}s_k=y_k`$ holds. The BFGS update of the inverse $`P_k=B_k^{-1}`$ is

```math
P_{k+1}=\Big(I-\rho_ks_ky_k^\top\Big)P_k\Big(I-\rho_ky_ks_k^\top\Big)+\rho_ks_ks_k^\top,\qquad\rho_k=\frac1{y_k^\top s_k}
```

  It needs only gradients, costs $`O(n^2)`$ per step and converges superlinearly. **L-BFGS** stores just the last few pairs $`(s_k,y_k)`$ and is the workhorse for large problems.

### 4.6 Conjugate directions and conjugate gradients

Steepest descent forgets the past and re-learns it, zig-zagging. **Conjugate directions** use the geometry of $`Q`$ so that a minimisation done along one direction is never spoiled by later ones.

**Definition.** Nonzero vectors $`d_0,\dots,d_{n-1}`$ are **$`Q`$-conjugate** (Q-orthogonal) if $`d_i^\top Qd_j=0`$ for $`i\ne j`$.

**Theorem 4.** $`Q`$-conjugate vectors are linearly independent.

*Proof.* Suppose $`\sum_ic_id_i=0`$. Multiply by $`d_j^\top Q`$: all terms with $`i\ne j`$ vanish, leaving $`c_j\,d_j^\top Qd_j=0`$. Since $`Q\succ0`$, $`d_j^\top Qd_j>0`$, so $`c_j=0`$. ∎

**Theorem 5 (finite termination).** Let $`d_0,\dots,d_{n-1}`$ be $`Q`$-conjugate. Starting from any $`x_0`$ and minimising $`f(x)=\tfrac12x^\top Qx-b^\top x`$ exactly along $`d_0`$, then $`d_1`$, …, reaches $`x^*`$ after at most $`n`$ steps.

*Proof (line by line).*

1. By Theorem 4 the $`d_i`$ form a basis, so $`x^*-x_0=\sum_{i=0}^{n-1}c_id_i`$ for some numbers $`c_i`$.
2. Multiply by $`d_j^\top Q`$; conjugacy kills all but one term: $`d_j^\top Q(x^*-x_0)=c_j\,d_j^\top Qd_j`$, so $`c_j=\dfrac{d_j^\top Q(x^*-x_0)}{d_j^\top Qd_j}`$.
3. The method's $`j`$-th step length is $`\alpha_j=-\dfrac{d_j^\top g_j}{d_j^\top Qd_j}`$ with $`g_j=Qx_j-b=Q(x_j-x^*)`$ (because $`Qx^*=b`$).
4. Now $`x_j-x_0=\sum_{i<j}\alpha_id_i`$, and $`d_j^\top Q\,d_i=0`$ for $`i<j`$, so $`d_j^\top Qx_j=d_j^\top Qx_0`$ and therefore $`d_j^\top g_j=d_j^\top Q(x_0-x^*)`$.
5. Hence $`\alpha_j=\dfrac{d_j^\top Q(x^*-x_0)}{d_j^\top Qd_j}=c_j`$.
6. After $`n`$ steps $`x_n=x_0+\sum c_id_i=x^*`$. ∎

**The conjugate gradient (CG) method** (Hestenes & Stiefel, 1952) generates the conjugate directions *on the fly* from the residuals $`r_k=b-Qx_k=-g_k`$, with only one matrix–vector product per step:

```math
\begin{aligned}
d_0&=r_0,\\
\alpha_k&=\frac{r_k^\top r_k}{d_k^\top Qd_k},\qquad x_{k+1}=x_k+\alpha_kd_k,\qquad r_{k+1}=r_k-\alpha_kQd_k,\\
\beta_k&=\frac{r_{k+1}^\top r_{k+1}}{r_k^\top r_k},\qquad d_{k+1}=r_{k+1}+\beta_kd_k
\end{aligned}
```

* Residuals are mutually orthogonal and directions are $`Q`$-conjugate (checked numerically in Example 13.4).
* In exact arithmetic CG stops in $`\le n`$ steps; in fact in as many steps as $`Q`$ has **distinct eigenvalues**.
* Error bound in the energy norm $`\lVert e\rVert_Q=\sqrt{e^\top Qe}`$:

```math
\lVert x_k-x^*\rVert_Q\ \le\ 2\Big(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\Big)^k\lVert x_0-x^*\rVert_Q
```

  Compare with steepest descent: $`\sqrt\kappa`$ instead of $`\kappa`$ — for $`\kappa=10^4`$ that is the difference between about $`10^2`$ and $`10^4`$ iterations (P13.10).
* **Nonlinear CG** replaces $`r_k`$ by $`-\nabla f(x_k)`$ and uses a line search; popular choices are $`\beta^{FR}_k=\dfrac{\lVert g_{k+1}\rVert^2}{\lVert g_k\rVert^2}`$ (Fletcher–Reeves) and $`\beta^{PR}_k=\dfrac{g_{k+1}^\top(g_{k+1}-g_k)}{\lVert g_k\rVert^2}`$ (Polak–Ribière), with periodic restarts.

### 4.7 Equality constraints: Lagrange multipliers

Minimise $`f(x)`$ subject to $`h_j(x)=0`$, $`j=1..p`$.

**Idea.** On the constraint surface, the only allowed moves $`d`$ are *tangent* to it: $`\nabla h_j(x)^\top d=0`$. At an optimum $`f`$ cannot decrease along any tangent move, so $`\nabla f`$ must be perpendicular to the whole tangent space — i.e. a combination of the constraint gradients.

**Theorem 6 (Lagrange).** Let $`x^*`$ be a local minimum with $`\nabla h_1(x^*),\dots,\nabla h_p(x^*)`$ linearly independent (the *LICQ* regularity condition). Then there are numbers $`\lambda_1,\dots,\lambda_p`$ with

```math
\nabla f(x^*)=\sum_{j=1}^{p}\lambda_j\,\nabla h_j(x^*),\qquad h_j(x^*)=0
```

*Proof sketch (line by line).*

1. Let $`T=\{d:\nabla h_j(x^*)^\top d=0\ \forall j\}`$ be the tangent space.
2. For each $`d\in T`$ there is a feasible curve $`x(t)`$ in the constraint set with $`x(0)=x^*`$, $`x'(0)=d`$ (this is where LICQ is used: the implicit function theorem).
3. $`t\mapsto f(x(t))`$ has a local minimum at $`t=0`$, so its derivative $`\nabla f(x^*)^\top d=0`$.
4. Thus $`\nabla f(x^*)\in T^\perp=\mathrm{span}\{\nabla h_j(x^*)\}`$. ∎

Writing the **Lagrangian** $`L(x,\lambda)=f(x)-\sum_j\lambda_jh_j(x)`$, the conditions say $`\nabla_xL=0`$ together with feasibility: $`n+p`$ equations for $`n+p`$ unknowns $`(x,\lambda)`$.

**Second-order sufficient condition.** If in addition $`d^\top\nabla_{xx}^2L(x^*,\lambda)\,d>0`$ for all nonzero $`d\in T`$, then $`x^*`$ is a strict local minimum.

**Meaning of $`\lambda`$ (shadow price).** If the constraint is relaxed to $`h_j(x)=b_j`$ and $`f^*(b)`$ is the optimal value, then

```math
\frac{\partial f^*}{\partial b_j}=\lambda_j
```

*Why:* $`f^*(b)=f(x(b))`$, so $`\partial f^*/\partial b_j=\nabla f^\top\partial x/\partial b_j=\sum_k\lambda_k\nabla h_k^\top\partial x/\partial b_j=\lambda_j`$, because $`h_k(x(b))=b_k`$ implies $`\nabla h_k^\top\partial x/\partial b_j=\delta_{jk}`$. This is the nonlinear twin of the shadow prices of Chapter 4 (Examples 13.5 and 13.8).

### 4.8 Inequality constraints: the KKT conditions

For the full problem write the Lagrangian

```math
L(x,\mu,\lambda)=f(x)+\sum_{i=1}^{m}\mu_ig_i(x)-\sum_{j=1}^{p}\lambda_jh_j(x)
```

(other books use $`+\lambda_jh_j`$; only the sign of $`\lambda`$ changes). The **Karush–Kuhn–Tucker (KKT) conditions** at $`x^*`$ are:

```math
\begin{aligned}
\text{(1) stationarity: }&\nabla f(x^*)+\sum_i\mu_i\nabla g_i(x^*)-\sum_j\lambda_j\nabla h_j(x^*)=0\\
\text{(2) primal feasibility: }&g_i(x^*)\le0,\quad h_j(x^*)=0\\
\text{(3) dual feasibility: }&\mu_i\ge0\\
\text{(4) complementary slackness: }&\mu_i\,g_i(x^*)=0\quad\forall i
\end{aligned}
```

**Reading them.** Condition (4) says a constraint with slack ($`g_i<0`$) has price zero, and a constraint with a positive price is tight — the same logic as Chapter 4's complementary slackness. Condition (1) with (3) says $`-\nabla f`$ lies in the **cone generated by the gradients of the active constraints**: the objective "wants" to move out of the feasible region, and the constraints push back with weights $`\mu_i\ge0`$ (Figure 13.7).

**Theorem 7 (KKT necessary).** If $`x^*`$ is a local minimum and a constraint qualification holds (e.g. LICQ: the gradients of the active $`g_i`$ and all $`h_j`$ are linearly independent; or, for convex problems, Slater: some point has all $`g_i<0`$), then multipliers satisfying (1)–(4) exist.

*Why a qualification is needed.* Take $`\min x`$ s.t. $`g(x)=x^2\le0`$. The only feasible point is $`x^*=0`$, but $`\nabla f+\mu\nabla g=1+\mu\cdot0=1\ne0`$ for every $`\mu`$: **no multiplier exists**, because $`\nabla g(x^*)=0`$ violates LICQ.

**Theorem 8 (KKT sufficient for convex problems).** If $`f`$ and all $`g_i`$ are convex and all $`h_j`$ are affine, then any $`x^*`$ satisfying (1)–(4) is a **global** minimum. (Proof in P13.9.)

**Solving KKT by hand.** There are at most $`2^m`$ choices of which constraints are active. Guess an active set, solve the resulting equations, and accept the guess only if the point is feasible and all $`\mu_i\ge0`$ (Figure in §3.2). Practical solvers search this combinatorial space cleverly (**active-set** methods) or avoid it (**interior-point** methods).

**Link to linear programming.** For $`\max c^\top x`$ s.t. $`Ax\le b`$, $`x\ge0`$ the KKT conditions are exactly: primal feasibility, dual feasibility $`A^\top y\ge c`$, and complementary slackness (Chapter 4, Theorem 3); the multipliers are the dual variables $`y`$ (P13.8). **LP duality is KKT for linear functions.**

### 4.9 Penalty, barrier and the multipliers they reveal

Many algorithms turn a constrained problem into a sequence of unconstrained ones.

* **Quadratic penalty** (equality constraints): minimise $`\phi_\mu(x)=f(x)+\tfrac\mu2\sum_jh_j(x)^2`$ for increasing $`\mu`$. Infeasibility shrinks like $`1/\mu`$, and $`\lambda_j\approx-\mu\,h_j(x(\mu))`$ estimates the multiplier — from the stationarity condition $`\nabla f=-\mu\sum_jh_j\nabla h_j`$. The price: the Hessian becomes ill-conditioned as $`\mu\to\infty`$.
* **Logarithmic barrier** (inequality constraints): minimise $`B_t(x)=f(x)-t\sum_i\ln\!\big(-g_i(x)\big)`$ for decreasing $`t>0`$. Iterates stay strictly **inside** the feasible region and follow the **central path** to $`x^*`$; the multiplier estimate is $`\mu_i\approx-t/g_i(x(t))`$. This is the basis of **interior-point methods**.
* Other families: **augmented Lagrangian** (penalty plus multiplier updates — no ill-conditioning), **sequential quadratic programming (SQP)** (solve a QP with the KKT-linearised model at every step).

### 4.10 Lagrange duality in one paragraph

The **dual function** $`q(\mu,\lambda)=\min_xL(x,\mu,\lambda)`$ is concave for any problem. For feasible $`x`$ and $`\mu\ge0`$ we have $`L(x,\mu,\lambda)\le f(x)`$, so $`q(\mu,\lambda)\le f(x)`$: **weak duality** ($`q\le f^*`$). For convex problems satisfying Slater's condition there is **no duality gap**, and the KKT multipliers maximise $`q`$ — the general version of Chapter 4's strong duality.

---

## 5. Worked numerical examples

### Example 13.1 — Stationary points and the Hessian test

Find and classify the stationary points of $`f(x)=x_1^3-3x_1+x_2^2`$.

**Step 1 — Gradient**

```math
\nabla f(x)=\begin{pmatrix}3x_1^2-3\\2x_2\end{pmatrix}
```

**Step 2 — Set it to zero**

```math
\begin{aligned}
3x_1^2-3&=0\ \Rightarrow\ x_1=\pm1\\
2x_2&=0\ \Rightarrow\ x_2=0
\end{aligned}
```

Two stationary points: $`(1,0)`$ and $`(-1,0)`$.

**Step 3 — Hessian**

```math
\nabla^2f(x)=\begin{pmatrix}6x_1&0\\0&2\end{pmatrix}
```

**Step 4 — Classify**

| Stationary point | Hessian | Eigenvalues | Verdict | $`f`$ |
|---|---|---|---|---|
| $`(1,0)`$ | $`\mathrm{diag}(6,2)`$ | 2, 6 | positive definite → strict local minimum | -2 |
| $`(-1,0)`$ | $`\mathrm{diag}(-6,2)`$ | -6, 2 | indefinite → saddle point | 2 |

**Step 5 — Function values.** $`f(1,0)=1-3+0=-2`$ and $`f(-1,0)=-1+3+0=2`$. The function is **unbounded below** ($`x_1\to-\infty`$), so $`(1,0)`$ is only a *local* minimum — no global minimum exists (Figure 13.2).

**Check your understanding 13.1** — Is $`f`$ convex? Why does Theorem 3 not apply?

<details><summary>Answer</summary>

No: the Hessian entry $`6x_1`$ is negative for $`x_1<0`$, so $`\nabla^2f`$ is not positive semidefinite everywhere. Theorem 3 needs convexity on the whole domain; a stationary point of a non-convex function can be a local-only minimum or a saddle.
</details>

---

### Example 13.2 — Steepest descent with exact line search

Minimise $`f(x)=x_1^2+5x_2^2=\tfrac12x^\top Qx`$ with $`Q=\begin{pmatrix}2&0\\0&10\end{pmatrix}`$ ($`b=0`$, $`x^*=0`$), starting at $`x_0=(5,1)`$.

The eigenvalues are 2 and 10, so $`\kappa=10/2=5`$ and the predicted contraction factor of $`f`$ per step is $`\big(\tfrac{5-1}{5+1}\big)^2=\tfrac49`$.

**Step 1 — Gradient at $`x_0`$**

```math
g_0=Qx_0=\begin{pmatrix}2\cdot5\\10\cdot1\end{pmatrix}=(10, 10)
```

**Step 2 — Exact step length**

```math
\begin{aligned}
g_0^\top g_0&=10^2+10^2=200\\
g_0^\top Qg_0&=2(10)^2+10(10)^2=1200\\
\alpha_0&=\frac{200}{1200}=1/6
\end{aligned}
```

**Step 3 — Move**

```math
x_1=x_0-\alpha_0g_0=\begin{pmatrix}5\\1\end{pmatrix}-\tfrac16\begin{pmatrix}10\\10\end{pmatrix}=(10/3, -2/3)
```

**Step 4 — Function values**

```math
\begin{aligned}
f(x_0)&=5^2+5(1)^2=30\\
f(x_1)&=\big(\tfrac{10}{3}\big)^2+5\big(\tfrac23\big)^2=40/3\qquad\text{ratio }\tfrac{40/3}{30}=\tfrac49
\end{aligned}
```

**Step 5 — Right-angle check.** $`g_1=(20/3, -20/3)`$ and $`g_0^\top g_1=10\cdot\tfrac{20}{3}+10\cdot(-\tfrac{20}{3})=0`$ ✓ (successive gradients are perpendicular).

**Step 6 — Continue (exact arithmetic)**

| $`k`$ | $`x_k`$ | $`g_k=Qx_k`$ | $`\alpha_k=\dfrac{g^\top g}{g^\top Qg}`$ | $`f(x_k)`$ | $`f(x_k)/f(x_{k-1})`$ |
|---|---|---|---|---|---|
| 0 | (5, 1) | (10, 10) | 1/6 | 30 | – |
| 1 | (10/3, -2/3) | (20/3, -20/3) | 1/6 | 40/3 | 4/9 |
| 2 | (20/9, 4/9) | (40/9, 40/9) | 1/6 | 160/27 | 4/9 |
| 3 | (40/27, -8/27) | (80/27, -80/27) | 1/6 | 640/243 | 4/9 |
| 4 | (80/81, 16/81) | (160/81, 160/81) | 1/6 | 2560/2187 | 4/9 |
| 5 | (160/243, -32/243) | (320/243, -320/243) | – | 10240/19683 | 4/9 |

Every step has the same length $`\alpha_k=\tfrac16`$, the iterates alternate sides of the valley, and $`f`$ shrinks by **exactly** $`\tfrac49`$ per step — the bound of §4.4 holds with equality because $`x_0`$ has equal components along both eigenvectors' gradient (Figure 13.3).

![Notebook card — Example 13.2](images/fig13_card_sd.png)  
*Notebook card (handwritten style) of Steps 1–4. Generated by `code/handwritten_cards.py`; the numbers come from the same exact-arithmetic run as the table.*

**Check your understanding 13.2** — How many iterations are needed to reduce $`f`$ by a factor $`10^{6}`$?

<details><summary>Answer</summary>

$`(4/9)^k\le10^{-6}\Rightarrow k\ge\dfrac{6\ln10}{\ln(9/4)}=\dfrac{13.82}{0.811}=17.04`$, so 18 iterations. For $`\kappa=100`$ the factor is $`(99/101)^2=0.9608`$ and the same reduction needs about 350 iterations.
</details>

---

### Example 13.3 — Newton's method: fast when the Hessian is healthy, slower when it is not

**(a) One variable, $`f(x)=e^x-2x`$.** $`f'(x)=e^x-2`$, $`f''(x)=e^x>0`$, minimiser $`x^*=\ln2=0.693147\ldots`$. Newton's step is $`x_{k+1}=x_k-\dfrac{e^{x_k}-2}{e^{x_k}}`$, starting at $`x_0=0`$:

| $`k`$ | $`x_k`$ | $`f'(x_k)=e^{x_k}-2`$ | $`f''(x_k)=e^{x_k}`$ | $`\lvert x_k-\ln2\rvert`$ |
|---|---|---|---|---|
| 0 | 0.0000000000 | -1.000e+00 | 1.000000 | 6.931e-01 |
| 1 | 1.0000000000 | +7.183e-01 | 2.718282 | 3.069e-01 |
| 2 | 0.7357588823 | +8.707e-02 | 2.087065 | 4.261e-02 |
| 3 | 0.6940422999 | +1.791e-03 | 2.001791 | 8.951e-04 |
| 4 | 0.6931475811 | +8.010e-07 | 2.000001 | 4.005e-07 |

The error falls $`0.69\to0.31\to4.3\times10^{-2}\to6.5\times10^{-4}\to\ldots`$: each error is roughly the *square* of the previous one (times a constant) — **quadratic convergence**.

**(b) Two variables, $`f(x)=(x_1-2)^4+(x_1-2x_2)^2`$**, start $`x_0=(0,3)`$, minimiser $`x^*=(2,1)`$ with $`f^*=0`$.

**Step 1 — Gradient and Hessian**

```math
\nabla f=\begin{pmatrix}4(x_1-2)^3+2(x_1-2x_2)\\-4(x_1-2x_2)\end{pmatrix},\qquad
\nabla^2f=\begin{pmatrix}12(x_1-2)^2+2&-4\\-4&8\end{pmatrix}
```

**Step 2 — At $`x_0=(0,3)`$**

```math
\begin{aligned}
g_0&=\begin{pmatrix}4(-2)^3+2(0-6)\\-4(0-6)\end{pmatrix}=\begin{pmatrix}-44\\24\end{pmatrix},\qquad
H_0=\begin{pmatrix}12\cdot4+2&-4\\-4&8\end{pmatrix}=\begin{pmatrix}50&-4\\-4&8\end{pmatrix}
\end{aligned}
```

**Step 3 — Solve $`H_0d_0=-g_0`$**

```math
\begin{aligned}
\det H_0&=50\cdot8-(-4)(-4)=400-16=384\\
H_0^{-1}&=\frac1{384}\begin{pmatrix}8&4\\4&50\end{pmatrix}\\
d_0&=-H_0^{-1}g_0=-\frac1{384}\begin{pmatrix}8(-44)+4(24)\\4(-44)+50(24)\end{pmatrix}=-\frac1{384}\begin{pmatrix}-256\\1024\end{pmatrix}=\begin{pmatrix}\tfrac23\\-\tfrac83\end{pmatrix}
\end{aligned}
```

**Step 4 — Update:** $`x_1=x_0+d_0=(\tfrac23,\ \tfrac13)`$. Continuing in exact arithmetic:

| $`k`$ | $`x_k`$ | $`f(x_k)`$ | $`\nabla f(x_k)`$ | $`\nabla^2f(x_k)`$ | $`d_k=-H^{-1}g`$ |
|---|---|---|---|---|---|
| 0 | (0, 3) | 52 | (-44, 24) | [[50, -4], [-4, 8]] | (2/3, -8/3) |
| 1 | (2/3, 1/3) | 256/81 | (-256/27, 0) | [[70/3, -4], [-4, 8]] | (4/9, 2/9) |
| 2 | (10/9, 5/9) | 4096/6561 | (-2048/729, 0) | [[310/27, -4], [-4, 8]] | (8/27, 4/27) |
| 3 | (38/27, 19/27) | 65536/531441 | (-16384/19683, 0) | [[1510/243, -4], [-4, 8]] | (16/81, 8/81) |
| 4 | (130/81, 65/81) | 1048576/43046721 | (-131072/531441, 0) | [[8470/2187, -4], [-4, 8]] | (32/243, 16/243) |

**Step 5 — Observe the pattern.** The first coordinate error $`x_1-2`$ is multiplied by exactly $`\tfrac23`$ at every step (measured ratio 0.6667). The reason: at the solution

```math
\nabla^2f(x^*)=\begin{pmatrix}2&-4\\-4&8\end{pmatrix}\ ,\qquad\det=2\cdot8-16=0.0
```

so the Hessian is **singular**, the assumption of quadratic convergence fails, and Newton degrades to a *linear* rate with factor $`\tfrac23`$. Even so it needs 18 iterations to reach $`10^{-8}`$ ($`x=(1.998647, 0.999323)`$), while gradient descent with Armijo backtracking needs **13718** iterations just to reach $`\lVert g\rVert\le10^{-6}`$ ($`x=(1.9939, 0.9970)`$) (Figure 13.4).

**Check your understanding 13.3** — Why does Newton solve a quadratic problem in one step, yet needs many steps here?

<details><summary>Answer</summary>

Newton minimises the *local quadratic model*. For a quadratic $`f`$ the model is $`f`$ itself, so one step suffices. The quartic term $`(x_1-2)^4`$ is flat at the solution (third derivative of the model error does not vanish and the curvature in that direction is zero), so the model keeps overshooting by a constant fraction.
</details>

---

### Example 13.4 — Conjugate gradients: a three-mass spring chain

**Real-world model.** Three masses are joined by springs in a chain; a load of 2 N hangs on the middle mass. With displacements $`x=(x_1,x_2,x_3)`$ the potential energy is

```math
f(x)=\tfrac12x^\top Qx-b^\top x,\qquad Q=\begin{pmatrix}2&-1&0\\-1&2&-1\\0&-1&4\end{pmatrix},\quad b=\begin{pmatrix}0\\2\\0\end{pmatrix}
```

The equilibrium is the minimiser, i.e. the solution of $`Qx=b`$. The eigenvalues of $`Q`$ are 0.830, 2.689, 4.481, so $`\kappa=5.40`$. Start at $`x_0=0`$.

**Step 1 — First residual and direction**

```math
r_0=b-Qx_0=\begin{pmatrix}0\\2\\0\end{pmatrix},\qquad d_0=r_0
```

**Step 2 — First step**

```math
\begin{aligned}
Qd_0&=\begin{pmatrix}2\cdot0-1\cdot2+0\\-1\cdot0+2\cdot2-1\cdot0\\0-1\cdot2+4\cdot0\end{pmatrix}=\begin{pmatrix}-2\\4\\-2\end{pmatrix}\\
\alpha_0&=\frac{r_0^\top r_0}{d_0^\top Qd_0}=\frac{4}{2\cdot4}=\frac12\\
x_1&=x_0+\alpha_0d_0=(0,1,0),\qquad r_1=r_0-\alpha_0Qd_0=(1,0,1)
\end{aligned}
```

**Step 3 — New direction**

```math
\beta_0=\frac{r_1^\top r_1}{r_0^\top r_0}=\frac24=\frac12,\qquad d_1=r_1+\beta_0d_0=(1,0,1)+\tfrac12(0,2,0)=(1,1,1)
```

**Steps 4–6 — Repeat (exact fractions; this table is the whole calculation)**

| $`k`$ | $`x_k`$ | $`r_k=b-Qx_k`$ | $`d_k`$ | $`Qd_k`$ | $`\alpha_k`$ | $`x_{k+1}`$ | $`r_{k+1}`$ | $`\beta_k`$ |
|---|---|---|---|---|---|---|---|---|
| 0 | (0, 0, 0) | (0, 2, 0) | (0, 2, 0) | (-2, 4, -2) | 1/2 | (0, 1, 0) | (1, 0, 1) | 1/2 |
| 1 | (0, 1, 0) | (1, 0, 1) | (1, 1, 1) | (1, 0, 3) | 1/2 | (1/2, 3/2, 1/2) | (1/2, 0, -1/2) | 1/4 |
| 2 | (1/2, 3/2, 1/2) | (1/2, 0, -1/2) | (3/4, 1/4, -1/4) | (5/4, 0, -5/4) | 2/5 | (4/5, 8/5, 2/5) | (0, 0, 0) | 0 |

**Step 7 — Result.** After exactly $`n=3`$ steps $`r_3=0`$:

```math
x^*=(4/5, 8/5, 2/5)=\Big(\tfrac45,\tfrac85,\tfrac25\Big),\qquad f(x^*)=-8/5
```

**Step 8 — Verify the theory**

* Residuals are orthogonal: $`r_0^\top r_1=0`$, $`r_0^\top r_2=0`$, $`r_1^\top r_2=0`$.
* Directions are $`Q`$-conjugate: $`d_0^\top Q d_1=0`$, $`d_0^\top Q d_2=0`$, $`d_1^\top Q d_2=0`$.
* Check $`Qx^*=b`$: first row $`2\cdot\tfrac45-\tfrac85=0`$ ✓; second $`-\tfrac45+\tfrac{16}5-\tfrac25=2`$ ✓; third $`-\tfrac85+\tfrac85=0`$ ✓.

**Comparison with steepest descent** (same start): reaching $`\lVert g\rVert\le10^{-10}\lVert b\rVert`$ takes **60** iterations (Figure 13.5). The first few iterates:

| $`k`$ | $`x_k`$ (decimal) | $`\lVert g_k\rVert`$ |
|---|---|---|
| 0 | (0.0000, 0.0000, 0.0000) | 2.0000 |
| 1 | (0.0000, 1.0000, 0.0000) | 1.4142 |
| 2 | (0.3333, 1.0000, 0.3333) | 0.8165 |
| 3 | (0.4762, 1.2857, 0.1905) | 0.6281 |
| 4 | (0.5882, 1.3177, 0.3664) | 0.3792 |
| 5 | (0.6487, 1.4544, 0.3030) | 0.2919 |
| 6 | (0.7015, 1.4688, 0.3844) | 0.1762 |
| 7 | (0.7297, 1.5323, 0.3549) | 0.1357 |
| 8 | (0.7542, 1.5390, 0.3928) | 0.0819 |

![Notebook card — Example 13.4](images/fig13_card_cg.png)  
*Notebook card of the first CG step and the final answer.*

**Check your understanding 13.4** — Why does CG stop after 3 steps although $`\kappa=5.4`$ is not tiny?

<details><summary>Answer</summary>

Theorem 5: the three directions are $`Q`$-conjugate, hence a basis of $`\mathbb R^3`$, and minimising along each in turn can never be undone. The condition number only governs how *fast* CG gets close when $`n`$ is large; the hard limit $`n`$ steps always applies in exact arithmetic.
</details>

---

### Example 13.5 — Lagrange multipliers

**(a) A quadratic with one equality constraint.** (This is the weighted allocation of Example P8.6 solved by calculus instead of dynamic programming.)

```math
\min f=x_1^2+2x_2^2+4x_3^2\quad\text{s.t.}\quad h(x)=x_1+x_2+x_3=10
```

**Step 1 — Stationarity** $`\nabla f=\lambda\nabla h`$:

```math
\begin{aligned}
2x_1&=\lambda\ \Rightarrow\ x_1=\tfrac\lambda2\\
4x_2&=\lambda\ \Rightarrow\ x_2=\tfrac\lambda4\\
8x_3&=\lambda\ \Rightarrow\ x_3=\tfrac\lambda8
\end{aligned}
```

**Step 2 — Use the constraint**

```math
\tfrac\lambda2+\tfrac\lambda4+\tfrac\lambda8=\tfrac{7\lambda}{8}=10\ \Rightarrow\ \lambda=\tfrac{80}{7}=11.4286
```

**Step 3 — Solution**

```math
x^*=(40/7, 20/7, 10/7)=(5.7143,\ 2.8571,\ 1.4286),\qquad f^*=400/7=57.1429
```

(identical to the DP answer of P8.6; SciPy gives [5.7143, 2.8571, 1.4286] → 57.1429).

**Step 4 — Shadow price.** Optimal value as a function of the right-hand side: $`f^*(b)=b^2/1.75`$. Then

```math
\frac{df^*}{db}\Big|_{b=10}=\frac{2\cdot10}{1.75}=11.4286=\lambda\ \checkmark
```

Test: raising $`b`$ from 10 to 10.01 changes $`f^*`$ by 0.11434 $`\approx\lambda\times0.01=0.11429`$ ✓. A full unit ($`b=11`$) changes it by 12.0000 — slightly more than $`\lambda=11.43`$ because $`f^*(b)`$ is curved: **the multiplier is the *marginal* price**.

**(b) A nonlinear equality constraint.** $`\min f=x_1+x_2`$ s.t. $`h(x)=x_1^2+x_2^2-2=0`$.

```math
\begin{aligned}
\nabla f=\begin{pmatrix}1\\1\end{pmatrix}&=\lambda\begin{pmatrix}2x_1\\2x_2\end{pmatrix}\ \Rightarrow\ x_1=x_2=\frac1{2\lambda}\\
x_1^2+x_2^2&=\frac{2}{4\lambda^2}=2\ \Rightarrow\ \lambda=\pm\tfrac12\ \Rightarrow\ x=\pm(1,1)
\end{aligned}
```

**Second-order check.** For $`L=f-\lambda h`$ the Hessian is $`\nabla^2L=-2\lambda I`$:

| Candidate | Multiplier | Value | Hessian of the Lagrangian | Verdict |
|---|---|---|---|---|
| $`(1,1)`$ | $`\lambda=1/2`$ | $`f=2`$ | $`\nabla^2L=-2\lambda I=\mathrm{diag}(-1,-1)`$ | negative definite → max on the circle |
| $`(-1,-1)`$ | $`\lambda=-1/2`$ | $`f=-2`$ | $`\nabla^2L=-2\lambda I=\mathrm{diag}(1,1)`$ | positive definite → min on the circle |

So $`(-1,-1)`$ with $`f=-2`$ is the constrained **minimum** and $`(1,1)`$ with $`f=2`$ the **maximum** (Figure 13.6): the Lagrange conditions alone cannot distinguish them.

**Check your understanding 13.5** — In (a), approximately how much does $`f^*`$ rise if the total to be allocated increases from 10 to 10.5?

<details><summary>Answer</summary>

$`\Delta f^*\approx\lambda\,\Delta b=11.43\times0.5=5.71`$. Exactly: $`10.5^2/1.75-10^2/1.75=63.0-57.14=5.86`$ (the small difference is the curvature of $`f^*(b)`$).
</details>

---

### Example 13.6 — KKT conditions by case enumeration

```math
\min f=(x_1-3)^2+(x_2-2)^2\quad\text{s.t.}\quad g_1:\ x_1+x_2\le4,\qquad g_2:\ x_2\le\tfrac12
```

The objective is convex and both constraints are linear, so the KKT conditions are **necessary and sufficient** (Theorems 7–8). The unconstrained minimum $`(3,2)`$ violates both constraints ($`5>4`$, $`2>\tfrac12`$).

**Step 1 — Write the KKT system**

```math
\begin{aligned}
\nabla f&=\begin{pmatrix}2(x_1-3)\\2(x_2-2)\end{pmatrix},\quad\nabla g_1=\begin{pmatrix}1\\1\end{pmatrix},\quad\nabla g_2=\begin{pmatrix}0\\1\end{pmatrix}\\
&2(x_1-3)+\mu_1=0,\qquad2(x_2-2)+\mu_1+\mu_2=0\\
&\mu_1(x_1+x_2-4)=0,\qquad\mu_2(x_2-\tfrac12)=0,\qquad\mu_1,\mu_2\ge0
\end{aligned}
```

**Step 2 — Try the four possible active sets**

| Active set | Solve | $`x`$ | $`\mu`$ | Verdict |
|---|---|---|---|---|
| none active | $`\nabla f=0`$ | (3, 2) | – | infeasible: violates g1, g2 |
| $`g_1`$ | $`\nabla f+\mu_1\nabla g_1=0,\ g_1=0`$ | (5/2, 3/2) | (1) | infeasible: violates g2 |
| $`g_2`$ | $`\nabla f+\mu_2\nabla g_2=0,\ g_2=0`$ | (3, 1/2) | (3) | **KKT point** |
| $`g_1`$ & $`g_2`$ | $`g_1=g_2=0`$ | (7/2, 1/2) | (-1, 4) | multiplier < 0 for g1 |

**Step 3 — Work through the accepted case ($`g_2`$ active only).** Then $`\mu_1=0`$ and $`x_2=\tfrac12`$:

```math
\begin{aligned}
2(x_1-3)+0&=0\ \Rightarrow\ x_1=3\\
2(\tfrac12-2)+0+\mu_2&=0\ \Rightarrow\ \mu_2=3\ \ge0\ \checkmark\\
g_1:\ 3+\tfrac12&=3.5\le4\ \checkmark\ (\text{inactive, }\mu_1=0)
\end{aligned}
```

**Step 4 — Answer:** $`x^*=(3, 1/2)=(3,\tfrac12)`$, $`\mu=(0, 3)`$, $`f^*=2.25`$.

**Step 5 — Interpret the multiplier.** If the bound is relaxed to $`x_2\le b_2`$, then $`f^*(b_2)=(b_2-2)^2`$, so $`df^*/db_2=2(b_2-2)=-3=-\mu_2`$: each extra $`0.01`$ of room in $`x_2`$ lowers the cost by about $`0.03`$ (exactly -0.02990 for $`b_2=0.5\to0.51`$). The *tight* constraint has a price; the slack one has none.

![Notebook card — Example 13.6](images/fig13_card_kkt.png)  
*Notebook card: the four cases and the KKT check.*

**Check your understanding 13.6** — Why was the case "$`g_1`$ and $`g_2`$ both active" rejected although the point $`(3.5,0.5)`$ is feasible?

<details><summary>Answer</summary>

There $`\mu_1=-1<0`$: the stationarity equations force a *negative* price on $`g_1`$, meaning the objective would improve by moving *into* the interior of $`g_1`$ — so $`g_1`$ should not be tight. Feasibility alone is not enough; dual feasibility must also hold.
</details>

---

### Example 13.7 — Penalty and barrier methods

**(a) Quadratic penalty.** $`\min x_1^2+x_2^2`$ s.t. $`x_1+x_2=1`$ (exact solution $`(0.5,0.5)`$, $`\lambda=1`$ from $`2x_1=\lambda`$).

```math
\phi_\mu(x)=x_1^2+x_2^2+\tfrac\mu2(x_1+x_2-1)^2
```

By symmetry $`x_1=x_2=x`$ and

```math
\begin{aligned}
\partial\phi_\mu/\partial x_1&=2x+\mu(2x-1)=0\\
x(\mu)&=\frac{\mu}{2+2\mu}
\end{aligned}
```

| $`\mu`$ | $`x(\mu)`$ | violation $`x_1+x_2-1`$ | $`f(x(\mu))`$ | multiplier estimate $`-\mu\,(x_1+x_2-1)`$ |
|---|---|---|---|---|
| 1 | (0.25000, 0.25000) | -0.50000 | 0.12500 | 0.50000 |
| 10 | (0.45455, 0.45455) | -0.09091 | 0.41322 | 0.90909 |
| 100 | (0.49505, 0.49505) | -0.00990 | 0.49015 | 0.99010 |
| 1000 | (0.49950, 0.49950) | -0.00100 | 0.49900 | 0.99900 |
| 10000 | (0.49995, 0.49995) | -0.00010 | 0.49990 | 0.99990 |

The iterates are infeasible (violation $`=-\tfrac1{1+\mu}`$) but approach $`(0.5,0.5)`$, and the multiplier estimate tends to $`\lambda=1`$. (SciPy check at $`\mu=100`$: (0.49505, 0.49505).)

**(b) Logarithmic barrier.** $`\min(x-2)^2`$ s.t. $`x\le1`$ (solution $`x^*=1`$, $`\mu=2`$ since $`f'(1)=-2`$).

```math
B_t(x)=(x-2)^2-t\ln(1-x),\qquad B_t'(x)=2(x-2)+\frac{t}{1-x}=0
```

```math
\begin{aligned}
2(x-2)(1-x)+t&=0\\
2x^2-6x+4-t&=0\\
x(t)&=\frac{6-\sqrt{4+8t}}{4}
\end{aligned}
```

| $`t`$ | $`x(t)`$ | slack $`1-x`$ | $`f(x(t))`$ | multiplier estimate $`t/(1-x)`$ |
|---|---|---|---|---|
| 1 | 0.63397 | 0.36603 | 1.86603 | 2.73205 |
| 0.3 | 0.86754 | 0.13246 | 1.28246 | 2.26491 |
| 0.1 | 0.95228 | 0.04772 | 1.09772 | 2.09545 |
| 0.03 | 0.98522 | 0.01478 | 1.02978 | 2.02956 |
| 0.01 | 0.99502 | 0.00498 | 1.00998 | 2.00995 |
| 0.001 | 0.99950 | 0.00050 | 1.00100 | 2.00100 |

Iterates stay inside ($`x<1`$) and the multiplier estimate $`t/(1-x)`$ tends to $`\mu=2`$. (SciPy check at $`t=0.1`$: 0.95228.)

**Check your understanding 13.7** — Which of the two methods needs a feasible starting point?

<details><summary>Answer</summary>

The barrier method: $`\ln(1-x)`$ is undefined for $`x\ge1`$, so every iterate must be strictly feasible. The penalty method accepts any start and is only *asymptotically* feasible.
</details>

---

### Example 13.8 — Case study: a minimum-variance portfolio (convex QP)

An investor splits ₹1 crore among three funds. Returns and risks (illustrative data):

| Fund | Expected return $`\mu_i`$ | Volatility $`\sigma_i`$ | Correlation with index | with mid-cap | with gold |
|---|---|---|---|---|---|
| Index fund | 11 % | 16 % | 1 | 0.7 | 0.1 |
| Mid-cap fund | 15 % | 25 % | 0.7 | 1 | 0.05 |
| Gold fund | 7 % | 14 % | 0.1 | 0.05 | 1 |

The covariance matrix $`\Sigma_{ij}=\sigma_i\sigma_j\rho_{ij}`$ is

```math
\Sigma=\begin{pmatrix}0.02560&0.02800&0.00224\\0.02800&0.06250&0.00175\\0.00224&0.00175&0.01960\end{pmatrix}
```

**Model.** Choose weights $`w`$ to minimise the variance $`w^\top\Sigma w`$ subject to a target return $`r`$, full investment and no short selling:

```math
\begin{aligned}
\min\ & w^\top\Sigma w\\
\text{s.t. }& \mu^\top w\ge r\quad(g_0),\qquad\mathbf 1^\top w=1\quad(h),\qquad w_i\ge0\quad(g_i)
\end{aligned}
```

The objective is convex ($`\Sigma\succ0`$) and all constraints are linear, so **KKT is necessary and sufficient**.

**Step 1 — KKT system.** With multipliers $`\mu_0`$ (return), $`\mu_i`$ ($`w_i\ge0`$) and $`\lambda`$ (budget):

```math
2\Sigma w-\mu_0\,\mu_{\text{ret}}-\sum_i\mu_ie_i-\lambda\mathbf 1=0,\qquad\text{complementarity for }g_0,g_1,g_2,g_3
```

**Step 2 — Target $`r=11\,\%`$.** Enumerating all active sets: 16 active sets examined: 5 infeasible, 1 KKT point, 5 negative multiplier, 5 singular. The accepted set: **return constraint**. Then

```math
w^*=(0.3747, 0.3126, 0.3126),\qquad\text{return}=11.000\,\%,\qquad\sigma_p=13.80\,\%
```

The multiplier of the return constraint is $`\mu_0=0.57662`$ (first entry; the others are 0). The stationarity residual is 6.9e-18, and CVXPY returns 0.3747, 0.3126, 0.3126, SLSQP 0.3747, 0.3126, 0.3126 ✓.

**Step 3 — Meaning of $`\mu_0`$.** It is the marginal cost of return in *variance* units:

```math
\frac{dV^*}{dr}=\mu_0=0.5766\quad\text{(finite-difference check: }0.5766\text{)}
```

Since $`\sigma=\sqrt V`$, one extra percentage point of expected return costs about $`\mu_0/(2\sigma_p)=2.09`$ percentage points of volatility — a **price of return** the investor can weigh against his appetite for risk.

**Step 4 — A different target, $`r=8\,\%`$.** Now 16 active sets examined: 5 infeasible, 5 negative multiplier, 1 KKT point, 5 singular; accepted set: **$`w_2\ge0`$ (Mid-cap fund)**:

```math
w^*=(0.4263, 0.0000, 0.5737),\qquad\text{return}=8.705\,\%,\qquad\sigma_p=11.04\,\%
```

The return constraint is *slack* ($`8.70\%>8\%`$, so $`\mu_0=0`$): this is simply the global minimum-variance portfolio, which drops the mid-cap fund entirely ($`w_2=0`$ is active, multiplier 0.00148).

**Step 5 — Summary**

|  | Index fund | Mid-cap fund | Gold fund | Return | Volatility | Active set |
|---|---|---|---|---|---|---|
| Target return ≥ 11 % | 37.47% | 31.26% | 31.26% | 11.00 % | 13.80 % | return constraint |
| Target return ≥ 8 % | 42.63% | 0.00% | 57.37% | 8.71 % | 11.04 % | $`w_2\ge0`$ (Mid-cap fund) |

**Check your understanding 13.8** — An advisor asks for a 14 % target. What do you expect from the weights?

<details><summary>Answer</summary>

The return constraint is binding with a larger multiplier (steeper frontier), the mid-cap fund (highest return) takes most of the money and the low-return gold fund is squeezed to $`w_3=0`$ (a non-negativity constraint becomes active): the numerical frontier of Figure 13.9 gives $`w\approx(0.25,0.75,0)`$ at $`r=14\%`$.
</details>

---

## 6. Computational implementation

**SciPy, with exact-fraction tables from `code/nlp_tools.py`** — `code/ch13_examples.py`

```python
import numpy as np
from scipy.optimize import minimize
from nlp_tools import steepest_descent_quad, cg_quad, kkt_enumerate, newton, gradient_descent

# Example 13.2: exact steepest-descent table
rows = steepest_descent_quad([[2,0],[0,10]], [0,0], [5,1], 4)         # alpha = 1/6 every step, f ratio 4/9

# Example 13.4: conjugate gradients in exact arithmetic
rows, x = cg_quad([[2,-1,0],[-1,2,-1],[0,-1,4]], [0,2,0], [0,0,0])  # x = (4/5, 8/5, 2/5) after 3 steps

# Example 13.6: KKT by active-set enumeration
cases, best = kkt_enumerate([[2,0],[0,2]], [-6,-4], [[1,1],[0,1]], [4, 0.5])   # best: x=(3, 1/2), mu=(0, 3)

# Examples 13.5 and 13.8: general-purpose solvers (constraints as dicts)
res = minimize(lambda v: v[0]**2 + 2*v[1]**2 + 4*v[2]**2, [3,3,4],
               constraints=[{"type": "eq", "fun": lambda v: v.sum() - 10}])
print(res.x, res.fun)                                                    # [5.714 2.857 1.429] 57.143
```

**Convex problems in CVXPY** (disciplined convex programming — the solver proves convexity and returns the duals):

```python
import cvxpy as cp
w = cp.Variable(3)
prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma)), [w.sum() == 1, mu @ w >= 0.11, w >= 0])
prob.solve()
print(w.value, prob.constraints[1].dual_value)       # weights and the multiplier of the return constraint (0.5766)
```

**Verified output** (`python code/ch13_examples.py`):

```
13.2 SD: alpha 1/6 x1 (10/3, -2/3) f ratio 4/9
13.3 Newton step from (0,3): (2/3, -8/3) -> x1 = (2/3, 1/3)
13.4 CG: 3 steps, x* = (4/5, 8/5, 2/5)  alphas ['1/2', '1/2', '2/5']
13.5 Lagrange: lambda = 80/7, x* = (40/7, 20/7, 10/7), f* = 400/7
13.6 KKT: (3, 1/2) mu = (3)
13.7 penalty x(mu=100) = 0.49505  barrier x(t=0.1) = 0.95228
13.8 portfolio r=11%: w = [0.3747 0.3126 0.3126]  sigma = 0.138  mu_ret = 0.5766
```

**Which tool when?**

| Need | Tool |
|---|---|
| Small smooth problem, gradients available | `scipy.optimize.minimize` (BFGS, CG, L-BFGS-B; SLSQP and trust-constr for constraints) |
| Convex model, want guaranteed global optimum and duals | [CVXPY](https://www.cvxpy.org/) |
| Large-scale or deep learning | automatic differentiation ([JAX](https://jax.readthedocs.io/), PyTorch) with L-BFGS or Adam |
| General NLP / MINLP, industrial | [IPOPT](https://coin-or.github.io/Ipopt/) (interior point), [KNITRO](https://www.artelys.com/solvers/knitro/), [Pyomo](https://www.pyomo.org/), [JuMP](https://jump.dev/), GAMS, AMPL |

R *(template — not executed)*: `optim(par, fn, gr, method = "BFGS")`, `constrOptim()` for linear inequality constraints. See also [Tools and Frameworks](Tools-and-Frameworks).

---

## 7. Interpretation

* **A multiplier is a price.** $`\lambda_j=\partial f^*/\partial b_j`$: the value of relaxing constraint $`j`$ by one unit (Examples 13.5, 13.6, 13.8). Positive $`\mu_i`$ marks a *bottleneck*; $`\mu_i=0`$ a constraint that costs nothing. Unlike LP, the price changes continuously with $`b`$ (the curve $`f^*(b)`$ is smooth, not piecewise linear).
* **Convexity is the dividing line between "solved" and "hard".** For convex problems a KKT point is the answer; for non-convex ones it is a *candidate* that must be checked (Hessian on the tangent space) and, ideally, compared with other starting points.
* **Conditioning, not dimension, controls first-order methods.** Steepest descent's rate depends on $`\kappa`$ only (Figure 13.3); conjugate gradients turn $`\kappa`$ into $`\sqrt\kappa`$ (P13.10). Rescaling variables (pre-conditioning) is often worth more than a cleverer algorithm.
* **Quadratic convergence needs a regular solution.** In Example 13.3(b) a singular Hessian turned Newton's celebrated speed into a plain linear rate — but it still beat steepest descent by three orders of magnitude.
* **Penalty and barrier methods explain interior-point solvers.** The multiplier estimates $`-\mu h`$ and $`-t/g`$ converge to the KKT multipliers, so the same pricing information comes out of a modern solver for free.

## 8. Limitations

* **Local optima.** Gradient-based methods find *a* local optimum. Non-convex landscapes (neural nets, power flow, molecular geometry) need multi-start, global methods (branch-and-bound for MINLP, Chapter 7 ideas) or metaheuristics (Chapter 16).
* **Smoothness.** Everything here assumes differentiable $`f`$ and $`g_i`$. Kinks (absolute values, max) need subgradient methods or reformulation (Chapter 2's linearisation toolkit).
* **Constraint qualification.** KKT can fail at degenerate points (Theorem 7's example); solvers then report non-convergence or huge multipliers.
* **Finite precision.** CG loses conjugacy in floating point and may need more than $`n`$ steps; Newton with an inexact Hessian is only superlinear; ill-conditioned penalty problems lose digits.
* **Cost per iteration.** Newton needs $`O(n^3)`$ work; BFGS stores $`O(n^2)`$ numbers; for $`n\sim10^6`$ only CG/L-BFGS are practical.
* **Integer variables** make the problem a mixed-integer NLP — far harder than either integer programming or NLP alone.

---

## 9. Practice problems

> Each problem is followed immediately by its complete solution — try it first, then open **Show solution**.

### Level A — classroom

#### P13.1 — Classify the stationary points

Find and classify all stationary points of $`f(x,y)=x^3+y^3-3xy`$.

<details><summary><b>Show solution</b></summary>

**Step 1 — Gradient**

```math
\nabla f=\begin{pmatrix}3x^2-3y\\3y^2-3x\end{pmatrix}
```

**Step 2 — Solve $`\nabla f=0`$**

```math
\begin{aligned}
3x^2-3y=0&\ \Rightarrow\ y=x^2\\
3y^2-3x=0&\ \Rightarrow\ x^4-x=0\ \Rightarrow\ x(x^3-1)=0\ \Rightarrow\ x=0\ \text{or}\ x=1
\end{aligned}
```

Stationary points: $`(0,0)`$ and $`(1,1)`$ (the other roots of $`x^3=1`$ are complex).

**Step 3 — Hessian and classification**

```math
\nabla^2f=\begin{pmatrix}6x&-3\\-3&6y\end{pmatrix}
```

| Point | Hessian | Eigenvalues | Verdict | $`f`$ |
|---|---|---|---|---|
| $`(0,0)`$ | $`\begin{pmatrix}0&-3\\-3&0\end{pmatrix}`$ | -3, 3 | indefinite → saddle point | 0 |
| $`(1,1)`$ | $`\begin{pmatrix}6&-3\\-3&6\end{pmatrix}`$ | 3, 9 | positive definite → strict local minimum | -1 |

**Answer.** $`(1,1)`$ is a local minimum with $`f=-1`$; $`(0,0)`$ is a saddle point with $`f=0`$ (the Hessian $`\begin{pmatrix}0&-3\\-3&0\end{pmatrix}`$ has eigenvalues $`\pm3`$).

![P13.1](images/fig_p13_1.png)

</details>

#### P13.2 — Is the Hessian definite?

Classify each symmetric matrix as positive definite, indefinite or semidefinite using (i) leading principal minors and (ii) eigenvalues.

$`A=\begin{pmatrix}2&1&0\\1&2&1\\0&1&2\end{pmatrix},\quad B=\begin{pmatrix}1&2\\2&1\end{pmatrix},\quad C=\begin{pmatrix}1&2\\2&4\end{pmatrix}`$

<details><summary><b>Show solution</b></summary>

**Step 1 — Leading principal minors and eigenvalues**

|  | $`Q`$ | Leading principal minors | Eigenvalues | Verdict |
|---|---|---|---|---|
| A | $`\begin{pmatrix}2&1&0\\1&2&1\\0&1&2\end{pmatrix}`$ | 2, 3, 4 | 0.586, 2.000, 3.414 | positive definite → strict local minimum |
| B | $`\begin{pmatrix}1&2\\2&1\end{pmatrix}`$ | 1, -3 | -1.000, 3.000 | indefinite → saddle point |
| C | $`\begin{pmatrix}1&2\\2&4\end{pmatrix}`$ | 1, 0 | 0.000, 5.000 | positive semidefinite → inconclusive (convex locally) |

**Step 2 — Reading the table**

* $`A`$: minors $`2,3,4`$ are all positive → **positive definite** (Sylvester); eigenvalues $`2,\ 2\pm\sqrt2`$ are all positive ✓. A quadratic form with this Hessian is strictly convex.
* $`B`$: the second minor is $`1\cdot1-2\cdot2=-3<0`$ → **indefinite**; eigenvalues $`3`$ and $`-1`$. A saddle.
* $`C`$: second minor $`1\cdot4-2\cdot2=0`$, eigenvalues $`0`$ and $`5`$ → **positive semidefinite** (flat along $`(2,-1)`$). Convex, but not strictly: the minimum is not unique.

**Warning.** For semidefiniteness *all* principal minors (not only the leading ones) must be $`\ge0`$; the leading-minor test is conclusive only for *positive definiteness*.

</details>

#### P13.3 — Steepest descent on a non-diagonal quadratic

$`f(x)=x_1^2+x_1x_2+x_2^2-3x_1=\tfrac12x^\top Qx-b^\top x`$ with $`Q=\begin{pmatrix}2&1\\1&2\end{pmatrix}`$, $`b=(3,0)`$. Start at $`x_0=(0,0)`$. Do four iterations with exact line search, find $`x^*`$ and check the rate.

<details><summary><b>Show solution</b></summary>

**Step 1 — Minimiser.** $`Qx^*=b`$:

```math
\begin{aligned}
2x_1+x_2&=3\\
x_1+2x_2&=0\\
\Rightarrow x_2&=-\tfrac{x_1}2,\ \ \tfrac32x_1=3\ \Rightarrow\ x^*=(2,-1),\quad f^*=-\tfrac12b^\top x^*=-3
\end{aligned}
```

**Step 2 — Eigenvalues** of $`Q`$: $`1`$ and $`3`$, so $`\kappa=3`$ and the predicted factor is $`\big(\tfrac{3-1}{3+1}\big)^2=\tfrac14`$.

**Step 3 — Iterations** ($`g=Qx-b`$, $`\alpha=g^\top g/g^\top Qg`$)

| $`k`$ | $`x_k`$ | $`g_k=Qx_k-b`$ | $`\alpha_k`$ | $`f(x_k)`$ | $`\dfrac{f(x_k)-f^*}{f(x_{k-1})-f^*}`$ |
|---|---|---|---|---|---|
| 0 | (0, 0) | (-3, 0) | 1/2 | 0 | – |
| 1 | (3/2, 0) | (0, 3/2) | 1/2 | -9/4 | 1/4 |
| 2 | (3/2, -3/4) | (-3/4, 0) | 1/2 | -45/16 | 1/4 |
| 3 | (15/8, -3/4) | (0, 3/8) | 1/2 | -189/64 | 1/4 |
| 4 | (15/8, -15/16) | (-3/16, 0) | – | -765/256 | 1/4 |

**Step 4 — Check.** The last column is exactly $`\tfrac14`$ at every step — the bound of §4.4 is attained. The path turns by $`90^\circ`$ each time (Figure) and creeps toward $`(2,-1)`$ without ever reaching it.

![P13.3](images/fig_p13_3.png)

</details>

#### P13.4 — Newton's method

**(a)** Apply Newton to the quadratic $`f(x)=x_1^2+x_1x_2+x_2^2-3x_1`$ from $`x_0=(5,5)`$.
**(b)** Apply Newton to $`f(x)=x-\ln x`$ ($`x>0`$) from $`x_0=0.5`$ and show that the error satisfies $`e_{k+1}=e_k^2`$.

<details><summary><b>Show solution</b></summary>

**(a) Quadratic — one step.**

```math
\begin{aligned}
g(x_0)&=Qx_0-b=\begin{pmatrix}2\cdot5+5-3\\5+2\cdot5\end{pmatrix}=(12, 15)\\
H^{-1}&=$`\tfrac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}`$\\
d_0&=-H^{-1}g_0=-(3, 6)\\
x_1&=x_0+d_0=(2, -1)=x^*\ \checkmark
\end{aligned}
```

**(b) One variable.** $`f'(x)=1-\tfrac1x`$, $`f''(x)=\tfrac1{x^2}`$, minimiser $`x^*=1`$.

```math
\begin{aligned}
x_{k+1}&=x_k-\frac{1-1/x_k}{1/x_k^2}=x_k-x_k^2+x_k=2x_k-x_k^2\\
1-x_{k+1}&=1-2x_k+x_k^2=(1-x_k)^2\ \Longrightarrow\ e_{k+1}=e_k^2
\end{aligned}
```

| $`k`$ | $`x_k`$ | $`e_k=1-x_k`$ | $`e_k^2`$ |
|---|---|---|---|
| 0 | 0.5000000000 | 5.000e-01 | 2.500e-01 |
| 1 | 0.7500000000 | 2.500e-01 | 6.250e-02 |
| 2 | 0.9375000000 | 6.250e-02 | 3.906e-03 |
| 3 | 0.9960937500 | 3.906e-03 | 1.526e-05 |
| 4 | 0.9999847412 | 1.526e-05 | 2.328e-10 |

The error is **squared** each step (0.5 → 0.25 → 0.0625 → $`3.9\times10^{-3}`$ → $`1.5\times10^{-5}`$): the number of correct digits doubles. Convergence from any $`x_0\in(0,2)`$; from $`x_0\ge2`$ the iterate becomes negative — Newton needs a safeguard.

</details>

#### P13.5 — Conjugate gradients, $`n=2`$

Solve $`Qx=b`$ with $`Q=\begin{pmatrix}4&1\\1&3\end{pmatrix}`$, $`b=(1,2)`$ by CG from $`x_0=0`$ and compare with steepest descent.

<details><summary><b>Show solution</b></summary>

| $`k`$ | $`x_k`$ | $`r_k`$ | $`d_k`$ | $`\alpha_k`$ | $`x_{k+1}`$ | $`r_{k+1}`$ | $`\beta_k`$ |
|---|---|---|---|---|---|---|---|
| 0 | (0, 0) | (1, 2) | (1, 2) | 1/4 | (1/4, 1/2) | (-1/2, 1/4) | 1/16 |
| 1 | (1/4, 1/2) | (-1/2, 1/4) | (-7/16, 3/8) | 4/11 | (1/11, 7/11) | (0, 0) | 0 |

**Result.** After $`n=2`$ steps $`r_2=0`$ and $`x=(1/11, 7/11)`$. Check: $`4\cdot\tfrac1{11}+\tfrac7{11}=1`$ ✓, $`\tfrac1{11}+3\cdot\tfrac7{11}=2`$ ✓.

**Conjugacy:** $`d_0^\top Qd_1=0`$ ✓.

**Comparison.** Steepest descent needs 19 iterations to reach $`\lVert g\rVert\le10^{-10}\lVert b\rVert`$; CG needs 2.

![P13.5](images/fig_p13_5.png)

</details>

### Level B — examination

#### P13.6 — Lagrange multipliers and utility

A consumer maximises utility $`u(x,y)=xy`$ subject to a budget $`2x+3y=12`$ (prices ₹2 and ₹3, budget ₹12). Find the optimum, interpret $`\lambda`$ and check by changing the budget.

<details><summary><b>Show solution</b></summary>

**Step 1 — Lagrange conditions** ($`\nabla u=\lambda\nabla h`$)

```math
\begin{aligned}
y&=2\lambda\\
x&=3\lambda\\
2x+3y&=12
\end{aligned}
```

**Step 2 — Solve**

```math
6\lambda+6\lambda=12\ \Rightarrow\ \lambda=1,\qquad x=3,\ y=2,\qquad u^*=6
```

(x = 3, y = 2, λ = 1, xy = 6).

**Step 3 — Interpretation.** Each rupee of extra budget raises maximal utility by about $`\lambda=1`$ unit ("marginal utility of money"). For budget $`b`$ the optimum is $`u^*(b)=b^2/24`$; then $`du^*/db=b/12=1`$ at $`b=12`$ ✓. Test: $`b=12.1`$ gives $`u^*-6=`$ 0.10042 $`\approx0.1`$ ✓.

**Step 4 — Second-order check.** Maximisation: use $`L=u-\lambda(2x+3y-12)`$, $`\nabla^2L=\begin{pmatrix}0&1\\1&0\end{pmatrix}`$. On the tangent space $`d=(3,-2)t`$: $`d^\top\nabla^2Ld=2\cdot3\cdot(-2)t^2=-12t^2<0`$ → negative definite on $`T`$ → a **maximum** ✓.

**Step 5 — Same ratio rule.** At the optimum the ratio of marginal utilities equals the price ratio: $`\dfrac{u_x}{u_y}=\dfrac yx=\dfrac23=\dfrac{p_x}{p_y}`$.

![P13.6](images/fig_p13_6.png)

</details>

#### P13.7 — KKT with three inequality constraints

```math
\min(x_1+1)^2+(x_2-3)^2\quad\text{s.t.}\quad g_1:\ x_1+x_2\le\tfrac52,\quad g_2:\ -x_1\le0,\quad g_3:\ -x_2\le0
```

Find the optimum by KKT and verify that the multipliers are non-negative.

<details><summary><b>Show solution</b></summary>

**Step 1 — Gradients**

```math
\nabla f=\begin{pmatrix}2(x_1+1)\\2(x_2-3)\end{pmatrix},\quad\nabla g_1=\begin{pmatrix}1\\1\end{pmatrix},\quad\nabla g_2=\begin{pmatrix}-1\\0\end{pmatrix},\quad\nabla g_3=\begin{pmatrix}0\\-1\end{pmatrix}
```

**Step 2 — Enumerate active sets** (convex problem, so the first KKT point is the global optimum)

| Active set | $`x`$ | $`\mu`$ | Verdict |
|---|---|---|---|
| none | (-1, 3) | – | infeasible: violates g2 |
| $`g_1`$ | (-3/4, 13/4) | (-1/2) | infeasible: violates g2 |
| $`g_2`$ | (0, 3) | (2) | infeasible: violates g1 |
| $`g_3`$ | (-1, 0) | (-6) | infeasible: violates g2 |
| $`g_1`$ & $`g_2`$ | (0, 5/2) | (1, 3) | **KKT point** |
| $`g_1`$ & $`g_3`$ | (5/2, 0) | (-7, -13) | multiplier < 0 for g1, g3 |
| $`g_2`$ & $`g_3`$ | (0, 0) | (2, -6) | multiplier < 0 for g3 |
| $`g_1`$ & $`g_2`$ & $`g_3`$ | – | – | singular system (constraints dependent) |

**Step 3 — Verify the accepted point** $`x^*=(0, 5/2)=(0,\tfrac52)`$ ($`g_1,g_2`$ active):

```math
\begin{aligned}
\text{(1) }&\begin{pmatrix}2(0+1)\\2(\tfrac52-3)\end{pmatrix}+\mu_1\begin{pmatrix}1\\1\end{pmatrix}+\mu_2\begin{pmatrix}-1\\0\end{pmatrix}=\begin{pmatrix}2+\mu_1-\mu_2\\-1+\mu_1\end{pmatrix}=0\\
&\Rightarrow\ \mu_1=1,\ \ \mu_2=3\quad(\mu=(1, 3))\ \ge0\ \checkmark\\
\text{(2) }&g_3=-\tfrac52<0\ \text{(inactive, }\mu_3=0)\ \checkmark
\end{aligned}
```

**Answer:** $`x^*=(0,2.5)`$, $`f^*=1.25`$. Geometrically $`-\nabla f=(-2,1)=1\cdot(1,1)+3\cdot(-1,0)`$ lies inside the cone of the two active normals.

![P13.7](images/fig_p13_7.png)

</details>

### Level C — research

#### P13.8 — LP is a special case of KKT

(a) Show that for $`\max c^\top x`$ s.t. $`Ax\le b`$, $`x\ge0`$ the KKT conditions are primal feasibility, dual feasibility and complementary slackness (Chapter 4). (b) Verify on the furniture LP of Example 3.1.

<details><summary><b>Show solution (proof and check)</b></summary>

**(a) Proof, line by line.** Write the problem as the minimisation of $`f(x)=-c^\top x`$ with constraints $`g_i(x)=a_i^\top x-b_i\le0`$ and $`g_{m+j}(x)=-x_j\le0`$.

1. Multipliers $`y_i\ge0`$ for the rows and $`s_j\ge0`$ for $`x_j\ge0`$.
2. Stationarity: $`-c+\sum_iy_ia_i-\sum_js_je_j=0`$, i.e. $`A^\top y-c=s\ge0`$ → **dual feasibility** $`A^\top y\ge c`$, and $`s_j`$ is the *reduced cost* of variable $`j`$.
3. Complementary slackness for rows: $`y_i(b_i-a_i^\top x)=0`$.
4. Complementary slackness for bounds: $`s_jx_j=0`$, i.e. $`x_j(a_j^\top y-c_j)=0`$.
5. Together with primal feasibility these are exactly Theorem 3 of Chapter 4, so a point satisfying KKT is primal-dual optimal. Since LPs are convex, KKT is also *sufficient* (Theorem 8): **LP duality is the KKT theory of linear problems.** ∎

**(b) Numerical check** for $`\max50T+40C`$ s.t. $`2T+C\le100`$, $`T+C\le80`$, $`T\le40`$: optimum $`x^*=(20, 60)`$.

| Constraint | slack $`b_i-a_i^\top x^*`$ | multiplier $`y_i`$ (= $`\mu_i`$) | product (must be 0) |
|---|---|---|---|
| carpentry $`2T+C\le100`$ | 0 | 10 | 0 |
| finishing $`T+C\le80`$ | 0 | 30 | 0 |
| demand $`T\le40`$ | 20 | 0 | 0 |

Reduced costs $`c-A^\top y=(0, 0)`$: both variables are positive, so both reduced costs must be 0 ✓. The multipliers $`y=(10,30,0)`$ are the shadow prices of Example 3.1.

![P13.8](images/fig_p13_8.png)

</details>

#### P13.9 — Proofs: convexity, stationarity and KKT sufficiency

Prove that (a) for a convex differentiable $`f`$ every stationary point is a global minimum, and (b) for a convex NLP any KKT point is a global minimum.

<details><summary><b>Show solution (proofs, line by line)</b></summary>

**(a)** (Theorem 3.)

1. Convexity gives, for every $`y`$ and $`t\in(0,1]`$: $`f(x+t(y-x))\le(1-t)f(x)+tf(y)`$.
2. Rearrange: $`\dfrac{f(x+t(y-x))-f(x)}{t}\le f(y)-f(x)`$.
3. Let $`t\to0^+`$: the left side tends to $`\nabla f(x)^\top(y-x)`$, so $`f(y)\ge f(x)+\nabla f(x)^\top(y-x)`$.
4. If $`\nabla f(x^*)=0`$ then $`f(y)\ge f(x^*)`$ for all $`y`$. ∎

**(b)** Let $`x^*`$ satisfy the KKT conditions with multipliers $`\mu\ge0`$, $`\lambda`$; let $`x`$ be any feasible point. Define $`L(z)=f(z)+\sum_i\mu_ig_i(z)-\sum_j\lambda_jh_j(z)`$.

1. $`L`$ is convex in $`z`$: a sum of convex functions with non-negative weights $`\mu_i`$, plus affine terms.
2. KKT stationarity says $`\nabla L(x^*)=0`$, so by (a) $`x^*`$ minimises $`L`$: $`L(x^*)\le L(x)`$.
3. At $`x^*`$: complementary slackness gives $`\mu_ig_i(x^*)=0`$ and $`h_j(x^*)=0`$, so $`L(x^*)=f(x^*)`$.
4. At the feasible $`x`$: $`\mu_ig_i(x)\le0`$ (since $`\mu_i\ge0`$, $`g_i\le0`$) and $`h_j(x)=0`$, so $`L(x)\le f(x)`$.
5. Chain: $`f(x^*)=L(x^*)\le L(x)\le f(x)`$.
6. Hence $`f(x^*)\le f(x)`$ for every feasible $`x`$. ∎

**Remark.** The same chain with the *dual function* shows $`f(x^*)=q(\mu,\lambda)`$: **no duality gap** at a KKT point of a convex problem.

</details>

#### P13.10 — Experiment: how much do conditioning and the method matter?

Measure (i) iterations of steepest descent and CG on random $`n=100`$ quadratics with $`\kappa=10,10^2,10^3,10^4`$; (ii) four methods on the Rosenbrock function $`f=100(x_2-x_1^2)^2+(1-x_1)^2`$ from $`(-1.2,1)`$. Script: `code/ch13_experiment.py`.

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.**

* (i) $`Q=V\,\mathrm{diag}(\lambda)V^\top`$ with a random orthogonal $`V`$ and $`\lambda`$ log-spaced in $`[1,\kappa]`$; random $`b`$; seed 13; stop when $`\lVert Qx-b\rVert\le10^{-8}\lVert b\rVert`$.
* (ii) Gradient descent with Armijo backtracking (cap 300 000), damped Newton, and SciPy's nonlinear CG (Polak–Ribière) and BFGS, all with analytic gradients, stopping at $`\lVert\nabla f\rVert\le10^{-6}`$ (Newton $`10^{-8}`$).

**Results (i)**

| $`\kappa`$ | SD iterations | SD rate $`((\kappa-1)/(\kappa+1))^2`$ | CG iterations | CG bound (theory) | CG relative error |
|---|---|---|---|---|---|
| 10 | 81 | 0.6694 | 28 | 30 | 6.8e-09 |
| 100 | 784 | 0.9608 | 75 | 96 | 6.9e-09 |
| 1,000 | 7,610 | 0.9960 | 169 | 303 | 3.7e-09 |
| 10,000 | 81,572 | 0.9996 | 340 | 956 | 8.6e-09 |

**Results (ii)** (one machine; timings machine-dependent)

| Method | Iterations | $`\lVert x-x^*\rVert`$ | Time (s) |
|---|---|---|---|
| Gradient descent (Armijo) | 13,756 | 1.8e-06 | 0.404 |
| Newton (damped, Armijo) | 21 | 1.4e-10 | 0.001 |
| Nonlinear CG (Polak-Ribiere, SciPy) | 37 | 1.2e-10 | 0.004 |
| BFGS (SciPy) | 33 | 1.7e-09 | 0.002 |

**Conclusion.**

* Steepest descent iterations grow **proportionally to $`\kappa`$** (81 → 784 → 7 610 → 81 572 for $`\kappa`$ ×10 each); CG grows roughly like **$`\sqrt\kappa`$** (28 → 75 → 169 → 340) and always stays below the theoretical bound.
* On Rosenbrock's curved valley gradient descent needs over **10 000** iterations; Newton, CG and BFGS need **20–40**. Gradient-only quasi-Newton (BFGS) is as fast as Newton in iterations without ever forming a Hessian.
* **Take-away:** use CG/L-BFGS for large problems, BFGS for medium ones, Newton when exact Hessians are cheap, and pre-condition whenever $`\kappa`$ is large.
* **Caveat:** random quadratics with spread-out eigenvalues are the *hard* case for CG; clustered spectra converge much faster. Results for one test function (Rosenbrock) are not a benchmark — see Chapter 19.

![P13.10](images/fig_p13_10.png)

</details>

---

## 10. References

1. Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer. [[search catalogue]](https://openlibrary.org/search?q=Nocedal+Wright+Numerical+Optimization)
2. Luenberger, D. G., & Ye, Y. (2016). *Linear and Nonlinear Programming* (4th ed.). Springer. [[search catalogue]](https://openlibrary.org/search?q=Luenberger+Ye+Linear+and+Nonlinear+Programming)
3. Bazaraa, M. S., Sherali, H. D., & Shetty, C. M. (2006). *Nonlinear Programming: Theory and Algorithms* (3rd ed.). Wiley. [[search catalogue]](https://openlibrary.org/search?q=Bazaraa+Sherali+Shetty+Nonlinear+Programming+Theory+and+Algorithms)
4. Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization.* Cambridge University Press — free PDF: [web.stanford.edu/~boyd/cvxbook](https://web.stanford.edu/~boyd/cvxbook/) (Chapters 4–5: problems, duality, KKT).
5. Bertsekas, D. P. (2016). *Nonlinear Programming* (3rd ed.). Athena Scientific. [[search catalogue]](https://openlibrary.org/search?q=Bertsekas+Nonlinear+Programming)
6. Hestenes, M. R., & Stiefel, E. (1952). Methods of conjugate gradients for solving linear systems. *Journal of Research of the National Bureau of Standards, 49*(6), 409–436. [[DOI]](https://doi.org/10.6028/jres.049.044)
7. Fletcher, R., & Reeves, C. M. (1964). Function minimization by conjugate gradients. *The Computer Journal, 7*(2), 149–154. [[DOI]](https://doi.org/10.1093/comjnl/7.2.149)
8. Armijo, L. (1966). Minimization of functions having Lipschitz continuous first partial derivatives. *Pacific Journal of Mathematics, 16*(1), 1–3. [[DOI]](https://doi.org/10.2140/pjm.1966.16.1)
9. Wolfe, P. (1969). Convergence conditions for ascent methods. *SIAM Review, 11*(2), 226–235. [[DOI]](https://doi.org/10.1137/1011036)
10. Kuhn, H. W., & Tucker, A. W. (1951). Nonlinear programming. In *Proceedings of the Second Berkeley Symposium on Mathematical Statistics and Probability*, 481–492. [[search]](https://www.google.com/search?q=Kuhn+Tucker+1951+Nonlinear+programming+Berkeley+Symposium)
11. Karush, W. (1939). *Minima of functions of several variables with inequalities as side constraints.* M.Sc. thesis, University of Chicago. [[search]](https://www.google.com/search?q=Karush+1939+Minima+of+functions+of+several+variables+with+inequalities+as+side+constraints)
12. Markowitz, H. (1952). Portfolio selection. *The Journal of Finance, 7*(1), 77–91. [[DOI]](https://doi.org/10.2307/2975974)
13. Rosenbrock, H. H. (1960). An automatic method for finding the greatest or least value of a function. *The Computer Journal, 3*(3), 175–184. [[DOI]](https://doi.org/10.1093/comjnl/3.3.175)
14. Shewchuk, J. R. (1994). *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain.* Carnegie Mellon University technical report. [[search]](https://www.google.com/search?q=Shewchuk+An+Introduction+to+the+Conjugate+Gradient+Method+Without+the+Agonizing+Pain)
15. Hillier, F. S., & Lieberman, G. J. (2015). *Introduction to Operations Research* — nonlinear programming chapter. [[search catalogue]](https://openlibrary.org/search?q=Hillier+Lieberman+Introduction+to+Operations+Research)
16. Taha, H. A. (2013). *Operations Research: An Introduction* (9th ed.) — classical optimisation theory and algorithms. [[search catalogue]](https://openlibrary.org/search?q=Taha+Operations+Research+An+Introduction)
17. Wikipedia: [Gradient descent](https://en.wikipedia.org/wiki/Gradient_descent) · [Newton's method in optimization](https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization) · [Conjugate gradient method](https://en.wikipedia.org/wiki/Conjugate_gradient_method) · [BFGS algorithm](https://en.wikipedia.org/wiki/Broyden%E2%80%93Fletcher%E2%80%93Goldfarb%E2%80%93Shanno_algorithm) · [Lagrange multiplier](https://en.wikipedia.org/wiki/Lagrange_multiplier) · [Karush–Kuhn–Tucker conditions](https://en.wikipedia.org/wiki/Karush%E2%80%93Kuhn%E2%80%93Tucker_conditions) · [Rosenbrock function](https://en.wikipedia.org/wiki/Rosenbrock_function)
18. Documentation: [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) · [CVXPY](https://www.cvxpy.org/) · [IPOPT](https://coin-or.github.io/Ipopt/)

*Previous: [Chapter 12](Ch12-Decision-and-Game-Theory). Next: [Chapter 14 — Stochastic and Robust Optimisation](Ch14-Stochastic-and-Robust-Optimisation).*
