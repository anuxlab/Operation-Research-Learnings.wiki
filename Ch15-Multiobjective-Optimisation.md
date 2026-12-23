# Chapter 15 — Multiobjective Optimisation

> **Level:** Postgraduate → research  
> **Syllabus coverage:** Research extension — optimisation with several conflicting objectives (Pareto optimality, weighted-sum and ε-constraint methods, goal programming, compromise and lexicographic methods, a first look at evolutionary methods).  
> **Prerequisites:** [Chapter 3](Ch03-Linear-Programming) (LP), [Chapter 4](Ch04-Simplex-Duality-Sensitivity) (duality), [Chapter 13](Ch13-Nonlinear-Optimisation) (convexity, portfolio QP)  
> **Runnable code:** `code/mo_tools.py` (all solvers), `code/ch15_examples.py` · **Figures and tables:** `build/build_ch15.py`

**Contents** — [1 Introduction](#1-introduction) · [2 Real-world applications](#2-real-world-applications) · [3 Visual explanation](#3-visual-explanation) · [4 Mathematical formulation](#4-mathematical-formulation) · [5 Worked numerical examples](#5-worked-numerical-examples) · [6 Computational implementation](#6-computational-implementation) · [7 Interpretation](#7-interpretation) · [8 Limitations](#8-limitations) · [9 Practice problems](#9-practice-problems) · [10 References](#10-references)

---

## 1. Introduction

Every model so far had **one** objective. Real decisions rarely do: a plant wants high profit *and* low emissions, an investor wants high return *and* low risk, a hospital wants short waiting times *and* low staffing cost. When objectives conflict, there is usually **no plan that is best for all of them at once**; the question changes from "what is optimal?" to "which trade-offs are worth making, and who decides?".

This chapter gives the vocabulary (dominance, Pareto front, ideal and nadir points) and five ways of turning the vector problem into ordinary single-objective problems that Chapters 3–13 already know how to solve.

| Method | Idea | You must supply | Typical weakness |
|---|---|---|---|
| **Weighted sum** | maximise $`w_1f_1+w_2f_2`$ | weights | cannot reach points on non-convex parts of the front; weights are not comparable across units |
| **ε-constraint** | optimise one objective, bound the others | bounds $`\varepsilon_j`$ | many solves; a bad ε can be infeasible |
| **Goal programming** | get as close as possible to stated targets | targets and penalties/priorities | result depends on the targets; may return a dominated plan |
| **Compromise programming** | minimise a distance to the ideal point | norm $`p`$ and scaling | needs normalisation; a choice, not a discovery |
| **Lexicographic** | satisfy objectives in strict priority order | a ranking | lower priorities may be ignored completely |

The central message: **a multiobjective method does not "solve" the conflict — it either shows you the trade-off curve (Pareto front) or applies a stated preference to pick one point on it.** Make the preference explicit and defensible.

## 2. Real-world applications

* **Production planning:** profit versus labour hours, overtime or carbon emissions (Examples 15.1–15.2).
* **Finance:** expected return versus risk (variance, CVaR) — the Markowitz frontier (Example 15.6, Chapter 13).
* **Workforce scheduling:** cover demand, stay within budget, limit headcount — usually a goal-programming model (Example 15.4).
* **Supply-chain design:** cost, service level and CO₂ of a network (Chapter 6–10 models with several objectives).
* **Engineering design:** weight versus stiffness versus cost; solved with evolutionary methods such as NSGA-II ([Chapter 16](Ch16-Heuristics-Metaheuristics)).
* **Public policy and health:** cost versus coverage versus equity in facility location and vaccination logistics.

## 3. Visual explanation

### 3.1 Two spaces

A multiobjective problem lives in two spaces at once: **decision space** (the plans $`x`$) and **objective space** (the outcomes $`(f_1,f_2)`$). The feasible region is mapped by the objectives into a region of objective space; the part of its boundary facing the "better" direction is the **Pareto front**.

![Figure 15.1](images/fig15_spaces.png)

*Figure 15.1 — the workshop problem of Example 15.1. A linear map sends the quadrilateral O-B-C-D to the quadrilateral O′-B′-C′-D′. Only the two green edges are efficient; O is dominated by everything. The ideal point $`(90,120)`$ is not achievable.*

### 3.2 Dominance

Plan $`P`$ **dominates** plan $`Q`$ if $`P`$ is at least as good in every objective and strictly better in at least one. Dominated plans can be discarded without regret; the rest are the Pareto set.

![Figure 15.2](images/fig15_dominance.png)

*Figure 15.2 — eight plans, both objectives minimised. $`P_6`$ and $`P_7`$ are dominated (they lie in the red region of some other plan); the six green plans cannot be improved in one objective without worsening the other (Example 15.3).*

## 4. Mathematical formulation

### 4.1 The problem

```math
\min_{x\in X}\ F(x)=\bigl(f_1(x),\dots,f_k(x)\bigr)
```

Maximised objectives are handled by negation. In this chapter $`k=2`$ unless stated, and $`X`$ is a polyhedron $`\{x\ge0:Ax\le b\}`$ or a finite set.

### 4.2 Dominance and Pareto optimality

For minimisation, $`x`$ **dominates** $`y`$ ($`x\prec y`$) if $`f_j(x)\le f_j(y)`$ for all $`j`$ and $`f_j(x)<f_j(y)`$ for some $`j`$.

* $`x^*`$ is **Pareto optimal** (efficient) if no $`x\in X`$ dominates it.
* $`x^*`$ is **weakly Pareto optimal** if no $`x\in X`$ is strictly better in *all* objectives.
* The **Pareto front** is the image $`F(x^*)`$ of the efficient set.
* A Pareto point is **supported** if it minimises some strictly positive weighted sum, and **unsupported** otherwise (it lies in a "dent" of the front).

### 4.3 Ideal and nadir points

```math
f_j^{\text{ideal}}=\min_{x\in X}f_j(x),\qquad
f_j^{\text{nadir}}=\max_{x\in X_E}f_j(x)\quad(X_E=\text{efficient set})
```

The ideal point is usually unattainable; the nadir point gives the worst value of each objective *among efficient plans* and is used to normalise scales. **Pitfall:** the nadir estimated from a payoff table (value of $`f_j`$ at the optimum of each other objective) is only reliable for $`k=2`$ with unique optima; with ties or $`k\ge3`$ it can be badly wrong (Problem P15.6).

### 4.4 Weighted-sum method

```math
\min_{x\in X}\ \sum_{j}w_jf_j(x),\qquad w_j>0
```

**Theorem 1.** If $`w>0`$, every optimal solution of the weighted-sum problem is Pareto optimal (proof: Problem P15.7).

**Theorem 2 (converse).** If $`X`$ is convex and every $`f_j`$ is convex, every Pareto optimal point is optimal for some $`w\ge0`$, $`w\ne0`$. Without convexity the converse fails: the unsupported points of Example 15.3 and the whole front of Figure 15.5 are never found.

For an LP the optimum is always a vertex, so a weight sweep finds only **vertices**: points in the interior of an efficient edge appear only for the single weight at which the two end vertices tie.

### 4.5 ε-constraint method

```math
\min_{x\in X}\ f_k(x)\quad\text{s.t.}\quad f_j(x)\le\varepsilon_j\ \ (j\ne k)
```

**Theorem 3.** An optimal solution is weakly Pareto optimal; it is Pareto optimal if it is the unique optimum, or if all $`\varepsilon`$-constraints are binding (Problem P15.7). Varying $`\varepsilon`$ traces the front **including non-convex parts**. The multiplier $`\lambda_j`$ of the constraint $`f_j\le\varepsilon_j`$ is the **trade-off rate**: $`\lambda_j=-\partial f_k^*/\partial\varepsilon_j`$ (the shadow price of Chapter 4, now read as "price of a unit of the other objective").

### 4.6 Goal programming

Choose a target $`t_i`$ for each criterion $`g_i(x)`$ and write

```math
g_i(x)+d_i^--d_i^+=t_i,\qquad d_i^-,d_i^+\ge0
```

$`d_i^-`$ is the shortfall, $`d_i^+`$ the excess. Penalise only the **unwanted** deviation: $`d_i^-`$ for a "$`\ge`$" goal, $`d_i^+`$ for a "$`\le`$" goal, both for "$`=`$".

* **Weighted GP:** $`\min\sum_iw_i\,(\text{unwanted }d_i)`$ — one LP; weights also fix units.
* **Preemptive (lexicographic) GP:** goals are grouped in priority levels $`P_1\succ P_2\succ\cdots`$; minimise the deviations of $`P_1`$, freeze that value as a constraint, then minimise $`P_2`$, and so on.

A goal-programming solution is **not guaranteed Pareto optimal** with respect to the original objectives (once a goal is met, surplus is not rewarded); add a small reward for exceeding goals if that matters.

### 4.7 Compromise programming

With normalised shortfalls $`s_j(x)=\dfrac{f_j^{\text{ideal}}-f_j(x)}{f_j^{\text{ideal}}-f_j^{\text{nadir}}}\in[0,1]`$ (for maximised objectives):

```math
\min_{x\in X}\ L_p(x)=\Bigl(\sum_js_j(x)^p\Bigr)^{1/p},\quad p\in\{1,2,\infty\}
```

$`p=1`$ is a weighted sum (an LP, vertex solution); $`p=\infty`$ minimises the *largest* shortfall (the "balanced" plan, an LP with one extra variable $`t\ge s_j`$); $`p=2`$ is a QP.

### 4.8 Lexicographic optimisation

Optimise $`f_{(1)}`$, add the constraint $`f_{(1)}\ge f_{(1)}^*`$, optimise $`f_{(2)}`$, and so on. It is preemptive goal programming with zero targets for the unattainable ideal.

### 4.9 Evolutionary methods (preview)

Population-based methods such as **NSGA-II** keep a whole set of plans and need no scalarisation. Two ingredients:

1. **Non-dominated sorting:** front 1 = non-dominated plans, front 2 = non-dominated after removing front 1, and so on; lower rank is better.
2. **Crowding distance** within a front: for each objective sort the plans and add $`(f_j^{\text{next}}-f_j^{\text{prev}})/(f_j^{\max}-f_j^{\min})`$; boundary plans get $`\infty`$. Larger is better — it spreads the population along the front.

Both are computed by hand in Example 15.3; the full algorithm (selection, crossover, mutation) is in [Chapter 16](Ch16-Heuristics-Metaheuristics).

### 4.10 Choosing a method

| Situation | Suggested method |
|---|---|
| Convex problem, want the whole trade-off curve | weighted-sum sweep, or ε-constraint |
| Non-convex, integer or non-linear problem | **ε-constraint** (weights miss points) |
| Decision-maker has targets or budgets | goal programming |
| Need one balanced answer, no preferences yet | compromise programming ($`L_\infty`$ after normalisation) |
| Strict ranking of objectives | lexicographic |
| Black-box, many objectives | NSGA-II or similar |

### 4.11 Derivations

**(a) The trade-off rate is the multiplier of the ε-constraint.** Let $`\phi(\varepsilon)=\max\{f_1(x):x\in X,\ f_2(x)\ge\varepsilon\}`$. For an LP with the constraint $`f_2(x)\ge\varepsilon`$ written as $`-f_2(x)\le-\varepsilon`$, strong duality gives $`\phi(\varepsilon)=\min_{y\ge0}\{b^\top y-\varepsilon\,y_{\varepsilon}\}`$ over dual-feasible $`y`$, where $`y_\varepsilon`$ is the multiplier of that row. While the optimal basis (and so the optimal dual vertex $`y^*`$) does not change, $`\phi`$ is linear in $`\varepsilon`$ and

```math
\phi'(\varepsilon)=-y^*_{\varepsilon}\quad\Longrightarrow\quad \text{trade-off rate}=-\frac{d f_1^*}{d f_2}=y^*_\varepsilon .
```

At a kink of the front the dual vertex changes, so the rate jumps; the slope of the front is monotone (concave front for a maximisation LP), which is why the rate rises from 1/5 to 1 in Example 15.2. Example 15.7 carries out this derivation by hand.

**(b) Weighted-sum breakpoints in general.** Vertices $`v_a,v_b`$ with images $`(f_1^a,f_2^a),(f_1^b,f_2^b)`$ tie under weights $`w`$ when $`w_1f_1^a+w_2f_2^a=w_1f_1^b+w_2f_2^b`$, i.e.

```math
\frac{w_1}{w_2}=-\frac{f_2^a-f_2^b}{f_1^a-f_1^b}
```

— minus the slope of the edge in objective space. Between two breakpoints exactly one vertex wins; the breakpoints are the negative slopes of the front's edges (here $`5`$ and $`1`$, giving $`w_1=5/6`$ and $`1/2`$).

**(c) Hypervolume of the two test fronts.** With reference point $`(1,1)`$ and a front $`f_2=g(f_1)`$, the dominated area is $`\int_0^1(1-g(f_1))\,df_1`$. For $`g=1-\sqrt{f_1}`$: $`\int_0^1\sqrt t\,dt=\tfrac23`$; for $`g=1-f_1^2`$: $`\int_0^1t^2\,dt=\tfrac13`$. For $`N`$ points $`(t_i,g(t_i))`$ sorted by $`t`$ the staircase area is $`\sum_i(t_{i+1}-t_i)(1-g(t_i))`$ with $`t_{N+1}=1`$; two end points $`(0,1),(1,0)`$ give $`(1-0)(1-1)+0=0`$, which is why the weighted sum has hypervolume 0 on the non-convex front (Problem P15.8).

## 5. Worked numerical examples

> **The workshop problem (Examples 15.1, 15.2, 15.5).** A workshop makes $`x_1`$ tables and $`x_2`$ stools. Wood limits $`x_1+x_2\le40`$, machine hours limit $`2x_1+x_2\le60`$. Objective 1 is **profit** $`f_1=3x_1+x_2`$ (₹ '000); objective 2 is **employment** $`f_2=x_1+3x_2`$ (worker-days, stools are labour-intensive). Both are maximised.

### Example 15.1 — Efficient set, ideal and nadir points, weighted-sum sweep

**Step 1 — Vertices and their images.** Intersect the constraint lines:

| Vertex | $`x=(x_1,x_2)`$ | $`f_1=3x_1+x_2`$ | $`f_2=x_1+3x_2`$ | Status |
|---|---|---|---|---|
| O | (0, 0) | 0 | 0 | dominated by every other vertex |
| B | (30, 0) | 90 | 30 | efficient — best for $`f_1`$ |
| C | (20, 20) | 80 | 80 | efficient |
| D | (0, 40) | 40 | 120 | efficient — best for $`f_2`$ |

**Step 2 — Which vertices are efficient?** O is dominated by every other vertex. B, C, D are not dominated by any other vertex, and on each edge B–C and C–D profit and employment trade off (one rises only if the other falls). So the efficient set is the **path B → C → D** (green in Figure 15.1). A check with 50 000 random feasible points found none above the claimed front.

**Step 3 — Ideal and nadir.** Optimising each objective alone gives the payoff table: maximum profit at B gives $`(90,30)`$; maximum employment at D gives $`(40,120)`$. Ideal $`=(90,120)`$; nadir over the efficient set $`=(40,30)`$. The ideal point is not attainable: no plan has both 90 and 120.

**Step 4 — Weighted sum.** Maximise $`w_1f_1+w_2f_2`$ with $`w_2=1-w_1`$ and compare vertices:

```math
\begin{aligned}
B\ \text{vs}\ C:&\ 90w_1+30w_2\ge80w_1+80w_2\iff w_1\ge5w_2\iff w_1\ge\tfrac56\\
C\ \text{vs}\ D:&\ 80w_1+80w_2\ge40w_1+120w_2\iff w_1\ge w_2\iff w_1\ge\tfrac12
\end{aligned}
```

So B wins for $`w_1>5/6`$, C for $`\tfrac12<w_1<\tfrac56`$, D for $`w_1<\tfrac12`$ (Figure 15.3). Solver check:

| Weights $`(w_1,w_2)`$ | Weighted-sum optimum | Objectives $`(f_1,f_2)`$ |
|---|---|---|
| (0.95, 0.05) | (30, 0) | (90, 30) |
| (0.8, 0.20) | (20, 20) | (80, 80) |
| (0.6, 0.40) | (20, 20) | (80, 80) |
| (0.45, 0.55) | (0, 40) | (40, 120) |
| (0.2, 0.80) | (0, 40) | (40, 120) |

![Figure 15.3](images/fig15_weighted.png)

*Figure 15.3 — a line of slope $`-w_1/w_2`$ is slid outwards; the last point it touches is the answer. Only the three vertices ever win; the points in the middle of the edges (for example $`x=(24,12)`$) are efficient but are reached only at the single tie weights $`w_1=\tfrac12,\tfrac56`$.*

**Conclusion.** The weighted sum finds the three corner plans. Which one you get depends on the weights **and on the units** of $`f_1`$ and $`f_2`$ (Problem P15.9).

### Example 15.2 — ε-constraint: the whole front, and the price of a trade-off

Maximise profit subject to employment at least $`\varepsilon`$: add $`x_1+3x_2\ge\varepsilon`$.

**Step 1 — Sweep ε.**

| $`\varepsilon`$ (min employment) | Optimal plan $`x`$ | $`(f_1,f_2)`$ | Formula $`f_1(\varepsilon)`$ |
|---|---|---|---|
| 30 | (30, 0) | (90, 30) | 90 |
| 50 | (26, 8) | (86, 50) | 86 |
| 60 | (24, 12) | (84, 60) | 84 |
| 80 | (20, 20) | (80, 80) | 80 |
| 100 | (10, 30) | (60, 100) | 60 |
| 120 | (0, 40) | (40, 120) | 40 |

On the edge B–C ($`30\le\varepsilon\le80`$): $`f_1=90-\dfrac{\varepsilon-30}{5}`$; on C–D ($`80\le\varepsilon\le120`$): $`f_1=160-\varepsilon`$. All solutions of the table lie on these lines, including the interior points $`(26,8),(24,12),(10,30)`$ that no weighted sum can produce.

![Figure 15.4](images/fig15_eps.png)

*Figure 15.4 — each ε is a horizontal cut; the highest-profit feasible plan on or above the cut is a Pareto point.*

**Step 2 — The trade-off rate.** Differentiating the formulas gives $`-\dfrac{df_1}{d\varepsilon}=\dfrac15`$ on B–C and $`1`$ on C–D. In money terms: **one more worker-day costs ₹200 of profit while $`\varepsilon<80`$, but ₹1 000 once $`\varepsilon>80`$.** The kink at C is where employment becomes expensive. The same numbers are the dual values of the ε-constraint (checked with the LP solver).

**Step 3 — By hand (one ε).**

**Worked numerical, step by step — Ex 15.2: ε-constraint, by hand**

**Given.** max $`f_1=3x_1+x_2`$ s.t. $`x_1+x_2\leq40`$, $`2x_1+x_2\leq60`$, and $`f_2=x_1+3x_2\geq\varepsilon=60`$

**Step 1 —** guess which constraints bind

$`f_2=60`$ and machine $`2x_1+x_2=60`$ (profit pushes $`x_1`$ up)

**Step 2 —** solve the pair

$`2(x_1+3x_2=60)-(2x_1+x_2=60)\Rightarrow 5x_2=60`$,  $`x_2=12`$,  $`x_1=24`$

**Step 3 —** check the other constraint

wood: $`24+12=36\leq40`$ $`\checkmark`$

**Step 4 —** read off the objectives

$`f_1=3(24)+12=84`$,  $`f_2=24+3(12)=60`$

**Check.** trade-off rate $`=\frac{1}{5}`$: raising $`\varepsilon`$ by 1 costs ₹200 of profit $`\checkmark`$ (matches $`f_1=90-\frac{\varepsilon-30}{5}`$)

> **Result.** Pareto point $`(f_1,f_2)=(84,60)`$ at $`x=(24,12)`$

**Lexicographic variant.** Maximising $`f_1`$ first gives B $`=(90,30)`$ uniquely, so the second objective changes nothing; maximising $`f_2`$ first gives D $`=(40,120)`$. Lexicographic optimisation just returns the two ends of the front.

### Example 15.3 — A non-convex discrete set, unsupported points and NSGA-II sorting

Eight candidate plans, **both objectives minimised**:

| Plan | $`f_1`$ | $`f_2`$ | Dominated by | Pareto? | Found by a weighted sum? |
|---|---|---|---|---|---|
| $`P_1`$ | 1 | 10 | — | yes | yes |
| $`P_2`$ | 2 | 6 | — | yes | yes |
| $`P_3`$ | 4 | 5 | — | yes | **never** |
| $`P_4`$ | 5 | 3 | — | yes | yes |
| $`P_5`$ | 8 | 2 | — | yes | **never** |
| $`P_6`$ | 3 | 8 | $`P_2`$ | no | — |
| $`P_7`$ | 6 | 6 | $`P_2`$, $`P_3`$, $`P_4`$ | no | — |
| $`P_8`$ | 9 | 1 | — | yes | yes |

**Step 1 — Dominance.** $`P_6=(3,8)`$ is dominated by $`P_2=(2,6)`$; $`P_7=(6,6)`$ is dominated by $`P_2`$, $`P_3`$, $`P_4`$. The other six are Pareto optimal.

**Step 2 — Which Pareto points can a weighted sum reach?** Only plans on the **lower convex hull**. $`P_3=(4,5)`$ lies above the segment $`P_2P_4`$ (the segment has slope $`-1`$, so at $`f_1=4`$ it is at $`f_2=6-2=4<5`$) and $`P_5=(8,2)`$ lies above $`P_4P_8`$ (slope $`-\tfrac12`$, so at $`f_1=8`$ it is at $`3-1.5=1.5<2`$). No positive weight ever selects them (a sweep of 20 000 weight angles confirms). They are Pareto optimal and **unsupported**; an ε-constraint solve (minimise $`f_1`$ subject to $`f_2\le5`$) finds $`P_3`$ immediately.

![Figure 15.5](images/fig15_nonconvex.png)

*Figure 15.5 — left: on a non-convex front 21 weights find only the two end points while 21 ε-constraint runs find 21 distinct points (Problem P15.8); right: the unsupported Pareto points $`P_3`$ and $`P_5`$ of this example lie above the lower convex hull, so no weight can select them.*

**Step 3 — NSGA-II ranking.** Front 1 is the six non-dominated plans, front 2 is $`\{P_6,P_7\}`$. Crowding distances inside front 1 (sorted lists: by $`f_1`$: $`P_1,P_2,P_3,P_4,P_5,P_8`$, range 8; by $`f_2`$: $`P_8,P_5,P_4,P_3,P_2,P_1`$, range 9):

| Plan (front 1) | $`f_1`$ | $`f_2`$ | Crowding distance |
|---|---|---|---|
| $`P_1`$ | 1 | 10 | ∞ (boundary) |
| $`P_2`$ | 2 | 6 | 0.931 |
| $`P_3`$ | 4 | 5 | 0.708 |
| $`P_4`$ | 5 | 3 | 0.833 |
| $`P_5`$ | 8 | 2 | 0.722 |
| $`P_8`$ | 9 | 1 | ∞ (boundary) |

For $`P_2`$: $`\dfrac{4-1}{8}+\dfrac{10-5}{9}=0.375+0.556=0.931`$. A selection step keeps lower rank first and, within a rank, the larger crowding distance — so $`P_1`$ and $`P_8`$ (the ends) and then $`P_2`$ are preferred over the crowded $`P_3`$.

### Example 15.4 — Goal programming: staffing a call centre

A centre staffs a day with **full-time agents** $`x_1`$ (8 h, ₹900/day) and **part-time agents** $`x_2`$ (4 h, ₹400/day). At most 40 part-timers are available (hard limit). Management's goals, in decreasing urgency:

1. **Coverage:** at least 160 agent-hours: $`8x_1+4x_2\ge160`$;
2. **Budget:** at most ₹15 000 per day: $`900x_1+400x_2\le15\,000`$;
3. **Seats:** at most 28 agents: $`x_1+x_2\le28`$.

**Step 1 — Deviation form.**

```math
\begin{aligned}
8x_1+4x_2+d_1^--d_1^+&=160 &&\text{(penalise }d_1^-)\\
900x_1+400x_2+d_2^--d_2^+&=15000 &&\text{(penalise }d_2^+)\\
x_1+x_2+d_3^--d_3^+&=28 &&\text{(penalise }d_3^+)
\end{aligned}
```

**Step 2 — Preemptive solution.** Goal 1 can be met exactly. On the line $`8x_1+4x_2=160`$, $`x_1=20-x_2/2`$, so cost $`=18\,000-50x_2`$ and agents $`=20+x_2/2`$. Goal 2 pushes $`x_2`$ up to its hard limit 40: cost ₹16 000, over budget by 1 000 (even the cheapest way of getting 160 hours exceeds ₹15 000). With $`x=(0,40)`$ fixed, goal 3 is missed by $`40-28=12`$ agents.

**Worked numerical, step by step — Ex 15.4: Goal programming, by hand**

**Given.** goals $`8x_1+4x_2\geq160`$, $`900x_1+400x_2\leq15000`$, $`x_1+x_2\leq28`$;  hard: $`x_2\leq40`$

**Step 1 —** add deviation variables

$`8x_1+4x_2+d_1^--d_1^+=160`$,  $`900x_1+400x_2+d_2^--d_2^+=15000`$,  $`x_1+x_2+d_3^--d_3^+=28`$

**Step 2 —** keep only the unwanted ones

under-cover $`d_1^-`$, over-cost $`d_2^+`$, over-staff $`d_3^+`$

**Step 3 —** priority 1: min $`d_1^-`$

$`d_1^-=0`$ is possible (e.g. $`x=(20,0)`$) $`\Rightarrow`$ freeze it: hours $`=160`$ exactly

**Step 4 —** priority 2: min $`d_2^+`$

on the hours line cost $`=18000-50x_2`$ $`\Rightarrow`$ push $`x_2`$ to its limit 40: cost 16000, $`d_2^+=1000`$

**Step 5 —** priority 3: min $`d_3^+`$

nothing left to move: heads $`=0+40=40`$, $`d_3^+=12`$

> **Result.** $`x=(0,40)`$,  $`d_1^-=0`$,  $`d_2^+=1000`$,  $`d_3^+=12`$

**Step 3 — Weighted solution depends on the weights.** Along the hours line the penalty is $`0.01\,(\text{over-cost})+w_3\,(\text{over-staff})`$; its slope on $`16\le x_2\le40`$ is $`-0.5+w_3/2`$, so $`w_3<1`$ prefers 40 part-timers, $`w_3>1`$ prefers 16, and $`w_3=1`$ is a tie.

| Method | Plan $`(x_1,x_2)`$ | $`(d_1^-, d_2^-, d_3^-)`$ | $`(d_1^+, d_2^+, d_3^+)`$ |
|---|---|---|---|
| preemptive P1≻P2≻P3 | (0, 40) | (0, 0, 0) | (0, 1000, 12) |
| weighted, $`w=(10,\,0.01,\,0.5)`$ | (0, 40) | (0, 0, 0) | (0, 1000, 12) |
| weighted, $`w=(10,\,0.01,\,1)`$ (tie) | (0, 40) | (0, 0, 0) | (0, 1000, 12) |
| weighted, $`w=(10,\,0.01,\,2)`$ | (12, 16) | (0, 0, 0) | (0, 2200, 0) |

![Figure 15.6](images/fig15_gp.png)

*Figure 15.6 — goals as lines. The plans of the table lie where goal 1 holds exactly; the two plans differ in which goal is violated.*

**Conclusion.** The answer is a statement about **priorities**, not just numbers: strict priorities give $`(0,40)`$ (cheapest but 12 seats over), and a weight of $`w_3>1`$ on seats buys $`(12,16)`$ for ₹1 200 more.

### Example 15.5 — Compromise programming on the workshop problem

Use the ideal point $`(90,120)`$ and normalise with the efficient ranges $`90-40=50`$ and $`120-30=90`$.

**Step 1 — $`L_1`$.** Minimise $`\dfrac{90-f_1}{50}+\dfrac{120-f_2}{90}`$, i.e. maximise $`\dfrac{f_1}{50}+\dfrac{f_2}{90}`$: a weighted sum with $`w_1=\dfrac{1/50}{1/50+1/90}=0.643`$ which lies in $`(\tfrac12,\tfrac56)`$, so the vertex **C = (20, 20)** wins.

**Step 2 — $`L_\infty`$.** Equalise the two normalised shortfalls on the edge C–D, where $`f_1+f_2=160`$:

```math
\frac{90-f_1}{50}=\frac{120-(160-f_1)}{90}=\frac{f_1-40}{90}\ \Rightarrow\ 8100-90f_1=50f_1-2000\ \Rightarrow\ f_1=\frac{10100}{140}=72.14
```

**Step 3 — $`L_2`$.** On the edge C–D write $`f=(80-40\mu,\,80+40\mu)`$ and minimise $`\left(\dfrac{10+40\mu}{50}\right)^2+\left(\dfrac{40-40\mu}{90}\right)^2`$; setting the derivative to zero gives $`\mu=\dfrac{19\,000}{424\,000}=0.0448`$, i.e. $`x=(19.10,20.90)`$.

| Norm | Solution $`x`$ | $`(f_1,f_2)`$ | Distance |
|---|---|---|---|
| $`L_1`$ | (20.000, 20.000) | (80.00, 80.00) | 0.6444 |
| $`L_2`$ | (19.104, 20.896) | (78.21, 81.79) | 0.4856 |
| $`L_\infty`$ | (16.071, 23.929) | (72.14, 87.86) | 0.3571 |

![Figure 15.7](images/fig15_compromise.png)

*Figure 15.7 — the three norms give three different "compromises". All lie on the front; the preference lies in the choice of norm.*

### Example 15.6 — Case study: risk versus return of a three-fund portfolio

Use the Chapter 13 funds: expected returns 11 %, 15 %, 7 %; volatilities 16 %, 25 %, 14 %; correlations index–mid-cap 0.7, index–gold 0.1, mid-cap–gold 0.05; fully invested, no short sales. Objectives: **maximise return** $`\mu^\top x`$, **minimise risk** $`\sqrt{x^\top\Sigma x}`$.

**Method.** ε-constraint on return: for each target $`r`$, solve the convex QP $`\min x^\top\Sigma x`$ s.t. $`\mu^\top x\ge r`$, $`\mathbf 1^\top x=1`$, $`x\ge0`$ (KKT conditions of Chapter 13 apply, the front is convex so a weighted sum would also work).

| Return target | Weights (index, mid-cap, gold) | Risk $`\sigma`$ | Achieved return |
|---|---|---|---|
| none (global minimum risk) | (42.6, 0.0, 57.4) % | 11.04 % | 8.71 % |
| 9 % | (43.9, 3.1, 53.1) % | 11.12 % | 9.00 % |
| 11 % | (37.5, 31.3, 31.3) % | 13.80 % | 11.00 % |
| 13 % | (31.0, 59.5, 9.5) % | 18.82 % | 13.00 % |
| 15 % | (0.0, 100.0, 0.0) % | 25.00 % | 15.00 % |

![Figure 15.8](images/fig15_portfolio.png)

*Figure 15.8 — the efficient frontier. 20 000 random portfolios all lie on or inside it (cross-check of the QP results).*

**Interpretation.**

* Holding only the index fund gives 11 % return at 16 % risk; the efficient mix with the same return has risk **13.80 %**: the same return for less risk.
* The gold fund alone (7 %, 14 %) is dominated by the minimum-risk portfolio (return 8.71 %, risk 11.04 %): that portfolio has **higher return and lower risk**. Efficient portfolios exist only for return $`\ge`$ 8.71 %.
* Above 13 % each extra percentage point of return costs several points of risk (the front steepens towards the all-mid-cap end).

### Example 15.7 — The ε-constraint front of the workshop problem derived by hand

The two edges of the front are obtained without a solver by solving the binding constraints as functions of ε.

**Step 1 — Edge B–C ($`30\le\varepsilon\le80`$): binding rows are employment $`x_1+3x_2=\varepsilon`$ and machine $`2x_1+x_2=60`$.** From the second, $`x_2=60-2x_1`$. Substituting into the first: $`x_1+180-6x_1=\varepsilon`$, so

```math
x_1=\frac{180-\varepsilon}{5}=36-\frac\varepsilon5,\qquad x_2=60-2x_1=\frac{2\varepsilon}{5}-12 .
```

**Step 2 — Profit.** $`f_1=3x_1+x_2=108-\tfrac{3\varepsilon}5+\tfrac{2\varepsilon}5-12=96-\dfrac\varepsilon5`$ (equal to $`90-\tfrac{\varepsilon-30}5`$ of Example 15.2).

**Step 3 — Range of validity.** $`x_2\ge0\Rightarrow\varepsilon\ge30`$; wood: $`x_1+x_2=24+\tfrac\varepsilon5\le40\Rightarrow\varepsilon\le80`$.

**Step 4 — Edge C–D ($`80\le\varepsilon\le120`$): binding rows are wood $`x_1+x_2=40`$ and employment.** $`x_1+3(40-x_1)=\varepsilon\Rightarrow x_1=60-\tfrac\varepsilon2,\ x_2=\tfrac\varepsilon2-20`$, and $`f_1=3x_1+x_2=160-\varepsilon`$. Validity: $`x_1\ge0\Rightarrow\varepsilon\le120`$; machine $`2x_1+x_2=100-\tfrac\varepsilon2\le60\Rightarrow\varepsilon\ge80`$.

**Step 5 — Dual check of the trade-off rate (edge B–C).** Dual of $`\max\,3x_1+x_2`$ s.t. $`2x_1+x_2\le60`$ and $`-x_1-3x_2\le-\varepsilon`$:

```math
\min\ 60y_1-\varepsilon y_2\quad\text{s.t.}\quad 2y_1-y_2\ge3,\quad y_1-3y_2\ge1,\quad y\ge0 .
```

Both dual constraints are tight at the optimum (both primal variables are positive): $`y_1=1+3y_2`$ and $`2+6y_2-y_2=3\Rightarrow y_2=\tfrac15,\ y_1=\tfrac85`$. Dual value $`60\cdot\tfrac85-\tfrac\varepsilon5=96-\tfrac\varepsilon5`$ — equal to the primal value ✓ — and the multiplier of the employment row is $`y_2=\tfrac15`$: **one extra worker-day costs 1/5 profit unit (₹200)**.

**Step 6 — Dual check on edge C–D.** With wood ($`y_w`$) and employment ($`y_2`$): $`y_w-y_2=3`$, $`y_w-3y_2=1`$ give $`y_2=1,\ y_w=4`$; dual value $`40\cdot4-\varepsilon=160-\varepsilon`$ ✓, rate $`1`$ (₹1 000 per worker-day).

> **Result.** $`f_1^*(\varepsilon)=96-\varepsilon/5`$ on $`[30,80]`$ and $`160-\varepsilon`$ on $`[80,120]`$; the kink at $`\varepsilon=80`$ is the vertex C; the trade-off rates are the dual values $`1/5`$ and $`1`$.

### Example 15.8 — The efficient portfolio at 11 % return, solved exactly by KKT

Data of Chapter 13: $`\mu=(0.11,0.15,0.07)`$, covariance $`\Sigma`$ with entries $`\Sigma_{ij}=\sigma_i\sigma_j\rho_{ij}`$:

```math
\Sigma=\begin{pmatrix}0.0256&0.0280&0.00224\\0.0280&0.0625&0.00175\\0.00224&0.00175&0.0196\end{pmatrix}.
```

**Step 1 — Problem.** $`\min x^\top\Sigma x`$ s.t. $`\mathbf 1^\top x=1`$, $`\mu^\top x\ge0.11`$, $`x\ge0`$. Guess that the return constraint binds and $`x>0`$ (check afterwards).

**Step 2 — Lagrange conditions** for the equality version ($`\lambda_1`$ for the budget, $`\lambda_2`$ for the return):

```math
2\Sigma x-\lambda_1\mathbf 1-\lambda_2\mu=0,\qquad \mathbf 1^\top x=1,\qquad \mu^\top x=0.11 .
```

**Step 3 — Solve the $`5\times5`$ linear system** (exact fractions):

```math
x=\Big(\tfrac{157}{419},\ \tfrac{131}{419},\ \tfrac{131}{419}\Big)=(0.37470,\ 0.31265,\ 0.31265),\qquad \lambda_1=-0.02534,\quad\lambda_2=\tfrac{483211}{838000}=0.5766 .
```

**Step 4 — Check the guess.** All weights are positive ✓ (so $`x\ge0`$ is inactive) and $`\lambda_2>0`$ ✓ (the sign required for a "$`\ge`$" constraint: the return constraint really binds and is "worth" 0.58 units of variance per unit of return).

**Step 5 — Verify the constraints.** $`\tfrac{157+131+131}{419}=1`$ ✓; $`0.11\cdot\tfrac{157}{419}+0.15\cdot\tfrac{131}{419}+0.07\cdot\tfrac{131}{419}=\tfrac{17.27+19.65+9.17}{419}=\tfrac{46.09}{419}=0.11`$ ✓.

**Step 6 — Risk.** $`x^\top\Sigma x=\tfrac{49879}{2618750}=0.019047`$, so $`\sigma=\sqrt{0.019047}=13.80\,\%`$, exactly the value of the table in Example 15.6 (the index fund alone has 16 %).

> **Result.** Efficient portfolio at 11 %: $`(37.47\,\%,\ 31.27\,\%,\ 31.27\,\%)`$, $`\sigma=13.80\,\%`$; the multiplier $`\lambda_2=0.5766`$ is the slope of variance against required return: $`d(\sigma^2)/dr=\lambda_2`$, i.e. $`d\sigma/dr=\lambda_2/(2\sigma)=2.09`$ (about 2.1 percentage points of risk per additional percentage point of return at this point of the frontier).

## 6. Computational implementation

**Python (SciPy/HiGHS)** — `code/mo_tools.py`, `code/ch15_examples.py`

```python
import numpy as np
from mo_tools import (weighted_sum_lp, eps_constraint_lp, payoff_table, lexicographic_lp,
                      goal_programming, compromise_lp, pareto_filter, nondominated_sort, crowding_distance)

C = np.array([[3, 1], [1, 3.]]); A = np.array([[1, 1], [2, 1.]]); b = np.array([40, 60.])   # maximise both objectives
x, f = weighted_sum_lp(C, A, b, [0.8, 0.2])             # -> x=(20,20), f=(80,80)
x, f = eps_constraint_lp(C, A, b, 0, {1: 60})           # max f1 s.t. f2>=60 -> x=(24,12), f=(84,60)
print(payoff_table(C, A, b))                             # rows: optimum of f1, then of f2

# goal programming (call-centre example): goals as rows, targets, which deviation is unwanted
Ag = [[8, 4], [900, 400], [1, 1]]; tg = [160, 15000, 28]; sense = [">=", "<=", "<="]
x, dminus, dplus = goal_programming(Ag, tg, sense, [[0, 1]], [40], priorities=[[0], [1], [2]])   # preemptive
x, dminus, dplus = goal_programming(Ag, tg, sense, [[0, 1]], [40], weights=[10, .01, 2])          # weighted

P = [(1, 10), (2, 6), (4, 5), (5, 3), (8, 2), (3, 8), (6, 6), (9, 1)]
fronts = nondominated_sort(P)                            # NSGA-II ranking
```

The derivations and hand-worked numericals of Sections 4–5 (exact fractions, tables, identities) are checked by `code/derivation_checks.py`; all its assertions pass.

**Verified output** (`python code/ch15_examples.py`):

```
vertices (x1,x2): [[20.0, 20.0], [0.0, 40.0], [30.0, -0.0], [-0.0, -0.0]]
images (f1,f2): [[80.0, 80.0], [40.0, 120.0], [90.0, 30.0], [0.0, 0.0]]
payoff table rows=optimise f1,f2: [[90.0, 30.0], [40.0, 120.0]]  ideal = [90.0, 120.0]  nadir (efficient) = [np.float64(40.0), np.float64(30.0)]
random feasible points above the claimed front: 0 of 50000
weights (0.95,0.05) -> [30.0, 0.0] [90.0, 30.0]
weights (0.8,0.20) -> [20.0, 20.0] [80.0, 80.0]
weights (0.6,0.40) -> [20.0, 20.0] [80.0, 80.0]
weights (0.45,0.55) -> [0.0, 40.0] [40.0, 120.0]
weights (0.2,0.80) -> [0.0, 40.0] [40.0, 120.0]
weight breakpoints: (20,20) is optimal for w1 in (1/2, 5/6)
eps-constraint f2>=30 -> [30.0, 0.0] [90.0, 30.0]
eps-constraint f2>=50 -> [26.0, 8.0] [86.0, 50.0]
eps-constraint f2>=60 -> [24.0, 12.0] [84.0, 60.0]
eps-constraint f2>=80 -> [20.0, 20.0] [80.0, 80.0]
eps-constraint f2>=100 -> [10.0, 30.0] [60.0, 100.0]
eps-constraint f2>=120 -> [-0.0, 40.0] [40.0, 120.0]
trade-off rate at eps=60 (dual of f2>=eps): 0.2
trade-off rate at eps=100 (dual of f2>=eps): 1.0
lexicographic f1>>f2: [np.float64(90.0), np.float64(30.0)]   f2>>f1: [np.float64(40.0), np.float64(120.0)]
compromise L1 -> [20.0, 20.0] [80.0, 80.0]
compromise L2 -> [19.1038, 20.8962] [78.2075, 81.7925]
compromise Linf -> [16.0714, 23.9286] [72.1429, 87.8571]
Pareto indices (1-based): [1, 2, 3, 4, 5, 8]  supported: [1, 2, 4, 8]
fronts: [[1, 2, 3, 4, 5, 8], [6, 7]]
crowding F1: {1: 'inf', 2: 0.9306, 3: 0.7083, 4: 0.8333, 5: 0.7222, 8: 'inf'}
GP preemptive P1>P2>P3: x=[-0.0, 40.0] d-=[-0.0, 0.0, 0.0] d+=[0.0, 1000.0, 12.0]
GP weighted (10, 0.01, 0.5): x=[-0.0, 40.0] d-=[0.0, 0.0, 0.0] d+=[0.0, 1000.0, 12.0]
GP weighted (10, 0.01, 1) [tie]: x=[0.0, 40.0] d-=[0.0, 0.0, 0.0] d+=[0.0, 1000.0, 12.0]
GP weighted (10, 0.01, 2): x=[12.0, 16.0] d-=[0.0, 0.0, 0.0] d+=[0.0, 2200.0, 0.0]
min risk for return>=0.09: x=[0.439, 0.0305, 0.5305] sigma=11.1165%
min risk for return>=0.11: x=[0.3747, 0.3126, 0.3126] sigma=13.8010%
min risk for return>=0.13: x=[0.3104, 0.5948, 0.0948] sigma=18.8209%
min risk for return>=0.15: x=[0.0, 1.0, 0.0] sigma=25.0000%
  random-sampling check t=0.09: best sampled sigma=11.1166% <= optimum? True
  random-sampling check t=0.11: best sampled sigma=13.8022% <= optimum? True
  random-sampling check t=0.13: best sampled sigma=18.8216% <= optimum? True
```

**Other tools.** [pymoo](https://pymoo.org/) (NSGA-II/III and many other evolutionary algorithms with test problems), [Platypus](https://platypus.readthedocs.io/), [DEAP](https://deap.readthedocs.io/) and [Pyomo](https://www.pyomo.org/) for scalarised MILPs; commercial solvers (Gurobi, CPLEX) offer built-in multi-objective modes with lexicographic and blended objectives. These were not run in the build environment; the chapter's numbers come from SciPy only.

---

## 7. Interpretation

* **The front is the answer; a point on it is a decision.** Presenting the whole front (Figures 15.1, 15.8) lets decision-makers see where a small sacrifice buys a big gain — the "knee" — instead of arguing about weights in the abstract.
* **Trade-off rates are shadow prices of the second objective.** ₹200 versus ₹1 000 per worker-day (Example 15.2) is exactly the kind of number a manager can judge.
* **Weights are not importance in the everyday sense.** They convert units; doubling a weight and doubling the unit of the objective are the same thing (Problem P15.9).
* **Goals encode satisficing.** Once the target is reached, further improvement is worth nothing — which is realistic for budgets and service levels, and unrealistic for profit.
* **Method choice is itself a modelling choice** (Section 4.10): on a non-convex front the weighted sum silently omits good plans.

## 8. Limitations

* The Pareto set can be **very large** (continuous problems) or **very hard to compute** (integer problems: unsupported points need ε-constraint MILPs, one per point).
* With **three or more objectives** the front is a surface; visualisation, nadir estimation and coverage all become harder (the payoff-table nadir can be wrong, Problem P15.6).
* **Normalisation** (ideal/nadir ranges) changes the compromise and weighted-sum answers; the numbers above use efficient ranges, which depend on the nadir estimate.
* Goal programming may return a plan **dominated** in the original objectives; check it.
* Evolutionary methods give approximate fronts without optimality guarantees and with several tuning parameters ([Chapter 16](Ch16-Heuristics-Metaheuristics)).
* Preferences of real decision-makers are vague and change after seeing results; **interactive** methods (reference-point, NIMBUS) are the research answer and are not covered here.

---

## 9. Practice problems

> Each problem is followed immediately by its complete solution — try it first, then open **Show solution**.

### Level A — classroom

#### P15.1 — Dominance

Six plans, both objectives minimised: $`(3,7),(4,4),(6,2),(5,5),(2,9),(7,3)`$. Find the non-dominated ones.

<details><summary><b>Show solution</b></summary>

**Step 1 — Compare each plan with all others.**

* $`(5,5)`$ is dominated by $`(4,4)`$ (better in both).
* $`(7,3)`$ is dominated by $`(6,2)`$ (better in both).
* $`(3,7)`$: dominated only if some plan has $`f_1\le3`$ and $`f_2\le7`$: $`(2,9)`$ has $`f_2=9>7`$; none. Non-dominated.
* $`(4,4)`$, $`(6,2)`$, $`(2,9)`$: no plan is at least as good in both coordinates. Non-dominated.

**Answer:** (3,7), (4,4), (6,2), (2,9). **Check** by sorting on $`f_1`$: $`f_2`$ must strictly decrease along the front: $`(2,9),(3,7),(4,4),(6,2)`$ ✓.

</details>

#### P15.2 — Weighted sum on a small LP

Maximise $`f_1=2x_1+x_2`$ and $`f_2=x_1+2x_2`$ subject to $`x_1+x_2\le8`$, $`x_1\le6`$, $`x_2\le6`$, $`x\ge0`$. (a) List the vertices and their images, (b) find ideal and nadir points, (c) solve the weighted sum with $`w=(0.7,0.3)`$.

<details><summary><b>Show solution</b></summary>

**(a)** Vertices $`\to`$ $`(f_1,f_2)`$: (0, 6)→(6, 12); (0, 0)→(0, 0); (2, 6)→(10, 14); (6, 2)→(14, 10); (6, 0)→(12, 6).

**(b)** Efficient vertices are $`(2,6)\to(10,14)`$ and $`(6,2)\to(14,10)`$ (they lie on the edge $`x_1+x_2=8`$, where $`f_1+f_2=24`$). Payoff table: ideal (14, 14), nadir (10, 10).

**(c)** Value $`0.7f_1+0.3f_2`$ at $`(2,6)`$: $`7+4.2=11.2`$; at $`(6,2)`$: $`9.8+3=12.8`$; others are smaller. The optimum is $`x=`$ (6, 2) with (14, 10).

**Check:** with equal weights both efficient vertices tie ($`12`$ each), so the whole edge between them is optimal.

</details>

#### P15.3 — ε-constraint on the same LP

Maximise $`f_1`$ subject to $`f_2\ge12`$ in P15.2.

<details><summary><b>Show solution</b></summary>

**Step 1 — Identify the efficient edge.** On $`x_1+x_2=8`$ we have $`x_2=8-x_1`$, so $`f_1=2x_1+x_2=x_1+8`$ and $`f_2=x_1+2x_2=16-x_1`$.

**Step 2 — Impose $`f_2\ge12`$.** $`16-x_1\ge12\Rightarrow x_1\le4`$, and profit $`x_1+8`$ is largest at $`x_1=4`$, $`x_2=4`$.

**Answer:** $`x=`$ (4.00, 4.00), $`(f_1,f_2)=`$ (12.00, 12.00). This point is the midpoint of the efficient edge, **not a vertex**: no weighted sum other than the tie weight $`w=(\tfrac12,\tfrac12)`$ produces it.

**Check:** $`f_2=4+8=12`$ ✓ binding, $`x_1+x_2=8`$ ✓ binding.

</details>

### Level B — examination

#### P15.4 — Preemptive goal programming and the order of priorities

Goals: G1: $`2x_1+x_2\ge12`$, G2: $`x_1+3x_2\le9`$, G3: $`x_1+x_2\le5`$; hard limits $`x_1\le4`$, $`x_2\le6`$. Solve with priorities (a) G1 ≻ G2 ≻ G3, (b) G2 ≻ G1 ≻ G3, (c) G3 ≻ G2 ≻ G1.

<details><summary><b>Show solution</b></summary>

Penalised deviations: $`d_1^-`$ (G1), $`d_2^+`$ (G2), $`d_3^+`$ (G3).

**(a) G1 first.** $`d_1^-=0`$ is attainable (for example $`x=(4,4)`$), so require $`2x_1+x_2\ge12`$, i.e. $`x_2\ge12-2x_1`$. Then $`x_1+3x_2\ge x_1+36-6x_1=36-5x_1\ge16`$ for $`x_1\le4`$, minimum at $`x_1=4`$: $`d_2^+=16-9=7`$. Then heads $`=8`$, $`d_3^+=3`$. Result: x=(4.000, 4.000), d⁻=(0.000, 0.000, 0.000), d⁺=(0.000, 7.000, 3.000).

**(b) G2 first.** $`d_2^+=0`$ is attainable (the origin). Keep $`x_1+3x_2\le9`$ and minimise the shortfall of $`2x_1+x_2`$: take $`x_1=4`$, $`x_2=\tfrac53`$, so hours $`=9\tfrac23`$, $`d_1^-=\tfrac73`$; then $`d_3^+=\tfrac23`$. Result: x=(4.000, 1.667), d⁻=(2.333, 0.000, 0.000), d⁺=(0.000, 0.000, 0.667).

**(c) G3 first.** $`x_1+x_2\le5`$ is attainable; with it keep G2 and maximise $`2x_1+x_2`$: $`x=(4,1)`$, hours 9, $`d_1^-=3`$; $`d_2^+=0`$. Result: x=(4.000, 1.000), d⁻=(3.000, 2.000, 0.000), d⁺=(0.000, 0.000, 0.000).

**Conclusion:** the three priority orders give **three different plans** — in (a) G1 is perfect but G2 and G3 are violated; in (c) only G1 is violated. The ranking is the real decision.

</details>

#### P15.5 — Does normalisation change the compromise?

For the workshop problem compute the $`L_\infty`$ compromise point to the ideal $`(90,120)`$ **without** normalising, and compare with Example 15.5.

<details><summary><b>Show solution</b></summary>

**Step 1 — Equalise the plain shortfalls** on the edge C–D ($`f_1+f_2=160`$): $`90-f_1=120-f_2=120-(160-f_1)=f_1-40`$, so $`f_1=65`$, $`f_2=95`$, $`x=`$ (12.50, 27.50), giving the point (65.00, 95.00) (both shortfalls equal 25).

**Step 2 — Compare.** With normalisation (ranges 50 and 90) the compromise was $`(72.14,87.86)`$. The un-normalised point treats one profit unit and one worker-day as equally important, although the profit range (50) is much smaller than the employment range (90); it therefore sacrifices more profit.

**Conclusion:** both points are Pareto optimal; the **normalisation is a preference**, and must be stated.

</details>

#### P15.6 — Lexicographic optimisation and the nadir pitfall

Maximise $`f_1=x_1+x_2`$ and $`f_2=x_1`$ subject to $`x_1+x_2\le6`$, $`x_1\le4`$, $`x\ge0`$. (a) Solve lexicographically with $`f_1`$ first. (b) A payoff table takes the optimum of $`f_1`$ returned by a solver, $`x=(0,6)`$. What nadir does it suggest for $`f_2`$? Is it right?

<details><summary><b>Show solution</b></summary>

**(a)** Vertices $`\to`$ $`(f_1,f_2)`$: (0, 6)→(6, 0); (0, 0)→(0, 0); (4, 2)→(6, 4); (4, 0)→(4, 4). The maximum of $`f_1`$ is 6 on the whole edge $`x_1+x_2=6`$ ($`0\le x_1\le4`$) — alternative optima. Fixing $`f_1\ge6`$ and maximising $`f_2`$ gives $`x_1=4`$: $`x=`$ (4.00, 2.00) with (6.00, 4.00).

**(b)** The solver may return $`(0,6)`$ with payoff row (6.00, 0.00), so the payoff-table nadir for $`f_2`$ would be $`0`$.

**But** $`(4,2)\to(6,4)`$ **dominates** every other point: the efficient set is the single point $`(6,4)`$, so the true nadir equals the ideal: $`f_2^{\text{nadir}}=4`$. The payoff-table estimate 0 is wrong because $`(0,6)`$ is only **weakly** Pareto optimal.

**Lesson:** break ties lexicographically before reading a payoff table; otherwise the nadir (and any normalisation based on it) is unreliable.

</details>

### Level C — research

#### P15.7 — Prove the weighted-sum and ε-constraint theorems

(a) If $`w>0`$ and $`x^*`$ minimises $`\sum w_jf_j`$ over $`X`$, then $`x^*`$ is Pareto optimal. (b) If $`x^*`$ solves $`\min f_k`$ s.t. $`f_j\le\varepsilon_j`$ ($`j\ne k`$), $`x\in X`$, then $`x^*`$ is weakly Pareto optimal; if the solution is unique it is Pareto optimal.

<details><summary><b>Show solution (proof, line by line)</b></summary>

**(a)** Suppose $`x^*`$ is not Pareto optimal. Then some $`x\in X`$ has $`f_j(x)\le f_j(x^*)`$ for all $`j`$ and $`f_i(x)<f_i(x^*)`$ for some $`i`$. Because every $`w_j>0`$,

```math
\sum_jw_jf_j(x)<\sum_jw_jf_j(x^*)
```

(each term is $`\le`$, and the $`i`$-th is strictly $`<`$ with $`w_i>0`$). This contradicts the optimality of $`x^*`$. $`\blacksquare`$ (If some $`w_j=0`$ the strict inequality is lost: the result is only weak Pareto optimality.)

**(b), weak part.** Suppose $`x^*`$ is not weakly Pareto optimal: some $`x\in X`$ has $`f_j(x)<f_j(x^*)`$ for **all** $`j`$. Then $`f_j(x)<f_j(x^*)\le\varepsilon_j`$ for $`j\ne k`$, so $`x`$ is feasible for the ε-problem, and $`f_k(x)<f_k(x^*)`$ contradicts optimality. $`\blacksquare`$

**(b), unique part.** Suppose $`x\ne x^*`$ dominates $`x^*`$: $`f_j(x)\le f_j(x^*)\le\varepsilon_j`$ for $`j\ne k`$ and $`f_k(x)\le f_k(x^*)`$. Then $`x`$ is feasible and at least as good, so it is also optimal; uniqueness forces $`x=x^*`$, a contradiction. $`\blacksquare`$

**Why the weak part is sharp:** in P15.6 the point $`(0,6)`$ is optimal for "$`\max f_1`$ s.t. $`f_2\ge0`$" but is dominated by $`(4,2)`$ — optimal yet only weakly Pareto.

**Remark.** The converse of (a) needs convexity (Theorem 2); the converse of (b) holds without convexity: *every* Pareto point solves an ε-problem with $`\varepsilon_j=f_j(x^*)`$ — which is why the ε-constraint method reaches unsupported points.

</details>

#### P15.8 — Experiment: coverage of weighted-sum versus ε-constraint

Compare the two methods on a convex front $`f_2=1-\sqrt{f_1}`$ and a non-convex front $`f_2=1-f_1^2`$, $`f_1\in[0,1]`$, both minimised, using $`N=11,21,51`$ runs each. Measure the number of distinct points found and the **hypervolume** (area dominated by the points, reference point $`(1,1)`$; exact values $`\tfrac23`$ and $`\tfrac13`$).

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** Weighted sum: for each $`w`$ in a uniform grid of $`N`$ values on $`[0,1]`$ minimise $`wf_1+(1-w)f_2`$ over a 100 001-point grid in $`x`$. ε-constraint: for each $`\varepsilon`$ in a uniform grid of $`N`$ values minimise $`f_2`$ s.t. $`f_1\le\varepsilon`$. Hypervolume of a point set: sort by $`f_1`$, sum the rectangles $`(f_1^{\text{next}}-f_1)(1-f_2)`$. Deterministic (no randomness) — `build/build_ch15.py`.

**Measured results.**

| Front | Runs $`N`$ | distinct pts (WS) | distinct pts (ε) | HV (WS) | HV (ε) | HV true | WS / true | ε / true |
|---|---|---|---|---|---|---|---|---|
| convex | 11 | 8 | 11 | 0.5491 | 0.6105 | 0.6667 | 82.4 % | 91.6 % |
| convex | 21 | 15 | 21 | 0.6042 | 0.6394 | 0.6667 | 90.6 % | 95.9 % |
| convex | 51 | 35 | 51 | 0.6397 | 0.6561 | 0.6667 | 96.0 % | 98.4 % |
| non-convex | 11 | 2 | 11 | 0.0000 | 0.2850 | 0.3333 | 0.0 % | 85.5 % |
| non-convex | 21 | 2 | 21 | 0.0000 | 0.3088 | 0.3333 | 0.0 % | 92.6 % |
| non-convex | 51 | 2 | 51 | 0.0000 | 0.3234 | 0.3333 | 0.0 % | 97.0 % |

![Figure 15.9](images/fig15_coverage.png)

**Analysis.**

* **Non-convex front:** $`wx+(1-w)(1-x^2)`$ is concave in $`x`$, so its minimum is at an endpoint for every $`w`$: only 2 distinct points and hypervolume 0, however many weights are used. The ε-constraint method returns exactly $`N`$ distinct, evenly spread points.
* **Convex front:** the weighted sum finds only 8, 15, 35 points for 11, 21, 51 weights — uniform weights do **not** give uniform points (every weight $`w<\tfrac13`$ lands on the same endpoint, since $`\sqrt{x^*}=\tfrac{1-w}{2w}\ge1`$ there), so it covers the front less well than ε-constraint at equal effort.
* ε-constraint is better at every $`N`$, but needs a bounded range for $`f_1`$ and one solve per point; cost is the same as for the weighted sum.

**Conclusion.** Use ε-constraint (or an adaptive weight scheme) when convexity is unknown; the weighted sum is a convex-case tool. Limitation: two analytic test fronts, one dimension of decision variable.

</details>

#### P15.9 — Experiment: the weighted sum depends on units, the others do not

Rescale the second objective of the workshop problem to $`f_2=s(x_1+3x_2)`$ for $`s\in\{0.01,0.1,0.5,2,10,100\}`$ (for example measuring employment in different units). Record the equal-weight weighted-sum plan, the normalised $`L_\infty`$ compromise, and the ε-constraint plan with $`\varepsilon=60s`$.

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** For each $`s`$ rebuild $`C`$, recompute ideal and nadir from the payoff table, and solve the three problems (deterministic, `build/build_ch15.py`).

**Measured results.**

| Scale $`s`$ ($`f_2=s(x_1+3x_2)`$) | Equal-weight WS plan | Normalised $`L_\infty`$ plan | ε-constraint with $`\varepsilon=60s`$ |
|---|---|---|---|
| 0.01 | (30, 0) | (16.07, 23.93) | (24, 12) |
| 0.1 | (30, 0) | (16.07, 23.93) | (24, 12) |
| 0.5 | (20, 20) | (16.07, 23.93) | (24, 12) |
| 2 | (0, 40) | (16.07, 23.93) | (24, 12) |
| 10 | (0, 40) | (16.07, 23.93) | (24, 12) |
| 100 | (0, 40) | (16.07, 23.93) | (24, 12) |

**Analysis.**

* The equal-weight plan **jumps** between vertices B, C and D as $`s`$ grows: with $`s=0.5`$ it picks $`C=(20,20)`$; with $`s\ge2`$ it picks $`D=(0,40)`$. Nothing about the problem changed except a unit.
* The normalised $`L_\infty`$ compromise and the ε-constraint plan are **invariant**: normalisation divides the scale out, and $`\varepsilon`$ is stated in the same units as the objective.

**Conclusion.** Weights are only meaningful relative to the objective scales; normalise (ideal–nadir ranges) before choosing weights, or prefer ε-constraint when the decision-maker can state bounds. Limitation: the normalised version still depends on the nadir estimate (P15.6).

</details>

---

## 10. References

1. Ehrgott, M. (2005). *Multicriteria Optimization* (2nd ed.). Springer. [[search catalogue]](https://openlibrary.org/search?q=Ehrgott+Multicriteria+Optimization)
2. Miettinen, K. (1999). *Nonlinear Multiobjective Optimization.* Kluwer. [[search catalogue]](https://openlibrary.org/search?q=Miettinen+Nonlinear+Multiobjective+Optimization)
3. Steuer, R. E. (1986). *Multiple Criteria Optimization: Theory, Computation and Application.* Wiley. [[search catalogue]](https://openlibrary.org/search?q=Steuer+Multiple+Criteria+Optimization)
4. Haimes, Y. Y., Lasdon, L. S., & Wismer, D. A. (1971). On a bicriterion formulation of the problems of integrated system identification and system optimization. *IEEE Transactions on Systems, Man, and Cybernetics, SMC-1*(3), 296–297. [[search]](https://www.google.com/search?q=Haimes+Lasdon+Wismer+1971+bicriterion+formulation)
5. Charnes, A., & Cooper, W. W. (1961). *Management Models and Industrial Applications of Linear Programming.* Wiley. [[search catalogue]](https://openlibrary.org/search?q=Charnes+Cooper+Management+Models+Industrial+Applications+Linear+Programming)
6. Zeleny, M. (1973). Compromise programming. In *Multiple Criteria Decision Making*, University of South Carolina Press, 262–301. [[search]](https://www.google.com/search?q=Zeleny+1973+Compromise+programming)
7. Markowitz, H. (1952). Portfolio selection. *The Journal of Finance, 7*(1), 77–91. [[DOI]](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x)
8. Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation, 6*(2), 182–197. [[DOI]](https://doi.org/10.1109/4235.996017)
9. Zitzler, E., & Thiele, L. (1999). Multiobjective evolutionary algorithms: a comparative case study and the strength Pareto approach. *IEEE Transactions on Evolutionary Computation, 3*(4), 257–271. [[DOI]](https://doi.org/10.1109/4235.797969)
10. Hillier, F. S., & Lieberman, G. J. (2015). *Introduction to Operations Research* — goal programming section. [[search catalogue]](https://openlibrary.org/search?q=Hillier+Lieberman+Introduction+to+Operations+Research)
11. Wikipedia: [Multi-objective optimization](https://en.wikipedia.org/wiki/Multi-objective_optimization) · [Pareto efficiency](https://en.wikipedia.org/wiki/Pareto_efficiency) · [Goal programming](https://en.wikipedia.org/wiki/Goal_programming) · [Modern portfolio theory](https://en.wikipedia.org/wiki/Modern_portfolio_theory)
12. Documentation: [`scipy.optimize.linprog`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html) · [pymoo](https://pymoo.org/) · [Pyomo](https://www.pyomo.org/)

*Previous: [Chapter 14](Ch14-Stochastic-and-Robust-Optimisation). Next: [Chapter 16 — Heuristics and Metaheuristics](Ch16-Heuristics-Metaheuristics).*
