# Chapter 16 — Heuristics and Metaheuristics

> **Level:** Postgraduate → research  
> **Syllabus coverage:** Research extension — approximate methods for problems that are too large for exact algorithms (greedy and local search, simulated annealing, tabu search, variable neighbourhood search, genetic algorithms, ant colony optimisation) and how to test them fairly.  
> **Prerequisites:** [Chapter 7](Ch07-Integer-Programming) (TSP, knapsack, branch and bound), [Chapter 8](Ch08-Dynamic-Programming) (knapsack DP), [Chapter 15](Ch15-Multiobjective-Optimisation) (NSGA-II ranking)  
> **Runnable code:** `code/meta_tools.py` (all algorithms and exact references), `code/ch16_examples.py`, `code/ch16_experiment.py` (cached experiments in `code/ch16_results/`) · **Figures and tables:** `build/build_ch16.py`

**Contents** — [1 Introduction](#1-introduction) · [2 Real-world applications](#2-real-world-applications) · [3 Visual explanation](#3-visual-explanation) · [4 Mathematical formulation](#4-mathematical-formulation) · [5 Worked numerical examples](#5-worked-numerical-examples) · [6 Computational implementation](#6-computational-implementation) · [7 Interpretation](#7-interpretation) · [8 Limitations](#8-limitations) · [9 Practice problems](#9-practice-problems) · [10 References](#10-references)

---

## 1. Introduction

Chapter 7 showed that integer programs and the travelling salesman problem (TSP) are NP-hard: exact methods (branch and bound, cutting planes, dynamic programming) can need exponential time. A routing problem with a few hundred stops, a timetable, a cutting pattern or a plant layout is often solved **approximately**: a **heuristic** is a rule that gives a good solution fast with no guarantee; a **metaheuristic** is a general strategy (annealing, tabu lists, populations) for steering heuristics away from poor local optima.

| Method | Core idea | Memory | Parameters to tune |
|---|---|---|---|
| **Greedy / constructive** | build a solution one best-looking step at a time | none | none |
| **Local search** (2-opt, swap) | move to a better neighbour until none exists | current solution | neighbourhood, first/best improvement |
| **Simulated annealing (SA)** | accept worse moves with probability $`e^{-\Delta/T}`$, cool $`T`$ | current + best | $`T_0`$, $`T_f`$, schedule |
| **Tabu search** | always move to the best allowed neighbour, forbid undoing recent moves | recent-move list | tenure, candidate list |
| **Variable neighbourhood search (VNS)** | shake, re-optimise, change neighbourhood on failure | current + best | shaking strength |
| **Genetic algorithm (GA)** | evolve a population by selection, crossover, mutation | population | size, $`p_c`$, $`p_m`$, operators |
| **Ant colony (ACO)** | probabilistic construction guided by pheromone | pheromone matrix | $`\alpha,\beta,\rho`$, ants |

The central message: **a metaheuristic is evidence, not proof.** Its value must be demonstrated by experiment — many seeds, equal budgets, an exact or best-known reference, and a statistical test (Section 4.9). The chapter does both: it explains the algorithms and then measures them.

## 2. Real-world applications

* **Vehicle routing and delivery:** TSP/VRP with time windows — 2-opt, tabu search and SA are the workhorses inside commercial routing software.
* **Timetabling and rostering:** exam, nurse and crew scheduling — SA and tabu search with penalty functions for violated rules.
* **Facility and layout design:** assignment-type problems where the number of layouts is factorial.
* **Chip design and wiring:** SA was invented for placement (Kirkpatrick et al., 1983).
* **Engineering design:** GAs and multiobjective evolutionary algorithms when evaluations come from a simulator ([Chapter 15](Ch15-Multiobjective-Optimisation), [17](Ch17-Simulation)).
* **Warm starts for exact solvers:** a good heuristic tour or knapsack gives branch and bound a strong incumbent (Chapter 7).

## 3. Visual explanation

### 3.1 Why local search is not enough

A descent method stops at the first local minimum it meets. Annealing, tabu search and populations are three ways of getting out of it.

![Figure 16.1](images/fig16_landscape.png)

*Figure 16.1 — hill climbing from $`x=1`$ stops in the nearest valley; a single annealing run, which accepts uphill moves at high temperature, finds the global minimum (it remembers the best point — the current point can later drift into another valley).*

### 3.2 A neighbourhood move: 2-opt

![Figure 16.2](images/fig16_2opt.png)

*Figure 16.2 — the six-city tour of Chapter 7 (Example 7.6). Deleting edges 2–4 and 3–1 and reconnecting 2–3, 4–1 shortens the tour from 67 to 59.*

### 3.3 Cooling and acceptance

![Figure 16.3](images/fig16_cooling.png)

*Figure 16.3 — left: three ways to lower the temperature; right: at high $`T`$ even large uphill steps are often accepted, at low $`T`$ almost none are.*

## 4. Mathematical formulation

### 4.1 The setting

Minimise $`f(x)`$ over a finite (huge) set $`X`$. A **neighbourhood** $`N(x)\subset X`$ lists the solutions reachable by one small change. A solution is a **local optimum** with respect to $`N`$ if $`f(x)\le f(y)`$ for all $`y\in N(x)`$. Every algorithm below is a rule for walking through $`X`$ using $`N`$ and $`f`$.

* **TSP:** $`x`$ is a tour; **2-opt** neighbourhood = reverse a segment, $`|N|=\binom n2-n`$; the change in length is computed in $`O(1)`$:

```math
\Delta=d(a,c)+d(b,e)-d(a,b)-d(c,e)\quad(\text{delete edges }a\!-\!b,\ c\!-\!e;\ \text{add }a\!-\!c,\ b\!-\!e)
```

* **0–1 knapsack:** $`x\in\{0,1\}^n`$; neighbourhood = flip one item (or swap one in, one out); infeasible neighbours are rejected or repaired.

### 4.2 Greedy and local search

**Nearest neighbour** (TSP): from the current city go to the nearest unvisited city. **Ratio greedy** (knapsack): take items in decreasing $`v_i/w_i`$ while they fit. **Local search:** repeat "apply any improving move" (*first improvement*) or "apply the best improving move" (*best improvement*) until none exists. It terminates (Problem P16.7) but only at a local optimum. **Multi-start** local search restarts from random solutions.

### 4.3 Simulated annealing

From the current solution $`x`$ draw a random neighbour $`y`$, $`\Delta=f(y)-f(x)`$; **accept** $`y`$ if $`\Delta\le0`$, otherwise with probability

```math
p=e^{-\Delta/T}\qquad(\text{Metropolis rule})
```

and lower $`T`$ slowly. Common schedules between $`T_0`$ and $`T_f`$ over $`K`$ iterations: **geometric** $`T_k=T_0(T_f/T_0)^{k/(K-1)}`$, **linear** $`T_k=T_0+(T_f-T_0)\tfrac{k}{K-1}`$, and a **logarithmic-type** schedule that cools slowly at first. Practical rule: choose $`T_0`$ so that a typical uphill move is accepted with probability $`\approx0.8`$ ($`T_0=-\bar\Delta/\ln0.8`$) and $`T_f`$ so that the smallest uphill step is accepted with probability $`\approx0.01`$. SA converges in probability to a global optimum under logarithmic cooling (outline in P16.8), which is far too slow to use; practical schedules give no guarantee.

### 4.4 Tabu search

Move at every iteration to the **best neighbour that is not tabu**, even if it is worse than the current solution; then declare the moves (or edges) just undone **tabu** for a number of iterations (the **tenure**) so the search cannot cycle straight back. An **aspiration criterion** overrides tabu status when a move produces a new best solution. For large neighbourhoods a **candidate list** (a random sample) replaces the full scan.

### 4.5 Variable neighbourhood search

Basic VNS: (1) **shake** the incumbent with $`k`$ random moves, (2) run local search from the shaken solution, (3) if the result is better, accept it and reset $`k=1`$; otherwise $`k\leftarrow k+1`$ (cycling back to 1 after $`k_{\max}`$). The idea is that a local optimum for one neighbourhood is not a local optimum for another.

### 4.6 Genetic algorithm

A **population** of solutions evolves: **selection** (tournament of size $`s`$: pick $`s`$ at random, keep the best), **crossover** with probability $`p_c`$, **mutation** with probability $`p_m`$, and **elitism** (copy the best few unchanged). For permutations (TSP) **order crossover (OX)** copies a segment from parent 1 and fills the remaining positions in the order the cities appear in parent 2; mutation swaps two positions. For bit strings (knapsack) use one-point crossover and bit flips, followed by **repair** of infeasible children.

### 4.7 Ant colony optimisation (short description)

Each artificial ant builds a tour city by city, choosing the next city $`j`$ from $`i`$ with probability proportional to $`\tau_{ij}^{\alpha}\,(1/d_{ij})^{\beta}`$ ($`\tau`$ = pheromone). After all ants finish, pheromone evaporates, $`\tau\leftarrow(1-\rho)\tau`$, and is added on edges used by tours, in proportion to $`1/L`$ for tour length $`L`$: short tours reinforce their own edges. ACO is a constructive population method; in this chapter it is run only as a short demonstration (Section 6) and is not part of the statistical study.

### 4.8 Evolutionary multiobjective algorithms

NSGA-II (Chapter 15) is the genetic algorithm above with the selection rule "lower non-dominated rank first, larger crowding distance second", so the whole Pareto front is evolved at once.

### 4.9 Benchmarking methodology

Because the algorithms are random, a single run proves nothing. A defensible comparison fixes:

1. **Instances** — at least one exactly solvable (exact reference) and some larger ones, with generators and seeds recorded.
2. **Budget** — equal numbers of objective evaluations (here 20 000) or equal wall-clock time, stated.
3. **Repetitions** — 30 or more seeds per method and instance, seeds recorded.
4. **Quality measure** — the **gap** $`100\,(L-L_{\text{ref}})/L_{\text{ref}}`$ to an exact optimum, to a **lower bound** (then the gap is a guaranteed upper bound on the true gap) or to the **best known** value (then say so).
5. **Statistics** — report mean, median, best, worst, standard deviation; compare methods with a **rank-based test**: Mann–Whitney $`U`$ for independent runs on one instance; **Wilcoxon signed-rank** for paired results across several instances; correct for multiple comparisons ([Chapter 19](Ch19-Computational-Experiments)).
6. **Performance profiles** (Dolan–Moré): for each instance and method compute the ratio $`r_{ps}=L_{ps}/\min_sL_{ps}`$; the profile $`\rho_s(\tau)`$ is the fraction of instances with $`r_{ps}\le\tau`$. A curve that is higher is better, and its start is the fraction of "wins".
7. **Parameter tuning on separate instances**, never on the test instance.

### 4.10 Derivations

**(a) The 2-opt move.** Deleting edges $`(a,b)`$ and $`(c,e)`$ of a tour $`\dots a\,b\dots c\,e\dots`$ splits it into two paths; reversing the path $`b\dots c`$ and reconnecting gives $`\dots a\,c\dots b\,e\dots`$. Only four edge lengths change (the interior of the reversed path keeps all its edges, with distances symmetric), so

```math
\Delta=\big(d_{ac}+d_{be}\big)-\big(d_{ab}+d_{ce}\big),
```

an $`O(1)`$ computation per move instead of $`O(n)`$ for recomputing the tour.

**(b) The Held–Karp recurrence.** Fix city 1 as the start. Let $`C(S,j)`$ be the length of the shortest path that starts at city 1, visits every city of $`S\subseteq\{2,\dots,n\}`$ exactly once and ends at $`j\in S`$. The last edge enters $`j`$ from some $`i\in S\setminus\{j\}`$, and the part before it must itself be a shortest path over $`S\setminus\{j\}`$ ending in $`i`$ (otherwise replace it by a shorter one — **principle of optimality**). Hence

```math
C(\{j\},j)=d_{1j},\qquad C(S,j)=\min_{i\in S\setminus\{j\}}\big[C(S\setminus\{j\},i)+d_{ij}\big],\qquad
L^*=\min_{j}\big[C(\{2..n\},j)+d_{j1}\big].
```

There are $`(n-1)2^{n-2}`$ states, each needing $`O(n)`$ work: **time $`O(n^22^n)`$, memory $`O(n2^n)`$**. For $`n=16`$ this is $`\approx10^7`$ operations (0.96 s here); each extra city multiplies the time by about 2.3.

**(c) The 1-tree lower bound.** A **1-tree** is a spanning tree on cities $`2,\dots,n`$ plus the two cheapest edges at city 1. Every tour is a spanning tree on $`2..n`$ (delete city 1: a path) plus two edges at city 1, so it is a 1-tree and the cheapest 1-tree is no longer than the optimal tour. With node penalties $`\pi_i`$ the modified lengths are $`d_{ij}+\pi_i+\pi_j`$; every tour visits each city twice, so a tour's modified length is $`L+2\sum_i\pi_i`$ regardless of the tour, whereas the cheapest 1-tree may change. Therefore for **every** $`\pi`$

```math
L^*\ \ge\ w(\pi)=\min_{\text{1-trees }T}\Big(\sum_{(i,j)\in T}(d_{ij}+\pi_i+\pi_j)\Big)-2\sum_i\pi_i ,
```

and the **Held–Karp bound** is $`\max_\pi w(\pi)`$ (a concave function, maximised by subgradient steps $`\pi_i\leftarrow\pi_i+t\,(\deg_T(i)-2)`$: raise the penalty of cities with too many tree edges, lower it for leaves). This is the bound used for the 40-city instance (498.8, 1.9 % below the optimum 508.5).

**(d) Why the Metropolis rule samples the Boltzmann distribution.** With symmetric proposals and acceptance probability $`\min\{1,e^{-\Delta/T}\}`$ the transition probabilities satisfy $`P_{xy}\,e^{-f(x)/T}=P_{yx}\,e^{-f(y)/T}`$: if $`f(y)\le f(x)`$ the left side is $`q\,e^{-f(x)/T}`$ and the right side is $`q\,e^{-f(y)/T}\,e^{-(f(x)-f(y))/T}=q\,e^{-f(x)/T}`$; the other case is symmetric. This **detailed balance** makes $`\pi_T(x)\propto e^{-f(x)/T}`$ stationary (full argument in Problem P16.8).

## 5. Worked numerical examples

> **Instances used throughout.** **S6** — the six-city TSP of Chapter 7 (Example 7.6; optimum 59). **B15** — 15 random cities (`random_instance(15, 1)`), exact optimum by Held–Karp dynamic programming: **329.91**. **C40** — 40 random cities (`random_instance(40, 2)`): exact optimisation is out of reach, so there are two references: the **Held–Karp 1-tree lower bound 498.8** (subgradient ascent; no tour can be shorter) and the **best known tour 508.5** (best of all runs in this chapter), which is at most 2.0 % above the optimum. (**Chapter 19 later solves C40 exactly by integer programming: the optimum is 508.52, so the best known tour is optimal and every gap in this chapter is a true gap to the optimum.**)

### Example 16.1 — Nearest neighbour and 2-opt on the six-city TSP

**Step 1 — Nearest neighbour** from city 1 (distances of Chapter 7): 1 → 6 (4) → 2 (1) → 4 (14) → 5 (21) → 3 (7) → 1 (20); length **67**.

**Step 2 — One 2-opt move.** Of the 9 admissible moves exactly one improves: delete edges 2–4 (14) and 3–1 (20), add 2–3 (16) and 4–1 (10): $`\Delta=26-34=-8`$ → tour 1-6-2-3-5-4, length **59** (Figure 16.2). The second pass finds no improving move: **local optimum**, 18 move evaluations in total.

**Step 3 — Exact check.** Held–Karp dynamic programming and brute force over all 60 tours both give 59, so the local optimum here **is** the global optimum.

**Step 4 — A census of local optima.** Starting 2-opt from all 60 tours: every one ends at 59 (at most 6 improving moves); this tiny instance has a single local optimum. Larger instances are different (same code, random starts):

* **B15:** 5 distinct local optima, 60.9 % of starts reach the optimum, mean gap 2.25 %, worst 16.41 %;
* **C40:** 273 distinct local optima among 300 starts, 0.3 % reach the best known, mean gap 6.39 %, worst 16.10 %.

**Conclusion.** For $`n=6`$ the landscape is benign; for $`n=40`$ local search alone almost never finds the best tour, which is exactly why metaheuristics exist.

### Example 16.2 — Simulated annealing: one step by hand, then a full run

**Step 1 — One iteration.** Current tour 1-6-2-3-5-4 (length 59), $`T=5`$.

**Worked numerical, step by step — Ex 16.2: One annealing step, by hand**

**Given.** current tour 1-6-2-3-5-4 (length 59), temperature $`T=5`$

**Step 1 —** propose a random 2-opt move

remove edges 1–6 (4) and 5–4 (21), add 1–5 (18) and 6–4 (13)

**Step 2 —** change in length

$`\Delta=(18+13)-(4+21)=+6`$  (uphill: new tour 1-5-3-2-6-4 has length 65)

**Step 3 —** acceptance probability

$`p=e^{-\Delta/T}=e^{-6/5}=0.301`$

**Step 4 —** draw a random number

$`u=0.25<p=0.301`$ $`\Rightarrow`$ ACCEPT the worse tour (if $`u=0.60`$: reject)

**Check.** cooling: $`T\leftarrow0.9\,T=4.5`$; best-so-far stays 59 $`\checkmark`$

> **Result.** new current tour 1-5-3-2-6-4, length 65 (best stays 59)

**Step 2 — Acceptance probabilities** for two uphill steps at three temperatures:

| Temperature $`T`$ | $`p`$ for $`\Delta=+3`$ | $`p`$ for $`\Delta=+10`$ |
|---|---|---|
| 5 | 0.549 | 0.1353 |
| 2 | 0.223 | 0.0067 |
| 0.5 | 0.002 | 0.0000 |

At $`T=5`$ a rise of 10 is accepted 14 % of the time; at $`T=0.5`$ almost never: the search is *exploratory when hot and greedy when cold*. With $`T_0=10`$ and geometric factor $`\alpha=0.9`$ the temperature falls below 1 after 22 iterations.

**Step 3 — A full run.** SA (2-opt neighbourhood, geometric cooling from $`T_0=0.1\bar d`$ to $`T_f=0.02\bar d`$ over 20 000 iterations, $`\bar d`$ = mean inter-city distance) on **B15** returned the exact optimum 329.91 in all 30 seeded runs (Example 16.6 table); on **C40** its mean gap to the best known tour is 1.12 % (Example 16.6).

### Example 16.3 — Tabu search and VNS: how they move

**Tabu search.** On S6 from the nearest-neighbour tour, with the full neighbourhood and tenure 2, the first iteration finds the 2-opt move of Example 16.1 (Δ = −8, length 59). From the optimum *every* neighbour is worse, so tabu search takes the least bad one (Problem P16.4 tabulates four iterations: lengths 67 → 59 → 60 → 63 → 67), refusing to undo the edges it just removed, and keeps the best tour (59) in memory. Plain local search would have stopped at iteration 1.

**VNS.** From a local optimum, VNS applies $`k=1`$ random 2-opt moves, re-optimises, and accepts the result only if it is shorter; after a failure it shakes harder ($`k=2,3,4`$).

**Run on C40** (20 000 evaluations, 30 seeds; tabu: 100 sampled moves per iteration, tenure 5, nearest-neighbour start; VNS: $`k_{\max}=4`$). The median best-so-far curves (Figure 16.4) show the typical pattern: trajectory methods drop fast, annealing takes longer to start paying off but ends lowest.

![Figure 16.4](images/fig16_converge.png)

*Figure 16.4 — median best tour length against evaluations. The multistart curve lies under the VNS curve. The dotted line is the lower bound, the dashed line the best known tour.*

### Example 16.4 — Genetic algorithm: order crossover by hand, then a run

**Worked numerical, step by step — Ex 16.4: Order crossover, by hand**

**Given.** Parents $`p_1=(1\,2\,3\,4\,5\,6\,7\,8)`$,  $`p_2=(3\,7\,5\,1\,6\,8\,2\,4)`$, cut positions 3 to 5

**Step 1 —** copy the segment of $`p_1`$

child $`=(\_\ \_\ 3\ 4\ 5\ \_\ \_\ \_)`$

**Step 2 —** list $`p_2`$ starting after the segment

$`8\ 2\ 4\ 3\ 7\ 5\ 1\ 6`$

**Step 3 —** delete cities already in the child

$`8\ 2\ 7\ 1\ 6`$

**Step 4 —** fill from position 6 onwards, wrapping round

positions 6, 7, 8, 1, 2 get $`8,\,2,\,7,\,1,\,6`$

**Check.** every city appears exactly once $`\checkmark`$

> **Result.** child $`=(1\ 6\ 3\ 4\ 5\ 8\ 2\ 7)`$

**GA run** (population 40, tournament size 3, $`p_c=0.9`$, swap mutation $`p_m=0.4`$, two elites, 20 000 evaluations, 30 seeds). On **B15** the GA found the exact optimum in 24 of 30 runs (mean gap 2.06 %, worst 21.5 %); on **C40** it is far behind (mean gap 19.4 %, Example 16.6). A plain GA with OX and swap mutation is a weak TSP method at this budget because it has no local search; **memetic** algorithms (GA + 2-opt on each child) are the standard fix and are a good extension exercise.

### Example 16.5 — 0–1 knapsack: greedy, SA and GA against dynamic programming

Instances: **K1** — Chapter 7 (values 28, 35, 20, 29, 39; weights 4, 12, 6, 3, 14; capacity 18). **K2** — Chapter 8 (weight, value): (3,4), (4,4), (2,3), (5,8), (3,5), capacity 9. **K3** — 60 items, weights uniform 5–50, values $`w+10\pm3`$ (strongly correlated, a hard type), capacity 40 % of total weight; exact optimum by DP. SA and GA each use 5 000 evaluations and 30 seeds.

| Instance | $`n`$ | capacity | exact (DP) | greedy | SA mean | SA optimal | GA mean | GA optimal |
|---|---|---|---|---|---|---|---|---|
| K1 (Ch. 7, n=5) | 5 | 18 | 77 | 77 | 77.0 | 30/30 | 77.0 | 30/30 |
| K2 (Ch. 8, n=5) | 5 | 9 | 13 | 13 | 13.0 | 30/30 | 13.0 | 30/30 |
| K3 (n=60, correlated) | 60 | 712 | 1081 | 1053 | 1029.1 | 0/30 | 1078.8 | 5/30 |

**Reading the table.**

* On the two textbook instances every method is optimal — they are too small to discriminate.
* On **K3** ratio-greedy is 2.6 % below the optimum, **SA is worse than greedy at this budget** (it improves with more iterations — 1057.0 at 50 000 evaluations, mean of 6 seeds, see the verified output — but is slower than the GA), and the **GA is within 0.2 % of the optimum on average and optimal in 5 of 30 runs**. No method dominates; the right choice depends on instance and budget.
* The exact DP takes $`O(nW)`$ and is the benchmark: when a pseudo-polynomial exact method exists, a metaheuristic must beat it in speed to be worth using.

### Example 16.6 — Case study: a 40-city delivery round, five methods, 30 seeds

**Setup.** C40 and B15; multistart 2-opt, SA, tabu, VNS, GA; 20 000 evaluations; seeds 0–29; gaps are measured against the exact optimum (B15) or the best known tour (C40). Parameters were tuned on a *different* 40-city instance (seed 99).

| Instance | Method | mean gap | median gap | best | worst | sd of length | optimum / best-known hit | time per run (s) |
|---|---|---|---|---|---|---|---|---|
| B15 | multistart 2-opt | 0.00 % | 0.00 % | -0.00 % | 0.00 % | 0.0 | 30/30 | 0.040 |
| B15 | simulated annealing | -0.00 % | -0.00 % | -0.00 % | 0.00 % | 0.0 | 30/30 | 0.072 |
| B15 | tabu search | 0.00 % | 0.00 % | -0.00 % | 0.00 % | 0.0 | 30/30 | 0.036 |
| B15 | VNS | 0.00 % | 0.00 % | -0.00 % | 0.00 % | 0.0 | 30/30 | 0.032 |
| B15 | genetic algorithm | 2.06 % | 0.00 % | 0.00 % | 21.51 % | 17.8 | 24/30 | 0.901 |
| C40 | multistart 2-opt | 3.31 % | 3.18 % | 0.00 % | 6.19 % | 8.1 | 1/30 | 0.034 |
| C40 | simulated annealing | 1.12 % | 0.63 % | 0.00 % | 4.69 % | 6.4 | 2/30 | 0.089 |
| C40 | tabu search | 3.02 % | 2.99 % | 0.00 % | 8.21 % | 8.8 | 0/30 | 0.046 |
| C40 | VNS | 2.53 % | 2.49 % | 0.00 % | 6.63 % | 7.3 | 0/30 | 0.027 |
| C40 | genetic algorithm | 19.41 % | 20.42 % | 8.14 % | 35.54 % | 36.1 | 0/30 | 1.155 |

![Figure 16.5](images/fig16_tours.png)

*Figure 16.5 — the nearest-neighbour tour (left) crosses itself many times; the best annealed tour (right) has none.*

![Figure 16.6](images/fig16_box.png)

*Figure 16.6 — spread of results (symmetric-log vertical axis). Annealing has the lowest median and the lowest mean; the GA is an order of magnitude worse.*

**Statistical tests (C40, independent runs).**

| Comparison on the 40-city instance (30 runs each) | Mann–Whitney p |
|---|---|
| SA vs multistart 2-opt | 2.0e-06 |
| SA vs tabu search | 1.5e-05 |
| SA vs VNS | 1.2e-04 |
| SA vs genetic algorithm | 3.0e-11 |

SA is significantly better than each other method on this instance (p < 0.001 in all four comparisons; with four comparisons even a Bonferroni threshold of 0.0125 is met).

**Guarantee.** The mean SA tour is within **3.1 %** of the 1-tree lower bound: *whatever the true optimum is, SA's average tour is at most that much longer*.

**A caution — the seeds matter too.** The 30-run mean of SA depends on which 30 random seeds were used. [Chapter 19](Ch19-Computational-Experiments) repeats the whole 30-run experiment with 20 independent master seeds: the SA mean gap ranges from 1.1 % to 2.3 % (standard deviation 0.36 percentage points), so the 1.12 % reported above is at the favourable end of that range. All 20 values are still below the VNS mean of 2.53 % reported here, so the ranking of SA over VNS on this instance survives, but the second decimal of any single 30-run mean should not be trusted.

**A caution — one instance is not a benchmark.** Over **12** different 30-city instances (10 runs each, same budget) the picture changes (Example 16.7 and Problem P16.9): the differences between SA, tabu, VNS and multistart are **not** statistically significant there. Conclusions must be stated for the instance set you actually tested.

### Example 16.7 — Parameter sensitivity and the value of more computing

**Annealing parameters** (C40, 30 runs, 20 000 evaluations, gap to the best known tour):

| $`T_0`$ | mean gap | sd of gap |
|---|---|---|
| 0.003 | 5.39 % | 3.38 |
| 0.01 | 5.56 % | 3.41 |
| 0.03 | 3.77 % | 2.53 |
| 0.1 | 1.12 % | 1.26 |
| 0.3 | 2.16 % | 2.19 |
| 1.0 | 2.80 % | 2.22 |
| 3.0 | 3.10 % | 2.29 |

| $`T_f`$ ($`T_0=0.1`$) | mean gap | sd of gap |
|---|---|---|
| 0.001 | 3.62 % | 2.83 |
| 0.003 | 2.80 % | 2.57 |
| 0.01 | 1.37 % | 1.48 |
| 0.02 | 1.12 % | 1.26 |
| 0.05 | 1.32 % | 1.61 |
| 0.1 | 4.42 % | 2.18 |

| Schedule | mean gap | sd of gap |
|---|---|---|
| geometric | 1.12 % | 1.26 |
| linear | 0.83 % | 1.36 |
| log | 2.59 % | 2.18 |

**Genetic-algorithm parameters:**

| $`p_m`$ | mean gap | sd of gap |
|---|---|---|
| 0.02 | 55.92 % | 9.07 |
| 0.05 | 42.12 % | 11.29 |
| 0.1 | 34.36 % | 9.23 |
| 0.2 | 28.03 % | 7.55 |
| 0.4 | 19.41 % | 7.10 |
| 0.6 | 21.49 % | 9.16 |
| 0.8 | 30.84 % | 6.91 |

| population | mean gap | sd of gap |
|---|---|---|
| 10 | 32.07 % | 9.21 |
| 20 | 26.90 % | 7.75 |
| 40 | 19.41 % | 7.10 |
| 100 | 19.74 % | 9.80 |
| 200 | 40.33 % | 11.38 |

![Figure 16.7](images/fig16_sens.png)

*Figure 16.7 — mean gap ± one standard deviation. The error bars are comparable in size to the differences between neighbouring settings.*

**Findings.**

* **SA is sensitive to temperature, in a bathtub shape.** Too cold ($`T_0\le0.01`$) behaves like local search (gap above 5 %); too hot wastes iterations (gap 2–3 %); the best setting is in the middle ($`T_0=0.1`$, $`T_f=0.02`$ — the values chosen on the separate tuning instance).
* **Linear versus geometric cooling:** 0.83 % versus 1.12 % mean gap with standard deviations near 1.3 — the difference is within noise (standard error ≈ 0.25); the logarithmic-type schedule is worse here.
* **GA mutation:** too little mutation gives premature convergence (gap 56 % at $`p_m=0.02`$); the best value is near 0.4 and it deteriorates beyond. A population of 40–100 is best at this budget; a population of 200 gets only 100 generations.

**More computing.** Mean tour length against budget (30 runs per point):

| Method | evaluations | mean length | mean gap to best known | time per run (s) |
|---|---|---|---|---|
| multistart 2-opt | 2000 | 555.3 | 9.20 % | 0.002 |
| multistart 2-opt | 5000 | 539.6 | 6.12 % | 0.005 |
| multistart 2-opt | 20000 | 525.3 | 3.31 % | 0.024 |
| multistart 2-opt | 50000 | 517.6 | 1.79 % | 0.058 |
| multistart 2-opt | 100000 | 513.9 | 1.05 % | 0.112 |
| simulated annealing | 2000 | 576.3 | 13.34 % | 0.009 |
| simulated annealing | 5000 | 534.7 | 5.15 % | 0.027 |
| simulated annealing | 20000 | 514.2 | 1.12 % | 0.074 |
| simulated annealing | 50000 | 511.2 | 0.52 % | 0.218 |
| simulated annealing | 100000 | 509.1 | 0.11 % | 0.382 |
| VNS | 2000 | 555.3 | 9.20 % | 0.002 |
| VNS | 5000 | 538.0 | 5.81 % | 0.007 |
| VNS | 20000 | 521.4 | 2.53 % | 0.034 |
| VNS | 50000 | 515.0 | 1.27 % | 0.078 |
| VNS | 100000 | 510.8 | 0.45 % | 0.135 |

![Figure 16.8](images/fig16_budget.png)

*Figure 16.8 — returns diminish: 5× more evaluations lowers SA's gap from 1.12 % to 0.11 %. At the smallest budget (2 000) multistart and VNS beat SA; SA is ahead from about 5 000 evaluations on.*

**Performance profile over 12 instances** (n = 30, mean of 10 runs per instance and method):

| τ | multistart 2-opt | simulated annealing | tabu search | VNS | genetic algorithm |
|---|---|---|---|---|---|
| 1.00 | 0.17 | 0.33 | 0.17 | 0.33 | 0.00 |
| 1.01 | 0.83 | 0.67 | 0.92 | 0.92 | 0.00 |
| 1.02 | 0.92 | 0.92 | 1.00 | 1.00 | 0.00 |
| 1.05 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| 1.10 | 1.00 | 1.00 | 1.00 | 1.00 | 0.08 |

![Figure 16.9](images/fig16_profile.png)

*Figure 16.9 — fraction of instances solved within a factor τ of the best method. Wins (ratio exactly 1): multistart 2-opt: 2, simulated annealing: 4, tabu search: 2, VNS: 4, genetic algorithm: 0. The GA is far off the plot's right edge.*

**Paired comparison across the 12 instances (Wilcoxon signed-rank on the mean lengths):**

| Paired comparison over 12 instances | Wilcoxon signed-rank p |
|---|---|
| SA vs multistart 2-opt | 0.7334 |
| SA vs tabu search | 0.5186 |
| SA vs VNS | 0.2036 |
| SA vs genetic algorithm | 0.0005 |

Only the GA differs significantly from SA; the other four methods are statistically indistinguishable at this budget on these instances.

### Example 16.8 — Held–Karp by hand, and the 1-tree lower bound, on four cities

Cities 1–4 of the Chapter 7 instance, distances

```math
D=\begin{pmatrix}0&5&20&10\\5&0&16&14\\20&16&0&25\\10&14&25&0\end{pmatrix}.
```

**Step 1 — Single-city sets** ($`C(\{j\},j)=d_{1j}`$): $`C(\{2\},2)=5`$, $`C(\{3\},3)=20`$, $`C(\{4\},4)=10`$.

**Step 2 — Two-city sets** ($`C(S,j)=C(S\setminus\{j\},i)+d_{ij}`$):

| $`S`$ | end $`j`$ | computation | $`C(S,j)`$ |
|---|---|---|---|
| {2,3} | 2 | $`C(\{3\},3)+d_{32}=20+16`$ | 36 |
| {2,3} | 3 | $`C(\{2\},2)+d_{23}=5+16`$ | 21 |
| {2,4} | 2 | $`C(\{4\},4)+d_{42}=10+14`$ | 24 |
| {2,4} | 4 | $`C(\{2\},2)+d_{24}=5+14`$ | 19 |
| {3,4} | 3 | $`C(\{4\},4)+d_{43}=10+25`$ | 35 |
| {3,4} | 4 | $`C(\{3\},3)+d_{34}=20+25`$ | 45 |

**Step 3 — The full set $`\{2,3,4\}`$** (minimum over the previous city):

```math
\begin{aligned}
C(\{2,3,4\},2)&=\min\{C(\{3,4\},3)+d_{32},\ C(\{3,4\},4)+d_{42}\}=\min\{35+16,\ 45+14\}=51\\
C(\{2,3,4\},3)&=\min\{C(\{2,4\},2)+d_{23},\ C(\{2,4\},4)+d_{43}\}=\min\{24+16,\ 19+25\}=40\\
C(\{2,3,4\},4)&=\min\{C(\{2,3\},2)+d_{24},\ C(\{2,3\},3)+d_{34}\}=\min\{36+14,\ 21+25\}=46
\end{aligned}
```

**Step 4 — Close the tour:** $`51+d_{21}=56`$, $`40+d_{31}=60`$, $`46+d_{41}=56`$. Minimum **56**, e.g. the tour $`1\to2\to3\to4\to1`$ ($`5+16+25+10`$) and its reverse. **Check** by enumerating all three distinct tours: $`1\text{-}2\text{-}3\text{-}4`$: 56; $`1\text{-}2\text{-}4\text{-}3`$: $`5+14+25+20=64`$; $`1\text{-}3\text{-}2\text{-}4`$: $`20+16+14+10=60`$ ✓.

**Step 5 — The 1-tree bound with $`\pi=0`$.** Remove city 1; the minimum spanning tree on $`\{2,3,4\}`$ uses the edges 2–4 (14) and 2–3 (16): weight 30. The two cheapest edges at city 1: 1–2 (5) and 1–4 (10): weight 15. 1-tree weight $`=45\le56`$ ✓ (a lower bound, 19.6 % below the optimum).

**Step 6 — Improve it with node penalties.** Using $`\pi=`$ $`(-3, 3, -3, -3)`$ the modified distances $`d_{ij}+\pi_i+\pi_j`$ are

|  | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| **1** | – | 5 | 14 | 4 |
| **2** | 5 | – | 16 | 14 |
| **3** | 14 | 16 | – | 19 |
| **4** | 4 | 14 | 19 | – |

The cheapest 1-tree has MST edges 2–4 (14), 2–3 (16) and city-1 edges 1–4 (4), 1–2 (5); its modified weight is 39, and subtracting $`2\sum\pi_i=-12`$ gives the bound **51** — still $`\le56`$ ✓ and better than 45. (A search over integer penalties in $`[-6,6]^4`$ reaches 56: the bound is tight for this tiny instance.)

> **Result.** $`L^*=56`$ by Held–Karp (3 table layers, 12 entries), and the Held–Karp bound is $`45`$ at $`\pi=0`$ and up to $`56`$ after optimising $`\pi`$.

### Example 16.9 — 0–1 knapsack: greedy and dynamic programming by hand

The Chapter 8 instance: items $`(w,v)=(3,4),(4,4),(2,3),(5,8),(3,5)`$, capacity 9.

**Step 1 — Ratio greedy.** Ratios $`v/w`$: $`1.33,\ 1.00,\ 1.50,\ 1.60,\ 1.67`$; order 5, 4, 3, 1, 2. Take item 5 (weight 3, value 5), item 4 (weight 8 in total, value 13); item 3 needs weight 2 but only 1 is left; items 1 and 2 do not fit. **Greedy value 13.**

**Step 2 — DP recurrence.** $`f(i,c)=\max\{f(i-1,c),\ f(i-1,c-w_i)+v_i\}`$ ($`f(i-1,c-w_i)`$ only if $`c\ge w_i`$). Table of $`f(i,c)`$, rows = items considered, columns = capacity $`c=0,\dots,9`$:

| $`i`$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 (3,4) | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| 2 (4,4) | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 8 | 8 | 8 |
| 3 (2,3) | 0 | 0 | 3 | 4 | 4 | 7 | 7 | 8 | 8 | 11 |
| 4 (5,8) | 0 | 0 | 3 | 4 | 4 | 8 | 8 | 11 | 12 | 12 |
| 5 (3,5) | 0 | 0 | 3 | 5 | 5 | 8 | 9 | 11 | 13 | 13 |

Example entries: $`f(4,8)=\max\{f(3,8),\,f(3,3)+8\}=\max\{8,\,4+8\}=12`$; $`f(5,9)=\max\{f(4,9),\,f(4,6)+5\}=\max\{12,\,8+5\}=13`$.

**Step 3 — Traceback** from $`f(5,9)=13`$: $`f(5,9)\ne f(4,9)`$ (13 ≠ 12), so item 5 is taken, $`c=9-3=6`$; $`f(4,6)=8\ne f(3,6)=7`$, so item 4 is taken, $`c=6-5=1`$; $`f(3,1)=0=f(2,1)=f(1,1)=0`$, so items 3, 2, 1 are not taken.

> **Result.** Optimal selection $`\{4,5\}`$, weight 8, value **13**; greedy finds the same here. The DP table has $`5\times10=50`$ entries, i.e. $`O(nW)`$ work — the benchmark any metaheuristic must beat (Example 16.5).

## 6. Computational implementation

**Python (NumPy only)** — `code/meta_tools.py`

```python
import numpy as np
from meta_tools import (euclid, random_instance, nearest_neighbour, two_opt, sa, tabu, vns, ga, multistart,
                        held_karp, one_tree_bound, aco, knap_dp, knap_sa, knap_ga, gap)

D = euclid(random_instance(40, 2))                         # 40 random cities
L, tour, trace = sa(D, np.random.default_rng(0), 20000, T0=0.1, Tf=0.02, schedule="geometric")
L, tour, trace = tabu(D, np.random.default_rng(0), 20000, tenure=5, cand=100)
L, tour, trace = vns(D, np.random.default_rng(0), 20000)
L, tour, trace = ga(D, np.random.default_rng(0), 20000, pop=40, pm=0.4)       # every call takes a numpy Generator -> reproducible

D15 = euclid(random_instance(15, 1)); exact, tour = held_karp(D15)             # exact DP, n <= 16
lb = one_tree_bound(D)                                                         # Held-Karp lower bound for n = 40
best, tour, history = aco(D15, np.random.default_rng(0), ants=10, iters=100)   # ant system demonstration
print(gap(L, lb))                                                              # percent above the lower bound
```

The derivations and hand-worked numericals of Sections 4–5 (exact fractions, tables, identities) are checked by `code/derivation_checks.py`; all its assertions pass.

**Verified output** (`python code/ch16_examples.py`; the experiments themselves are run once with `python code/ch16_experiment.py study|sens_sa|sens_ga_pm|sens_ga_pop|budget|profile|knap` and cached):

```
six cities: exact (Held-Karp) = 59.0  brute force = 59.0  optimal tour (1-based): [1, 6, 2, 3, 5, 4]
nearest neighbour: [1, 6, 2, 4, 5, 3] 67.0
2-opt from NN: [1, 6, 2, 3, 5, 4] 59.0 {'passes': 2, 'moves': 1, 'evals': 18}
improving move found: i,j = [(2, 5, np.float64(-8.0))]
tours: 60  2-opt local optima: 1  lengths: {59.0: 1}
local search from all 60 tours ends at lengths: {59.0: 60}  max improving moves needed: 6
B15: 2-opt from random starts -> 5 distinct local optima; share at reference 60.9%; mean gap 2.25 %; worst gap 16.41 %
C40: 2-opt from random starts -> 273 distinct local optima; share at reference 0.3%; mean gap 6.39 %; worst gap 16.10 %
SA step: from optimal tour [1, 6, 2, 3, 5, 4] (59): move (i=0, j=4) delta=+6, T=5.0, p=exp(-d/T)=0.3012
  acceptance probability exp(-Delta/T) for Delta=+3,+10 at T=5: 0.5488 0.1353
  acceptance probability exp(-Delta/T) for Delta=+3,+10 at T=2: 0.2231 0.0067
  acceptance probability exp(-Delta/T) for Delta=+3,+10 at T=0.5: 0.0025 0.0
geometric cooling T0=10, alpha=0.9: first k with T<1: 22
OX(p1,p2; positions 3..5 (1-based)) = [1, 6, 3, 4, 5, 8, 2, 7]
B15 exact (Held-Karp) = 329.91;  C40 Held-Karp 1-tree lower bound = 498.79;  best-known (best over every run) = 508.52;  gap(best-known, LB) = 1.95 %
B15 multistart 2-opt     mean gap   0.00 %  median   0.00  best  -0.00  worst   0.00  sd   0.00  time 0.040s  optimum found: 30/30
B15 simulated annealing  mean gap  -0.00 %  median  -0.00  best  -0.00  worst   0.00  sd   0.00  time 0.072s  optimum found: 30/30
B15 tabu search          mean gap   0.00 %  median   0.00  best  -0.00  worst   0.00  sd   0.00  time 0.036s  optimum found: 30/30
B15 VNS                  mean gap   0.00 %  median   0.00  best  -0.00  worst   0.00  sd   0.00  time 0.032s  optimum found: 30/30
B15 genetic algorithm    mean gap   2.06 %  median   0.00  best   0.00  worst  21.51  sd  17.82  time 0.901s  optimum found: 24/30
C40 multistart 2-opt     mean gap   3.31 %  median   3.18  best   0.00  worst   6.19  sd   8.07  time 0.034s  optimum found: 1/30
C40 simulated annealing  mean gap   1.12 %  median   0.63  best   0.00  worst   4.69  sd   6.42  time 0.089s  optimum found: 2/30
C40 tabu search          mean gap   3.02 %  median   2.99  best   0.00  worst   8.21  sd   8.82  time 0.046s  optimum found: 0/30
C40 VNS                  mean gap   2.53 %  median   2.49  best   0.00  worst   6.63  sd   7.31  time 0.027s  optimum found: 0/30
C40 genetic algorithm    mean gap  19.41 %  median  20.42  best   8.14  worst  35.54  sd  36.08  time 1.155s  optimum found: 0/30
Mann-Whitney SA vs multistart 2-opt on C40: U-test p = 2.00e-06
Mann-Whitney SA vs tabu search on C40: U-test p = 1.53e-05
Mann-Whitney SA vs VNS on C40: U-test p = 1.17e-04
Mann-Whitney SA vs genetic algorithm on C40: U-test p = 3.02e-11
profile: wins per method (ratio=1): {'multistart 2-opt': 2, 'simulated annealing': 4, 'tabu search': 2, 'VNS': 4, 'genetic algorithm': 0}  mean ratio: {'multistart 2-opt': 1.0052, 'simulated annealing': 1.0067, 'tabu search': 1.0041, 'VNS': 1.0021, 'genetic algorithm': 1.1447}
Wilcoxon signed-rank (12 instances) SA vs multistart 2-opt: p = 0.7334
Wilcoxon signed-rank (12 instances) SA vs tabu search: p = 0.5186
Wilcoxon signed-rank (12 instances) SA vs VNS: p = 0.2036
Wilcoxon signed-rank (12 instances) SA vs genetic algorithm: p = 0.0005
K1 (Ch. 7, n=5) optimum 77 greedy 77 SA mean 77.0 found opt 30 /30; GA mean 77.0 found opt 30 /30
K2 (Ch. 8, n=5) optimum 13 greedy 13 SA mean 13.0 found opt 30 /30; GA mean 13.0 found opt 30 /30
K3 (n=60, correlated) optimum 1081 greedy 1053 SA mean 1029.1 found opt 0 /30; GA mean 1078.8 found opt 5 /30
knapsack K3, SA with 50 000 evaluations (6 seeds): mean 1057.0
ACO on S6 (10 ants, 50 iterations, 10 seeds): [59.0, 59.0, 59.0, 59.0, 59.0, 59.0, 59.0, 59.0, 59.0, 59.0]
ACO on B15 (10 ants, 100 iterations, 10 seeds): [329.91, 329.91, 329.91, 329.91, 329.91, 329.91, 329.91, 329.91, 329.91, 329.91]
```

**ACO demonstration** (Ant System, 10 ants, 10 seeds, `aco`; 50 iterations on S6, 100 on B15): on S6 the optimum 59 was found in 10/10 runs; on B15 the best tour length was 329.91 (exact 329.91), mean 329.91, optimum found in 10/10 runs. It was not timed and is not part of the statistical study.

**Other tools.** [OR-Tools](https://developers.google.com/optimization) (routing library with guided local search and SA-style metaheuristics), [pymoo](https://pymoo.org/), [DEAP](https://deap.readthedocs.io/), [jMetalPy](https://github.com/jMetal/jMetalPy), [LKH-3](http://webhotel4.ruc.dk/~keld/research/LKH-3/) (state-of-the-art TSP heuristic), [Concorde](https://www.math.uwaterloo.ca/tsp/concorde.html) (exact TSP), [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) benchmark instances. None of these were run in the build environment.

---

## 7. Interpretation

* **Quality has a price in computing time, with diminishing returns** (Figure 16.8): the first 20 000 evaluations buy most of the improvement.
* **"Best" is conditional.** SA wins on one 40-city instance (Example 16.6) but ties with three other methods over 12 instances; trajectory methods win at small budgets (Example 16.7). State the instance set, budget and measure.
* **Parameters matter — and noise matters more than small parameter differences.** Report standard deviations; tune on separate instances; do not read rankings from differences smaller than the run-to-run spread.
* **Know your reference.** A gap to an exact optimum, to a lower bound and to a "best known" value are three different statements; the 1-tree bound turned the SA result into a guaranteed upper limit.
* **If an exact method is available and fast (knapsack DP, TSP with $`n\le16`$ by Held–Karp, MILP for moderate sizes), use it** — a metaheuristic is for the cases where it is not.

## 8. Limitations

* **No optimality guarantee**; SA's convergence theorem needs cooling so slow that it is slower than enumeration, and the other methods have no such theorem.
* **Parameter dependence:** the best $`T_0`$, tenure or $`p_m`$ differ across instance families; automatic tuning (irace, SMAC) is a research topic.
* **Constraint handling** by penalties or repair adds more parameters and can bias the search.
* **Comparisons are budget-dependent:** the ranking at 2 000 evaluations differs from 100 000 (Figure 16.8), and counting evaluations ignores that a GA evaluation costs $`O(n)`$ while a 2-opt delta costs $`O(1)`$ — here the GA was also roughly 13–40× slower in seconds.
* **Results shown here are for random Euclidean instances** of 6–40 cities and one knapsack family; structured or much larger instances (TSPLIB) can behave differently. Only the algorithms of this chapter were tested; ACO was run only as a demonstration.
* The GA used no local search; published GA results for the TSP almost always include it.

---

## 9. Practice problems

> Each problem is followed immediately by its complete solution — try it first, then open **Show solution**.

### Level A — classroom

#### P16.1 — 2-opt on a five-city tour

Cities at $`(0,0),(4,0),(4,3),(0,3),(2,5)`$ (numbered 1–5, Euclidean distances). The tour 1-3-2-4-5-(1) has length 21.21. List every 2-opt move, apply the best, and compare with the optimum.

<details><summary><b>Show solution</b></summary>

**Step 1 — Moves.** For a tour with 5 cities there are 5 admissible 2-opt moves ($`\Delta=`$ added − removed edge lengths):

| move (i, j) | edges removed | edges added | Δ |
|---|---|---|---|
| (0,3) | 1–3, 4–5 | 1–4, 3–5 | -2.00 |
| (0,2) | 1–3, 2–4 | 1–2, 3–4 | -2.00 |
| (2,4) | 2–4, 5–1 | 2–5, 4–1 | -2.00 |
| (1,4) | 3–2, 5–1 | 3–5, 2–1 | -1.56 |
| (1,3) | 3–2, 4–5 | 3–4, 2–5 | 3.56 |

**Step 2 — Best move.** Three moves tie at $`\Delta=-2`$; take the first, $`(i,j)=(0,3)`$: new tour 1-4-2-3-5, length 19.21 (check: 21.21 − 2).

**Step 3 — Compare with the optimum.** Brute force over all 12 tours gives 15.66, so one 2-opt move is not enough; repeating local search continues until no move has $`\Delta<0`$.

</details>

#### P16.2 — Acceptance probabilities and cooling

(a) At $`T=4`$, compute the acceptance probability of uphill moves $`\Delta=2`$ and $`\Delta=8`$. (b) With $`T_0=10`$ and $`T_{k+1}=0.9\,T_k`$, how many iterations until $`T<1`$? (c) A random number $`u=0.3`$ is drawn for the move with $`\Delta=2`$ at $`T=4`$: accept?

<details><summary><b>Show solution</b></summary>

**(a)** $`e^{-2/4}=0.607`$, $`e^{-8/4}=e^{-2}=0.135`$.

**(b)** $`10(0.9)^k<1\iff k>\dfrac{\ln0.1}{\ln0.9}=21.85`$, so **22 iterations** ($`10(0.9)^{22}=0.985`$).

**(c)** $`u=0.3<0.607`$: **accept** (a move is accepted when $`u<p`$).

**Check:** probabilities decrease with $`\Delta`$ and increase with $`T`$ (Figure 16.3).

</details>

#### P16.3 — Order crossover

Parents $`p_1=(1\,2\,3\,4\,5\,6\,7)`$, $`p_2=(4\,6\,2\,7\,1\,3\,5)`$; copy positions 2–4 of $`p_1`$. Construct the child.

<details><summary><b>Show solution</b></summary>

**Step 1 — Segment:** positions 2–4 of $`p_1`$ are $`(2\,3\,4)`$; child $`=(\_\,2\,3\,4\,\_\,\_\,\_)`$.

**Step 2 — Order from $`p_2`$ starting after position 4:** $`1\,3\,5\,4\,6\,2\,7`$; delete $`2,3,4`$: **1 5 6 7**.

**Step 3 — Fill positions 5, 6, 7, then 1:** child **(7 2 3 4 1 5 6)**.

**Check:** the child is a permutation of $`1,\dots,7`$ ✓.

</details>

### Level B — examination

#### P16.4 — Tabu search by hand

Run tabu search on the six-city instance of Example 16.1 from the nearest-neighbour tour (length 67), using the full 2-opt neighbourhood, **tenure 2** (an edge removed at iteration $`t`$ may not be re-added at iterations $`t+1,t+2`$) and aspiration "allowed if it beats the best length so far". Take the least-length admissible move at each iteration (ties: smallest $`(i,j)`$). Show four iterations.

<details><summary><b>Show solution</b></summary>

**Table (computed with `meta_tools.delta2`):**

| iteration | move | edges removed (now tabu) | Δ | tour | length |
|---|---|---|---|---|---|
| 1 | (2,5) | 2–4, 3–1 | -8 | 1-6-2-3-5-4 | 59 |
| 2 | (0,2) | 1–6, 2–3 | +1 | 1-2-6-3-5-4 | 60 |
| 3 | (2,4) | 6–3, 5–4 | +3 | 1-2-6-5-3-4 | 63 |
| 4 | (0,4) | 1–2, 3–4 | +4 | 1-3-5-6-2-4 | 67 |

**Reading.**

* Iteration 1 is the improving move of Example 16.1 (length 59, the optimum).
* Iteration 2: the best moves from the optimum are uphill; the reverse of iteration 1 is **forbidden** (it would re-add the tabu edges 2–4 and 3–1). The cheapest admissible move has $`\Delta=+1`$.
* Iterations 3–4 continue to move away (+3, +4) rather than returning, which is the purpose of the tabu list.
* The best tour found remains **59** from iteration 1: tabu search keeps the incumbent separately.

**Check:** lengths follow $`67-8=59,\ 59+1=60,\ 60+3=63,\ 63+4=67`$ ✓.

</details>

#### P16.5 — When greedy fails

(a) Items $`(v,w)=(60,10),(100,20),(120,30)`$, capacity 50: compare ratio-greedy with the optimum. (b) Show that ratio-greedy can be arbitrarily bad: items $`(2,1)`$ and $`(M,M)`$, capacity $`M`$.

<details><summary><b>Show solution</b></summary>

**(a)** Ratios 6, 5, 4: greedy takes items 1 and 2 (weight 30), item 3 does not fit: value **160**. The optimum takes items 2 and 3 (weight 50): **220** (DP). Greedy is $`27\%`$ below the optimum.

**(b)** Ratios $`2`$ and $`1`$: greedy takes item 1 (weight 1) and cannot add item 2 (needs $`M`$ but only $`M-1`$ is left): value 2. The optimum takes item 2: value $`M`$. The ratio greedy/optimum is $`2/M\to0`$ as $`M\to\infty`$.

**Remedy:** compare greedy's value with the best single item; the larger of the two is at least half the optimum (a classical 2-approximation).

</details>

#### P16.6 — Choosing SA temperatures

The average uphill move of your problem is $`\bar\Delta=12`$ and the smallest is $`\Delta_{\min}=1`$. Choose $`T_0`$ so that the average uphill step is accepted with probability 0.8 and $`T_f`$ so that the smallest is accepted with probability 0.01; find the geometric factor $`\alpha`$ for $`K=5000`$ steps.

<details><summary><b>Show solution</b></summary>

**Step 1 — $`T_0`$:** $`e^{-12/T_0}=0.8\Rightarrow T_0=-12/\ln0.8=53.8`$.

**Step 2 — $`T_f`$:** $`e^{-1/T_f}=0.01\Rightarrow T_f=-1/\ln0.01=0.217`$.

**Step 3 — $`\alpha`$:** $`T_{K-1}=T_0\alpha^{K-1}=T_f\Rightarrow\alpha=(T_f/T_0)^{1/4999}=0.998898`$.

**Check:** $`T_0/T_f=248`$, and $`\alpha^{4999}`$ reproduces $`T_f/T_0`$ by construction; each step cools by about 0.11 %.

</details>

### Level C — research

#### P16.7 — Prove that 2-opt local search terminates

Show that local search with the 2-opt neighbourhood and strictly improving moves stops after finitely many moves, and give a bound when all distances are integers.

<details><summary><b>Show solution (proof, line by line)</b></summary>

**Claim 1 (finiteness).** Each accepted move has $`\Delta<0`$, so the tour length strictly decreases along the sequence of tours visited. A strictly decreasing sequence cannot visit a tour twice, and the number of distinct tours is $`(n-1)!/2`$, which is finite. Hence the process stops after at most $`(n-1)!/2`$ moves, at a tour with no improving 2-opt move (a local optimum). $`\blacksquare`$

**Claim 2 (integer distances).** If all $`d_{ij}`$ are integers, every tour length is an integer and every improving move decreases it by at least 1. If $`L_0`$ is the length of the starting tour and $`L_{\min}\ge0`$ a lower bound on any tour, at most $`L_0-L_{\min}`$ moves can be made. For the nearest-neighbour start of Example 16.1 this bound is $`67-0`$ (the actual number of moves was 1).

**Remark (sharpness of the weak point).** Both bounds are very pessimistic: the exponential bound is useless in practice and the integer bound can be large. Practical running time is observed to be roughly polynomial, but the **worst-case** number of 2-opt steps is exponential for some instances (Englert, Röglin & Vöcking, 2014 — cited as a research result, not proved here). With real-valued distances the argument needs the finite-tour count, as in Claim 1; with a tolerance (move only if $`\Delta<-10^{-12}`$, as in the code) it also guards against floating-point cycling.

</details>

#### P16.8 — Outline: convergence of simulated annealing

Outline why simulated annealing with logarithmic cooling converges in probability to the set of global minima, and explain why this does not justify using it.

<details><summary><b>Show solution (outline — a sketch, not a complete proof)</b></summary>

**Step 1 — A Markov chain at fixed $`T`$.** For fixed $`T`$ the sequence of states is a Markov chain with transition probability $`P_{xy}=q_{xy}\min\{1,e^{-(f(y)-f(x))/T}\}`$ for $`y\ne x`$, where $`q`$ is the symmetric neighbour-proposal probability. Assume the neighbourhood graph is connected, so the chain is irreducible, and aperiodic (rejections give self-loops).

**Step 2 — Stationary distribution.** The **Boltzmann distribution** $`\pi_T(x)=e^{-f(x)/T}/Z_T`$ satisfies detailed balance $`\pi_T(x)P_{xy}=\pi_T(y)P_{yx}`$ (check the two cases $`f(y)\le f(x)`$ and $`f(y)>f(x)`$), so it is stationary and, by irreducibility, unique.

**Step 3 — Concentration as $`T\to0`$.** With $`f^*=\min f`$ and $`X^*`$ the set of minimisers,

```math
\pi_T(X^*)=\frac{|X^*|}{|X^*|+\sum_{x\notin X^*}e^{-(f(x)-f^*)/T}}\ \longrightarrow\ 1\qquad(T\to0).
```

**Step 4 — Slow enough cooling.** If $`T`$ is lowered so slowly that the chain stays close to $`\pi_T`$ at each temperature, the state distribution follows $`\pi_T`$ and also concentrates on $`X^*`$. Hajek (1988) proved that this holds for $`T_k=c/\ln(k+2)`$ if and only if $`c`$ is at least the largest **depth of a local-but-not-global minimum** (the height one must climb to escape it).

**Step 4a — The catch.** The number of iterations needed for the guarantee is, in the worst case, exponential in the problem size — no better than exhaustive search. Practical SA uses much faster cooling (geometric), which loses the guarantee and must be justified by experiment (Examples 16.6–16.7).

**Status of this outline.** Steps 1–3 are elementary and can be completed rigorously; Step 4 is quoted from the literature and not reproved here.

</details>

#### P16.9 — Experiment: a benchmark with performance profiles

Compare multistart 2-opt, SA, tabu, VNS and the GA on 12 random 30-city instances with performance profiles and a paired statistical test.

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** 12 instances `random_instance(30, 200+k)`, $`k=0..11`$; 5 methods with the default parameters of Section 6; 10 seeds per method and instance; budget 20 000 evaluations. For instance $`p`$ and method $`s`$ take the mean tour length $`L_{ps}`$ over the seeds, $`r_{ps}=L_{ps}/\min_sL_{ps}`$, and $`\rho_s(\tau)`$ = fraction of instances with $`r_{ps}\le\tau`$. Pairwise comparison with SA by the Wilcoxon signed-rank test over the 12 instances (`code/ch16_experiment.py profile`, `build/build_ch16.py`).

**Measured results.**

| τ | multistart 2-opt | simulated annealing | tabu search | VNS | genetic algorithm |
|---|---|---|---|---|---|
| 1.00 | 0.17 | 0.33 | 0.17 | 0.33 | 0.00 |
| 1.01 | 0.83 | 0.67 | 0.92 | 0.92 | 0.00 |
| 1.02 | 0.92 | 0.92 | 1.00 | 1.00 | 0.00 |
| 1.05 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| 1.10 | 1.00 | 1.00 | 1.00 | 1.00 | 0.08 |

Wins (ratio = 1): multistart 2-opt: 2, simulated annealing: 4, tabu search: 2, VNS: 4, genetic algorithm: 0; mean performance ratios: multistart 2-opt: 1.0052, simulated annealing: 1.0067, tabu search: 1.0041, VNS: 1.0021, genetic algorithm: 1.1447.

| Paired comparison over 12 instances | Wilcoxon signed-rank p |
|---|---|
| SA vs multistart 2-opt | 0.7334 |
| SA vs tabu search | 0.5186 |
| SA vs VNS | 0.2036 |
| SA vs genetic algorithm | 0.0005 |

![Figure 16.9](images/fig16_profile.png)

**Analysis.**

* VNS and annealing win most often (4 instances each), but all four local-search-based methods are within 2 % of the best on at least 92 % of the instances ($`\tau=1.02`$).
* The GA never wins and is on average 14 % worse than the best method on each instance.
* **Wilcoxon:** SA is not significantly different from multistart, tabu or VNS (all $`p>0.2`$); only the GA is (p = 0.0005). With 12 instances the test has little power to detect differences of 0.5 %, so "not significant" means "not shown", not "equal".

**Conclusion.** At 20 000 evaluations on 30-city random Euclidean instances, simple multistart and VNS match annealing; the lesson of Example 16.6 (SA clearly best on C40) does not generalise from one instance. Limitations: one instance family, one budget, 10 seeds, default parameters, no local search in the GA, and the reference is the best of the five methods (not an optimum).

</details>

---

## 10. References

1. Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science, 220*(4598), 671–680. [[DOI]](https://doi.org/10.1126/science.220.4598.671)
2. Glover, F. (1989). Tabu search — Part I. *ORSA Journal on Computing, 1*(3), 190–206. [[DOI]](https://doi.org/10.1287/ijoc.1.3.190)
3. Mladenović, N., & Hansen, P. (1997). Variable neighborhood search. *Computers & Operations Research, 24*(11), 1097–1100. [[DOI]](https://doi.org/10.1016/S0305-0548(97)00031-2)
4. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems.* University of Michigan Press. [[search catalogue]](https://openlibrary.org/search?q=Holland+Adaptation+in+Natural+and+Artificial+Systems)
5. Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant system: optimization by a colony of cooperating agents. *IEEE Transactions on Systems, Man, and Cybernetics B, 26*(1), 29–41. [[DOI]](https://doi.org/10.1109/3477.484436)
6. Croes, G. A. (1958). A method for solving traveling-salesman problems. *Operations Research, 6*(6), 791–812. [[DOI]](https://doi.org/10.1287/opre.6.6.791)
7. Held, M., & Karp, R. M. (1962). A dynamic programming approach to sequencing problems. *Journal of the SIAM, 10*(1), 196–210. [[DOI]](https://doi.org/10.1137/0110015)
8. Held, M., & Karp, R. M. (1970). The traveling-salesman problem and minimum spanning trees. *Operations Research, 18*(6), 1138–1162. [[DOI]](https://doi.org/10.1287/opre.18.6.1138)
9. Hajek, B. (1988). Cooling schedules for optimal annealing. *Mathematics of Operations Research, 13*(2), 311–329. [[DOI]](https://doi.org/10.1287/moor.13.2.311)
10. Dolan, E. D., & Moré, J. J. (2002). Benchmarking optimization software with performance profiles. *Mathematical Programming, 91*(2), 201–213. [[DOI]](https://doi.org/10.1007/s101070100263)
11. Englert, M., Röglin, H., & Vöcking, B. (2014). Worst case and probabilistic analysis of the 2-opt algorithm for the TSP. *Algorithmica, 68*(1), 190–264. [[DOI]](https://doi.org/10.1007/s00453-013-9801-4)
12. Gendreau, M., & Potvin, J.-Y. (Eds.). (2019). *Handbook of Metaheuristics* (3rd ed.). Springer. [[search catalogue]](https://openlibrary.org/search?q=Gendreau+Potvin+Handbook+of+Metaheuristics)
13. Talbi, E.-G. (2009). *Metaheuristics: From Design to Implementation.* Wiley. [[search catalogue]](https://openlibrary.org/search?q=Talbi+Metaheuristics+From+Design+to+Implementation)
14. Wikipedia: [Simulated annealing](https://en.wikipedia.org/wiki/Simulated_annealing) · [Tabu search](https://en.wikipedia.org/wiki/Tabu_search) · [Genetic algorithm](https://en.wikipedia.org/wiki/Genetic_algorithm) · [2-opt](https://en.wikipedia.org/wiki/2-opt) · [Ant colony optimization algorithms](https://en.wikipedia.org/wiki/Ant_colony_optimization_algorithms)
15. Documentation: [OR-Tools routing](https://developers.google.com/optimization/routing) · [NumPy random Generator](https://numpy.org/doc/stable/reference/random/generator.html) · [`scipy.stats.wilcoxon`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)

*Previous: [Chapter 15](Ch15-Multiobjective-Optimisation). Next: [Chapter 17 — Simulation and Stochastic Modelling](Ch17-Simulation).*
