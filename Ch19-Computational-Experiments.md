# Chapter 19 — Computational Experiments and Research Methodology

> **Level:** Research  
> **Syllabus coverage:** Research extension — how to design, run, analyse, report and reproduce computational experiments on optimisation algorithms: benchmark libraries, experimental design, statistical comparison, performance profiles, reproducibility and reporting standards.  
> **Prerequisites:** [Chapter 7](Ch07-Integer-Programming) (exact methods), [Chapter 16](Ch16-Heuristics-Metaheuristics) (metaheuristics and their experiments), [Chapter 17](Ch17-Simulation) (confidence intervals, random numbers)  
> **Runnable code:** `code/exp_tools.py` (exact TSP by MILP, p-value corrections, effect sizes, bootstrap, power, seeds, manifest), `code/ch19_examples.py`, `code/ch19_experiment.py` (cached in `code/ch19_results/`) · **Figures and tables:** `build/build_ch19.py` · **Template:** [Mini-Paper-Template](Mini-Paper-Template)

**Contents** — [1 Introduction](#1-introduction) · [2 Real-world applications](#2-real-world-applications) · [3 Visual explanation](#3-visual-explanation) · [4 Mathematical formulation](#4-mathematical-formulation) · [5 Worked numerical examples](#5-worked-numerical-examples) · [6 Computational implementation](#6-computational-implementation) · [7 Interpretation](#7-interpretation) · [8 Limitations](#8-limitations) · [9 Practice problems](#9-practice-problems) · [10 References](#10-references)

---

## 1. Introduction

Chapters 7 and 16 presented algorithms; Chapters 16–18 already ran experiments with them. This chapter makes the method of those experiments explicit. The claim "algorithm A is better than algorithm B" is a **statistical statement about a population of instances and a defined computational budget** — and it is easy to get wrong: tuning on the test instances, comparing unequal budgets, running too few seeds, testing many pairs and reporting the lucky one, using a test that does not match the design, or forgetting to record what was run.

The chapter follows the lifecycle in Figure 19.1 and ends with a **capstone** that puts every ingredient to work: the exact methods of Chapter 7 (dynamic programming and integer programming) are compared with the metaheuristics of Chapter 16 on a shared set of instances, with statistical tests, performance profiles and a reproducibility package. Along the way it **audits Chapter 16**: its best-known 40-city tour is proved optimal, and the seed-sensitivity of its headline number is measured.

## 2. Real-world applications

* **Algorithm papers and theses:** the experimental section is judged on exactly the points of this chapter.
* **Solver evaluation and procurement:** choosing between commercial and open-source solvers on a company's own instances.
* **Industrial pilot studies:** before replacing a planning heuristic, run a controlled comparison on historical data with a stated protocol.
* **Parameter tuning and algorithm configuration:** which setting is better? The same statistical machinery.
* **Reproducibility and audit:** a regulator, a client or a successor must be able to re-run the study.

## 3. Visual explanation

![Figure 19.1](images/fig19_workflow.png)

*Figure 19.1 — the lifecycle of a computational experiment. A bug or surprise sends you back to the start of the affected step: results are never patched by hand.*

## 4. Mathematical formulation

### 4.1 Research question and hypotheses

State **one primary question** before running anything, in a testable form: "At a budget of 10 000 evaluations, algorithm A has a higher probability of reaching the optimum than algorithm B on random Euclidean TSP instances with 8–16 cities." Analyses added later are **exploratory** and must be labelled as such. The **unit of analysis** is the **instance** (or the run, when only one instance is studied); conclusions about a *class* of instances need many instances, not many runs on one.

### 4.2 Benchmark libraries and instance selection

| Library | Content | Why use it | Caution |
|---|---|---|---|
| **MIPLIB 2017** | 1 065 mixed-integer programs (benchmark set of 240) | the standard for MIP solvers; known best bounds | instances are heterogeneous; summarise with shifted geometric means |
| **TSPLIB** | symmetric/asymmetric TSP, 14–85 900 cities, many with proven optima | direct comparison with the literature | small famous instances are very well known to solvers |
| **Netlib LP** | classic hard LPs (degeneracy, bad scaling) | stress-testing LP codes | numerically difficult by design |
| **OR-Library** (Beasley) | assignment, knapsack, scheduling, location, VRP, … | many textbook problem classes | different file formats |
| **QPLIB**, **CVRPLIB**, **Solomon VRPTW** | quadratic, vehicle-routing instances | domain-specific benchmarks | check which variant of the problem |
| **Own generator** | random instances with controlled size and structure | full control, many instances | document the generator and seeds; random instances may be easier than real ones |

(Links in the references; none of these libraries was downloaded in the build environment — the capstone uses generated instances.) **Selection principles:** instances should be *representative* of the intended use, *diverse* in size and structure, *hard enough* to separate the methods and *solvable* enough to have a reference; the set used for **tuning** must be **disjoint** from the set used for **testing**.

### 4.3 Experimental design

* **Factors and levels:** method, instance size, budget, parameter setting.
* **Blocking:** instance is a blocking factor — every method is run on the same instances, and the analysis is *paired* by instance.
* **Equal budget:** evaluations of the objective (machine-independent) or CPU time (state the machine); report both when the cost per evaluation differs between methods (Chapter 16).
* **Replication:** random methods need many independent runs; the number follows from a power calculation (Section 4.5).
* **Pilot runs** to find bugs and set parameters, on separate instances.
* **Ceiling and floor effects:** if all methods nearly always reach the optimum (or never do), the experiment cannot discriminate between them — the instance set was badly designed (the capstone shows exactly this).

### 4.4 Performance measures

For minimisation with reference value $`L_{\text{ref}}`$ (exact optimum, lower bound, or best known — always say which):

```math
\text{gap}=100\,\frac{L-L_{\text{ref}}}{L_{\text{ref}}},\qquad
\text{success rate}=\frac{\#\{\text{runs with }L\le L_{\text{ref}}+\varepsilon\}}{\#\text{runs}},\qquad
\text{SGM}_s(t)=\exp\Bigl(\tfrac1n\sum_i\ln(t_i+s)\Bigr)-s
```

The **shifted geometric mean** (shift $`s`$ = 1 or 10 s) is the usual way to summarise solver run times: it is not dominated by the few longest runs (as the arithmetic mean is) nor by the very short ones (as the plain geometric mean is). For proportions use a **Wilson interval**, not the normal approximation. Always report the **spread** (standard deviation, quartiles, worst case), not only the mean.

### 4.5 Statistical comparison

**Independent samples (one instance, runs of two methods):** Mann–Whitney $`U`$ test (rank-based; does not assume normality) or Welch's $`t`$-test.

**Paired samples (two methods on the same $`n`$ instances; $`d_i`$ = difference on instance $`i`$):**

* **Paired $`t`$-test:** $`t=\bar d/(s_d/\sqrt n)`$; assumes approximately normal differences.
* **Wilcoxon signed-rank test:** rank $`|d_i|`$, let $`W^{\pm}`$ be the sums of ranks of positive and negative $`d_i`$; test statistic $`W=\min(W^+,W^-)`$, small values indicate an effect. Under "no effect" the signs are symmetric, which gives the exact null distribution ($`2^n`$ equally likely sign patterns). Zero differences are dropped.
* **Friedman test** for $`k\ge3`$ methods on $`n`$ instances: rank the methods within every instance, compare the mean ranks; follow a significant result by corrected pairwise tests.

**Effect sizes** say how large, not just whether: **Vargha–Delaney** $`A_{12}=P(X>Y)+\tfrac12P(X=Y)`$ ($`0.5`$ = no difference; for minimisation $`A_{12}<0.5`$ means $`X`$ tends to be smaller), **Cliff's** $`\delta=2A_{12}-1`$, and **bootstrap** confidence intervals for a median difference.

**Multiple comparisons.** Testing $`m`$ hypotheses at level $`\alpha`$ each makes a false positive likely: $`P(\text{at least one})=1-(1-\alpha)^m`$ (40 % for $`m=10`$). Corrections for sorted p-values $`p_{(1)}\le\dots\le p_{(m)}`$:

```math
\text{Bonferroni: }m\,p_{(k)};\qquad
\text{Holm: }\max_{j\le k}\,(m-j+1)\,p_{(j)};\qquad
\text{Benjamini–Hochberg: }\min_{j\ge k}\ \tfrac{m}{j}\,p_{(j)}
```

(all capped at 1). Bonferroni and Holm control the **family-wise error rate** (probability of any false rejection); Holm is never less powerful than Bonferroni (Problem P19.7). Benjamini–Hochberg controls the **false discovery rate** (expected share of false rejections among the rejections) and is more liberal.

**Power and sample size.** To detect a mean difference $`\delta`$ between two groups with standard deviation $`\sigma`$ at level $`\alpha`$ and power $`1-\beta`$: $`n=2\bigl((z_{1-\alpha/2}+z_{1-\beta})\,\sigma/\delta\bigr)^2`$ runs per group.

### 4.6 Performance profiles

For solvers $`s`$ and problems $`p`$ with cost $`c_{ps}`$ (length, time): $`r_{ps}=c_{ps}/\min_{s'}c_{ps'}\ge1`$ and $`\rho_s(\tau)=\frac1{|P|}\#\{p:r_{ps}\le\tau\}`$ (Dolan–Moré 2002). $`\rho_s(1)`$ is the fraction of problems on which $`s`$ is best; $`\rho_s(\tau)`$ for large $`\tau`$ is its robustness. The curves show the whole distribution, so they are less sensitive to a few extreme problems than a table of means.

### 4.7 Reproducibility

* **Seeds:** record one master seed and derive independent streams with `SeedSequence(master).spawn(k)`; never share one generator between methods in parallel runs.
* **Instances:** archive the files, or the generator and seeds, plus a **hash** (SHA-256) of each instance so that "the same instance" is verifiable.
* **Software and hardware:** versions of Python and every library, solver versions, CPU model, operating system — an **environment manifest**.
* **Tolerances and limits:** solver gap tolerance, feasibility tolerance, time limit, thread count — these change results (Example 19.6).
* **One command** (`run_all`) that regenerates every table and figure; raw results stored, not only summaries; code and data archived with a permanent identifier (for example Zenodo).
* **Verify before you measure:** check the implementation against an exact result or a second implementation (Chapters 16–17 did).

### 4.8 Reporting standards

Following Barr et al. (1995) and Johnson (2002), report: the **purpose** of the experiment; **instances** (source, size, hashes); **algorithm** descriptions and parameters (and how they were set); **budget**; **number of runs and seeds**; **reference values**; **hardware and software**; **raw and summary results with variability**; **statistical tests with corrected p-values and effect sizes**; and the **limits** of the conclusion. A one-page structure is given in [Mini-Paper-Template](Mini-Paper-Template).

### 4.9 Derivations

**(a) Moments of the signed-rank statistic.** Under "no effect" each rank $`k\in\{1,\dots,n\}`$ belongs to the positive sum independently with probability $`\tfrac12`$, so $`W^+=\sum_{k=1}^nk\,I_k`$ with independent $`I_k\sim\text{Bernoulli}(\tfrac12)`$. Therefore

```math
E[W^+]=\tfrac12\sum_{k=1}^nk=\frac{n(n+1)}4,\qquad
\mathrm{Var}(W^+)=\tfrac14\sum_{k=1}^nk^2=\frac{n(n+1)(2n+1)}{24}.
```

For $`n=8`$: mean $`18`$, variance $`51`$ (confirmed by enumerating all $`2^8=256`$ sign patterns). For large $`n`$ the normal approximation $`z=(W^+-n(n+1)/4)/\sqrt{n(n+1)(2n+1)/24}`$ is used; for $`n\le20`$ or so, use the exact distribution.

**(b) Bonferroni.** Let $`A_i`$ be the event "hypothesis $`i`$ (a true null) is rejected at level $`\alpha/m`$". By the union bound $`P(\bigcup A_i)\le\sum P(A_i)\le m\cdot\alpha/m=\alpha`$, whatever the dependence between the tests — hence "multiply every p-value by $`m`$". Without correction the probability of at least one false rejection among $`m`$ independent tests is $`1-(1-\alpha)^m`$: $`0.226`$ for $`m=5`$, $`0.401`$ for $`m=10`$ at $`\alpha=0.05`$.

**(c) Sample size for two means.** Test $`H_0:\delta=0`$ with the statistic $`\bar d/(\sigma\sqrt{2/n})`$. It is rejected when $`|\bar d|>z_{1-\alpha/2}\,\sigma\sqrt{2/n}`$. If the true difference is $`\delta`$, $`\bar d\sim N(\delta,\sigma^2\cdot2/n)`$, and power $`1-\beta`$ requires $`\delta-z_{1-\alpha/2}\sigma\sqrt{2/n}\ge z_{1-\beta}\,\sigma\sqrt{2/n}`$, so

```math
n\ \ge\ 2\Big(\frac{(z_{1-\alpha/2}+z_{1-\beta})\,\sigma}{\delta}\Big)^2 .
```

**(d) Why the Miller–Tucker–Zemlin constraints remove subtours.** Variables $`x_{ij}\in\{0,1\}`$ ($`i\to j`$ used), each city entered and left once, plus order variables $`u_i`$ for $`i=2,\dots,n`$ and

```math
u_i-u_j+(n-1)\,x_{ij}\le n-2\qquad(i\ne j;\ i,j\ge2).
```

*A genuine tour satisfies them:* number the cities $`2,\dots,n`$ by their position on the tour, $`u_i\in\{1,\dots,n-1\}`$. If $`x_{ij}=1`$ then $`u_j=u_i+1`$ and the left side is $`-1+(n-1)=n-2`$ ✓; if $`x_{ij}=0`$ the left side is $`u_i-u_j\le(n-1)-1=n-2`$ ✓. *A subtour is excluded:* suppose a cycle $`i_1\to i_2\to\dots\to i_k\to i_1`$ not through city 1 used only edges with $`x=1`$. Each edge forces $`u_{i_{r+1}}\ge u_{i_r}+1`$ (from $`u_i-u_j+(n-1)\le n-2`$), and adding the $`k`$ inequalities around the cycle gives $`0\ge k`$ — a contradiction. $`\blacksquare`$

## 5. Worked numerical examples

### Example 19.1 — Instances, generators and hashes

The capstone uses **random Euclidean TSP instances**: $`n`$ cities with coordinates uniform in $`[0,100]^2`$, instance $`k`$ of size $`n`$ generated from seed $`1000+10n+k`$ (`random_instance`). To make "the same instance" checkable the SHA-256 hash of the coordinate array is stored:

| Instance (n, k) | SHA-256 of coordinates (first 16 hex) | optimum |
|---|---|---|
| (8, 0) | `9723ef22fa854a9f` | 270.704 |
| (8, 1) | `84085aa0588138e0` | 264.441 |
| (8, 2) | `7580b3ae84adec98` | 266.798 |
| (8, 3) | `8198e40fdae7121e` | 225.631 |

Anyone regenerating the instances with the same NumPy version must get the same hashes (NumPy guarantees stream stability for `default_rng` within a version family, but the manifest records the version in case it ever changes). Instances were generated for sizes 8, 10, 12, 14 and 16 (4 each, 20 in all); their exact optima are verified in Example 19.7.

### Example 19.2 — Design: how many runs are enough?

Chapter 16 used 30 runs per method. Was that enough? The run-to-run standard deviation of the 40-city annealing tour length is $`\sigma=6.42`$ units (30 runs). With $`\alpha=0.05`$ and power 0.8, $`z_{0.975}+z_{0.8}=2.8016`$:

| difference to detect (tour-length units) | as % of the optimum (≈ 508.5) | runs needed per method |
|---|---|---|
| 2 | 0.39 % | 162 |
| 3 | 0.59 % | 72 |
| 5 | 0.98 % | 26 |
| 8 | 1.57 % | 10 |
| 12 | 2.36 % | 4 |

![Figure 19.2](images/fig19_power.png)

*Figure 19.2 — runs needed for 80 % power. Halving the detectable difference quadruples the runs.*

**Reading.** With 30 runs per method the smallest difference reliably detected is $`2.8016\,\sigma\sqrt{2/30}=4.64`$ units (0.9 % of the tour length). Chapter 16's comparisons (differences of 7–93 units) were far above this, so 30 runs sufficed *there*; it would not have sufficed to separate methods differing by 2 units (162 runs needed). **Decide the number of runs from the effect size you care about, before the experiment.**

### Example 19.3 — One instance, many comparisons: tests, effect sizes, corrections

Data: the 30 runs of each method on the 40-city instance of Chapter 16. SA is compared with each of the other four methods — four tests:

| Comparison (40 cities, 30 runs each) | Mann–Whitney p | Welch t p | Vargha–Delaney $`A_{12}`$ | Cliff's $`\delta`$ | Holm-adjusted p |
|---|---|---|---|---|---|
| SA vs multistart 2-opt | 2.0e-06 | 2.4e-07 | 0.142 | -0.716 | 6.0e-06 |
| SA vs tabu search | 1.5e-05 | 1.2e-05 | 0.174 | -0.651 | 3.1e-05 |
| SA vs VNS | 1.2e-04 | 1.7e-04 | 0.210 | -0.580 | 1.2e-04 |
| SA vs genetic algorithm | 3.0e-11 | 8.1e-15 | 0.000 | -1.000 | 1.2e-10 |

* Independent runs on one instance: **Mann–Whitney** (rank-based) and **Welch's $`t`$** agree to within an order of magnitude and all p-values are below $`2\times10^{-4}`$ here.
* **Effect sizes:** $`A_{12}`$ close to 0 means SA's tours are almost always shorter than the other method's; Cliff's $`\delta`$ near $`-1`$ says the same. With such separation the p-value hardly matters; with $`A_{12}`$ near 0.5 a small p-value from many runs would not matter either — report both.
* **Median difference** SA − VNS: -9.43 (bootstrap 95 % interval [-12.64, -4.08] from resampling 30 runs of each method).
* **Correction.** Four tests, so Holm multiplies the sorted p-values by 4, 3, 2, 1; every comparison stays significant.

**How the corrections work when p-values are close to 0.05** — five hypotheses with raw p-values 0.001, 0.011, 0.014, 0.030, 0.045:

**Worked numerical, step by step — Ex 19.3: Multiple-comparison corrections, by hand**

**Given.** $`m=5`$ tests with sorted raw p-values $`0.001,\ 0.011,\ 0.014,\ 0.030,\ 0.045`$,  $`\alpha=0.05`$

**Step 1 —** Bonferroni: multiply every p by m = 5

adjusted: 0.005, 0.055, 0.070, 0.150, 0.225  ⇒ only the first is below 0.05

**Step 2 —** Holm: multiply the k-th smallest by (m − k + 1), keep the running maximum

$`5(0.001)=0.005,\ 4(0.011)=0.044,\ 3(0.014)=0.042\to0.044,\ 2(0.030)=0.060,\ 0.045\to0.060`$

Holm adjusted: 0.005, 0.044, 0.044, 0.060, 0.060  ⇒ three below 0.05

**Step 3 —** Benjamini–Hochberg (controls the false-discovery rate)

adjusted: 0.0050, 0.0233, 0.0233, 0.0375, 0.0450  ⇒ all five below 0.05

> **Result.** reject: Bonferroni 1, Holm 3, Benjamini–Hochberg 5 (of the 5 hypotheses)

| Hypothesis (sorted) | raw p | Bonferroni | Holm | Benjamini–Hochberg |
|---|---|---|---|---|
| H1 | 0.001 | 0.005 | 0.005 | 0.0050 |
| H2 | 0.011 | 0.055 | 0.044 | 0.0233 |
| H3 | 0.014 | 0.070 | 0.044 | 0.0233 |
| H4 | 0.030 | 0.150 | 0.060 | 0.0375 |
| H5 | 0.045 | 0.225 | 0.060 | 0.0450 |

### Example 19.4 — Many instances: paired tests and the Friedman test

When the question is "which method is better **on this class of instances**", the 12 instances (n = 30, Chapter 16, 10 runs each; instance mean lengths) are the sample, and the analysis is **paired by instance**. Per instance, SA minus method $`X`$ in mean tour length; Wilcoxon signed-rank by hand for eight such differences:

**Worked numerical, step by step — Ex 19.4: Wilcoxon signed-rank, by hand**

**Given.** 8 paired differences $`d_i`$ = (method A) − (method B) in tour length: $`3.1,\,-0.4,\,2.2,\,5.0,\,-1.5,\,0.9,\,2.8,\,4.1`$

**Step 1 —** rank the absolute values (smallest = 1)

$`|d|`$ sorted: 0.4(1) 0.9(2) 1.5(3) 2.2(4) 2.8(5) 3.1(6) 4.1(7) 5.0(8)

**Step 2 —** add the ranks of the negative and of the positive differences

$`W^-=1+3=4`$,  $`W^+=2+4+5+6+7+8=32`$  (check: $`36`$ total)

**Step 3 —** compare the smaller sum with the exact distribution

only 7 of the $`2^8=256`$ sign patterns give $`W\leq4`$ $`\Rightarrow`$ two-sided $`p=2\times7/256=0.0547`$

**Check.** scipy.stats.wilcoxon gives $`p=0.0547`$ $`\checkmark`$

> **Result.** $`W=4`$, $`p=0.055>0.05`$: not significant (borderline)

Results for the 12 instances:

| Paired comparison over 12 instances | paired t p | Wilcoxon p | Holm-adjusted Wilcoxon p |
|---|---|---|---|
| SA vs multistart 2-opt | 0.6487 | 0.7334 | 1.0000 |
| SA vs tabu search | 0.3809 | 0.5186 | 1.0000 |
| SA vs VNS | 0.1552 | 0.2036 | 0.6108 |
| SA vs genetic algorithm | 0.0000 | 0.0005 | 0.0020 |

**Friedman test** across the five methods: χ² = 26.33, p = 2.7e-05; mean ranks:

| Method | mean rank over 12 instances (1 = shortest tours) |
|---|---|
| multistart 2-opt | 2.83 |
| simulated annealing | 2.67 |
| tabu search | 2.58 |
| VNS | 1.92 |
| genetic algorithm | 5.00 |

**Reading.** Friedman rejects "all methods equal", but the pairwise Holm-adjusted tests show that only the GA differs from SA: SA, VNS, tabu search and multistart cannot be separated on these 12 instances at 20 000 evaluations. The signed-rank test and the paired $`t`$-test agree. With 12 instances the test has little power, so "not significant" means *not shown*, not *equal*.

**Why Chapter 16 used two tests.** Four methods on one instance gave independent runs (Mann–Whitney, Example 19.3); the same methods across 12 instances give paired results (Wilcoxon). Using the wrong one wastes power (an unpaired test on paired data) or overstates evidence (a paired test on unrelated pairs, or runs treated as independent instances).

### Example 19.5 — Summarising run times and comparing exact methods

Solution times of the integer program (MTZ formulation, HiGHS) over the 25 instances solved exactly in this chapter (20 capstone instances of 8–16 cities plus five of 20–40 cities):

| Summary of the 25 MILP solution times (s) | value |
|---|---|
| arithmetic mean | 4.08 |
| geometric mean (no shift) | 0.410 |
| shifted geometric mean, shift 1 s | 1.31 |
| shifted geometric mean, shift 10 s | 2.64 |
| median | 0.33 |
| maximum | 42.2 |

The arithmetic mean is dominated by the 40-city run; the plain geometric mean by the many instances solved in 0.02–0.2 s; the shifted geometric mean (shift 10 s, the MIPLIB convention) gives a stable summary. Comparing the two exact methods on the 20 small instances by performance ratio: Held–Karp is fastest on **18** instances, the integer program on only **2** (two 14-city instances that branch-and-bound happened to solve in 0.02–0.03 s). Held–Karp's time grows by a factor of about 5 for every two extra cities (its $`n^22^n`$ growth: 0.18 s at 14 cities, 0.96 s at 16), whereas the integer program's time is erratic (0.02 to 5.3 s among the 14- and 16-city instances) because branch-and-bound effort depends on the instance, not only on its size. Extrapolating the dynamic program's growth puts its crossover with the integer program (1 s at 20 cities) somewhere between 16 and 20 cities — an extrapolation, not a measurement, since Held–Karp was not run beyond 16 cities.

### Example 19.6 — Reproducibility: seeds, tolerances, manifest

**(a) Seed sensitivity.** The whole 30-run annealing experiment of Chapter 16 (40 cities, 20 000 evaluations) is repeated with 20 different **master seeds** (each spawning 30 independent seeds):

![Figure 19.4](images/fig19_seeds.png)

*Figure 19.4 — the 30-run mean gap ranges from 1.11 % to 2.28 % (average 1.70 %, standard deviation 0.36 percentage points). The value 1.12 % reported in Chapter 16 (seeds 0–29) lies at the favourable end.*

All 20 of 20 values stay below VNS's 2.53 % (Chapter 16), so the ranking SA < VNS survives; but the second decimal of a 30-run mean is noise. **A difference between two means is credible only if it is large compared with this seed-to-seed spread.**

**(b) Solver tolerances and time limits.** The 30-city instance (optimum 486.27) solved by the integer program with different settings:

| `mip_rel_gap` | time limit (s) | solver status | tour length | above true optimum | reported gap | time (s) |
|---|---|---|---|---|---|---|
| 0.0 | 120 | optimal | 486.27 | 0.00 % | 0.0 % | 14.1 |
| 0.01 | 120 | optimal | 486.27 | 0.00 % | 1.0 % | 10.1 |
| 0.05 | 120 | optimal | 498.16 | 2.45 % | 5.0 % | 5.0 |
| 0.2 | 120 | optimal | 583.27 | 19.95 % | 19.1 % | 2.0 |
| 0.0 | 1.0 | time limit, no tour | — | — | — | 1.0 |
| 0.0 | 3.0 | time limit, incumbent | 552.41 | 13.60 % | 14.6 % | 3.0 |

(Status *optimal* here means optimal **within the requested gap tolerance**.) A relative gap tolerance of 5 % returned a tour 2.4 % above the optimum (in 5 s instead of 14 s); 20 % returned a tour 20 % above; a 3-second limit returned a tour 13.6 % above the optimum (with a certified lower bound); a 1-second limit returned nothing. Tolerances and limits are part of the experiment and must be reported; "the solver found the optimum" is meaningful only for a zero gap tolerance and a status of *optimal*.

**(c) Environment manifest** recorded by `environment_manifest()` for this build:

```json
{
  "python": "3.12.3",
  "platform": "Linux-6.18.44-fc-v4990-x86_64-with-glibc2.39",
  "numpy": "2.5.4",
  "scipy": "1.18.1",
  "statsmodels": "0.15.0",
  "matplotlib": "3.11.2"
}
```

### Example 19.7 — Capstone: exact methods against metaheuristics

**Question.** At a budget of 10 000 evaluations, how close do the five metaheuristics of Chapter 16 come to the exact optimum of small TSPs, and how does the cost of the exact methods grow?

**Design.** 20 random Euclidean instances (5 sizes × 4 instances, seeds in Example 19.1); exact optimum by **two independent methods** — Held–Karp dynamic programming (Chapter 16) and the MTZ integer program (Chapter 7 style) — which agree to $`10^{-6}`$ on every instance, so the reference values are verified; metaheuristics with the defaults of Chapter 16 (parameters tuned there on a different instance), 10 000 evaluations, 20 runs per method and instance from `SeedSequence(2024).spawn(20)`; analysis paired by instance.

**Results by instance size** (cell: mean gap to optimum / share of runs that reached the optimum, over 4 instances × 20 runs):

| cities | Held–Karp (s) | MILP (s) | multistart 2-opt: gap / optimum found | simulated annealing: gap / optimum found | tabu search: gap / optimum found | VNS: gap / optimum found | genetic algorithm: gap / optimum found |
|---|---|---|---|---|---|---|---|
| 8 | 0.001 | 0.04 | 0.00 % / 100 % | 0.00 % / 100 % | 0.00 % / 100 % | 0.00 % / 100 % | 0.00 % / 100 % |
| 10 | 0.005 | 0.17 | 0.00 % / 100 % | 0.00 % / 100 % | 0.00 % / 100 % | 0.00 % / 100 % | 0.10 % / 91 % |
| 12 | 0.032 | 0.20 | 0.00 % / 100 % | 0.00 % / 100 % | 0.03 % / 99 % | 0.00 % / 100 % | 0.26 % / 95 % |
| 14 | 0.179 | 0.74 | 0.00 % / 100 % | 0.00 % / 100 % | 0.00 % / 100 % | 0.00 % / 100 % | 1.34 % / 74 % |
| 16 | 0.962 | 3.17 | 0.00 % / 100 % | 0.04 % / 96 % | 0.00 % / 100 % | 0.00 % / 100 % | 4.50 % / 38 % |

| Method | mean gap over 20 instances | median gap | runs reaching the optimum (400 per method) | mean time per run (s) |
|---|---|---|---|---|
| multistart 2-opt | 0.00 % | 0.00 % | 100.0 % | 0.012 |
| simulated annealing | 0.01 % | 0.00 % | 99.2 % | 0.029 |
| tabu search | 0.01 % | 0.00 % | 99.8 % | 0.014 |
| VNS | 0.00 % | 0.00 % | 100.0 % | 0.012 |
| genetic algorithm | 1.24 % | 0.16 % | 79.5 % | 0.410 |

![Figure 19.8](images/fig19_success.png)

*Figure 19.8 — share of runs reaching the exact optimum.*

**Statistics.** Friedman test on the mean gaps of the 20 instances: χ² = 26.7, p = 2.3e-05. Pairwise Wilcoxon signed-rank tests (10 pairs) with corrections; where all differences are zero the p-value is 1:

| Pair | Wilcoxon p (raw) | Holm | Benjamini–Hochberg | mean difference in gap (points) |
|---|---|---|---|---|
| multistart 2-opt vs simulated annealing | 2.3e-01 | 9.4e-01 | 3.3e-01 | -0.01 |
| multistart 2-opt vs tabu search | 1.1e-01 | 6.7e-01 | 1.9e-01 | -0.01 |
| multistart 2-opt vs VNS | 1.0e+00 | 1.0e+00 | 1.0e+00 | +0.00 |
| multistart 2-opt vs genetic algorithm | 6.5e-04 | 5.9e-03 | 1.9e-03 | -1.24 |
| simulated annealing vs tabu search | 4.4e-01 | 1.0e+00 | 5.6e-01 | +0.00 |
| simulated annealing vs VNS | 6.4e-01 | 1.0e+00 | 7.1e-01 | +0.01 |
| simulated annealing vs genetic algorithm | 7.8e-04 | 6.2e-03 | 1.9e-03 | -1.23 |
| tabu search vs VNS | 1.2e-01 | 6.7e-01 | 1.9e-01 | +0.01 |
| tabu search vs genetic algorithm | 7.8e-04 | 6.2e-03 | 1.9e-03 | -1.23 |
| VNS vs genetic algorithm | 5.3e-04 | 5.3e-03 | 1.9e-03 | -1.24 |

![Figure 19.3](images/fig19_multi.png)

*Figure 19.3 — the ten p-values and their Bonferroni, Holm and Benjamini–Hochberg adjustments. Only the four pairs that involve the genetic algorithm stay below 0.05 after correction.*

![Figure 19.6](images/fig19_profile.png)

*Figure 19.6 — performance profile (ratio of mean tour length to the optimum, 20 instances): four methods are at ratio 1.00 almost everywhere; the GA needs ratios up to about 1.08 to cover all instances.*

**Run time of the exact methods.**

![Figure 19.5](images/fig19_runtime.png)

*Figure 19.5 — Held–Karp, the integer program and annealing against the number of cities: the heuristic has a flat, budget-controlled cost; the exact methods grow with size.*

**Beyond 16 cities** (one instance per size, so descriptive only): optimum by integer program (status *optimal* in every case), 20 runs per method at 20 000 evaluations:

| cities | optimum (MILP) | MILP time (s) | multistart 2-opt: gap / optimum found | simulated annealing: gap / optimum found | tabu search: gap / optimum found | VNS: gap / optimum found |
|---|---|---|---|---|---|---|
| 20 | 380.70 | 1.0 | 0.00 % / 100 % | 0.11 % / 95 % | 0.00 % / 100 % | 0.00 % / 100 % |
| 25 | 425.14 | 14.1 | 0.00 % / 95 % | 0.33 % / 90 % | 0.18 % / 65 % | 0.08 % / 95 % |
| 30 | 486.27 | 15.7 | 0.49 % / 25 % | 0.62 % / 35 % | 1.64 % / 5 % | 0.30 % / 30 % |
| 35 | 456.59 | 11.9 | 1.19 % / 50 % | 1.72 % / 35 % | 2.55 % / 10 % | 1.15 % / 55 % |
| 40 | 487.68 | 42.2 | 2.22 % / 0 % | 1.69 % / 10 % | 2.57 % / 0 % | 1.92 % / 10 % |

**Reading.**

* **At 8–16 cities the experiment cannot discriminate between multistart 2-opt, VNS, tabu search and SA** — they reach the optimum in 99–100 % of the runs (a **ceiling effect**): a small instance set was chosen so that exact optima exist, and it turned out too easy. Only the GA, which has no local search, differs (80 % success).
* **Differences appear as $`n`$ grows** (table above): at 30 and 35 cities VNS has the smallest gap and tabu search the largest; at 40 cities annealing is best. With one instance per size this is a *hint*, not a result; a proper study needs many instances per size (Problem P19.9).
* **Exact methods are practical to about 40 cities here** (integer program: 1 s at 20 cities, 12–42 s at 30–40 cities) — more than 'heuristics are needed for any realistic TSP' suggests; the heuristic's advantage is for larger or more complex problems, or for time-critical settings.
* **Audit of Chapter 16.** The integer program also solves Chapter 16's 40-city instance: optimum **508.52** (32 s, status optimal), exactly the 'best known' tour of that chapter. Its gaps are therefore gaps to the true optimum, and the 1-tree lower bound of 498.8 was loose by about 2 %.

### Example 19.8 — The exact null distribution of the signed-rank statistic ($`n=8`$)

**Step 1 — Sign patterns.** With no effect each of the $`2^8=256`$ assignments of "+" or "−" to the ranks $`1,\dots,8`$ is equally likely; $`W^+`$ is the sum of the ranks with "+".

**Step 2 — Count patterns with small $`W=\min(W^+,W^-)`$.** Subsets of $`\{1,\dots,8\}`$ with sum $`\le4`$: sum 0: $`\emptyset`$ (1 subset); sum 1: $`\{1\}`$ (1); sum 2: $`\{2\}`$ (1); sum 3: $`\{3\},\{1,2\}`$ (2); sum 4: $`\{4\},\{1,3\}`$ (2). Total **7** subsets.

**Step 3 — p-values.** $`P(W^-\le4)=7/256=0.0273`$; two-sided $`p=2\times7/256=0.0547`$ (the example of Example 19.4 with $`W^-=4`$). The smallest possible $`W`$ values give $`p=2/256=0.0078`$ ($`W=0`$) and $`4/256=0.0156`$ ($`W=1`$), and $`W\le3`$ gives $`2\times5/256=0.039`$: **the 5 % critical value for $`n=8`$ is $`W\le3`$**.

**Step 4 — Moments and normal approximation.** Mean $`=18`$, variance $`=51`$ (derivation (a)). For $`W=4`$: $`z=(4-18)/\sqrt{51}=-1.96`$, two-sided normal p-value $`0.050`$ — close to, but not equal to, the exact 0.0547: the approximation is already acceptable at $`n=8`$ but not exact.

> **Result.** Exact $`p=7/128=0.0547`$; normal approximation $`p=0.050`$; critical value $`W\le3`$. Enumeration gives mean 18 and variance 51, as derived.

### Example 19.9 — The Miller–Tucker–Zemlin constraints on a four-city tour

Cities 1–4, $`n=4`$, so the constraints read $`u_i-u_j+3x_{ij}\le2`$ for $`i,j\in\{2,3,4\}`$, $`i\ne j`$.

**Step 1 — A tour.** $`1\to2\to3\to4\to1`$: $`u_2=1,\ u_3=2,\ u_4=3`$. Used edges among cities 2–4: $`x_{23}=x_{34}=1`$. Check: $`u_2-u_3+3=1-2+3=2\le2`$ ✓ (tight), $`u_3-u_4+3=2-3+3=2\le2`$ ✓ (tight). Unused edge, e.g. $`x_{24}=0`$: $`u_2-u_4=1-3=-2\le2`$ ✓; $`x_{42}=0`$: $`u_4-u_2=2\le2`$ ✓.

**Step 2 — A subtour that must be excluded.** Suppose cities 2 and 3 form their own loop, $`x_{23}=x_{32}=1`$ (and 1, 4 form another). The constraints for the two used edges are

```math
u_2-u_3+3\le2\ \Rightarrow\ u_2-u_3\le-1,\qquad u_3-u_2+3\le2\ \Rightarrow\ u_3-u_2\le-1 .
```

Adding gives $`0\le-2`$, impossible: **no values $`u_2,u_3`$ exist**, so the integer program cannot choose this subtour.

**Step 3 — Size and use.** $`n(n-1)`$ binary variables and $`n-1`$ continuous ones; $`2n+(n-1)(n-2)`$ constraints. For $`n=14`$: $`14\cdot13=182`$ binaries plus 13 continuous variables (195 in all) and $`2\cdot14+13\cdot12=184`$ constraints. HiGHS solved the 14-city instances in 0.02–2.6 s (Example 19.5) and the 40-city instance of Chapter 16 in 32 s, proving $`L^*=508.52`$ there.

> **Result.** The MTZ rows are tight along a tour (the $`u`$'s count the visiting order) and infeasible for any subtour not through city 1.

## 6. Computational implementation

**Python (NumPy/SciPy)** — `code/exp_tools.py`

```python
import numpy as np
from exp_tools import (tsp_mtz, holm, bonferroni, benjamini_hochberg, vargha_delaney_a12, cliffs_delta,
                       bootstrap_ci, wilson_ci, n_per_group, shifted_geomean, spawn_seeds, sha256_array, environment_manifest)
from meta_tools import euclid, random_instance, held_karp, sa

P = random_instance(14, 1000 + 10 * 14 + 0); D = euclid(P)
opt = tsp_mtz(D, time_limit=60, mip_rel_gap=0.0)           # exact integer program (status 0 = optimal)
assert abs(opt["length"] - held_karp(D)[0]) < 1e-6         # second, independent exact method
seeds = spawn_seeds(2024, 20)                              # 20 independent streams from one master seed
L = [sa(D, np.random.default_rng(s), 10000)[0] for s in seeds]
print(sha256_array(P)[:16], environment_manifest())        # instance hash, environment manifest

p = np.array([0.001, 0.011, 0.014, 0.030, 0.045])
print(holm(p), bonferroni(p), benjamini_hochberg(p))       # adjusted p-values
print(n_per_group(sd=6.42, delta=3.0))                     # runs per group for 80 % power
```

The derivations and hand-worked numericals of Sections 4–5 (exact fractions, tables, identities) are checked by `code/derivation_checks.py`; all its assertions pass.

**Verified output** (`python code/ch19_examples.py`; experiments are run once with `python code/ch19_experiment.py capstone_a|capstone_ga|scaling <n>|tests|repro|seeds` and cached):

```
--- environment manifest: {'python': '3.12.3', 'platform': 'Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39', 'numpy': '2.5.4', 'scipy': '1.18.1', 'statsmodels': '0.15.0', 'matplotlib': '3.11.2'}
--- capstone: 20 TSP instances (8-16 cities), exact optimum by Held-Karp AND by MTZ-MILP (equal to 1e-6 on every instance; checked by assertion in the experiment)
mean gap per method (%): {'multistart 2-opt': -0.0, 'simulated annealing': 0.008, 'tabu search': 0.005, 'VNS': -0.0, 'genetic algorithm': 1.24}
success rate per method: {'multistart 2-opt': 1.0, 'simulated annealing': 0.992, 'tabu search': 0.997, 'VNS': 1.0, 'genetic algorithm': 0.795}
Friedman across 20 instances: FriedmanchisquareResult(statistic=np.float64(26.69333333333331), pvalue=np.float64(2.2928060699603846e-05))
pairwise Wilcoxon raw / Holm: [0.234321, 0.111769, 1.0, 0.000655, 0.444587, 0.63787, 0.000776, 0.116664, 0.000776, 0.000531] [0.937284, 0.670612, 1.0, 0.005895, 1.0, 1.0, 0.006211, 0.670612, 0.006211, 0.005312]
scaling n=20: MILP optimum 380.701 (status 0, 1.0 s); mean lengths {'multistart 2-opt': 380.7, 'simulated annealing': 381.1, 'tabu search': 380.7, 'VNS': 380.7}
scaling n=25: MILP optimum 425.142 (status 0, 14.1 s); mean lengths {'multistart 2-opt': 425.15, 'simulated annealing': 426.54, 'tabu search': 425.9, 'VNS': 425.47}
scaling n=30: MILP optimum 486.269 (status 0, 15.7 s); mean lengths {'multistart 2-opt': 488.67, 'simulated annealing': 489.27, 'tabu search': 494.23, 'VNS': 487.75}
scaling n=35: MILP optimum 456.585 (status 0, 11.9 s); mean lengths {'multistart 2-opt': 462.02, 'simulated annealing': 464.43, 'tabu search': 468.23, 'VNS': 461.84}
scaling n=40: MILP optimum 487.678 (status 0, 42.2 s); mean lengths {'multistart 2-opt': 498.51, 'simulated annealing': 495.9, 'tabu search': 500.19, 'VNS': 497.02}
Chapter 16's 40-city instance (random_instance(40, 2)) solved exactly by MILP: optimum 508.5184 (status optimal, 32 s) = Chapter 16 best-known 508.52; Held-Karp 1-tree lower bound 498.79
SA mean gap over 20 master seeds: range 1.11 2.28 mean 1.7 sd 0.36
MILP tolerance table: [(0.0, 120, 0, 486.27), (0.01, 120, 0, 486.27), (0.05, 120, 0, 498.16), (0.2, 120, 0, 583.27), (0.0, 1.0, 1, None), (0.0, 3.0, 1, 552.41)]
tests (size/power): {'normal': {'0.0': {'t': 0.0464, 'wilcoxon': 0.0398}, '0.5': {'t': 0.3434, 'wilcoxon': 0.3054}}, 'skewed, mean 0 but median below 0 (not a valid null)': {'0.0': {'t': 0.156, 'wilcoxon': 0.1744}, '0.5': {'t': 0.0496, 'wilcoxon': 0.0492}}, 'heavy tails (t, 3 df)': {'0.0': {'t': 0.0426, 'wilcoxon': 0.0418}, '0.5': {'t': 0.2182, 'wilcoxon': 0.2266}}, 'contaminated normal (10 % of values sd 10)': {'0.0': {'t': 0.0214, 'wilcoxon': 0.0378}, '0.5': {'t': 0.1752, 'wilcoxon': 0.2376}}}
runs needed for 80 % power, sd 6.42: [[2, 161.71542128580003], [3, 71.87352057146668], [5, 25.87446740572801], [8, 10.107213830362502], [12, 4.492095035716668]]
--- hand checks
Wilcoxon worked-example data: W- = 4.0  exact p = 0.0546875 = 7/128 = 0.0546875
Bonferroni [0.005, 0.055, 0.07, 0.15, 0.225]  Holm [0.005, 0.044, 0.044, 0.06, 0.06]  BH [0.005, 0.0233, 0.0233, 0.0375, 0.045]
```

**Other tools.** [SciPy](https://docs.scipy.org/doc/scipy/reference/stats.html) (`wilcoxon`, `mannwhitneyu`, `friedmanchisquare`, `ttest_rel`), [scikit-posthocs](https://scikit-posthocs.readthedocs.io/) (post-hoc tests after Friedman), [pingouin](https://pingouin-stats.org/), [irace](https://mlopez-ibanez.github.io/irace/) and [SMAC](https://automl.github.io/SMAC3/) (automatic algorithm configuration), [Sacred](https://sacred.readthedocs.io/), [MLflow](https://mlflow.org/) and [DVC](https://dvc.org/) (experiment tracking), [Snakemake](https://snakemake.readthedocs.io/) (workflow), Docker/conda (environments), [Zenodo](https://zenodo.org/) (archiving). Only SciPy was run in the build environment.

---

## 7. Interpretation

* **A comparison is a statement about a population:** instances (unit of analysis), a budget and a metric. Conclusions do not travel beyond them (Example 19.7: small instances cannot separate four methods).
* **Seeds are part of the sample.** A 30-run mean has its own sampling error (Example 19.6a); differences smaller than about two seed-to-seed standard deviations are noise.
* **p-values answer only "could this be chance?"** — effect sizes, intervals and practical relevance answer "does it matter?"
* **Corrections matter** as soon as several comparisons are made; say which family of hypotheses you correct over.
* **Exact methods are the ground truth where they exist**: use them to verify heuristics and to audit earlier claims — the audit of Chapter 16 took one integer program.
* **Reproducibility is a design property**, not an afterthought: seeds, hashes, manifest and a one-command rerun cost little if built in from the start.

## 8. Limitations

* **Small, generated instances.** The capstone has 20 random Euclidean TSPs of 8–16 cities plus single instances up to 40; results on structured or large (TSPLIB-scale) instances may differ, and instance generators are not real-world data.
* **One problem, one budget, default parameters.** Rankings can change with budget (Chapter 16) and with tuning; the algorithms were tuned only on one other instance.
* **Tests assume more than they check:** Wilcoxon assumes symmetric differences; Mann–Whitney assumes independent runs; the Friedman test needs enough instances; with 12–20 instances power is limited.
* **Simulation of test properties** (Problem P19.8) uses only four distributions of differences and one sample size.
* **Hardware and timing:** run times are from a single sandbox machine and relative only; evaluation counts, not seconds, define budgets.
* **The MILP results depend on the solver** (HiGHS via SciPy) and its default settings; a commercial solver would be faster, but the optima are solver-independent.
* **Reproducibility is not guaranteed across library versions** even with seeds; the manifest records them but cannot freeze them (use containers for that).

---

## 9. Practice problems

> Each problem is followed immediately by its complete solution — try it first, then open **Show solution**.

### Level A — classroom

#### P19.1 — Find the flaws

A student reports: "SA is better than tabu search: on our 10 instances SA was better on 6 (best of 3 runs each, SA run for 60 s and tabu search for 20 s, parameters tuned on those 10 instances). The p-value of a $`t`$-test on all 30 runs is 0.03." List the design and analysis flaws.

<details><summary><b>Show solution</b></summary>

1. **Unequal budgets** (60 s versus 20 s) — the comparison is confounded with time.
2. **Best of 3 runs** instead of all runs — reporting the best run hides the spread and favours methods with high variance.
3. **Too few runs** per method and instance (3) to estimate a mean or success rate.
4. **Tuning on the test instances** — parameters adapted to the same 10 instances overstate performance on new ones; a separate tuning set is required.
5. **Wrong unit of analysis**: 30 runs of 10 instances are not 30 independent observations; the instance is the unit (paired, 10 pairs), so the $`t`$-test is invalid (pseudo-replication).
6. **Win count (6 of 10) is no test**; a sign test on 6/10 gives $`p=0.75`$, nowhere near significance.
7. **No reference value, spread, effect size or reproducibility information** (seeds, versions, hardware) reported.

**Check:** the claim "SA is better" is not supported by this design; it is at best an anecdote.

</details>

#### P19.2 — Wilcoxon signed-rank by hand

Paired differences (method A − method B, minimisation) on six instances: 1.2, −0.5, 2.0, 0.8, 3.1, 1.7. Compute $`W^+`$, $`W^-`$ and the exact two-sided p-value.

<details><summary><b>Show solution</b></summary>

**Step 1 — Ranks of $`|d|`$** (0.5, 0.8, 1.2, 1.7, 2.0, 3.1): 3, 1, 5, 2, 6, 4 in the order of the data (1.2→3, 0.5→1, 2.0→5, 0.8→2, 3.1→6, 1.7→4).

**Step 2 — Rank sums.** $`W^-=1`$ (the single negative difference, $`|{-0.5}|`$ has rank 1); $`W^+=2+3+4+5+6=20`$ (check: $`1+20=21=6\cdot7/2`$).

**Step 3 — Exact p.** Of the $`2^6=64`$ sign patterns, those with $`W\le1`$ are: no negatives ($`W=0`$) and only rank 1 negative ($`W=1`$): 2 patterns. Two-sided $`p=2\times2/64=0.0625`$.

**Conclusion:** $`p>0.05`$ although five of six differences are positive — with $`n=6`$ the smallest possible two-sided p-value is $`2/64=0.031`$, so the test has hardly any power.

</details>

#### P19.3 — Summarising run times

Three solvers' times on one instance family: 2 s, 30 s, 600 s. Compute the arithmetic mean, the geometric mean and the shifted geometric mean with shift 10 s.

<details><summary><b>Show solution</b></summary>

**Arithmetic mean** $`=(2+30+600)/3=210.7`$ s — dominated by the 600 s.

**Geometric mean** $`=(2\cdot30\cdot600)^{1/3}=33.0`$ s.

**Shifted geometric mean (shift 10):** $`\ln(t+10)`$ = 2.4849, 3.6889, 6.4135, mean 4.1957; $`e^{4.1957}-10=`$ **56.4** s.

**Check:** the shifted mean lies between the geometric and arithmetic means, damping the influence of the very small value (2 s) that distorts the plain geometric mean.

</details>

### Level B — examination

#### P19.4 — Holm versus Bonferroni

Four raw p-values: 0.003, 0.012, 0.020, 0.040. Which hypotheses are rejected at $`\alpha=0.05`$ by Bonferroni, Holm and Benjamini–Hochberg?

<details><summary><b>Show solution</b></summary>

**Bonferroni** (×4): 0.012, 0.048, 0.080, 0.160 → the first two are below 0.05 (**two rejections**).

**Holm** ($`4\cdot0.003,\ 3\cdot0.012,\ 2\cdot0.020,\ 1\cdot0.040`$, running maximum): 0.012, 0.036, 0.040, 0.040 → all four adjusted values are below 0.05, so **all four are rejected**.

**Benjamini–Hochberg:** 0.0120, 0.0240, 0.0267, 0.0400 → all four rejected.

**Reading:** here Holm and BH both reject all four, Bonferroni only two; Holm's step-down reuses the information that earlier hypotheses were rejected.

**Check:** adjusted values are never smaller than raw values and Holm ≤ Bonferroni element-wise ✓.

</details>

#### P19.5 — Sample size

The run-to-run standard deviation is 6.42 tour-length units. How many runs per method are needed to detect a difference of 3 units with 80 % power at $`\alpha=0.05`$? What difference can 30 runs detect?

<details><summary><b>Show solution</b></summary>

**Step 1.** $`z_{0.975}+z_{0.8}=2.8016`$.

**Step 2.** $`n=2\,(2.8016\cdot6.42/3)^2=`$ **72** runs per method.

**Step 3.** With $`n=30`$: $`\delta=2.8016\cdot6.42\sqrt{2/30}=`$ **4.64** units.

**Check:** halving $`\delta`$ quadruples $`n`$ (3 → 72, 5 → 26 runs).

</details>

#### P19.6 — Performance profile by hand

Costs of three solvers on four problems (rows: problems; columns: solvers): $`\begin{pmatrix}10&12&30\\20&18&20\\5&5&10\\8&16&8\end{pmatrix}`$. Compute the ratios and $`\rho_s(\tau)`$ at $`\tau=1,1.5,2,3`$.

<details><summary><b>Show solution</b></summary>

**Step 1 — Ratios $`r_{ps}=c_{ps}/\min_sc_{ps}`$:**

| problem | solver 1 | solver 2 | solver 3 |
|---|---|---|---|
| P1 | 1.00 | 1.20 | 3.00 |
| P2 | 1.11 | 1.00 | 1.11 |
| P3 | 1.00 | 1.00 | 2.00 |
| P4 | 1.00 | 2.00 | 1.00 |

**Step 2 — Profile** (fraction of problems with $`r\le\tau`$):

| τ | ρ₁(τ) | ρ₂(τ) | ρ₃(τ) |
|---|---|---|---|
| 1.0 | 0.75 | 0.50 | 0.25 |
| 1.5 | 1.00 | 0.75 | 0.50 |
| 2.0 | 1.00 | 1.00 | 0.75 |
| 3.0 | 1.00 | 1.00 | 1.00 |

**Reading:** solver 1 is best (or tied) on 2 of 4 problems ($`\rho_1(1)=0.5`$) and within 1.5× on 3 of 4; solver 2 wins on one problem but is within 2× on all but one; solver 3 is best on 2 problems but is the least robust ($`\rho_3(2)=0.75`$). Which is "best" depends on whether wins or robustness matter.

**Check:** every profile is non-decreasing and reaches 1 when $`\tau`$ is at least the largest ratio (3.0) ✓.

</details>

### Level C — research

#### P19.7 — Prove that Holm's procedure controls the family-wise error rate

Let $`m`$ hypotheses be tested, $`m_0`$ of them true nulls, with valid p-values ($`P(p_i\le u)\le u`$ under a true null). Holm rejects $`H_{(1)},\dots,H_{(k)}`$ where $`k`$ is the largest index with $`p_{(j)}\le\alpha/(m-j+1)`$ for all $`j\le k`$. Show that the probability of rejecting at least one true null is at most $`\alpha`$, and that Holm rejects whatever Bonferroni rejects.

<details><summary><b>Show solution (proof, line by line)</b></summary>

**Step 1 — Setup.** Let $`I_0`$ be the set of true nulls, $`|I_0|=m_0`$, and $`p_{\min}=\min_{i\in I_0}p_i`$. Suppose Holm rejects some true null. Let $`r`$ be the rank (position in the sorted list) of the **first** true null in the sorted order; it is rejected only if all hypotheses before it, and it, pass their thresholds, in particular $`p_{\min}\le\alpha/(m-r+1)`$.

**Step 2 — Bounding the rank.** Before the first true null in the sorted order there are only false nulls, and there are $`m-m_0`$ of them, so $`r\le m-m_0+1`$. Hence $`m-r+1\ge m_0`$ and

```math
\{\text{Holm rejects a true null}\}\subseteq\{p_{\min}\le\alpha/(m-r+1)\}\subseteq\{p_{\min}\le\alpha/m_0\}.
```

**Step 3 — Union bound.** $`P(p_{\min}\le\alpha/m_0)\le\sum_{i\in I_0}P(p_i\le\alpha/m_0)\le m_0\cdot\alpha/m_0=\alpha`$. No independence assumption is needed. $`\blacksquare`$

**Step 4 — Holm is at least as powerful as Bonferroni.** If Bonferroni rejects $`H_{(j)}`$ then $`mp_{(j)}\le\alpha`$, hence for every $`l\le j`$: $`(m-l+1)p_{(l)}\le m\,p_{(j)}\le\alpha`$ (since $`p_{(l)}\le p_{(j)}`$ and $`m-l+1\le m`$), so Holm's sequential conditions up to $`j`$ all hold and it rejects $`H_{(j)}`$ too. $`\blacksquare`$

**Remark.** The proof shows why the threshold relaxes: after $`j-1`$ rejections, at most $`m-j+1`$ hypotheses can still be true, so Bonferroni may divide by that number instead of $`m`$.

</details>

#### P19.8 — Experiment: paired $`t`$-test versus Wilcoxon

For $`n=12`$ paired differences simulate the rejection rate at $`\alpha=0.05`$ of the paired $`t`$-test and the Wilcoxon signed-rank test when (a) there is no effect and (b) the true shift is 0.5 standard deviations, for four distributions of the differences.

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** 5 000 simulated experiments per distribution and shift (`code/ch19_experiment.py tests`, seed 1901). Distributions: normal; heavy tails ($`t`$ with 3 df); contaminated normal (90 % standard normal, 10 % with standard deviation 10); and a skewed distribution with mean 0 but median below 0, included as a **pitfall**.

**Measured results** (size = rejection rate with no effect; power = rejection rate with the shift):

| Distribution of the paired differences | t-test: size / power | Wilcoxon: size / power |
|---|---|---|
| normal | 4.6 % / 34.3 % | 4.0 % / 30.5 % |
| skewed, mean 0 but median below 0 (not a valid null) | 15.6 % / 5.0 % | 17.4 % / 4.9 % |
| heavy tails (t, 3 df) | 4.3 % / 21.8 % | 4.2 % / 22.7 % |
| contaminated normal (10 % of values sd 10) | 2.1 % / 17.5 % | 3.8 % / 23.8 % |

![Figure 19.7](images/fig19_tests.png)

**Analysis.**

* **Normal differences:** both tests keep their size near 5 % (4.6 % and 4.0 %); the $`t`$-test has slightly more power (34 % versus 31 %), as theory says.
* **Heavy tails and outliers:** the Wilcoxon test is as good or better: with contaminated data its power is 23.8 % against 17.5 % for the $`t`$-test (whose size drops to 2.1 %: the outliers inflate the variance estimate).
* **Skewed row (pitfall):** with mean 0 but median $`\ne0`$ *both* tests reject far too often (16–17 %), because they test different things — the $`t`$-test tests the mean, Wilcoxon (symmetry about the median) the location of the median; and this is not a valid null for paired comparisons anyway: if two algorithms are equivalent, swapping them flips the sign of every difference, so the differences are **symmetric** under the null. Skewness in the differences signals a real effect or a badly chosen metric.
* With 12 pairs even the best test has only about 30 % power for a 0.5 sd effect: **small experiments miss real differences**.

**Conclusion.** For paired comparisons across instances, use the Wilcoxon test by default (robust, nearly as powerful under normality), but do not expect much from 12 instances. Limitations: four distributions, $`n=12`$, symmetric null only, 5 000 repetitions (standard error of a rate about 0.3 percentage points).

</details>

#### P19.9 — Capstone: write the mini-paper

Using the capstone data of Example 19.7, write a mini-paper following [Mini-Paper-Template](Mini-Paper-Template) that answers: *at a budget of 10 000 evaluations, how often do the five methods reach the exact optimum of random Euclidean TSPs with 8–16 cities?*

<details><summary><b>Show solution (the mini-paper)</b></summary>

> **Title.** How often do five metaheuristics reach the exact optimum of 8–16-city random TSPs at 10 000 evaluations?
>
> **Abstract.** On 20 random Euclidean TSP instances (8–16 cities) with exactly known optima, multistart 2-opt, simulated annealing, tabu search and variable neighbourhood search each reached the optimum in 99.2–100 % of 400 runs at a budget of 10 000 evaluations; a genetic algorithm without local search reached it in 79.5 %. The four local-search-based methods are statistically indistinguishable (Friedman χ² = 4.33, p = 0.23); all pairs that include the GA differ (Holm-adjusted p ≤ 0.007). The instance set is too easy to rank the four methods (ceiling effect). Larger instances (20–40 cities, one instance each) show mean gaps up to 2.6 % but support no statistical claim.
>
> **1. Research question.** Primary: at 10 000 evaluations, what is each method's probability of reaching the exact optimum on small random Euclidean TSPs? Hypothesis: the methods with local search reach it at least as often as the GA. Exploratory: how the picture changes for $`n>16`$.
>
> **2. Methods.** *Instances:* 5 sizes (8, 10, 12, 14, 16) × 4 instances, coordinates uniform in $`[0,100]^2`$, seed $`1000+10n+k`$, SHA-256 hashes archived. *Reference:* exact optimum by Held–Karp DP **and** by the MTZ integer program (HiGHS, gap tolerance 0); the two agree to $`10^{-6}`$ on all 20. *Algorithms:* the defaults of Chapter 16 (SA $`T_0=0.1\bar d`$, $`T_f=0.02\bar d`$, geometric; tabu: 100 sampled moves, tenure 5; VNS $`k_{\max}=4`$; GA population 40, $`p_m=0.4`$, OX); tuned on a separate 40-city instance. *Budget:* 10 000 objective evaluations for every method. *Runs:* 20 per method and instance, seeds from `SeedSequence(2024).spawn(20)` (same seeds for every method and instance). *Measures:* success (tour length within $`10^{-6}`$ of the optimum), mean gap. *Statistics:* instance is the unit; Friedman test, pairwise Wilcoxon signed-rank tests on the instance-level mean gap, Holm correction over 10 pairs; Wilson intervals for success rates. *Environment:* Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1 (manifest archived).
>
> **3. Results.**
>
> | Method | runs reaching the optimum | success rate | 95 % Wilson interval | mean gap |
|---|---|---|---|---|
| multistart 2-opt | 400/400 | 100.0 % | [99.0, 100.0] % | 0.000 % |
| simulated annealing | 397/400 | 99.2 % | [97.8, 99.7] % | 0.008 % |
| tabu search | 399/400 | 99.8 % | [98.6, 100.0] % | 0.005 % |
| VNS | 400/400 | 100.0 % | [99.0, 100.0] % | 0.000 % |
| genetic algorithm | 318/400 | 79.5 % | [75.3, 83.2] % | 1.240 % |
>
> Friedman test over all five methods: χ² = 26.7, p = 2.3e-05; over the four non-GA methods: χ² = 4.33, p = 0.23. Holm-adjusted p-values of the four pairs that include the GA: 0.0059, 0.0062, 0.0062, 0.0053; smallest adjusted p-value among the six other pairs: 0.67. (Performance profile: Figure 19.6; success heat map: Figure 19.8.)
>
> **4. Discussion.** The answer to the primary question is: multistart 2-opt and VNS reached the optimum in every run, tabu search in 99.8 % and SA in 99.2 %, the GA in 79.5 % (the GA's success rate falls with size: 100 %, 91 %, 95 %, 74 % and 38 % at 8, 10, 12, 14 and 16 cities). The differences among the four local-search methods (0–0.8 percentage points) are within what 20 runs on 20 instances can resolve. *Threats to validity:* (i) **ceiling effect** — the instances are so small that four methods are at 99–100 %; the experiment has almost no power to separate them, so "indistinguishable" must not be read as "equal"; (ii) generated instances only; (iii) default parameters; (iv) one budget; (v) the GA lacks local search, so its result does not speak for evolutionary methods in general; (vi) the exploratory 25–40-city results have one instance per size.
>
> **5. Conclusion.** At 10 000 evaluations, local-search-based metaheuristics solve 8–16-city random TSPs to optimality almost always; a GA without local search does not. A discriminating comparison requires larger instances (≥ 30 cities) and many of them.
>
> **Availability.** All code in `code/exp_tools.py`, `code/meta_tools.py`, `code/ch19_experiment.py`; raw results in `code/ch19_results/`; manifest in Example 19.6.

**Check against the data:** Wilson interval widths are about ±1 percentage point at 100 %/99 % and ±4 at 80 %, consistent with 400 runs per method; the mini-paper makes no claim the data cannot support.

</details>

---

## 10. References

1. Barr, R. S., Golden, B. L., Kelly, J. P., Resende, M. G. C., & Stewart, W. R. (1995). Designing and reporting on computational experiments with heuristic methods. *Journal of Heuristics, 1*(1), 9–32. [[DOI]](https://doi.org/10.1007/BF02430363)
2. Hooker, J. N. (1995). Testing heuristics: we have it all wrong. *Journal of Heuristics, 1*(1), 33–42. [[DOI]](https://doi.org/10.1007/BF02430364)
3. Johnson, D. S. (2002). A theoretician's guide to the experimental analysis of algorithms. In *Data Structures, Near Neighbor Searches, and Methodology*, AMS, 215–250. [[search]](https://www.google.com/search?q=Johnson+2002+A+theoretician%27s+guide+to+the+experimental+analysis+of+algorithms)
4. McGeoch, C. C. (2012). *A Guide to Experimental Algorithmics.* Cambridge University Press. [[search catalogue]](https://openlibrary.org/search?q=McGeoch+A+Guide+to+Experimental+Algorithmics)
5. Dolan, E. D., & Moré, J. J. (2002). Benchmarking optimization software with performance profiles. *Mathematical Programming, 91*(2), 201–213. [[DOI]](https://doi.org/10.1007/s101070100263)
6. Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*, 1–30. [[link]](https://jmlr.org/papers/v7/demsar06a.html)
7. Derrac, J., García, S., Molina, D., & Herrera, F. (2011). A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms. *Swarm and Evolutionary Computation, 1*(1), 3–18. [[DOI]](https://doi.org/10.1016/j.swevo.2011.02.002)
8. Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80–83. [[DOI]](https://doi.org/10.2307/3001968)
9. Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics, 18*(1), 50–60. [[DOI]](https://doi.org/10.1214/aoms/1177730491)
10. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70. [[search]](https://www.google.com/search?q=Holm+1979+A+simple+sequentially+rejective+multiple+test+procedure)
11. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B, 57*(1), 289–300. [[DOI]](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
12. Vargha, A., & Delaney, H. D. (2000). A critique and improvement of the CL common language effect size statistics of McGraw and Wong. *Journal of Educational and Behavioral Statistics, 25*(2), 101–132. [[DOI]](https://doi.org/10.3102/10769986025002101)
13. Miller, C. E., Tucker, A. W., & Zemlin, R. A. (1960). Integer programming formulation of traveling salesman problems. *Journal of the ACM, 7*(4), 326–329. [[DOI]](https://doi.org/10.1145/321043.321046)
14. Gleixner, A., et al. (2021). MIPLIB 2017: data-driven compilation of the 6th mixed-integer programming library. *Mathematical Programming Computation, 13*, 443–490. [[DOI]](https://doi.org/10.1007/s12532-020-00194-3) · [miplib.zib.de](https://miplib.zib.de/)
15. Reinelt, G. (1991). TSPLIB — a traveling salesman problem library. *ORSA Journal on Computing, 3*(4), 376–384. [[DOI]](https://doi.org/10.1287/ijoc.3.4.376) · [TSPLIB95](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/)
16. Dongarra, J. J., & Grosse, E. (1987). Distribution of mathematical software via electronic mail. *Communications of the ACM, 30*(5), 403–407 (Netlib). [[DOI]](https://doi.org/10.1145/22899.22900) · [netlib.org/lp](https://www.netlib.org/lp/)
17. Beasley, J. E. (1990). OR-Library: distributing test problems by electronic mail. *Journal of the Operational Research Society, 41*(11), 1069–1072. [[DOI]](https://doi.org/10.1057/jors.1990.166)
18. Peng, R. D. (2011). Reproducible research in computational science. *Science, 334*(6060), 1226–1227. [[DOI]](https://doi.org/10.1126/science.1213847)
19. Sandve, G. K., Nekrutenko, A., Taylor, J., & Hovig, E. (2013). Ten simple rules for reproducible computational research. *PLoS Computational Biology, 9*(10), e1003285. [[DOI]](https://doi.org/10.1371/journal.pcbi.1003285)
20. Wikipedia: [Wilcoxon signed-rank test](https://en.wikipedia.org/wiki/Wilcoxon_signed-rank_test) · [Mann–Whitney U test](https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U_test) · [Multiple comparisons problem](https://en.wikipedia.org/wiki/Multiple_comparisons_problem) · [Holm–Bonferroni method](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method) · [False discovery rate](https://en.wikipedia.org/wiki/False_discovery_rate) · [Effect size](https://en.wikipedia.org/wiki/Effect_size)
21. Documentation: [`scipy.optimize.milp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) · [NumPy `SeedSequence`](https://numpy.org/doc/stable/reference/random/bit_generators/generated/numpy.random.SeedSequence.html) · [`scipy.stats.wilcoxon`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)

*Previous: [Chapter 18](Ch18-Forecasting-and-DSS). End of the main text — see [Home](Home) for the full map.*
