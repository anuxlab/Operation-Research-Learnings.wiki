# Chapter 17 — Simulation and Stochastic Modelling

> **Level:** Postgraduate → research  
> **Syllabus coverage:** Research extension — Monte Carlo methods, random-variate generation, variance reduction, discrete-event simulation, input modelling, output analysis, verification and validation.  
> **Prerequisites:** [Chapter 9](Ch09-Project-Management) (PERT), [Chapter 11](Ch11-Queueing-Theory) (M/M/c, Erlang C), [Chapter 14](Ch14-Stochastic-and-Robust-Optimisation) (two-stage plans), [Chapter 16](Ch16-Heuristics-Metaheuristics) (seeded experiments)  
> **Runnable code:** `code/sim_tools.py` (Monte Carlo, event-list engine, output analysis, input modelling), `code/ch17_examples.py`, `code/ch17_experiment.py` (cached experiments in `code/ch17_results/`) · **Figures and tables:** `build/build_ch17.py`

**Contents** — [1 Introduction](#1-introduction) · [2 Real-world applications](#2-real-world-applications) · [3 Visual explanation](#3-visual-explanation) · [4 Mathematical formulation](#4-mathematical-formulation) · [5 Worked numerical examples](#5-worked-numerical-examples) · [6 Computational implementation](#6-computational-implementation) · [7 Interpretation](#7-interpretation) · [8 Limitations](#8-limitations) · [9 Practice problems](#9-practice-problems) · [10 References](#10-references)

---

## 1. Introduction

Analytical models (Chapter 11's M/M/c, Chapter 9's PERT normal approximation) are exact or tidy only under strong assumptions. When arrivals are bursty, service times are not exponential, several paths compete, or the system has rules no formula covers, we **simulate**: build a computer model of the system, drive it with random numbers, and estimate performance from the output. Simulation answers "what if?" questions cheaply, but every answer is a **statistical estimate** with an error that must be measured and reported.

This chapter builds the whole workflow from scratch and checks it against the formulas of earlier chapters:

1. **Monte Carlo estimation** and its $`1/\sqrt n`$ error (Section 4.1).
2. **Generating random variates** from uniform numbers (Section 4.2).
3. **Variance reduction** — antithetic variates, control variates, stratification, common random numbers (Section 4.3).
4. **Discrete-event simulation (DES)** with an event list, written from scratch (Section 4.4).
5. **Input modelling** — fitting and testing distributions to data (Section 4.5).
6. **Output analysis** — warm-up, replications, batch means, confidence intervals (Section 4.6).
7. **Verification and validation** — is the code right, and is the model right? (Section 4.7).

The central message: **a simulation without a confidence interval, a stated run length and a verification check is an anecdote.**

## 2. Real-world applications

* **Call centres, hospitals, airports, ports:** staffing and layout under random demand — the Chapter 11 call centre is simulated here (Examples 17.3–17.6).
* **Project risk:** probability of finishing a construction or software project on time; which activities are really critical (Example 17.8).
* **Supply chains and inventory:** service levels under random demand and lead time; testing (Q, R) policies that have no closed form ([Chapter 10](Ch10-Inventory-and-Supply-Chain)).
* **Finance and risk:** value-at-risk and CVaR of portfolios or production plans (Example 17.7, [Chapter 14](Ch14-Stochastic-and-Robust-Optimisation)).
* **Manufacturing:** throughput of lines with breakdowns, buffers and setups.
* **Evaluating optimisation methods:** randomised algorithms ([Chapter 16](Ch16-Heuristics-Metaheuristics)) and stochastic programs are themselves Monte Carlo experiments.

## 3. Visual explanation

### 3.1 Monte Carlo: random points, deterministic answer

Throw random points into the unit square; the fraction inside the quarter circle estimates $`\pi/4`$. The estimate is noisy, but the noise shrinks in a predictable way.

![Figure 17.1](images/fig17_pi.png)

*Figure 17.1 — left: 400 random points, right: root-mean-square error of $`\hat\pi`$ against sample size (200 repetitions per size, 40 for $`n=10^6`$). The measured error follows the theoretical line $`1.642/\sqrt n`$: ten times the accuracy costs a hundred times the work.*

### 3.2 A sample path of a queue

A discrete-event simulation does not step through every second; it jumps from event to event (an arrival, a departure). The result is a **sample path** — one possible history of the system.

![Figure 17.2](images/fig17_des.png)

*Figure 17.2 — the number of calls in a four-agent call centre over three simulated hours (λ = 40 calls/h, mean service 240 s). Whenever the count exceeds 4, callers wait.*

## 4. Mathematical formulation

### 4.1 Monte Carlo estimation

To estimate $`\theta=E[Y]`$ draw independent copies $`Y_1,\dots,Y_n`$ and use

```math
\hat\theta_n=\frac1n\sum_{i=1}^nY_i,\qquad
\widehat{\mathrm{se}}=\frac{s}{\sqrt n},\qquad
\text{95 \% CI: }\ \hat\theta_n\pm t_{n-1,0.975}\,\frac{s}{\sqrt n}
```

with $`s`$ the sample standard deviation. By the central limit theorem the error is of order $`\sigma/\sqrt n`$ **whatever the dimension of the problem** — the reason Monte Carlo is used for high-dimensional integrals. **Sample size for a half-width $`\varepsilon`$:** $`n\ge(z_{0.975}\,\sigma/\varepsilon)^2`$. For a probability $`p`$ estimated by a proportion, $`\sigma=\sqrt{p(1-p)}`$.

### 4.2 Generating random variates

Computers produce **pseudo-random** uniform numbers $`U\sim\mathrm U(0,1)`$ from a deterministic generator with a seed (NumPy's default is PCG64; Mersenne Twister is the classic). Fixing the seed makes a run exactly reproducible. Other distributions follow by:

* **Inverse transform:** if $`F`$ is the CDF, $`X=F^{-1}(U)`$ has distribution $`F`$. Exponential with mean $`m`$: $`X=-m\ln(1-U)`$. Discrete: return the first value whose cumulative probability exceeds $`U`$. Triangular$`(a,m,b)`$ with $`F_c=\frac{m-a}{b-a}`$: $`X=a+\sqrt{U(b-a)(m-a)}`$ if $`U<F_c`$, else $`X=b-\sqrt{(1-U)(b-a)(b-m)}`$.
* **Acceptance–rejection** and **transformations** (e.g. Box–Muller for normals) when $`F^{-1}`$ is not available.

### 4.3 Variance reduction

Since the error is $`\sigma/\sqrt n`$, cutting $`\sigma`$ is as good as adding samples.

**Antithetic variates.** Use pairs $`(f(U),f(1-U))`$ and average them: $`\mathrm{Var}\bigl[\tfrac12(f(U)+f(1-U))\bigr]=\tfrac12\bigl(\sigma^2+\mathrm{Cov}(f(U),f(1-U))\bigr)`$. For **monotone** $`f`$ the covariance is $`\le0`$, so the pair average is better than two independent draws (proof: Problem P17.7). For non-monotone $`f`$ it can be worse (Problem P17.8).

**Control variates.** If $`X`$ is correlated with $`Y`$ and $`E[X]=\mu_X`$ is known, use $`Y-c\,(X-\mu_X)`$. The best $`c^*=\mathrm{Cov}(Y,X)/\mathrm{Var}(X)`$ gives variance $`(1-\rho_{XY}^2)\mathrm{Var}(Y)`$. Estimating $`c^*`$ from the same sample introduces a negligible bias for large $`n`$.

**Stratified sampling.** Split $`[0,1]`$ into $`n`$ equal strata and draw one point in each; for smooth $`f`$ the variance drops from $`O(1/n)`$ to $`O(1/n^3)`$.

**Common random numbers (CRN).** To compare two systems $`A`$ and $`B`$ drive both with the **same** random numbers. Then

```math
\mathrm{Var}(\bar X_A-\bar X_B)=\mathrm{Var}\bar X_A+\mathrm{Var}\bar X_B-2\mathrm{Cov}(\bar X_A,\bar X_B)
```

and positive correlation between the two outputs reduces the variance of the difference. CRN works best when the systems are similar; it is a design choice for **comparisons**, not for estimating one system.

### 4.4 Discrete-event simulation

**State** (number in system, server status), **events** (arrival, departure), a **clock**, and an **event list** — a priority queue of future events ordered by time. Algorithm (next-event time advance):

1. Initialise the clock and schedule the first arrival.
2. Remove the earliest event from the list and advance the clock to its time.
3. Update the state and the statistics; schedule new events it causes (an arrival schedules the next arrival and, if a server is free, a departure; a departure starts the next waiting customer).
4. Repeat until the list is empty or the stopping rule is met.

For a FIFO multi-server queue there is an independent check: the **Kiefer–Wolfowitz recursion** — each customer starts at $`\max(\text{arrival},\ \text{time the earliest-free server becomes free})`$. With the same random numbers, the event-list engine and the recursion must give **identical** waiting times (Example 17.3).

### 4.5 Input modelling

Simulation output is only as good as the input distributions. Steps: (1) **collect data** and look at it (histogram, mean, squared coefficient of variation $`c^2=s^2/\bar x^2`$; $`c^2\approx1`$ suggests exponential, $`c^2<1`$ gamma/Erlang); (2) **fit** candidate families by maximum likelihood and compare by **AIC** $`=2k-2\ln L`$; (3) **test** the fit. The **Kolmogorov–Smirnov** statistic is

```math
D=\max_i\max\Bigl\{\tfrac in-F(x_{(i)}),\ F(x_{(i)})-\tfrac{i-1}n\Bigr\}
```

**Pitfall:** the textbook KS critical values assume the distribution was specified *before* seeing the data. When the parameters are estimated from the same data, $`D`$ is smaller than under that assumption and the textbook $`p`$-value is too large. A valid $`p`$-value comes from a **parametric bootstrap** (Lilliefors-type): simulate samples from the fitted model, refit each, and compare their $`D`$ with the observed one. With no data, use expert three-point estimates and a triangular or beta distribution (Chapter 9).

### 4.6 Output analysis

Observations from one run (successive waiting times) are **autocorrelated** and the first ones depend on the initial state, so the usual $`s/\sqrt n`$ formula is wrong. Two cases:

* **Terminating simulations** (a day at a clinic, a project): the run has a natural end; use $`n`$ **independent replications** and a $`t`$-interval on the replication means.
* **Steady-state simulations** (long-run averages): the start-up transient biases the estimate. **Delete** an initial warm-up period (found with a moving-average plot over many replications, Welch's method), then use either **replication/deletion** ($`k`$ replications, each with the warm-up removed) or **batch means** (one long run, split into $`k`$ batches whose means are nearly independent: CI $`=\bar B\pm t_{k-1}\,s_B/\sqrt k`$, typically $`k=20`$–40).

The **naive** interval that treats all $`n`$ correlated waits as independent is too narrow and undercovers badly (Problem P17.9).

### 4.7 Verification and validation

* **Verification** — is the model implemented as intended? Compare with a case that has a known answer (M/M/c formulas), compare two independent implementations (event list versus recursion), trace by hand a few events, test extreme cases (one customer, no arrivals).
* **Validation** — does the model represent the real system? Compare outputs with real data not used to build the model, check face validity with experts, use sensitivity analysis on uncertain inputs.

A model can be verified but invalid (correct code of the wrong system); validation is never fully finished.

### 4.8 Derivations

**(a) Inverse transform.** Let $`F`$ be a continuous, strictly increasing CDF and $`X=F^{-1}(U)`$ with $`U\sim\mathrm U(0,1)`$. Then $`P(X\le x)=P(F^{-1}(U)\le x)=P(U\le F(x))=F(x)`$, because $`P(U\le u)=u`$ on $`[0,1]`$. For a general $`F`$ use $`F^{-1}(u)=\inf\{x:F(x)\ge u\}`$. **Exponential with mean $`m`$:** $`F(x)=1-e^{-x/m}`$; solving $`u=1-e^{-x/m}`$ gives $`x=-m\ln(1-u)`$ (and, since $`1-U`$ is also uniform, $`-m\ln U`$).

**(b) Control variates.** For $`Y`$ with a correlated $`X`$ of known mean $`\mu_X`$, $`Y_c=Y-c(X-\mu_X)`$ is unbiased for every $`c`$ and

```math
\mathrm{Var}(Y_c)=\sigma_Y^2-2c\mathrm{Cov}(Y,X)+c^2\sigma_X^2 .
```

Setting the derivative $`-2\mathrm{Cov}(Y,X)+2c\,\sigma_X^2`$ to zero gives $`c^*=\mathrm{Cov}(Y,X)/\sigma_X^2`$, and substituting, $`\mathrm{Var}(Y_{c^*})=\sigma_Y^2-\dfrac{\mathrm{Cov}(Y,X)^2}{\sigma_X^2}=\sigma_Y^2(1-\rho_{XY}^2)`$.

**(c) Antithetic pair.** $`\mathrm{Var}\big[\tfrac12(Y_1+Y_2)\big]=\tfrac14\big(\sigma^2+\sigma^2+2\mathrm{Cov}(Y_1,Y_2)\big)=\tfrac{\sigma^2}2\,(1+\rho_{12})`$ — less than the independent value $`\sigma^2/2`$ exactly when $`\rho_{12}<0`$ (Problem P17.7 shows this holds for monotone $`f`$).

**(d) Common random numbers.** $`\mathrm{Var}(\bar X_A-\bar X_B)=\sigma_A^2/n+\sigma_B^2/n-2\rho\,\sigma_A\sigma_B/n`$; the gain over independent streams is $`2\rho\sigma_A\sigma_B/n`$, small when $`\sigma_A\gg\sigma_B`$ even for $`\rho`$ near 1 (Example 17.6).

**(e) Lindley's recursion (one server, FIFO).** Customer $`n`$ arrives at $`t_n`$, waits $`W_n`$, is served for $`S_n`$ and leaves at $`t_n+W_n+S_n`$. Customer $`n+1`$ arrives $`A_{n+1}=t_{n+1}-t_n`$ later. If the server is still busy at that moment, the wait is the remaining busy time, else zero:

```math
W_{n+1}=\max\{0,\ W_n+S_n-A_{n+1}\},\qquad W_1=0 .
```

For $`c`$ servers (Kiefer–Wolfowitz) customer $`n+1`$ starts at $`\max\{t_{n+1},\ \text{earliest server-free time}\}`$. These recursions are the independent check of the event-list engine (Example 17.3).

**(f) Why the naive interval undercovers.** For stationary, positively correlated output with autocovariances $`\gamma_k`$ the variance of the mean of $`n`$ observations is $`\dfrac{\gamma_0}{n}\Big[1+2\sum_{k=1}^{n-1}\big(1-\tfrac kn\big)\rho_k\Big]\approx\dfrac{\gamma_0}n\,\mathrm{VIF}`$ with the **variance inflation factor** $`\mathrm{VIF}=1+2\sum_{k\ge1}\rho_k`$. The naive interval uses $`\gamma_0/n`$ and is too narrow by the factor $`\sqrt{\mathrm{VIF}}`$. Batch means with batches much longer than the correlation time estimate the correct variance directly (Section 4.6). From the measured interval widths of Problem P17.9 the implied inflation is $`\mathrm{VIF}\approx(42.0/8.1)^2=27`$ for $`\rho=0.67`$ and $`\approx(448.7/38.7)^2=134`$ for $`\rho=0.89`$ (5 000 customers): heavily loaded systems have long memory.

## 5. Worked numerical examples

> **The call centre of Chapter 11 (Examples 17.3–17.6).** Calls arrive at $`\lambda=40`$ per hour (mean 90 s between calls); each agent handles a call in 240 s on average ($`\mu=15`$ per hour). Times are in seconds. Theory for $`c`$ agents: $`W_q=C(c,a)/(c\mu-\lambda)`$ with the Erlang C probability $`C`$ of waiting: $`c=4`$: $`C=0.3784`$, $`W_q=68.1`$ s; $`c=5`$: $`C=0.1616`$, $`W_q=16.6`$ s; $`c=3`$ ($`\rho=0.889`$): $`C=0.7975`$, $`W_q=574.2`$ s.

### Example 17.1 — Monte Carlo: estimating π and the $`1/\sqrt n`$ law

**Worked numerical, step by step — Ex 17.1: Monte Carlo by hand**

**Given.** Estimate $`\pi`$ from $`n=8`$ random points $`(u_1,u_2)`$ in the unit square

**Step 1 —** a point is inside the quarter circle if $`u_1^2+u_2^2\leq1`$

(0.81, 0.81): $`0.648+0.653=1.301`$ outside;  (0.52, 0.29): $`0.266+0.082=0.347`$ inside

(0.05, 0.38): $`0.003+0.147=0.150`$ inside;  (0.41, 0.05): $`0.167+0.002=0.169`$ inside

(0.05, 1.00): $`0.002+0.998=1.001`$ outside;  (0.65, 0.23): $`0.426+0.055=0.481`$ inside

(0.43, 0.97): $`0.189+0.949=1.138`$ outside;  (0.90, 0.84): $`0.806+0.713=1.519`$ outside

**Step 2 —** the area ratio gives the estimate

$`\hat\pi=4\times\frac{\mathrm{inside}}{n}=4\times\frac{4}{8}=2.0`$

**Check.** standard error $`\approx4\sqrt{0.25/8}=0.71`$: with 8 points the estimate is only a rough guess

> **Result.** $`\hat\pi=2.0`$ (true value 3.14159)

**Error law.** The indicator "inside" is a Bernoulli variable with $`p=\pi/4`$, so $`\sigma_{\hat\pi}=4\sqrt{p(1-p)/n}=1.642/\sqrt n`$. Measured root-mean-square error over repeated experiments (Figure 17.1):

| $`n`$ | measured RMSE | theory $`1.642/\sqrt n`$ |
|---|---|---|
| 100 | 0.15508 | 0.16422 |
| 1,000 | 0.05320 | 0.05193 |
| 10,000 | 0.01724 | 0.01642 |
| 100,000 | 0.00555 | 0.00519 |
| 1,000,000 | 0.00141 | 0.00164 |

Each factor of 100 in $`n`$ cuts the error by a factor 10. **Sample size:** to have a 95 % half-width of 0.01 one needs $`n=(1.96\times1.642/0.01)^2\approx103\,600`$ points (Problem P17.2).

### Example 17.2 — Variance reduction for $`\int_0^1e^x\,dx=e-1=1.71828`$

Equal work in every case: 1 000 evaluations of $`e^x`$, repeated 4 000 times to measure the variance of each estimator.

**Theory.** $`\mathrm{Var}(e^U)=\tfrac{e^2-1}2-(e-1)^2=0.2420`$ and $`\mathrm{Cov}(e^U,e^{1-U})=e-(e-1)^2=-0.2342`$ (strongly negative, as monotonicity guarantees). So the antithetic pair average has variance $`\tfrac12(0.2420-0.2342)=0.00392`$ per pair, i.e. $`0.00392/500=7.82\times10^{-6}`$ for 500 pairs, against $`0.2420/1000=2.42\times10^{-4}`$ for the plain estimator: a **31×** reduction. With the control variate $`X=U`$ ($`E[U]=\tfrac12`$): $`c^*=\mathrm{Cov}(e^U,U)/\mathrm{Var}(U)=1.6903`$, $`\rho^2=0.9837`$, so the variance is multiplied by $`1-\rho^2=0.0163`$: a **61×** reduction.

| Estimator (1 000 evaluations of $`e^x`$) | measured variance | exact variance | reduction vs plain |
|---|---|---|---|
| plain | 2.433e-04 | 2.420e-04 | 1× |
| antithetic (500 pairs) | 7.927e-06 | 7.825e-06 | 30.7× |
| control variate $`U`$ ($`c^*=1.6903`$) | 4.033e-06 | 3.940e-06 | 60.3× |

![Figure 17.3](images/fig17_vr.png)

*Figure 17.3 — left: histograms of 600 repetitions of each estimator (same work); right: measured versus exact variance (logarithmic axis). Theory and experiment agree.*

**Conclusion.** A 30- to 60-fold variance reduction is worth the same as a 30- to 60-fold longer run — for free. It relies on structure (monotonicity, a correlated quantity with a known mean); Problem P17.8 shows where it fails.

### Example 17.3 — A discrete-event simulation written from scratch

**Step 1 — By hand.** One agent; arrivals at 2, 3, 6, 7, 11 minutes; service times 3, 2, 1, 4, 2 minutes.

**Worked numerical, step by step — Ex 17.3: Event list by hand**

**Given.** One agent. Arrival times 2, 3, 6, 7, 11 min; service times 3, 2, 1, 4, 2 min

**Step 1 —** process the event list in time order

t=2 A1: idle, start, D1 at 5.  t=3 A2: busy, queue [2]

t=5 D1: C2 starts, wait 2, D2 at 7.  t=6 A3: queue [3]

t=7 A4: queue [3,4]; D2: C3 starts, wait 1, D3 at 8

t=8 D3: C4 starts, wait 1, D4 at 12.  t=11 A5: queue [5]

t=12 D4: C5 starts, wait 1, D5 at 14.  t=14 D5: idle

**Step 2 —** summarise

waits $`=(0,2,1,1,1)`$,  mean $`=5/5=1.0`$ min

**Check.** the same numbers come out of the Python engine in code/sim_tools.py $`\checkmark`$

> **Result.** mean wait $`=1.0`$ min, server busy 12 of 14 min

**Step 2 — The engine.** `des_mmc(c, interarrival, service)` in `code/sim_tools.py` keeps a heap of `(time, sequence, kind, customer)` events, a FIFO queue and the busy count, and accumulates time-averages. On the hand example it reproduces the hand solution above exactly (waits 0, 2, 1, 1, 1).

**Step 3 — Verification against an independent algorithm.** On 20 000 simulated customers (same random numbers) the event-list engine and the Kiefer–Wolfowitz recursion agree to the last digit: the largest difference in any waiting time is **0.0** for both $`c=4`$ and $`c=5`$.

**Step 4 — Verification against theory.** 30 independent replications of 20 000 customers each (first 2 000 deleted):

| Agents | Measure | Erlang C theory | Simulation (30 replications) | 95 % CI | theory inside CI? |
|---|---|---|---|---|---|
| 4 | mean wait $`W_q`$ (s) | 68.12 | 68.60 | [66.74, 70.47] | yes |
| 4 | $`P(\text{wait}>0)`$ | 0.3784 | 0.3800 | [0.3765, 0.3834] | yes |
| 4 | $`P(\text{wait}\le30\,\text{s})`$ | 0.6797 | 0.6784 | [0.6745, 0.6822] | yes |
| 5 | mean wait $`W_q`$ (s) | 16.63 | 16.72 | [16.15, 17.29] | yes |
| 5 | $`P(\text{wait}>0)`$ | 0.1616 | 0.1624 | [0.1598, 0.1650] | yes |
| 5 | $`P(\text{wait}\le30\,\text{s})`$ | 0.8793 | 0.8786 | [0.8761, 0.8811] | yes |

In all six comparisons the theoretical value lies inside the simulation's 95 % confidence interval. A single DES run with $`c=4`$ gave a time-average queue length 0.796 (theory $`L_q=0.757`$; one run, so a deviation of this size is expected) and agent utilisation 0.657 (theory 0.667).

**Conclusion.** The engine is **verified** on a case with a known answer, and can now be trusted on cases without one (Examples 17.4–17.6).

### Example 17.4 — Input modelling: which distribution fits the service times?

A sample of 200 measured service times (generated here from a gamma distribution with shape 2, scale 120 s so that the truth is known): mean 229.9 s, standard deviation 156.3 s, squared coefficient of variation 0.462. Since $`c^2=0.46<1`$, the exponential assumption of Chapter 11 is suspicious.

| Family | fitted parameters (shape/σ, scale) | log-likelihood | AIC | KS statistic $`D`$ | p (textbook table, invalid) | p (parametric bootstrap, valid) |
|---|---|---|---|---|---|---|
| exponential | 229.904 | -1287.5 | 2577.1 | 0.1462 | 0.0003 | 0.002 |
| gamma | 1.922, 119.592 | -1266.6 | 2537.2 | 0.0542 | 0.5793 | 0.168 |
| lognormal | 0.853, 173.395 | -1283.2 | 2570.4 | 0.1021 | 0.0286 | 0.002 |

![Figure 17.4](images/fig17_fit.png)

*Figure 17.4 — the exponential density misses the shape of the data; the gamma fit follows it.*

**Reading the table.**

* The **exponential** is rejected ($`p=0.002`$), as is the **lognormal** ($`p=0.002`$); the **gamma** is not ($`p=0.17`$ by bootstrap) and has the lowest AIC (2 537 versus 2 570 and 2 577).
* The **textbook** KS $`p`$-value for the gamma (0.58) is far larger than the valid bootstrap value (0.17): using the table after fitting overstates the fit, exactly as the pitfall of Section 4.5 says.

**Why it matters.** Simulate the four-agent call centre with exponential service (the Chapter 11 assumption) and with the gamma that fits (same mean 240 s):

| Service-time model (same mean 240 s) | mean wait $`W_q`$, 4 agents (30 replications) |
|---|---|
| exponential (mean 240 s) | 69.50 s ± 0.95 (SE) |
| gamma shape 2, scale 120 (mean 240 s) | 53.27 s ± 0.73 (SE) |

The variability of service times, not only their mean, drives the wait: the gamma model gives a mean wait about **23 % lower**. The classical **Allen–Cunneen approximation** $`W_q\approx W_q^{M/M/c}\,\tfrac{1+c_s^2}{2}=68.1\times0.75=`$ 51.1 s is about 4 % below the simulation. Choosing the exponential by default would have over-staffed.

### Example 17.5 — Output analysis: warm-up, replications and batch means

**Warm-up.** With three agents ($`\rho=0.889`$) the system starts empty, so early customers wait less than in steady state. Averaging the $`i`$-th customer's wait over 1 000 replications and smoothing shows the transient:

![Figure 17.5](images/fig17_warm.png)

*Figure 17.5 — the average wait climbs and levels off after roughly 500 customers (the first plotted point averages customers 1–100); the dashed line is the steady-state value from Erlang C.*

Effect of the number of deleted observations (1 000 replications of 4 000 customers; theory 574.2 s):

| Observations deleted | mean of replication means (s) | standard error | bias relative to theory |
|---|---|---|---|
| 0 | 562.9 | 5.6 | -1.96 % |
| 500 | 574.9 | 6.0 | +0.13 % |
| 1000 | 571.1 | 6.2 | -0.54 % |
| 2000 | 563.9 | 7.5 | -1.80 % |

Keeping everything biases the estimate low by about 2 % (about two standard errors); deleting 500 removes the bias; deleting more only adds noise (the standard error grows). **Batch means** on one long run (600 000 customers, first 20 000 deleted, 40 batches): 589.5 s with 95 % CI [558.1, 620.8], which contains the theoretical 574.2 s.

**Conclusion.** Delete a transient found from a plot, never by guess, and report an interval, not a point.

### Example 17.6 — Common random numbers: comparing 4 and 5 agents

We want the *difference* in mean wait between two designs. Two ways:

* **Independent streams:** the two systems see different random calls.
* **Common random numbers:** both see the **same** arrival and service sequence.

![Figure 17.6](images/fig17_crn.png)

*Figure 17.6 — each point is one replication. With common random numbers (right) a "busy" replication is busy for both systems, so the two outputs are strongly correlated.*

| Comparison (200 replications of 5 000 customers) | true difference (s) | independent streams: mean ± SE | common random numbers: mean ± SE | SE reduction |
|---|---|---|---|---|
| 4 agents versus 5 agents | 51.49 | 51.99 ± 0.81 | 51.84 ± 0.62 | 1.3× |
| 4 agents, service 240 s versus 228 s (5 % faster) | 16.63 | 16.46 ± 0.95 | 16.49 ± 0.21 | 4.5× |

**Reading.** For the 4-versus-5 comparison the standard error shrinks only from 0.81 s to 0.62 s: the five-agent system's output varies much less than the four-agent one, so the covariance term $`2\mathrm{Cov}`$ is small compared with $`\mathrm{Var}\bar X_A`$ even at correlation 0.91. For two **similar** systems (service times differing by 5 %) the gain is large: the standard error falls about 4.5-fold, equivalent to about 20 times more replications. CRN is most valuable when ranking close alternatives.

### Example 17.7 — Case study: the three Chapter 14 production plans under random demand

Chapter 14 evaluated three plans on three demand scenarios. Here demand is continuous: lognormal with the **same means and standard deviations** as the scenarios (means 100 and 80, standard deviation 31 each) and correlation 0.9 between the products (the scenarios had correlation 1). Net cost is $`c\cdot x+q\cdot(d-x)^+-v\cdot(x-d)^+`$ with the Chapter 14 data. 200 000 demand draws, **the same draws for all plans** (CRN):

| Plan $`(x_1,x_2)`$ | expected cost (₹) | std. dev. | 95th percentile | CVaR 95 % | $`P(\text{cost}>1500)`$ | difference to RP (CRN) |
|---|---|---|---|---|---|---|
| RP (100, 100) | 976.2 ± 0.9 | 415.7 | 1840 | 2322 | 9.9 % | — |
| EEV (100, 80) | 992.7 ± 1.1 | 476.3 | 1980 | 2462 | 13.0 % | 16.46 ± 0.17 |
| CVaR (140, 80) | 1004.7 ± 0.9 | 391.3 | 1786 | 2264 | 9.5 % | 28.49 ± 0.13 |

![Figure 17.7](images/fig17_cost.png)

*Figure 17.7 — left: distribution of the net cost of each plan; right: expected cost and CVaR (mean of the worst 5 %).*

**Reading.**

* The ranking of **expected** cost matches Chapter 14 (RP best, EEV and the CVaR plan more expensive by about ₹16 and ₹28), and the RP expected cost (₹976) is close to the scenario value 978.
* The **tail** reverses the ranking: the CVaR plan has the lowest standard deviation, 95th percentile and CVaR, and the smallest chance of a cost above ₹1 500 (9.5 % versus 9.9 % for RP and 13.0 % for EEV). This is what "risk-averse" means in numbers.
* Thanks to CRN the differences are measured to ±0.17 ₹, while independent draws would give ±1.31 ₹ (about 8 times larger).

### Example 17.8 — Case study: PERT merge-event bias and criticality

The 10-activity network of Chapter 9 (Examples 9.1–9.2) with triangular durations $`(a,m,b)`$, simulated by inverse transform; 200 000 projects, duration = longest path.

| Quantity | PERT (critical path only) | Simulation (200 000 projects) | Chapter 9 table |
|---|---|---|---|
| mean duration (days) | 19.000 | 19.171 ± 0.003 | 19.163 |
| standard deviation | 1.1055 | 1.2823 | 1.281 |
| $`P(T\le19)`$ | 0.500 | 0.4499 | 0.4525 |
| $`P(T\le21)`$ | 0.9648 | 0.9205 ± 0.0006 | 0.9218 |
| 95th percentile (days) | 20.82 | 21.29 | — |

![Figure 17.8](images/fig17_pert.png)

*Figure 17.8 — the simulated project duration is right-skewed with mean above 19; the PERT normal (red) is centred on 19 and too narrow on the right.*

**Criticality index** (fraction of simulated projects in which the activity lies on a longest path):

| Activity | A | B | C | D | E | F | G | H | I | J |
|---|---|---|---|---|---|---|---|---|---|---|
| criticality index | 0.774 | 0.226 | 0.000 | 0.774 | 0.226 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |

**Reading.**

* The mean project duration is $`19.171\pm0.003`$ days, not 19: PERT's critical-path-only calculation is optimistic because the longest of several paths is, on average, longer than any single one (the **merge-event bias**). The probability of finishing in 21 days is 92.1 %, not 96.5 %.
* G, H and J are always critical; **A and D are critical in 77 % of projects and B and E in 23 %**: the path B → E → G → H → J (18 days) is a real competitor. C, F and I are never critical here.
* **What-if with CRN.** Shortening activity D by one day (all three estimates reduced by 1) changes the mean duration by -0.643 days (SE 0.0010 with common random numbers, 0.0040 with independent samples: 4.2× larger). The saving is only about 0.64 days, not 1, because the path through B and E takes over; deterministic CPM would claim the full day.

### Example 17.9 — Lindley's recursion by hand (and why it agrees with the event list)

The data of Example 17.3: interarrival times $`A_2,\dots,A_5=1,3,1,4`$ min (arrivals at 2, 3, 6, 7, 11), service times $`S_1,\dots,S_5=3,2,1,4,2`$ min.

**Step 1 — Start.** $`W_1=0`$ (the first customer finds the server idle).

**Step 2 — Recursion $`W_{n+1}=\max\{0,W_n+S_n-A_{n+1}\}`$.**

| $`n`$ | $`W_n`$ | $`S_n`$ | $`A_{n+1}`$ | $`W_n+S_n-A_{n+1}`$ | $`W_{n+1}`$ |
|---|---|---|---|---|---|
| 1 | 0 | 3 | 1 | 2 | 2 |
| 2 | 2 | 2 | 3 | 1 | 1 |
| 3 | 1 | 1 | 1 | 1 | 1 |
| 4 | 1 | 4 | 4 | 1 | 1 |

**Step 3 — Result.** $`W=(0,2,1,1,1)`$, mean $`1.0`$ min — identical to the event-list solution of Example 17.3 (and to the engine's output).

**Step 4 — Why they must agree.** In both, customer $`n+1`$ starts service at $`\max\{t_{n+1},\,t_n+W_n+S_n\}`$ (arrival or departure of its predecessor, whichever is later) — the event list finds this by processing events in time order, the recursion by algebra. A mismatch would signal a bug in the engine.

### Example 17.10 — What the Monte Carlo loop computes: the Chapter 14 plans, scenario by scenario

Net cost of plan $`x`$ in demand $`d`$ (Chapter 14 data $`c=(4,5)`$, $`q=(9,12)`$, $`v=(2,3)`$):

```math
z(x,d)=\sum_{i=1}^2\Big[c_ix_i+q_i\,(d_i-x_i)^+-v_i\,(x_i-d_i)^+\Big].
```

**Step 1 — Plan RP $`x=(100,100)`$, low demand $`d=(60,40)`$.** Production $`4(100)+5(100)=900`$; no shortage; leftover $`(40,60)`$ sold at salvage: $`-(2\cdot40+3\cdot60)=-260`$. Cost $`=900-260=640`$.

**Step 2 — Same plan, medium demand $`d=(100,80)`$.** Production 900; leftover $`(0,20)`$: $`-3\cdot20=-60`$. Cost $`=840`$.

**Step 3 — Same plan, high demand $`d=(140,120)`$.** Production 900; shortages $`(40,20)`$: $`9\cdot40+12\cdot20=600`$. Cost $`=1500`$.

**Step 4 — Expected cost** with probabilities $`(0.3,0.4,0.3)`$: $`0.3(640)+0.4(840)+0.3(1500)=192+336+450=978`$ ✓ (the value of Chapter 14).

**Step 5 — The other plans in the same way:**

| Plan $`x`$ | low | medium | high | expected |
|---|---|---|---|---|
| RP $`(100,100)`$ | 640 | 840 | 1500 | 978 |
| EEV $`(100,80)`$ | 600 | 800 | 1640 | 992 |
| CVaR plan $`(140,80)`$ | 680 | 880 | 1440 | 988 |

**Step 6 — From three scenarios to simulation.** Replace the three scenarios by $`n`$ random demand pairs drawn from a continuous distribution and average $`z(x,d_i)`$ — exactly the loop of Example 17.7. Using the **same** draws $`d_i`$ for all plans makes the cost differences (for example $`16.5`$ for EEV $`-`$ RP) far more precise than independent draws would.

> **Result.** The scenario table reproduces the Chapter 14 values 978, 992, 988; the high scenario is where the plans differ most (1 440 versus 1 640), which is why the risk measure CVaR ranks them differently from the expected cost.

### Example 17.11 — One simulated PERT project, by hand

Chapter 9 network with triangular durations $`(a,m,b)`$; here every activity is symmetric ($`m=(a+b)/2`$), so $`F^{-1}(u)=a+\sqrt{u(b-a)(m-a)}`$ for $`u<\tfrac12`$ and $`b-\sqrt{(1-u)(b-a)(b-m)}`$ for $`u\ge\tfrac12`$.

**Step 1 — Draw one uniform number per activity and invert.** For D ($`a,m,b=3,5,7`$) with $`u=0.85`$: $`7-\sqrt{0.15\cdot4\cdot2}=7-\sqrt{1.2}=5.905`$; for G ($`4,6,8`$) with $`u=0.2`$: $`4+\sqrt{0.2\cdot4\cdot2}=4+\sqrt{1.6}=5.265`$; with $`u=0.5`$ the duration equals the mode.

**Step 2 — Forward pass** (earliest start = latest earliest-finish of the predecessors):

| Activity | predecessors | $`(a,m,b)`$ | $`u`$ | duration | ES | EF |
|---|---|---|---|---|---|---|
| A | – | (2, 3, 4) | 0.50 | 3.000 | 0.000 | 3.000 |
| B | – | (2, 3, 4) | 0.90 | 3.553 | 0.000 | 3.553 |
| C | A | (1, 2, 3) | 0.50 | 2.000 | 3.000 | 5.000 |
| D | A | (3, 5, 7) | 0.85 | 5.905 | 3.000 | 8.905 |
| E | B | (2, 4, 6) | 0.95 | 5.368 | 3.553 | 8.920 |
| F | C, D | (2, 3, 4) | 0.50 | 3.000 | 8.905 | 11.905 |
| G | D, E | (4, 6, 8) | 0.20 | 5.265 | 8.920 | 14.185 |
| H | F, G | (1, 2, 3) | 0.50 | 2.000 | 14.185 | 16.185 |
| I | E | (3, 4, 5) | 0.50 | 4.000 | 8.920 | 12.920 |
| J | H, I | (2, 3, 4) | 0.50 | 3.000 | 16.185 | 19.185 |

**Step 3 — Project duration** $`=EF_J=`$ **19.185** days.

**Step 4 — Critical path** (trace back from J through the predecessor whose finish equals the start): B–E–G–H–J.

> **Result.** In this simulated project the longest path is **B–E–G–H–J**, not the PERT path A–D–G–H–J, and the duration 19.185 exceeds the deterministic 19 days: one concrete instance of the merge-event bias seen in Example 17.8. A full simulation repeats this forward pass 200 000 times.

## 6. Computational implementation

**Python (NumPy/SciPy)** — `code/sim_tools.py`

```python
import numpy as np
from sim_tools import des_mmc, kw_waits, mmc_theory, batch_means_ci, mc_ci, fit_family, ks_bootstrap_p, tri_inv

rng = np.random.default_rng(0)                                   # seed -> reproducible
ia = rng.exponential(90, 20000); sv = rng.exponential(240, 20000)  # interarrival and service times (seconds)
out = des_mmc(4, ia, sv)                                         # event-list engine: waits, avg queue, utilisation
w = kw_waits(4, ia, sv)                                          # independent recursion: identical waits, much faster
print(abs(out["wait"] - w).max())                                # 0.0  (verification)
print(mmc_theory(1/90, 1/240, 4)["Wq"])                          # 68.1 s (Erlang C)

mean, se, ci = batch_means_ci(w[2000:], k=20)                    # steady-state CI from one run, 2 000 customers deleted
d, p = ks_bootstrap_p(sv[:200], "gamma", 500, rng)               # valid KS p-value after fitting

# common random numbers: the SAME arrays drive both designs
diff = kw_waits(4, ia, sv).mean() - kw_waits(5, ia, sv).mean()
# inverse-transform triangular durations for a PERT network
dur = tri_inv(rng.random(100000), 2, 3, 4)
```

The derivations and hand-worked numericals of Sections 4–5 (exact fractions, tables, identities) are checked by `code/derivation_checks.py`; all its assertions pass.

**Verified output** (`python code/ch17_examples.py`; experiments are run once with `python code/ch17_experiment.py mc|des|fit|warm|crn|cover|cost|pert|vr2` and cached):

```
--- Example 17.1  Monte Carlo
pi: rmse vs 1.642/sqrt(n): [(100, 0.15508, 0.16422), (1000, 0.0532, 0.05193), (10000, 0.01724, 0.01642), (100000, 0.00555, 0.00519), (1000000, 0.00141, 0.00164)]
hand example: 8 points, inside = 4 -> pi_hat = 2.0
--- Example 17.2  variance reduction for integral of e^x on [0,1] = 1.718282
{'n': 1000, 'R': 4000, 'var_plain': 0.0002433342964957477, 'th_plain': 0.00024203560745276543, 'var_anti': 7.92715703925767e-06, 'th_anti': 7.824993899251176e-06, 'var_cv': 4.033288200057871e-06, 'th_cv': 3.9402229236287714e-06, 'cstar': 1.6903090292457295, 'rho2': 0.9837204824319177}
variance ratios: antithetic 30.7  control 60.3
--- Example 17.3  discrete-event engine
max |DES - Kiefer-Wolfowitz| waiting time, c=4 / c=5 (20 000 customers): 0.0 0.0
hand trace waits: [0.0, 2.0, 1.0, 1.0, 1.0]  second hand example: [0.0, 2.0, 3.0, 3.0, 3.0]
c=4 theory Wq 68.12 s, P(wait>0) 0.3784, P(W<=30s) 0.6797 | 30 replications: Wq 68.60 [66.74, 70.47], P(wait>0) 0.3800, P(W<=30) 0.6784
c=5 theory Wq 16.63 s, P(wait>0) 0.1616, P(W<=30s) 0.8793 | 30 replications: Wq 16.72 [16.15, 17.29], P(wait>0) 0.1624, P(W<=30) 0.8786
one DES run c=4: time-average queue length 0.796 (theory 0.757 ), utilisation 0.657
--- Example 17.4  input modelling
{'mean': 229.90442267911865, 'sd': 156.2743492249857, 'cv2': 0.462041245946502}
exponential {'params': [0.0, 229.904], 'loglik': -1287.5327, 'aic': 2577.0655, 'ks': 0.1462, 'p_boot': 0.002, 'p_naive': 0.0003}
gamma {'params': [1.922, 119.592], 'loglik': -1266.6003, 'aic': 2537.2005, 'ks': 0.0542, 'p_boot': 0.1677, 'p_naive': 0.5793}
lognormal {'params': [0.853, 173.395], 'loglik': -1283.1899, 'aic': 2570.3799, 'ks': 0.1021, 'p_boot': 0.002, 'p_naive': 0.0286}
{'exponential (mean 240 s)': (69.5, 0.95), 'gamma shape 2, scale 120 (mean 240 s)': (53.27, 0.73)}  Allen-Cunneen: 51.09
--- Example 17.5  output analysis (c=3, rho=0.889)
{'theory': 574.2056074766355, 'rho': 0.888888888888889, 'C': 0.7975077881619939, 'del0': {'mean': 562.9243425083448, 'se': 5.583655254982493, 'bias': -1.9646734238396817}, 'del500': {'mean': 574.9257384131807, 'se': 6.04961911997763, 'bias': 0.12541342807673236}, 'del1000': {'mean': 571.1248164404773, 'se': 6.208428012228768, 'bias': -0.5365309909976013}, 'del2000': {'mean': 563.8569550776158, 'se': 7.531250755443714, 'bias': -1.8022555447511472}, 'batch': {'mean': 589.4502271855139, 'ci': [558.1380031947904, 620.7624511762374]}}
n5000_c4 coverage {'naive': 0.25, 'batch': 0.92, 'repdel': 0.9325} mean width {'naive': 8.1, 'batch': 42.0, 'repdel': 45.6}
n5000_c3 coverage {'naive': 0.09, 'batch': 0.7775, 'repdel': 0.755} mean width {'naive': 38.7, 'batch': 448.7, 'repdel': 435.7}
n50000_c4 coverage {'naive': 0.2625, 'batch': 0.945, 'repdel': 0.9525} mean width {'naive': 2.6, 'batch': 14.7, 'repdel': 15.4}
n50000_c3 coverage {'naive': 0.1025, 'batch': 0.9225, 'repdel': 0.9225} mean width {'naive': 13.0, 'batch': 218.7, 'repdel': 231.7}
--- Example 17.6  common random numbers
{'theory': 51.489954749244404, 'ind_mean': 51.98685399719625, 'ind_se': 0.8141010095781989, 'crn_mean': 51.843561390505876, 'crn_se': 0.6224921170572725, 'corr_crn': 0.9148154901825272, 'corr_ind': 0.15484971210672283, 'R': 200}
similar systems: {'theory': 16.631039681682218, 'ind_mean': 16.461063374569097, 'ind_se': 0.9479993563751913, 'crn_mean': 16.488034535195624, 'crn_se': 0.20863576353192265}
--- Example 17.7  Chapter 14 plans under continuous demand
demand mean/sd: [100.14  80.09] [31.04 31.  ]
RP (100, 100) {'mean': 976.198, 'se': 0.929, 'sd': 415.672, 'q95': 1840.002, 'cvar95': 2322.279, 'p1500': 0.099, 'diff_vs_RP': {'mean': 0.0, 'se': 0.0}}
EEV (100, 80) {'mean': 992.656, 'se': 1.065, 'sd': 476.336, 'q95': 1980.002, 'cvar95': 2462.279, 'p1500': 0.13, 'diff_vs_RP': {'mean': 16.457580611245042, 'se': 0.17092711430989205}}
CVaR (140, 80) {'mean': 1004.685, 'se': 0.875, 'sd': 391.326, 'q95': 1786.081, 'cvar95': 2263.737, 'p1500': 0.095, 'diff_vs_RP': {'mean': 28.48720579851315, 'se': 0.1349850820430961}}
independent-sampling se of a cost difference would be 1.314
--- Example 17.8  PERT merge bias
{'mean': 19.171347418958064, 'se': 0.002867372339099881, 'ci': [19.165727438431865, 19.176967399484262], 'sd': 1.2823278934059823, 'p21': 0.920535, 'p21_se': 0.0006047739816452093, 'p19': 0.449925, 'crit': {'A': 0.77436, 'B': 0.22564, 'C': 0.0, 'D': 0.77436, 'E': 0.22564, 'F': 0.0, 'G': 1.0, 'H': 1.0, 'I': 0.0, 'J': 1.0}, 'q95': 21.292997090475087, 'whatif_crn': {'mean': -0.6433955530501783, 'se': 0.0009574539078254703}, 'whatif_ind': {'mean': -0.6532753462288827, 'se': 0.004013770162107075}}
--- small hand problems
P17.1 inside: [True, True, False, True, False]
P17.2 n for half-width 0.01 on pi: 103599
P17.5 KS D+ D- : [-0.0146, -0.029, -0.0276, -0.0608, 0.0456, 0.0821] [0.1813, 0.1957, 0.1943, 0.2275, 0.1211, 0.0846] D = 0.2275  5% critical (n=6) = 0.521
```

**Other tools.** [SimPy](https://simpy.readthedocs.io/) (process-based DES in Python), [Ciw](https://ciw.readthedocs.io/) (queueing networks), commercial packages (Arena, Simio, AnyLogic, FlexSim), `scipy.stats` (distributions and goodness-of-fit tests), `numpy.random.Generator` (reproducible streams). These were not run in the build environment; every number above comes from `sim_tools.py`.

---

## 7. Interpretation

* **Always report a confidence interval and the number of replications.** "The mean wait is 68.6 s" is incomplete; "68.6 s (95 % CI 66.7–70.5, 30 replications)" is a result.
* **Accuracy costs work: $`1/\sqrt n`$.** Variance reduction (30–60× in Example 17.2) and CRN (up to 20× for close alternatives in Example 17.6) are cheaper than waiting for more samples.
* **Input distributions matter, not just means.** The same mean service time gave 69.5 s or 53.3 s of waiting depending on the shape (Example 17.4).
* **Simulation exposes what formulas hide:** the merge bias of PERT, the real criticality of paths, the tail risk behind equal expected costs.
* **Verification first, then trust:** a simulation that matches Erlang C (Example 17.3) earns the right to be used where Erlang C does not apply.

## 8. Limitations

* **Statistical, not exact.** Results carry sampling error; rare events (probability $`10^{-6}`$) need importance sampling or splitting, not covered here.
* **Run length and warm-up** must be chosen with care; Example 17.5 shows that the right choice is visible only with many replications, and Problem P17.9 shows that intervals from short runs of heavily loaded systems undercover (75–78 % instead of 95 % at ρ = 0.89 with 5 000 customers).
* **Garbage in, garbage out:** the case-study distributions here are known by construction (a gamma sample, a lognormal demand); real input models must be estimated from real data and validated.
* **Optimisation by simulation** (finding the best design when each evaluation is a noisy run) needs ranking-and-selection or stochastic approximation; only comparison by CRN was treated.
* **Random numbers:** the generators used are good for these purposes; parallel streams and very long runs need properly spawned independent streams (`SeedSequence.spawn`).
* All demonstrations use small, well-understood models; large simulation projects also face data collection, software and organisational limits.

---

## 9. Practice problems

> Each problem is followed immediately by its complete solution — try it first, then open **Show solution**.

### Level A — classroom

#### P17.1 — Estimating π by hand

Five random points in the unit square: $`(0.12,0.85),(0.67,0.23),(0.91,0.77),(0.45,0.58),(0.30,0.96)`$. Estimate $`\pi`$.

<details><summary><b>Show solution</b></summary>

**Step 1 — Test $`u_1^2+u_2^2\le1`$.**

* $`(0.12,0.85)`$: $`0.0144+0.7225=0.737`$ inside.
* $`(0.67,0.23)`$: $`0.449+0.053=0.502`$ inside.
* $`(0.91,0.77)`$: $`0.828+0.593=1.421`$ outside.
* $`(0.45,0.58)`$: $`0.2025+0.3364=0.539`$ inside.
* $`(0.30,0.96)`$: $`0.09+0.9216=1.012`$ outside.

**Step 2 — Estimate.** $`\hat\pi=4\times\tfrac35=2.4`$.

**Check:** five points give a standard error of about $`1.642/\sqrt5=0.73`$, so 2.4 is within one standard error of 3.14 — consistent, but very imprecise.

</details>

#### P17.2 — How many points?

How many random points are needed so that the 95 % confidence half-width of the hit-or-miss estimate of $`\pi`$ is 0.01? How many for 0.001?

<details><summary><b>Show solution</b></summary>

**Step 1.** $`\sigma=4\sqrt{p(1-p)}=4\sqrt{0.7854\times0.2146}=1.642`$.

**Step 2.** $`n\ge(1.96\sigma/\varepsilon)^2=(1.96\times1.642/0.01)^2=103\,599`$.

**Step 3.** For 0.001 the half-width is ten times smaller, so $`n`$ is **100 times larger**: about $`1.04\times10^7`$.

**Check:** consistent with the measured RMSE in Example 17.1 (0.0014 at $`n=10^6`$).

</details>

#### P17.3 — Inverse transform

(a) Generate an exponential service time with mean 4 minutes from $`u=0.5`$ and from $`u=0.9`$. (b) A demand takes values 0, 1, 2 with probabilities 0.2, 0.5, 0.3. What demand results from $`u=0.10,\ 0.65,\ 0.95`$?

<details><summary><b>Show solution</b></summary>

**(a)** $`x=-4\ln(1-u)`$: $`u=0.5\Rightarrow4\ln2=2.77`$; $`u=0.9\Rightarrow4\ln10=9.21`$ minutes.

**(b)** Cumulative probabilities: 0.2 (demand 0), 0.7 (demand 1), 1.0 (demand 2). $`u=0.10\le0.2\Rightarrow0`$; $`u=0.65\in(0.2,0.7]\Rightarrow1`$; $`u=0.95\in(0.7,1]\Rightarrow2`$.

**Check:** $`P(X\le x)=1-e^{-x/4}`$ gives 0.5 and 0.9 back ✓.

</details>

### Level B — examination

#### P17.4 — Hand simulation of a single-server queue

Interarrival times 1, 2, 1, 3, 1 minutes; service times 4, 2, 3, 1, 2 minutes (first customer arrives at time 1). Find each customer's wait, the mean wait and the time the last customer leaves.

<details><summary><b>Show solution</b></summary>

**Step 1 — Arrival times:** 1, 3, 4, 7, 8.

**Step 2 — Process in order.**

* C1 arrives 1, server idle, starts 1, leaves 5; wait 0.
* C2 arrives 3, server busy, starts 5, leaves 7; wait 2.
* C3 arrives 4, starts 7 (when C2 leaves), leaves 10; wait 3.
* C4 arrives 7, starts 10, leaves 11; wait 3.
* C5 arrives 8, starts 11, leaves 13; wait 3.

**Answer:** waits $`(0,2,3,3,3)`$, mean $`11/5=2.2`$ minutes; last departure at time 13 (the engine `des_mmc` returns the same waits).

**Check:** server busy $`4+2+3+1+2=12`$ minutes from time 1 to 13 — no idle time, as the waits $`\ge0`$ after the first customer imply.

</details>

#### P17.5 — Kolmogorov–Smirnov by hand

Six service times 0.4, 0.9, 1.5, 2.6, 3.1, 5.0 minutes. Test an exponential distribution with mean 2 minutes (specified in advance) at the 5 % level; the critical value for $`n=6`$ is 0.521.

<details><summary><b>Show solution</b></summary>

**Step 1 — $`F(x)=1-e^{-x/2}`$:** 0.181, 0.362, 0.528, 0.727, 0.788, 0.918.

**Step 2 — Differences.** $`D^+=\max(i/n-F)`$: $`0.167-0.181=-0.015`$, $`0.333-0.362=-0.029`$, $`0.5-0.528=-0.028`$, $`0.667-0.727=-0.061`$, $`0.833-0.788=0.046`$, $`1-0.918=0.082`$; $`D^+=0.082`$. $`D^-=\max(F-(i-1)/n)`$: $`0.181,0.195,0.194,0.228,0.121,0.085`$; $`D^-=0.2275`$.

**Step 3 — Decision.** $`D=\max(D^+,D^-)=0.2275<0.521`$: **do not reject** the exponential model.

**Check:** with only six observations the test has little power; and since the mean was *specified* the table is valid — if the mean had been estimated from these six values the bootstrap correction of Section 4.5 would be needed.

</details>

#### P17.6 — Common random numbers by the variance formula

Two designs have replication outputs with $`\mathrm{Var}X=4`$, $`\mathrm{Var}Y=9`$. (a) Compute $`\mathrm{Var}(X-Y)`$ for independent streams and for common random numbers inducing correlation 0.8. (b) What correlation halves the variance of the difference?

<details><summary><b>Show solution</b></summary>

**(a)** Independent: $`4+9=13`$. CRN: $`4+9-2(0.8)(2)(3)=13-9.6=3.4`$ — a variance reduction of $`13/3.4=3.8`$ (standard error $`\div1.96`$).

**(b)** $`13-12\rho=6.5\Rightarrow\rho=0.542`$.

**Check:** the larger the difference between $`\sigma_X`$ and $`\sigma_Y`$, the smaller the benefit at a given $`\rho`$ — as seen in Example 17.6 where $`\rho=0.91`$ gave only a 1.7-fold variance reduction.

</details>

### Level C — research

#### P17.7 — Prove the antithetic-variates theorem

Let $`f`$ be monotone on $`[0,1]`$, $`U\sim\mathrm U(0,1)`$. Show $`\mathrm{Cov}(f(U),f(1-U))\le0`$, and deduce that the antithetic pair average has variance no larger than the average of two independent draws.

<details><summary><b>Show solution (proof, line by line)</b></summary>

**Setup.** Let $`g(u)=f(1-u)`$. If $`f`$ is nondecreasing, $`g`$ is nonincreasing (and vice versa).

**Step 1 — A pointwise inequality.** For all $`u,v\in[0,1]`$ the product $`(f(u)-f(v))(g(u)-g(v))\le0`$: if $`u\ge v`$ then $`f(u)-f(v)\ge0`$ and $`g(u)-g(v)\le0`$; if $`u\le v`$ both signs flip.

**Step 2 — Take expectations with $`U,V`$ independent copies.**

```math
0\ge E\bigl[(f(U)-f(V))(g(U)-g(V))\bigr]=2E[f(U)g(U)]-2E[f(U)]E[g(U)]=2\mathrm{Cov}(f(U),g(U)).
```

(Expanding, $`E[f(U)g(V)]=E[f(U)]E[g(V)]=E[f(U)]E[g(U)]`$ by independence, and the same for $`E[f(V)g(U)]`$.) Hence $`\mathrm{Cov}(f(U),f(1-U))\le0`$. $`\blacksquare`$

**Step 3 — Variance of the pair.** Since $`f(1-U)`$ has the same distribution as $`f(U)`$, $`\mathrm{Var}f(1-U)=\mathrm{Var}f(U)=\sigma^2`$ and

```math
\mathrm{Var}\Bigl[\tfrac{f(U)+f(1-U)}2\Bigr]=\tfrac12\bigl(\sigma^2+\mathrm{Cov}(f(U),f(1-U))\bigr)\le\tfrac{\sigma^2}2,
```

the variance of the mean of two independent draws. The estimator stays **unbiased** because $`E[f(1-U)]=E[f(U)]`$. $`\blacksquare`$

**Where monotonicity is essential.** If $`f(1-u)=f(u)`$ (a symmetric $`f`$) then $`\mathrm{Cov}=\sigma^2`$ and the pair average has variance $`\sigma^2`$ — **twice** that of two independent draws (Problem P17.8).

</details>

#### P17.8 — Experiment: when does variance reduction work?

For four integrands on $`[0,1]`$ compare plain Monte Carlo, antithetic variates and stratified sampling at the same number of evaluations ($`n=1\,000`$, 4 000 repetitions): $`e^u`$, $`u^2`$ (monotone), $`\sin^2(2\pi u)`$ (symmetric: $`f(1-u)=f(u)`$), $`\sin(2\pi u)`$ (antisymmetric: $`f(1-u)=-f(u)`$, true mean 0).

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** Plain: mean of $`f(U_i)`$ over 1 000 uniforms. Antithetic: 500 pairs $`\tfrac12(f(V)+f(1-V))`$. Stratified: one uniform point in each of 1 000 equal strata. Variances measured over 4 000 repetitions (`code/ch17_experiment.py vr2`, seed 1705).

**Measured results.**

| Integrand on $`[0,1]`$ | plain variance | antithetic variance | plain / antithetic | stratified variance | plain / stratified |
|---|---|---|---|---|---|
| $`e^u`$ (monotone) | 2.41e-04 | 7.99e-06 | 30.20× | 2.65e-10 | 911,923× |
| $`u^2`$ (monotone) | 8.79e-05 | 1.09e-05 | 8.05× | 1.13e-10 | 780,292× |
| $`\sin^2(2\pi u)`$ (symmetric, f(1-u)=f(u)) | 1.27e-04 | 2.51e-04 | 0.51× | 1.65e-09 | 77,296× |
| $`\sin(2\pi u)`$ (antisymmetric, f(1-u)=-f(u)) | 5.19e-04 | 2.58e-35 | 0 (to rounding) | 1.63e-09 | 318,479× |

**Analysis.**

* **Monotone integrands** ($`e^u`$, $`u^2`$): antithetic variates reduce the variance 30-fold and 8-fold, in line with the theorem of P17.7.
* **Symmetric** $`\sin^2(2\pi u)`$: the pair $`(f(V),f(1-V))`$ consists of two identical numbers, so the antithetic estimator is the plain mean of 500 values: its variance is **twice** the plain one (ratio 0.51).
* **Antisymmetric** $`\sin(2\pi u)`$: each pair averages to exactly 0, so the variance is zero to rounding: **perfect** — not because of monotonicity (the function is not monotone) but because of a special structure. The theorem is sufficient, not necessary.
* **Stratified sampling** wins by a factor of $`10^5`$–$`10^6`$ in every case here: for smooth one-dimensional integrands the variance falls like $`n^{-3}`$ instead of $`n^{-1}`$. Its advantage fades in high dimensions (strata multiply), where antithetic and control variates remain useful.

**Conclusion.** Variance-reduction methods exploit structure; check the structure first and measure the result, never assume it. Limitations: four one-dimensional integrands, one sample size.

</details>

#### P17.9 — Experiment: do confidence intervals for steady-state output cover?

Estimate the steady-state mean wait of the call centre with 3 agents ($`\rho=0.889`$, $`W_q=574.2`$ s) and 4 agents ($`\rho=0.667`$, $`W_q=68.1`$ s). Compare three 95 % interval procedures: **naive** (treat all waits after the warm-up as independent), **batch means** (20 batches) and **replication/deletion** (10 runs). Measure coverage over 400 repetitions, for runs of 5 000 and of 50 000 customers.

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** Each repetition simulates the queue from empty (Kiefer–Wolfowitz recursion), deletes 10 % (batch/naive) or 1 % per run (replication/deletion), builds the interval and records whether it contains the exact Erlang C value. Coverage standard error with 400 repetitions: about 1.1 percentage points (`code/ch17_experiment.py cover`).

**Measured results.**

| customers per run | $`\rho`$ | coverage: naive | coverage: batch means | coverage: replication/deletion | mean width: naive (s) | mean width: batch means (s) |
|---|---|---|---|---|---|---|
| 5,000 | 0.67 | 25.0 % | 92.0 % | 93.2 % | 8.1 | 42.0 |
| 5,000 | 0.89 | 9.0 % | 77.8 % | 75.5 % | 38.7 | 448.7 |
| 50,000 | 0.67 | 26.2 % | 94.5 % | 95.2 % | 2.6 | 14.7 |
| 50,000 | 0.89 | 10.2 % | 92.2 % | 92.2 % | 13.0 | 218.7 |

![Figure 17.9](images/fig17_cover.png)

**Analysis.**

* **The naive interval is useless:** it covers the true value only 9–26 % of the time — successive waits are positively correlated, so the effective sample size is far smaller than $`n`$ and the interval is much too narrow (its width is about one fifth of the batch-means width).
* **Batch means and replication/deletion** are about equally good. With 50 000 customers they reach 92–95 %, close to the nominal 95 %.
* **Short runs at heavy traffic are not enough even for the right methods:** at $`\rho=0.889`$ with 5 000 customers coverage is only 75–78 % (the batches are still correlated and the mean is biased by the start-up). The cure is a longer run, not a cleverer formula.

**Conclusion.** Use batch means or replications with a deleted warm-up, and check that the run is long relative to the system's correlation time (heavier traffic means longer correlation). Limitations: two traffic levels, M/M/c only, one batch count.

</details>

---

## 10. References

1. Law, A. M. (2015). *Simulation Modeling and Analysis* (5th ed.). McGraw-Hill. [[search catalogue]](https://openlibrary.org/search?q=Law+Simulation+Modeling+and+Analysis)
2. Banks, J., Carson, J. S., Nelson, B. L., & Nicol, D. M. (2010). *Discrete-Event System Simulation* (5th ed.). Pearson. [[search catalogue]](https://openlibrary.org/search?q=Banks+Carson+Nelson+Discrete-Event+System+Simulation)
3. Ross, S. M. (2022). *Simulation* (6th ed.). Academic Press. [[search catalogue]](https://openlibrary.org/search?q=Ross+Simulation+Academic+Press)
4. Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering.* Springer. [[search catalogue]](https://openlibrary.org/search?q=Glasserman+Monte+Carlo+Methods+in+Financial+Engineering)
5. Hammersley, J. M., & Handscomb, D. C. (1964). *Monte Carlo Methods.* Methuen. [[search catalogue]](https://openlibrary.org/search?q=Hammersley+Handscomb+Monte+Carlo+Methods)
6. Matsumoto, M., & Nishimura, T. (1998). Mersenne Twister: a 623-dimensionally equidistributed uniform pseudo-random number generator. *ACM Transactions on Modeling and Computer Simulation, 8*(1), 3–30. [[DOI]](https://doi.org/10.1145/272991.272995)
7. Lilliefors, H. W. (1967). On the Kolmogorov–Smirnov test for normality with mean and variance unknown. *Journal of the American Statistical Association, 62*(318), 399–402. [[DOI]](https://doi.org/10.1080/01621459.1967.10482916)
8. Kiefer, J., & Wolfowitz, J. (1955). On the theory of queues with many servers. *Transactions of the American Mathematical Society, 78*(1), 1–18. [[search]](https://www.google.com/search?q=Kiefer+Wolfowitz+1955+On+the+theory+of+queues+with+many+servers)
9. Welch, P. D. (1983). The statistical analysis of simulation results. In S. S. Lavenberg (Ed.), *The Computer Performance Modeling Handbook*, Academic Press, 268–328. [[search]](https://www.google.com/search?q=Welch+1983+statistical+analysis+of+simulation+results)
10. Allen, A. O. (1990). *Probability, Statistics, and Queueing Theory with Computer Science Applications* (2nd ed.). Academic Press — Allen–Cunneen approximation. [[search catalogue]](https://openlibrary.org/search?q=Allen+Probability+Statistics+and+Queueing+Theory)
11. Sargent, R. G. (2013). Verification and validation of simulation models. *Journal of Simulation, 7*(1), 12–24. [[search]](https://www.google.com/search?q=Sargent+2013+Verification+and+validation+of+simulation+models)
12. Wikipedia: [Monte Carlo method](https://en.wikipedia.org/wiki/Monte_Carlo_method) · [Variance reduction](https://en.wikipedia.org/wiki/Variance_reduction) · [Discrete-event simulation](https://en.wikipedia.org/wiki/Discrete-event_simulation) · [Kolmogorov–Smirnov test](https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test) · [Inverse transform sampling](https://en.wikipedia.org/wiki/Inverse_transform_sampling)
13. Documentation: [NumPy random Generator](https://numpy.org/doc/stable/reference/random/generator.html) · [`scipy.stats`](https://docs.scipy.org/doc/scipy/reference/stats.html) · [SimPy](https://simpy.readthedocs.io/)

*Previous: [Chapter 16](Ch16-Heuristics-Metaheuristics). Next: [Chapter 18 — Forecasting and Decision Support Systems](Ch18-Forecasting-and-DSS).*
