# Chapter 18 — Forecasting and Decision Support Systems

> **Level:** Postgraduate → research  
> **Syllabus coverage:** Research extension and Unit 4 case studies — time-series forecasting (moving average, exponential smoothing, Holt, Holt–Winters, ARIMA), forecast accuracy and bias, the link from forecasts to optimisation decisions, and the architecture of decision support systems (DSS) with industrial case studies.  
> **Prerequisites:** [Chapter 2](Ch02-Mathematical-Modelling) (error measures), [Chapter 3](Ch03-Linear-Programming) (LP), [Chapter 10](Ch10-Inventory-and-Supply-Chain) (newsvendor, $`(Q,R)`$), [Chapter 11](Ch11-Queueing-Theory) (Erlang C), [Chapter 17](Ch17-Simulation) (Monte Carlo)  
> **Runnable code:** `code/fc_tools.py` (forecasting methods, accuracy, rolling origin), `code/ch18_examples.py`, `code/ch18_experiment.py` (cached experiments in `code/ch18_results/`) · **Figures and tables:** `build/build_ch18.py`

**Contents** — [1 Introduction](#1-introduction) · [2 Real-world applications](#2-real-world-applications) · [3 Visual explanation](#3-visual-explanation) · [4 Mathematical formulation](#4-mathematical-formulation) · [5 Worked numerical examples](#5-worked-numerical-examples) · [6 Computational implementation](#6-computational-implementation) · [7 Interpretation](#7-interpretation) · [8 Limitations](#8-limitations) · [9 Practice problems](#9-practice-problems) · [10 References](#10-references)

---

## 1. Introduction

Almost every model in this wiki takes **demand, arrival rates, costs or prices as data**. In reality those numbers are *forecasts*, and the quality of a decision is limited by the quality of the forecast that feeds it. This chapter closes the loop in three steps:

1. **Forecasting methods** — from the naive forecast to exponential smoothing, Holt–Winters and ARIMA (Sections 4.1–4.5).
2. **Honest evaluation** — accuracy measures, bias, and *rolling-origin* testing that never lets a method see the future (Section 4.6).
3. **From forecast to decision** — how forecast error turns into safety stock, expected cost and service level, and how forecasting, optimisation and simulation are packaged into a **decision support system** (Sections 4.7–4.8 and Examples 18.6–18.8).

The central message: **a forecast is a distribution, not a number.** The point forecast sets the plan; the error spread sets the buffer, the cost and the risk.

## 2. Real-world applications

* **Retail and distribution:** weekly and monthly demand forecasts drive replenishment, safety stock and promotions ([Chapter 10](Ch10-Inventory-and-Supply-Chain), Example 18.6).
* **Process industries (refineries, steel, chemicals):** product demand forecasts bound the monthly production-planning LP (Example 18.7).
* **Call centres, hospitals, transport:** hourly or daily volume forecasts determine rosters (Example 18.8, [Chapter 11](Ch11-Queueing-Theory)).
* **Energy and utilities:** load forecasting for scheduling generation.
* **Finance and budgeting:** revenue and cost projections with prediction intervals.
* **Operations research practice:** nearly every deployed optimisation tool sits inside a DSS fed by a forecasting module.

## 3. Visual explanation

### 3.1 The demand series

The chapter uses one monthly demand series, generated so that the truth is known: a linear trend of 4 units per month, a yearly seasonal pattern, and random noise (standard deviation 30). Eight years are generated; the last twelve months are held out.

![Figure 18.1](images/fig18_series.png)

*Figure 18.1 — the series (left) and the seasonal pattern used to generate it (right). The dashed line is the noise-free signal, which a real forecaster never sees.*

### 3.2 Smoothing: noise versus lag

![Figure 18.2](images/fig18_ses.png)

*Figure 18.2 — simple exponential smoothing after a sudden level shift from 100 to 120. A small smoothing constant α filters noise well but reacts slowly; a large α reacts at once but passes the noise through. The moving average behaves like a SES with a fixed memory length.*

### 3.3 Why trend and seasonality need their own terms

![Figure 18.3](images/fig18_trend.png)

*Figure 18.3 — SES produces a flat forecast and falls ever further below a trending series; Holt's method adds a trend term (Example 18.2).*

## 4. Mathematical formulation

### 4.1 Notation and benchmarks

Observations $`x_1,\dots,x_n`$; a **one-step forecast** $`\hat x_{t+1|t}`$ uses only $`x_1,\dots,x_t`$; the **forecast error** is $`e_t=x_t-\hat x_t`$ (actual minus forecast). Two benchmarks every method must beat:

* **Naive:** $`\hat x_{t+h|t}=x_t`$.
* **Seasonal naive** (season length $`m`$): $`\hat x_{t+h|t}=x_{t+h-m\lceil h/m\rceil}`$ — the value from the same season last year.

### 4.2 Moving average and simple exponential smoothing (SES)

```math
\hat x_{t+1}=\frac1k\sum_{j=0}^{k-1}x_{t-j}\quad(\text{moving average}),\qquad
\ell_t=\alpha x_t+(1-\alpha)\ell_{t-1},\quad \hat x_{t+h|t}=\ell_t\quad(\text{SES},\ 0<\alpha<1)
```

Unrolling gives $`\ell_t=\alpha\sum_{j\ge0}(1-\alpha)^jx_{t-j}+(1-\alpha)^t\ell_0`$: **exponentially decaying weights** (Problem P18.7). Large $`\alpha`$ means short memory. $`\alpha`$ is chosen by minimising the sum of squared one-step errors; $`\ell_0`$ is set to $`x_1`$ here. Both methods give a *flat* forecast, so they suit series without trend or seasonality.

### 4.3 Holt's linear trend method

```math
\ell_t=\alpha x_t+(1-\alpha)(\ell_{t-1}+b_{t-1}),\qquad
b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1},\qquad
\hat x_{t+h|t}=\ell_t+h\,b_t
```

### 4.4 Holt–Winters (additive seasonality, period $`m`$)

```math
\begin{aligned}
\ell_t&=\alpha(x_t-s_{t-m})+(1-\alpha)(\ell_{t-1}+b_{t-1})\\
b_t&=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}\\
s_t&=\gamma(x_t-\ell_{t-1}-b_{t-1})+(1-\gamma)s_{t-m}\\
\hat x_{t+h|t}&=\ell_t+h\,b_t+s_{t+h-m(k+1)},\qquad k=\lfloor(h-1)/m\rfloor
\end{aligned}
```

Initial states are estimated from the first two seasons (level = mean of season 1, trend = difference of season means divided by $`m`$, seasonal indices = deviations of season 1); $`\alpha,\beta,\gamma`$ minimise the one-step SSE. The **multiplicative** variant ($`x_t/s_{t-m}`$) suits seasonal swings that grow with the level.

### 4.5 Autoregressive and ARIMA models

An **AR(1)** model $`z_t=c+\phi z_{t-1}+\varepsilon_t`$ ($`|\phi|<1`$) has process mean $`c/(1-\phi)`$ and forecast $`\hat z_{t+h|t}=\mu+\phi^h(z_t-\mu)`$ — the forecast decays geometrically to the mean. Its least-squares estimates are the regression of $`z_t`$ on $`z_{t-1}`$:

```math
\hat\phi=\frac{\sum(z_{t-1}-\bar x)(z_t-\bar y)}{\sum(z_{t-1}-\bar x)^2},\qquad \hat c=\bar y-\hat\phi\,\bar x
```

**ARIMA$`(p,d,q)`$** = autoregression of order $`p`$ and moving average of order $`q`$ applied to the series differenced $`d`$ times; **SARIMA$`(p,d,q)(P,D,Q)_m`$** adds seasonal terms and seasonal differencing. Special case: ARIMA$`(0,1,1)`$ is exactly SES with $`\alpha=1+\theta`$ (Problem P18.7). Parameters are estimated by maximum likelihood (here with `statsmodels`).

### 4.6 Accuracy, bias and honest evaluation

```math
\text{bias}=\tfrac1n\sum e_t,\quad \text{MAE}=\tfrac1n\sum|e_t|,\quad \text{RMSE}=\sqrt{\tfrac1n\sum e_t^2},\quad \text{MAPE}=\tfrac{100}n\sum\tfrac{|e_t|}{x_t},\quad \text{MASE}=\frac{\text{MAE}}{\text{MAE of the in-sample seasonal naive}}
```

MASE is scale-free and below 1 means "better than seasonal naive". The **tracking signal** $`TS_t=\sum_{s\le t}e_s\big/\text{MAD}_t`$ flags persistent bias (common alarm level: $`|TS|>4`$).

**Rolling-origin evaluation.** A method must be judged on forecasts made *before* the data were seen: choose origins $`t_0,t_0+1,\dots`$; at each origin refit using only $`x_1,\dots,x_t`$, forecast $`h=1,\dots,H`$ steps, compare with what happened, and average the errors by horizon. A single hold-out year is one noisy realisation of this (Problem P18.8). **Never** evaluate on the data used for fitting: in-sample fit always flatters flexible methods.

### 4.7 From forecast error to decisions

If the forecast error is (approximately) normal with standard deviation $`\sigma`$:

* **Newsvendor** (Chapter 10, $`C_u=p-c`$, $`C_o=c-v`$): optimal order $`Q^*=\mu+z\sigma`$ with $`z=\Phi^{-1}\!\big(\tfrac{C_u}{C_u+C_o}\big)`$ and minimum expected cost
```math
G(Q^*)=(C_u+C_o)\,\sigma\,\varphi(z)\qquad\text{— proportional to }\sigma .
```
* **$`(Q,R)`$ policy:** reorder point $`R=L\mu+z_{\text{SL}}\,\sigma\sqrt L`$; the safety stock $`z_{\text{SL}}\,\sigma\sqrt L`$ is proportional to $`\sigma`$.

So **halving the forecast error halves the cost of uncertainty and the safety stock**, whereas the central order quantity hardly changes (Example 18.6).

### 4.8 Decision support systems

A **DSS** is an interactive computer system that helps decision-makers use data and models to solve semi-structured problems (Gorry & Scott Morton, 1971; Sprague & Carlson, 1982). The classical architecture has three subsystems around the user:

![Figure 18.8](images/fig18_dss.png)

*Figure 18.8 — data management (what is known), model management (forecasts, optimisation, simulation, heuristics from Chapters 3–18) and the interface (dashboards, what-if). The decision-maker stays in the loop; the feedback path (actual outcomes versus forecasts) keeps the models honest.*

Design principles that matter in practice: (1) **the model is a tool, not an oracle** — show assumptions, intervals and alternatives; (2) **what-if and sensitivity analysis** are first-class features; (3) **monitor forecast accuracy** continuously (tracking signal, rolling errors) and retrain; (4) keep the **data pipeline** reliable — most DSS failures are data failures; (5) involve users — a DSS that planners do not trust is not used.

### 4.9 Derivations

**(a) AR(1) by least squares.** Minimise $`S(c,\phi)=\sum_{t=2}^n(z_t-c-\phi z_{t-1})^2`$ over the pairs $`(x_t,y_t)=(z_{t-1},z_t)`$. Setting the partial derivatives to zero gives the **normal equations**

```math
\frac{\partial S}{\partial c}=-2\sum(y-c-\phi x)=0\ \Rightarrow\ c=\bar y-\phi\bar x,\qquad
\frac{\partial S}{\partial\phi}=-2\sum x(y-c-\phi x)=0\ \Rightarrow\ \phi=\frac{\sum(x-\bar x)(y-\bar y)}{\sum(x-\bar x)^2}=\frac{S_{xy}}{S_{xx}} .
```

(Substitute $`c`$ into the second equation and use $`\sum x(y-\bar y)=\sum(x-\bar x)(y-\bar y)`$.)

**(b) AR(1) forecast and its error variance.** Let $`\mu=c/(1-\phi)`$ and $`z_t-\mu=\phi(z_{t-1}-\mu)+\varepsilon_t`$. Iterating $`h`$ times,

```math
z_{t+h}-\mu=\phi^h(z_t-\mu)+\sum_{j=0}^{h-1}\phi^j\varepsilon_{t+h-j},
```

so the forecast is $`\hat z_{t+h}=\mu+\phi^h(z_t-\mu)`$ and, the shocks being independent with variance $`\sigma^2`$,

```math
\operatorname{Var}(z_{t+h}-\hat z_{t+h})=\sigma^2\sum_{j=0}^{h-1}\phi^{2j}=\sigma^2\,\frac{1-\phi^{2h}}{1-\phi^2}\ \longrightarrow\ \frac{\sigma^2}{1-\phi^2}\quad(h\to\infty),
```

the variance of the process itself: far ahead the forecast is no better than the mean. For $`\phi=0.55,\ \sigma^2=1`$ the formula gives $`1,\ 1.3025,\ 1.394`$ for $`h=1,2,3`$ (confirmed by simulating one million paths: $`0.998,\ 1.301,\ 1.393`$).

**(c) Forecast variance of SES.** SES is optimal for the local-level model $`x_t=\ell_{t-1}+\varepsilon_t,\ \ell_t=\ell_{t-1}+\alpha\varepsilon_t`$. The forecast is $`\ell_t`$, and $`x_{t+h}=\ell_{t+h-1}+\varepsilon_{t+h}=\ell_t+\alpha\sum_{j=1}^{h-1}\varepsilon_{t+j}+\varepsilon_{t+h}`$, so

```math
\operatorname{Var}(x_{t+h}-\ell_t)=\sigma^2\big[1+(h-1)\alpha^2\big]:
```

the error variance grows **linearly** in $`h`$ (for $`\alpha=0.4`$: $`1,\ 1.16,\ 1.32`$; simulated $`0.995,\ 1.162,\ 1.318`$) — unlike the AR(1) which levels off. Prediction intervals are $`\hat x_{t+h}\pm z\sigma\sqrt{1+(h-1)\alpha^2}`$.

**(d) The newsvendor solution and its cost.** With demand $`D`$, order $`Q`$, underage cost $`C_u`$ and overage cost $`C_o`$, $`G(Q)=C_uE(D-Q)^++C_oE(Q-D)^+`$. Since $`\dfrac d{dQ}E(D-Q)^+=-P(D>Q)`$ and $`\dfrac d{dQ}E(Q-D)^+=P(D\le Q)`$,

```math
G'(Q)=-C_u\,(1-F(Q))+C_o\,F(Q)=0\ \Longrightarrow\ F(Q^*)=\frac{C_u}{C_u+C_o}.
```

For $`D\sim N(\mu,\sigma^2)`$ and $`z=(Q-\mu)/\sigma`$: $`E(D-Q)^+=\sigma[\varphi(z)-z(1-\Phi(z))]`$ and $`E(Q-D)^+=\sigma[\varphi(z)+z\Phi(z)]`$. Adding with weights,

```math
G=(C_u+C_o)\,\sigma\varphi(z)+\sigma z\big[C_o\Phi(z)-C_u(1-\Phi(z))\big],
```

and the bracket is $`0`$ at $`Q^*`$ (that is the first-order condition), leaving $`G(Q^*)=(C_u+C_o)\,\sigma\,\varphi(z^*)`$ — **proportional to $`\sigma`$**.

**(e) Safety stock.** If successive one-month forecast errors are independent with standard deviation $`\sigma`$, the error of the demand over a lead time of $`L`$ months has variance $`L\sigma^2`$; protecting it with service factor $`z`$ costs the safety stock $`z\,\sigma\sqrt L`$.

## 5. Worked numerical examples

> **Data conventions.** Examples 18.1–18.6 use the series of Figure 18.1 (months 1–84 for fitting, months 85–96 as the final hold-out; rolling origins start at month 60). The case studies (18.6–18.8) use ₹ and Indian industry units; all demand data are **simulated** with the generator in `code/fc_tools.py` and are not real company data.

### Example 18.1 — Moving average and simple exponential smoothing

{{STEPS_fig18_card_ses}}

**Moving average.** The 3-month moving average forecast of the next value is $`(60+58+63)/3=60.33`$.

**Choosing α.** The sum of squared one-step errors (for $`t=2,\dots,6`$):

{{SES_SSE}}

SSE falls as α grows because this short series trends upward, and a trending series needs a short memory. With a noisy *level* series a small α wins (Figure 18.2). SES with α = 0.3 forecasts **{{SES_NEXT}}** for the next value.

### Example 18.2 — A series with trend: SES versus Holt

A series $`x_t=1000+6t+\text{noise}`$ (standard deviation 25); both methods are fitted on $`t=0,\dots,59`$ (α, β by least squares) and forecast 12 months ahead:

{{TREND_TAB}}

![Figure 18.3 is shown in Section 3.3](images/fig18_trend.png)

**Reading.** SES (α = 0.52) is flat at 1 351: 9 units below the truth after one month and 75 below after twelve. Holt follows the trend; its slope estimate is slightly high (the least-squares fit put β at its upper bound 0.999 and α at 0.065, so the slope tracks recent increments closely), so it overshoots by about 13 after 1 month and 23 after 12. Neither is exact, but the flat forecast is biased by construction.

### Example 18.3 — Holt–Winters on the demand series, checked against `statsmodels`

**Step 1 — Fit.** Additive Holt–Winters on months 1–84: {{HW_PAR}} (β hit the lower bound: the data hold a steady trend, so the slope hardly needs updating). Residual standard deviation $`\hat\sigma=32.6`$ (the true noise standard deviation is 30). State at month 84: {{HW_STATE}}.

**Step 2 — Forecast the held-out year.**

{{HW_TAB}}

{{HW_ACC}}.

![Figure 18.4](images/fig18_hw.png)

*Figure 18.4 — one-step fits and the 12-month forecast with a ±1.96 σ̂ band; the realised values stay inside the band.*

**Step 3 — Cross-check.** With identical initial states and parameters, `statsmodels.tsa.holtwinters.ExponentialSmoothing` reproduces the fitted values to $`2\times10^{-13}`$ and the forecasts for steps 1–11 exactly. At step 12 (and 24) it differs from the textbook formula $`s_{t+h-m(k+1)}`$ used here by {{HW_DIFF}} units (0.5 %) — a seasonal-index convention at $`h=m`$ that I did not resolve; the textbook formula is used throughout.

**Reading.** The forecast is too low by 22.6 units on average (bias). The cause is visible in the parameters: the fitted trend, 3.4 units per month, is below the true 4.0, so the error accumulates over the year; the MAPE of 2.2 % hides a systematic bias that the bias and tracking-signal measures reveal.

### Example 18.4 — AR(1) by hand, and ARIMA

{{STEPS_fig18_card_ar}}

**Result.** {{AR_PAR}}; one-step forecast $`\hat z_{11}={{AR_FC}}`$ and long-run mean $`c/(1-\phi)={{AR_MEAN}}`$. `statsmodels.tsa.ar_model.AutoReg` (which is least squares) gives identical $`c`$ and $`\phi`$. The forecast decays towards the mean: $`\hat z_{11+h}=\mu+\phi^h(z_{10}-\mu)`$.

![Figure 18.5](images/fig18_ar.png)

*Figure 18.5 — the AR(1) fit is a straight line through the lagged scatter plot.*

**ARIMA on the demand series.** {{ARIMA_TXT}}. Three remarks: (1) plain ARIMA(1,1,1) has no seasonal term and cannot represent the yearly pattern (AIC 888.6 versus 702.3); (2) the seasonal model's MA coefficients sit at the invertibility boundary ($`-1`$), a classical sign of **over-differencing**: the series is a deterministic trend plus seasonality plus white noise, and differencing it twice introduces unit MA roots — the forecasts remain good (Example 18.5) but the parameters are not interpretable; (3) automatic order selection by AIC is common practice, but residual diagnostics must still be checked.

### Example 18.5 — Rolling-origin evaluation of seven methods

25 origins (months 60 to 84), forecast horizons 1–12, models refitted at every origin; MASE scale (in-sample seasonal-naive MAE of months 1–60) = {{MASE_SCALE}}.

{{ROLL_TAB}}

![Figure 18.6](images/fig18_roll.png)

*Figure 18.6 — RMSE by forecast horizon (left) and mean error (right).*

**Reading.**

* **Methods that model seasonality win** — Holt–Winters and SARIMA reach RMSE ≈ 30 at every horizon (close to the noise level 30), MASE ≈ 0.5. They are statistically indistinguishable here; Holt–Winters is simpler and transparent.
* **Naive and SES are equivalent** (the fitted α is 0.999, so SES just repeats the last value) and degrade with horizon, being wrong by about a full season swing at $`h=3`$–6 (RMSE up to 142).
* **Holt is worse than SES at medium horizons** (RMSE 166 at $`h=6`$): extrapolating a trend without the seasonal pattern is worse than not extrapolating.
* **Seasonal naive has a bias of +46 at $`h=1`$, rising to +52 at $`h=12`$**: it repeats last year's value and misses 12 months of trend growth (12 × 4 = 48). Its tracking signal exceeds 4 at the {{TS_FIRST}}th origin and reaches {{TS_FINAL}} at the last: a clear alarm. Naive, SES, Holt, Holt–Winters and SARIMA are within ±6 units of unbiased at $`h=1`$.
* **The moving average (12)** lags the trend and the season: bias +22 to +67.

### Example 18.6 — Case study C (inventory): what forecast accuracy is worth

A distributor sells a seasonal product with mean monthly demand 1 100 units, buys at ₹70, sells at ₹120 and clears leftovers at ₹40: $`C_u=50`$, $`C_o=30`$, critical ratio {{VAL_CR}}, $`z={{VAL_Z}}`$. The forecast-error standard deviations are the **one-step rolling-origin RMSEs** of Example 18.5. Expected cost per period at the optimal order (formula of Section 4.7), checked by a Monte Carlo simulation of 400 000 demands ([Chapter 17](Ch17-Simulation)); also the safety stock for a $`(Q,R)`$ policy with lead time $`L=2`$ months and 95 % cycle service ($`z=1.645`$, $`\sigma\sqrt L`$):

{{VAL_TAB}}

![Figure 18.7](images/fig18_value.png)

*Figure 18.7 — the expected cost and the safety stock are straight lines in σ.*

**Reading.**

* The formula and the simulation agree within the simulation's standard error (for example 938.6 versus 937.7 ± 1.1).
* **Holt–Winters cuts the expected cost of demand uncertainty from ₹1 567 to ₹939 per period (₹{{VAL_SAVE}}, {{VAL_SAVE_PCT}} %)** compared with the naive forecast, and the safety stock by {{VAL_SS}} units — because both are proportional to σ (51.7 versus 30.9).
* **The order quantity hardly changes** (1 116 versus 1 110): the gain comes from the buffer, not from the central plan. This is why accuracy improvements are valuable even when the point forecast looks similar.
* The seasonal naive forecast, which looks reasonable by eye, is the most expensive: its σ is 61, driven by its bias.

### Example 18.7 — Case study A (industrial planning): refinery crude-slate LP fed by forecasts

**Setting.** A small refinery processes up to 100 kbbl/day of two crudes: A (≤ 70 kbbl/day, costs ₹5 600/bbl) and B (₹5 100/bbl). Yields: crude A gives 0.40 gasoline, 0.35 diesel, 0.25 residue; crude B gives 0.25, 0.45, 0.30. Prices (₹/bbl): gasoline 7 800, diesel 7 300, residue 3 600. Gasoline and diesel sales are limited by monthly **demand**; production above demand is downgraded and sold at ₹3 600/bbl. Margins per barrel of crude: A ₹975, B ₹1 215.

**The DSS loop** (Figure 18.8): the forecast module predicts next month's gasoline and diesel demand ($`D_g,D_d`$ in kbbl/day); the model module solves

```math
\max\ \text{margin}_A\,x_A+\text{margin}_B\,x_B\quad\text{s.t.}\quad x_A+x_B\le100,\ x_A\le70,\ 0.40x_A+0.25x_B\le D_g,\ 0.35x_A+0.45x_B\le D_d
```

and the interface shows the plan. For forecast demand $`(33,41)`$ the LP gives $`x=`$ {{REF_X}} kbbl/day with profit ₹{{REF_PROFIT}} million/day: diesel demand and total capacity both bind.

**Experiment.** 12 test months of simulated gasoline and diesel demand (monthly means about 33 and 41 kbbl/day with trend and seasonality); the plan is made with each forecast and **evaluated on the actual demand**:

{{REF_TAB}}

![Figure 18.9](images/fig18_refinery.png)

*Figure 18.9 — profit lost against a planner who knew the demand, and the forecast errors behind it.*

**Reading.**

* Even the best forecast loses ₹{{REF_LOSS_HW_DAY}} million/day ({{REF_LOSS_HW_PCT}} % of profit) against perfect foresight: forecast error has a price.
* Holt–Winters beats seasonal naive by ₹{{REF_HW_SN}} million per year, but beats plain naive by only ₹{{REF_HW_NAIVE}} million per year — a difference that 12 months of data cannot distinguish from noise. The LP plan is flat near its optimum, so **a more accurate forecast helps only as much as the decision is sensitive to it**: the value of accuracy must be measured through the decision model, not through RMSE alone.
* Limitations of the case: two products, one-month horizon, simulated demand, no inventory carry-over.

### Example 18.8 — Case study B (services): call-centre staffing from hourly forecasts

**Setting.** A call centre (calls handled at 15 per agent-hour, as in Chapter 11) must meet **80 % of calls answered within 30 s** in every hour of a 12-hour day. For a forecast call rate $`\lambda`$ the DSS picks the smallest number of agents $`c`$ with Erlang C service level $`1-C(c,\lambda/\mu)\,e^{-(c\mu-\lambda)\,30/3600}\ge0.8`$ (an agent costs ₹400 per hour). Five weeks of hourly volumes with weekday pattern and random day-level shocks are simulated; the staffing for week 5 is computed from week 1–4 data, and then **evaluated with the true call rates**:

{{CALL_TAB}}

![Figure 18.10](images/fig18_callc.png)

*Figure 18.10 — left: forecast and staffing for one Monday; right: cost against reliability for the policies.*

**Reading.**

* The 4-week weekday average (RMSE 4.4 calls/h) misses the target in 11 % of hours; using only last week's value (RMSE 6.2) misses 18 %; using yesterday (RMSE 20) misses 23 %, since weekends and weekdays differ.
* Buying reliability by adding one agent to every hour makes **all** hours meet the target (for the two better forecasts) at {{CALL_EXTRA}} % higher staffing cost, whereas staffing from the true rate meets every hour at ₹26 114 per day — cheaper than both. The gap between the first two policies and the oracle is the price of forecast error; the decision-maker's cost-versus-reliability trade-off is exactly what a DSS should expose.
* The service level is computed with a steady-state formula per hour; transient effects and abandonment are ignored (see the simulation methods of Chapter 17).

### Example 18.9 — Holt's method by hand

Data $`x=100,\,108,\,115,\,119,\,128,\,135`$; $`\alpha=0.5`$, $`\beta=0.3`$; initial level $`\ell_0=100`$, trend $`b_0=8`$.

**Step 1 — Rules.** Forecast $`\hat x_t=\ell_{t-1}+b_{t-1}`$; then $`\ell_t=\alpha x_t+(1-\alpha)(\ell_{t-1}+b_{t-1})`$ and $`b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}`$.

**Step 2 — First period in full.** $`\hat x_1=100+8=108`$, error $`x_1-\hat x_1=100-108=-8`$; $`\ell_1=0.5(100)+0.5(108)=104`$; $`b_1=0.3(104-100)+0.7(8)=1.2+5.6=6.8`$.

**Step 3 — All periods.**

{{HOLT_TAB}}

**Step 4 — Forecasts from the last state** ($`\ell_6={{HOLT_L}}`$, $`b_6={{HOLT_B}}`$): $`\hat x_{7}=\ell_6+b_6={{HOLT_F1}}`$, $`\hat x_8={{HOLT_F2}}`$, $`\hat x_9={{HOLT_F3}}`$ — a straight line with the current slope.

> **Result.** The trend estimate falls from the initial 8 to about 6.4 because the data grow by about 7 per period; the sum of squared one-step errors is {{HOLT_SSE}}.

### Example 18.10 — One Holt–Winters update by hand

First observation of the demand series: $`x_1={{HW1_X}}`$. Initial states from the first year (Section 4.4): level $`\ell_0={{HW1_L0}}`$, trend $`b_0={{HW1_B0}}`$, seasonal index of month 1 $`s_{1-12}={{HW1_S0}}`$; parameters $`\alpha=0.0815,\ \beta=0.001,\ \gamma=0.2377`$.

**Step 1 — One-step forecast.** $`\hat x_1=\ell_0+b_0+s_{1-12}={{HW1_L0}}+{{HW1_B0}}+({{HW1_S0}})={{HW1_F}}`$.

**Step 2 — Error.** $`x_1-\hat x_1={{HW1_X}}-{{HW1_F}}={{HW1_E}}`$.

**Step 3 — Level.** $`\ell_1=\alpha(x_1-s_{1-12})+(1-\alpha)(\ell_0+b_0)=0.0815({{HW1_X}}+{{HW1_S0N}})+0.9185({{HW1_LB}})={{HW1_L1}}`$.

**Step 4 — Trend.** $`b_1=\beta(\ell_1-\ell_0)+(1-\beta)b_0=0.001({{HW1_DL}})+0.999({{HW1_B0}})={{HW1_B1}}`$ (almost unchanged: $`\beta`$ is tiny).

**Step 5 — Seasonal index.** $`s_1=\gamma(x_1-\ell_0-b_0)+(1-\gamma)s_{1-12}=0.2377({{HW1_RES}})+0.7623({{HW1_S0}})={{HW1_S1}}`$ — the index of month 1 moves down by {{HW1_DS}} because the month was lower than forecast.

> **Result.** After one observation: $`\ell_1={{HW1_L1}}`$, $`b_1={{HW1_B1}}`$, $`s_1={{HW1_S1}}`$. The same three lines, repeated 84 times, give the fit of Example 18.3.

### Example 18.11 — The refinery crude-slate LP solved by hand

For forecast demand $`(D_g,D_d)=(33,41)`$ kbbl/day (Example 18.7): $`\max\ 975x_A+1215x_B`$ s.t. $`x_A+x_B\le100`$, $`x_A\le70`$, $`0.40x_A+0.25x_B\le33`$, $`0.35x_A+0.45x_B\le41`$, $`x\ge0`$.

**Step 1 — Vertices** (intersections of pairs of constraint lines that satisfy all constraints) and the objective in ₹ thousand per day (111 900 means ₹111.9 million per day):

{{REF_VERT}}

**Step 2 — Optimum.** The largest value is at $`(40,60)`$: $`975(40)+1215(60)=39\,000+72\,900=111\,900`$ (₹111.9 million/day), where total capacity and diesel demand both bind: $`x_A+x_B=100`$ and $`0.35x_A+0.45x_B=41`$ give $`0.35x_A+45-0.45x_A=41\Rightarrow x_A=40`$, $`x_B=60`$. Check the others: gasoline $`0.40(40)+0.25(60)=31\le33`$ ✓, $`x_A=40\le70`$ ✓.

**Step 3 — Dual values (shadow prices).** With the two binding rows: $`y_1+0.35y_2=975`$ and $`y_1+0.45y_2=1215`$. Subtract: $`0.10\,y_2=240\Rightarrow y_2=2400`$ ₹ per bbl of diesel demand, and $`y_1=975-0.35(2400)=135`$ ₹ per bbl of crude capacity. Dual objective $`100(135)+41(2400)=13\,500+98\,400=111\,900`$ ✓ equal to the primal value (strong duality).

**Step 4 — Interpretation.** One more kbbl/day of diesel demand is worth ₹2 400 thousand/day; one more kbbl/day of crude capacity only ₹135 thousand/day — the plan is **demand-limited, not capacity-limited**. This is why forecasting diesel demand matters far more than expanding crude intake.

**Step 5 — Check by perturbation.** Solving the LP again with $`D_d=42`$ gives profit 114 300, i.e. $`+2\,400`$ ✓.

### Example 18.12 — Staffing one hour by Erlang C, by hand

The forecast call rate for an hour is $`\lambda=60`$ per hour; each agent serves $`\mu=15`$ per hour, so the offered load is $`a=\lambda/\mu=4`$ and at least $`c=5`$ agents are needed for stability. Target: 80 % of calls answered within 30 s.

**Step 1 — Formulas.**

```math
C(c,a)=\frac{\dfrac{a^c}{c!\,(1-a/c)}}{\displaystyle\sum_{k=0}^{c-1}\frac{a^k}{k!}+\dfrac{a^c}{c!\,(1-a/c)}},\qquad
P(W\le t)=1-C(c,a)\,e^{-(c\mu-\lambda)t}.
```

**Step 2 — $`c=5`$.** $`\sum_{k=0}^{4}\dfrac{4^k}{k!}=1+4+8+10.667+10.667=34.333`$; $`\dfrac{4^5}{5!(1-0.8)}=\dfrac{8.533}{0.2}=42.667`$; $`C=\dfrac{42.667}{34.333+42.667}=0.5541`$. $`P(W\le30\text{ s})=1-0.5541\,e^{-15\cdot30/3600}=1-0.5541(0.8825)=0.511`$.

**Step 3 — $`c=6`$.** $`\sum_{k=0}^{5}=34.333+8.533=42.867`$; $`\dfrac{4^6/6!}{1-4/6}=\dfrac{5.689}{0.3333}=17.067`$; $`C=\dfrac{17.067}{42.867+17.067}=0.2848`$; $`P=1-0.2848\,e^{-30\cdot30/3600}=1-0.2848(0.7788)=0.778`$.

**Step 4 — $`c=7`$.** $`\sum_{k=0}^{6}=42.867+5.689=48.556`$; $`\dfrac{4^7/7!}{1-4/7}=\dfrac{3.251}{0.4286}=7.585`$; $`C=\dfrac{7.585}{48.556+7.585}=0.1351`$; $`P=1-0.1351\,e^{-45\cdot30/3600}=1-0.1351(0.6873)=0.907`$.

| Agents $`c`$ | $`C(c,a)`$ | $`P(W\le30\text{ s})`$ | meets 80 %? |
|---|---|---|---|
| 5 | 0.5541 | 0.511 | no |
| 6 | 0.2848 | 0.778 | no (just) |
| 7 | 0.1351 | 0.907 | **yes** |

> **Result.** Staff **7 agents** in this hour (cost 7 × ₹400 = ₹2 800). If the true rate were 65 calls/hour instead of 60, seven agents would give $`P(W\le30\text{ s})=0.866`$ (still above 80 %) but six agents only $`0.697`$ — so a forecast that is 5 calls/hour too low would lead to a missed target only if it also made us choose six agents; the margin between the plans is what Example 18.8 measures.

## 6. Computational implementation

**Python (NumPy/SciPy; `statsmodels` for SARIMA and cross-checks)** — `code/fc_tools.py`

```python
import numpy as np
from fc_tools import gen_series, ses, holt, holt_winters, hw_init, hw_forecast, fit_params, ar1_ols, accuracy, rolling_origin, fc_hw, fc_snaive, newsvendor_normal

y, signal = gen_series(96, seed=1)                                          # demand series of this chapter
p, sse = fit_params(y[:84], lambda x, a, b, g: holt_winters(x, 12, a, b, g), 3)   # alpha, beta, gamma by least squares
fitted, state = holt_winters(y[:84], 12, *p)
print(hw_forecast(state, 12))                                               # 12-month forecast

c, phi, s2, resid = ar1_ols(np.array([2.0, 2.6, 3.1, 3.4, 2.8, 2.1, 1.7, 2.2, 2.9, 3.3]))   # AR(1) by least squares

E = rolling_origin(y, fc_hw, t0=60, H=12)                                   # errors: origins x horizons (actual - forecast)
print(np.sqrt((E**2).mean(0)))                                              # RMSE by horizon
nv = newsvendor_normal(1100, np.sqrt((E[:, 0]**2).mean()), price=120, cost=70, salvage=40)   # forecast error -> decision
```

The derivations and hand-worked numericals of Sections 4–5 (exact fractions, tables, identities) are checked by `code/derivation_checks.py`; all its assertions pass.

**Verified output** (`python code/ch18_examples.py`; experiments are run once with `python code/ch18_experiment.py series|roll|value|refinery|callc|multi` and cached):

```
{{VERIFIED}}
```

**Other tools.** `statsmodels` (`ExponentialSmoothing`, `ARIMA`, `SARIMAX`), `statsforecast` and `sktime` (fast automatic forecasting), Prophet; commercial demand-planning systems (SAP IBP, Oracle Demantra, Blue Yonder); Power BI / Tableau / Streamlit for the DSS interface. Only `statsmodels` was run in the build environment.

---

## 7. Interpretation

* **The benchmark comes first.** A forecasting method is only worth its complexity if it beats naive and seasonal naive on *out-of-sample, rolling-origin* errors (Example 18.5).
* **Bias is a separate failure mode from noise.** The seasonal naive and Holt–Winters forecasts had small MAPEs and persistent bias; track bias and the tracking signal, not only RMSE.
* **Accuracy is valued through the decision.** A 40 % lower forecast error cut inventory cost of uncertainty by 40 % (Example 18.6) but changed the refinery plan's profit by only a few percent (Example 18.7).
* **Forecast intervals matter as much as point forecasts**, because buffers and risk come from the spread; naive intervals are slightly too narrow (Problem P18.9).
* **A DSS keeps the human in the loop:** the model proposes, the planner disposes, and the feedback loop (actual versus forecast) is part of the system.

## 8. Limitations

* **All data here are simulated** with a known structure; real series have outliers, structural breaks, promotions, stock-outs (censored demand) and missing data. Methods that win here may not win there.
* **One horizon structure, one noise level.** Rolling-origin results depend on the series length (25 origins here); conclusions about two close methods (Holt–Winters versus SARIMA) are not statistically supported.
* **Parameters hit their bounds** (β = 0.001): a sign that the model is over-parameterised for the data; simpler methods or priors may be preferable.
* **Interval forecasts** here assume normal, uncorrelated errors with constant variance; real errors are skewed and heteroscedastic. Quantile and probabilistic forecasting methods are not covered.
* **Multiplicative seasonality, damped trends, hierarchical forecasts, intermittent demand (Croston), causal (regression) forecasts and machine-learning forecasters** are not treated; see the references.
* **The case studies are stylised** (two products, one-period horizon, steady-state staffing formula); real DSS projects add data engineering, governance and change management.
* The `statsmodels` forecast at $`h=m`$ differs from the textbook formula (Example 18.3); this was noted, not resolved.

---

## 9. Practice problems

> Each problem is followed immediately by its complete solution — try it first, then open **Show solution**.

### Level A — classroom

#### P18.1 — Moving average and SES by hand

Demand for five periods: 20, 24, 22, 28, 26. (a) Forecast period 6 with a 3-period moving average. (b) Forecast period 6 by SES with α = 0.4 and $`\ell_0=x_1=20`$.

<details><summary><b>Show solution</b></summary>

**(a)** $`(22+28+26)/3={{P181_MA}}`$.

**(b)** $`\ell_t=0.4x_t+0.6\ell_{t-1}`$: levels {{P181_STEPS}} for $`t=1,\dots,5`$, e.g. $`\ell_2=0.4(24)+0.6(20)=21.6`$. The forecast of period 6 is $`\ell_5=`$ **{{P181_SES}}**.

**Check:** the SES forecast (24.95) is below the moving average (25.33) because SES keeps weight on the older, lower values.

</details>

#### P18.2 — Accuracy measures

Actual demand 100, 110, 105, 120; forecasts 98, 115, 100, 118. Compute bias, MAE, RMSE and MAPE.

<details><summary><b>Show solution</b></summary>

**Errors** (actual − forecast): {{P182_E}}.

**Bias** $`=({{P182_E}})/4={{P182_BIAS}}`$; **MAE** $`=(2+5+5+2)/4={{P182_MAE}}`$; **RMSE** $`=\sqrt{(4+25+25+4)/4}={{P182_RMSE}}`$; **MAPE** $`=\frac{100}4\left(\frac2{100}+\frac5{110}+\frac5{105}+\frac2{120}\right)={{P182_MAPE}}\,\%`$.

**Check:** RMSE ≥ MAE ✓ (RMSE penalises the two errors of 5).

</details>

#### P18.3 — One Holt update

At the end of period $`t-1`$: level $`\ell=100`$, trend $`b=5`$; α = 0.4, β = 0.2. The observation is 112. Update and forecast one and two periods ahead.

<details><summary><b>Show solution</b></summary>

**Step 1 — Forecast made earlier:** $`\ell+b=105`$, error $`112-105=+7`$.

**Step 2 — Level:** $`\ell_t=0.4(112)+0.6(105)={{P183_L}}`$.

**Step 3 — Trend:** $`b_t=0.2(107.8-100)+0.8(5)={{P183_B}}`$.

**Step 4 — Forecasts:** $`\hat x_{t+1}=\ell_t+b_t={{P183_F1}}`$, $`\hat x_{t+2}=\ell_t+2b_t={{P183_F2}}`$.

**Check:** the trend estimate rose from 5 to 5.56 because the observation exceeded the forecast.

</details>

### Level B — examination

#### P18.4 — AR(1) by least squares

Series $`z=10,12,13,11,9,10,12,14`$. Estimate $`c`$ and $`\phi`$ by least squares, forecast the next two values and give the long-run mean.

<details><summary><b>Show solution</b></summary>

**Step 1 — Pairs** $`(z_{t-1},z_t)`$ for $`t=2,\dots,8`$ (7 pairs): means $`\bar x={{P184_MX}}`$, $`\bar y={{P184_MY}}`$.

**Step 2 — Sums:** $`S_{xy}={{P184_SXY}}`$, $`S_{xx}={{P184_SXX}}`$.

**Step 3 — Coefficients:** $`\hat\phi=S_{xy}/S_{xx}={{P184_PHI}}`$, $`\hat c=\bar y-\hat\phi\bar x={{P184_C}}`$.

**Step 4 — Forecasts:** $`\hat z_9=\hat c+\hat\phi(14)={{P184_FC}}`$; $`\hat z_{10}=\hat c+\hat\phi\hat z_9={{P184_FC2}}`$; mean $`\hat c/(1-\hat\phi)={{P184_MEAN}}`$.

**Check:** the forecasts move from 14 towards the mean, as the geometric decay predicts.

</details>

#### P18.5 — Newsvendor with a forecast of known accuracy

Expected demand 500, forecast-error standard deviation 40, price ₹90, cost ₹50, salvage ₹20. (a) Optimal order and expected cost. (b) What if a better method brings σ down to 25?

<details><summary><b>Show solution</b></summary>

**(a)** $`C_u=40`$, $`C_o=30`$, critical ratio $`40/70={{P185_CR}}`$, $`z={{P185_Z}}`$. $`Q^*=500+{{P185_Z}}(40)={{P185_Q1}}`$. Expected cost $`=(C_u+C_o)\sigma\varphi(z)=70\times40\times{{P185_PHI}}=`$ **₹{{P185_C1}}**.

**(b)** $`Q^*={{P185_Q2}}`$, expected cost ₹{{P185_C2}}: **₹{{P185_SAVE}} lower** per period.

**Check:** cost is proportional to σ: $`25/40=0.625`$ and $`{{P185_C2}}/{{P185_C1}}=0.625`$ ✓; the order quantity changes by only about 3 units.

</details>

#### P18.6 — Tracking signal

Forecast errors in six successive periods: 2, 3, 4, 5, 6, 7. Compute the tracking signal and say when it first exceeds 4 in absolute value.

<details><summary><b>Show solution</b></summary>

{{P186_TAB}}

The tracking signal is the cumulative error divided by the mean absolute deviation so far. It equals exactly 4.0 at period 4 and first exceeds the threshold 4 at period **{{P186_FIRST}}**, and then continues to rise: all errors have the same sign, so the forecasts are persistently too low.

**Check:** with unbiased errors the signs alternate and $`TS`$ stays near 0.

</details>

### Level C — research

#### P18.7 — SES is an exponentially weighted average, and optimal for ARIMA(0,1,1)

(a) Show that $`\ell_t=\alpha\sum_{j=0}^{t-1}(1-\alpha)^jx_{t-j}+(1-\alpha)^t\ell_0`$ and that the weights sum to 1. (b) Show that for the process $`x_t=x_{t-1}+\varepsilon_t+\theta\varepsilon_{t-1}`$ ($`-1<\theta<0`$) the optimal one-step forecast is SES with $`\alpha=1+\theta`$.

<details><summary><b>Show solution (proof, line by line)</b></summary>

**(a)** By induction. For $`t=1`$: $`\ell_1=\alpha x_1+(1-\alpha)\ell_0`$ ✓. If the formula holds for $`t-1`$,

```math
\ell_t=\alpha x_t+(1-\alpha)\Bigl[\alpha\sum_{j=0}^{t-2}(1-\alpha)^jx_{t-1-j}+(1-\alpha)^{t-1}\ell_0\Bigr]=\alpha\sum_{j=0}^{t-1}(1-\alpha)^jx_{t-j}+(1-\alpha)^t\ell_0 .
```

The weights sum to $`\alpha\frac{1-(1-\alpha)^t}{\alpha}+(1-\alpha)^t=1`$. $`\blacksquare`$

**(b)** In the invertible model $`\varepsilon_t`$ is the one-step forecast error $`x_t-\hat x_{t|t-1}`$, and the best forecast is $`\hat x_{t+1|t}=x_t+\theta\varepsilon_t`$ (the future shock $`\varepsilon_{t+1}`$ has mean 0). Substituting $`\varepsilon_t=x_t-\hat x_{t|t-1}`$:

```math
\hat x_{t+1|t}=x_t+\theta\bigl(x_t-\hat x_{t|t-1}\bigr)=(1+\theta)x_t-\theta\hat x_{t|t-1}=\alpha x_t+(1-\alpha)\hat x_{t|t-1},\qquad\alpha=1+\theta .
```

This is the SES recursion; $`\alpha\in(0,1)`$ exactly when $`-1<\theta<0`$. $`\blacksquare`$

**Consequence.** SES is not just a heuristic: it is the minimum-mean-square-error forecast for a random walk observed with noise (a local-level model). It is optimal only for that model; with trend or seasonality (Example 18.5) it is not.

</details>

#### P18.8 — Experiment: one hold-out year versus rolling origins

Generate 30 monthly series of 96 months (trend 0–6, noise 20–50, AR(1) noise coefficient 0–0.5, seasonal amplitude 0.5–1.5 times the base pattern). For seasonal naive, SES and Holt–Winters compute the RMSE of 12-month forecasts (a) from one origin at month 84 and (b) averaged over 25 rolling origins (months 60–84). How often do the two evaluations choose the same best method? How different are the RMSE values?

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** `code/ch18_experiment.py multi`; seed 1804; methods refitted at every origin; RMSE over all 12 horizons.

**Measured results.**

{{MULTI_TAB}}

Both evaluations pick the same best method in **{{MULTI_AGREE}} of 30** series.

![Figure 18.11](images/fig18_calib.png)

**Analysis.**

* **Ranking** is quite stable: Holt–Winters wins almost every series in both evaluations, SES never wins.
* **The size of the error is not stable:** for a single series the RMSE from one hold-out year differs from the rolling-origin value by a median of 14 % (Holt–Winters) and 30 % (SES); for SES the mean RMSE is 161 on one split and 120 on rolling origins. A single 12-month test is one noisy draw; anything that compares close methods or quotes accuracy to two digits needs many origins.

**Conclusion.** Use rolling-origin evaluation. Limitations: one data-generating family; the 25 origins of a series overlap heavily and are not independent.

</details>

#### P18.9 — Experiment: are Holt–Winters prediction intervals calibrated?

For the 30 series of P18.8 and 25 origins each, build the interval $`\hat x_{t+h|t}\pm1.96\hat\sigma`$ with $`\hat\sigma`$ the in-sample one-step residual standard deviation. Measure the fraction of realised values inside the interval for horizons 1, 3, 6, 12.

<details><summary><b>Show solution (design, measured results, conclusion)</b></summary>

**Design.** Same series; the model is refitted at each origin; 750 forecast–actual pairs per horizon.

**Measured results.**

{{COV_TAB}}

**Analysis.**

* The interval is nearly right at $`h=1`$ (95.9 % versus 95 %) and **too narrow at longer horizons** (about 92–93 %): $`\hat\sigma`$ describes one-step errors only, ignores the growth of forecast variance with the horizon (parameter and state uncertainty, and the AR(1) noise, whose coefficient is between 0 and 0.5 in every series) and is estimated in sample, which is optimistic.
* The shortfall of 2–3 percentage points looks small, but with 750 correlated pairs per horizon (origins of the same series overlap) the standard error is probably larger than the binomial 0.8 points, so the exact size is uncertain.

**Conclusion.** For planning, intervals should be calibrated on **rolling-origin errors by horizon** (as in Example 18.6, where σ came from out-of-sample errors), not on in-sample residuals. Limitations: normal errors, one model, one data family.

</details>

---

## 10. References

1. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. [[free online]](https://otexts.com/fpp3/)
2. Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley. [[search catalogue]](https://openlibrary.org/search?q=Box+Jenkins+Time+Series+Analysis+Forecasting+and+Control)
3. Holt, C. C. (2004). Forecasting seasonals and trends by exponentially weighted moving averages. *International Journal of Forecasting, 20*(1), 5–10 (reprint of the 1957 report). [[DOI]](https://doi.org/10.1016/j.ijforecast.2003.09.015)
4. Winters, P. R. (1960). Forecasting sales by exponentially weighted moving averages. *Management Science, 6*(3), 324–342. [[DOI]](https://doi.org/10.1287/mnsc.6.3.324)
5. Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. [[DOI]](https://doi.org/10.1016/j.ijforecast.2006.03.001)
6. Gardner, E. S. (2006). Exponential smoothing: the state of the art — Part II. *International Journal of Forecasting, 22*(4), 637–666. [[DOI]](https://doi.org/10.1016/j.ijforecast.2006.03.005)
7. Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting, 16*(4), 437–450. [[search]](https://www.google.com/search?q=Tashman+2000+Out-of-sample+tests+of+forecasting+accuracy)
8. Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting, 36*(1), 54–74. [[DOI]](https://doi.org/10.1016/j.ijforecast.2019.04.014)
9. Gorry, G. A., & Scott Morton, M. S. (1971). A framework for management information systems. *Sloan Management Review, 13*(1), 55–70. [[search]](https://www.google.com/search?q=Gorry+Scott+Morton+1971+A+framework+for+management+information+systems)
10. Sprague, R. H., & Carlson, E. D. (1982). *Building Effective Decision Support Systems.* Prentice-Hall. [[search catalogue]](https://openlibrary.org/search?q=Sprague+Carlson+Building+Effective+Decision+Support+Systems)
11. Power, D. J. (2002). *Decision Support Systems: Concepts and Resources for Managers.* Quorum Books. [[search catalogue]](https://openlibrary.org/search?q=Power+Decision+Support+Systems+Concepts+and+Resources+for+Managers)
12. Wikipedia: [Exponential smoothing](https://en.wikipedia.org/wiki/Exponential_smoothing) · [Autoregressive integrated moving average](https://en.wikipedia.org/wiki/Autoregressive_integrated_moving_average) · [Decision support system](https://en.wikipedia.org/wiki/Decision_support_system) · [Forecast error](https://en.wikipedia.org/wiki/Forecast_error)
13. Documentation: [`statsmodels.tsa.holtwinters`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html) · [`statsmodels` ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html) · [`scipy.optimize.linprog`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html)

*Previous: [Chapter 17](Ch17-Simulation). Next: [Chapter 19 — Computational Experiments and Research Methodology](Ch19-Computational-Experiments).*
