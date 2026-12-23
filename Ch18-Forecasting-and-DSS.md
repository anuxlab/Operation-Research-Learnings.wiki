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
\mathrm{Var}(z_{t+h}-\hat z_{t+h})=\sigma^2\sum_{j=0}^{h-1}\phi^{2j}=\sigma^2\,\frac{1-\phi^{2h}}{1-\phi^2}\ \longrightarrow\ \frac{\sigma^2}{1-\phi^2}\quad(h\to\infty),
```

the variance of the process itself: far ahead the forecast is no better than the mean. For $`\phi=0.55,\ \sigma^2=1`$ the formula gives $`1,\ 1.3025,\ 1.394`$ for $`h=1,2,3`$ (confirmed by simulating one million paths: $`0.998,\ 1.301,\ 1.393`$).

**(c) Forecast variance of SES.** SES is optimal for the local-level model $`x_t=\ell_{t-1}+\varepsilon_t,\ \ell_t=\ell_{t-1}+\alpha\varepsilon_t`$. The forecast is $`\ell_t`$, and $`x_{t+h}=\ell_{t+h-1}+\varepsilon_{t+h}=\ell_t+\alpha\sum_{j=1}^{h-1}\varepsilon_{t+j}+\varepsilon_{t+h}`$, so

```math
\mathrm{Var}(x_{t+h}-\ell_t)=\sigma^2\big[1+(h-1)\alpha^2\big]:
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

**Worked numerical, step by step — Ex 18.1: Exponential smoothing, by hand**

**Given.** Data $`x=52,\,48,\,55,\,60,\,58,\,63`$;  SES with $`\alpha=0.3`$ and starting level $`\ell_0=x_1=52`$

**Step 1 —** recursion $`\ell_t=\alpha x_t+(1-\alpha)\ell_{t-1}`$,  forecast of $`x_{t+1}`$ is $`\ell_t`$

$`\ell_1=52`$,  $`\ell_2=0.3(48)+0.7(52)=50.80`$,  $`\ell_3=0.3(55)+0.7(50.80)=52.06`$

$`\ell_4=0.3(60)+0.7(52.06)=54.442`$,  $`\ell_5=0.3(58)+0.7(54.442)=55.509`$

$`\ell_6=0.3(63)+0.7(55.509)=57.757`$

**Step 2 —** errors of the one-step forecasts (actual − forecast)

$`e_2=-4.0,\ e_3=4.2,\ e_4=7.94,\ e_5=3.558,\ e_6=7.491`$,  SSE $`=165.45`$

**Check.** errors are mostly positive: the data trend up, so SES lags $`\checkmark`$

> **Result.** forecast of $`x_7`$ $`=57.76`$  (SSE at $`\alpha=0.9`$ is only 117.2)

**Moving average.** The 3-month moving average forecast of the next value is $`(60+58+63)/3=60.33`$.

**Choosing α.** The sum of squared one-step errors (for $`t=2,\dots,6`$):

| $`\alpha`$ | SSE of one-step errors (t = 2…6) |
|---|---|
| 0.1 | 214.77 |
| 0.3 | 165.45 |
| 0.5 | 134.83 |
| 0.7 | 120.13 |
| 0.9 | 117.24 |

SSE falls as α grows because this short series trends upward, and a trending series needs a short memory. With a noisy *level* series a small α wins (Figure 18.2). SES with α = 0.3 forecasts **57.76** for the next value.

### Example 18.2 — A series with trend: SES versus Holt

A series $`x_t=1000+6t+\text{noise}`$ (standard deviation 25); both methods are fitted on $`t=0,\dots,59`$ (α, β by least squares) and forecast 12 months ahead:

| Method | α | β | forecast 1 month ahead | 6 months | 12 months |
|---|---|---|---|---|---|
| SES | 0.523 | — | 1351.0 | 1351.0 | 1351.0 |
| Holt | 0.065 | 0.999 | 1372.8 | 1407.5 | 1449.1 |
| true trend line |  |  | 1360 | 1390 | 1426 |

![Figure 18.3 is shown in Section 3.3](images/fig18_trend.png)

**Reading.** SES (α = 0.52) is flat at 1 351: 9 units below the truth after one month and 75 below after twelve. Holt follows the trend; its slope estimate is slightly high (the least-squares fit put β at its upper bound 0.999 and α at 0.065, so the slope tracks recent increments closely), so it overshoots by about 13 after 1 month and 23 after 12. Neither is exact, but the flat forecast is biased by construction.

### Example 18.3 — Holt–Winters on the demand series, checked against `statsmodels`

**Step 1 — Fit.** Additive Holt–Winters on months 1–84: α = 0.0815, β = 0.0010, γ = 0.2377 (β hit the lower bound: the data hold a steady trend, so the slope hardly needs updating). Residual standard deviation $`\hat\sigma=32.6`$ (the true noise standard deviation is 30). State at month 84: level 1316.3, trend 3.405 per month.

**Step 2 — Forecast the held-out year.**

| Month | actual | forecast | error |
|---|---|---|---|
| 1 | 1279.2 | 1227.7 | 51.5 |
| 2 | 1297.1 | 1267.3 | 29.8 |
| 3 | 1301.5 | 1304.2 | -2.8 |
| 4 | 1364.6 | 1338.8 | 25.9 |
| 5 | 1422.0 | 1394.9 | 27.1 |
| 6 | 1456.7 | 1410.9 | 45.8 |
| 7 | 1483.0 | 1445.0 | 37.9 |
| 8 | 1438.4 | 1407.3 | 31.1 |
| 9 | 1391.8 | 1378.9 | 12.9 |
| 10 | 1350.9 | 1350.5 | 0.4 |
| 11 | 1344.3 | 1289.1 | 55.3 |
| 12 | 1209.1 | 1253.1 | -43.9 |

RMSE 34.9, MAE 30.4, MAPE 2.24 %, bias +22.6.

![Figure 18.4](images/fig18_hw.png)

*Figure 18.4 — one-step fits and the 12-month forecast with a ±1.96 σ̂ band; the realised values stay inside the band.*

**Step 3 — Cross-check.** With identical initial states and parameters, `statsmodels.tsa.holtwinters.ExponentialSmoothing` reproduces the fitted values to $`2\times10^{-13}`$ and the forecasts for steps 1–11 exactly. At step 12 (and 24) it differs from the textbook formula $`s_{t+h-m(k+1)}`$ used here by 6.77 units (0.5 %) — a seasonal-index convention at $`h=m`$ that I did not resolve; the textbook formula is used throughout.

**Reading.** The forecast is too low by 22.6 units on average (bias). The cause is visible in the parameters: the fitted trend, 3.4 units per month, is below the true 4.0, so the error accumulates over the year; the MAPE of 2.2 % hides a systematic bias that the bias and tracking-signal measures reveal.

### Example 18.4 — AR(1) by hand, and ARIMA

**Worked numerical, step by step — Ex 18.4: AR(1) by least squares, by hand**

**Given.** Series $`z=2.0,\,2.6,\,3.1,\,3.4,\,2.8,\,2.1,\,1.7,\,2.2,\,2.9,\,3.3`$  (10 values, 9 pairs $`(z_{t-1},z_t)`$)

**Step 1 —** means of the 9 pairs

$`\bar x=\overline{z_{t-1}}=2.5333`$,  $`\bar y=\overline{z_t}=2.6778`$

**Step 2 —** sums of products

$`S_{xy}=\sum(x-\bar x)(y-\bar y)=1.4067`$,  $`S_{xx}=\sum(x-\bar x)^2=2.5600`$

**Step 3 —** least-squares coefficients

$`\hat\phi=S_{xy}/S_{xx}=0.5495`$,  $`\hat c=\bar y-\hat\phi\bar x=1.2858`$

**Step 4 —** forecast

$`\hat z_{11}=\hat c+\hat\phi\,z_{10}=1.2858+0.5495(3.3)=3.099`$

**Check.** matches statsmodels AutoReg exactly $`\checkmark`$

> **Result.** $`\hat\phi=0.549`$, forecast of $`z_{11}=3.10`$

**Result.** c = 1.2858, φ = 0.5495, σ² = 0.2718; one-step forecast $`\hat z_{11}=3.099`$ and long-run mean $`c/(1-\phi)=2.854`$. `statsmodels.tsa.ar_model.AutoReg` (which is least squares) gives identical $`c`$ and $`\phi`$. The forecast decays towards the mean: $`\hat z_{11+h}=\mu+\phi^h(z_{10}-\mu)`$.

![Figure 18.5](images/fig18_ar.png)

*Figure 18.5 — the AR(1) fit is a straight line through the lagged scatter plot.*

**ARIMA on the demand series.** ARIMA(1,1,1) on the raw series: AR coefficient 0.410, MA coefficient -0.207, AIC 888.6; SARIMA(1,1,1)(0,1,1)$`_{12}`$: AR 0.054, MA -0.9995, seasonal MA -0.9985, AIC 702.3. Three remarks: (1) plain ARIMA(1,1,1) has no seasonal term and cannot represent the yearly pattern (AIC 888.6 versus 702.3); (2) the seasonal model's MA coefficients sit at the invertibility boundary ($`-1`$), a classical sign of **over-differencing**: the series is a deterministic trend plus seasonality plus white noise, and differencing it twice introduces unit MA roots — the forecasts remain good (Example 18.5) but the parameters are not interpretable; (3) automatic order selection by AIC is common practice, but residual diagnostics must still be checked.

### Example 18.5 — Rolling-origin evaluation of seven methods

25 origins (months 60 to 84), forecast horizons 1–12, models refitted at every origin; MASE scale (in-sample seasonal-naive MAE of months 1–60) = 48.3.

| Method | RMSE h=1 | h=3 | h=6 | h=12 | MAE (all h) | MASE | bias |
|---|---|---|---|---|---|---|---|
| naive | 51.7 | 99.5 | 141.6 | 65.0 | 88.1 | 1.83 | +34.4 |
| seasonal naive | 61.4 | 61.6 | 66.1 | 65.0 | 54.7 | 1.13 | +50.0 |
| moving average (12) | 73.5 | 74.8 | 87.9 | 102.8 | 74.0 | 1.53 | +50.0 |
| SES | 51.7 | 99.5 | 141.5 | 65.0 | 88.1 | 1.83 | +34.4 |
| Holt | 53.2 | 108.5 | 166.0 | 75.8 | 103.9 | 2.15 | +9.7 |
| Holt-Winters | 30.9 | 29.7 | 31.9 | 31.1 | 24.9 | 0.52 | +10.4 |
| SARIMA(1,1,1)(0,1,1)12 | 29.9 | 28.7 | 29.4 | 29.3 | 23.3 | 0.48 | +5.4 |

![Figure 18.6](images/fig18_roll.png)

*Figure 18.6 — RMSE by forecast horizon (left) and mean error (right).*

**Reading.**

* **Methods that model seasonality win** — Holt–Winters and SARIMA reach RMSE ≈ 30 at every horizon (close to the noise level 30), MASE ≈ 0.5. They are statistically indistinguishable here; Holt–Winters is simpler and transparent.
* **Naive and SES are equivalent** (the fitted α is 0.999, so SES just repeats the last value) and degrade with horizon, being wrong by about a full season swing at $`h=3`$–6 (RMSE up to 142).
* **Holt is worse than SES at medium horizons** (RMSE 166 at $`h=6`$): extrapolating a trend without the seasonal pattern is worse than not extrapolating.
* **Seasonal naive has a bias of +46 at $`h=1`$, rising to +52 at $`h=12`$**: it repeats last year's value and misses 12 months of trend growth (12 × 4 = 48). Its tracking signal exceeds 4 at the 5th origin and reaches 22.4 at the last: a clear alarm. Naive, SES, Holt, Holt–Winters and SARIMA are within ±6 units of unbiased at $`h=1`$.
* **The moving average (12)** lags the trend and the season: bias +22 to +67.

### Example 18.6 — Case study C (inventory): what forecast accuracy is worth

A distributor sells a seasonal product with mean monthly demand 1 100 units, buys at ₹70, sells at ₹120 and clears leftovers at ₹40: $`C_u=50`$, $`C_o=30`$, critical ratio 0.625, $`z=0.3186`$. The forecast-error standard deviations are the **one-step rolling-origin RMSEs** of Example 18.5. Expected cost per period at the optimal order (formula of Section 4.7), checked by a Monte Carlo simulation of 400 000 demands ([Chapter 17](Ch17-Simulation)); also the safety stock for a $`(Q,R)`$ policy with lead time $`L=2`$ months and 95 % cycle service ($`z=1.645`$, $`\sigma\sqrt L`$):

| Forecast method | σ (h=1 RMSE) | optimal order $`Q^*`$ | expected cost, formula (Rs) | expected cost, Monte Carlo (Rs) | safety stock | reorder point $`R`$ |
|---|---|---|---|---|---|---|
| naive | 51.7 | 1116.5 | 1567 | 1569 ± 2 | 120 | 2320 |
| seasonal naive | 61.4 | 1119.6 | 1862 | 1859 ± 2 | 143 | 2343 |
| SES | 51.7 | 1116.5 | 1567 | 1568 ± 2 | 120 | 2320 |
| Holt-Winters | 30.9 | 1109.9 | 939 | 938 ± 1 | 72 | 2272 |
| SARIMA(1,1,1)(0,1,1)12 | 29.9 | 1109.5 | 906 | 907 ± 1 | 70 | 2270 |

![Figure 18.7](images/fig18_value.png)

*Figure 18.7 — the expected cost and the safety stock are straight lines in σ.*

**Reading.**

* The formula and the simulation agree within the simulation's standard error (for example 938.6 versus 937.7 ± 1.1).
* **Holt–Winters cuts the expected cost of demand uncertainty from ₹1 567 to ₹939 per period (₹629, 40 %)** compared with the naive forecast, and the safety stock by 48 units — because both are proportional to σ (51.7 versus 30.9).
* **The order quantity hardly changes** (1 116 versus 1 110): the gain comes from the buffer, not from the central plan. This is why accuracy improvements are valuable even when the point forecast looks similar.
* The seasonal naive forecast, which looks reasonable by eye, is the most expensive: its σ is 61, driven by its bias.

### Example 18.7 — Case study A (industrial planning): refinery crude-slate LP fed by forecasts

**Setting.** A small refinery processes up to 100 kbbl/day of two crudes: A (≤ 70 kbbl/day, costs ₹5 600/bbl) and B (₹5 100/bbl). Yields: crude A gives 0.40 gasoline, 0.35 diesel, 0.25 residue; crude B gives 0.25, 0.45, 0.30. Prices (₹/bbl): gasoline 7 800, diesel 7 300, residue 3 600. Gasoline and diesel sales are limited by monthly **demand**; production above demand is downgraded and sold at ₹3 600/bbl. Margins per barrel of crude: A ₹975, B ₹1 215.

**The DSS loop** (Figure 18.8): the forecast module predicts next month's gasoline and diesel demand ($`D_g,D_d`$ in kbbl/day); the model module solves

```math
\max\ \text{margin}_A\,x_A+\text{margin}_B\,x_B\quad\text{s.t.}\quad x_A+x_B\le100,\ x_A\le70,\ 0.40x_A+0.25x_B\le D_g,\ 0.35x_A+0.45x_B\le D_d
```

and the interface shows the plan. For forecast demand $`(33,41)`$ the LP gives $`x=`$ (40, 60) kbbl/day with profit ₹111.9 million/day: diesel demand and total capacity both bind.

**Experiment.** 12 test months of simulated gasoline and diesel demand (monthly means about 33 and 41 kbbl/day with trend and seasonality); the plan is made with each forecast and **evaluated on the actual demand**:

| Demand forecast used to plan | profit (Rs million/day) | per year (Rs million) | loss vs perfect foresight (Rs million/yr) | forecast RMSE gasoline / diesel (kbbl/d) |
|---|---|---|---|---|
| oracle | 116.12 | 42,382 | — | — |
| naive | 113.95 | 41,591 | 791 | 1.68 / 2.22 |
| seasonal naive | 112.46 | 41,048 | 1,335 | 1.65 / 1.99 |
| Holt-Winters | 114.00 | 41,608 | 774 | 1.39 / 1.47 |

![Figure 18.9](images/fig18_refinery.png)

*Figure 18.9 — profit lost against a planner who knew the demand, and the forecast errors behind it.*

**Reading.**

* Even the best forecast loses ₹2.12 million/day (1.8 % of profit) against perfect foresight: forecast error has a price.
* Holt–Winters beats seasonal naive by ₹561 million per year, but beats plain naive by only ₹17 million per year — a difference that 12 months of data cannot distinguish from noise. The LP plan is flat near its optimum, so **a more accurate forecast helps only as much as the decision is sensitive to it**: the value of accuracy must be measured through the decision model, not through RMSE alone.
* Limitations of the case: two products, one-month horizon, simulated demand, no inventory carry-over.

### Example 18.8 — Case study B (services): call-centre staffing from hourly forecasts

**Setting.** A call centre (calls handled at 15 per agent-hour, as in Chapter 11) must meet **80 % of calls answered within 30 s** in every hour of a 12-hour day. For a forecast call rate $`\lambda`$ the DSS picks the smallest number of agents $`c`$ with Erlang C service level $`1-C(c,\lambda/\mu)\,e^{-(c\mu-\lambda)\,30/3600}\ge0.8`$ (an agent costs ₹400 per hour). Five weeks of hourly volumes with weekday pattern and random day-level shocks are simulated; the staffing for week 5 is computed from week 1–4 data, and then **evaluated with the true call rates**:

| Staffing based on | forecast RMSE (calls/h) | cost per day (Rs) | hours meeting 80/30 | mean service level |
|---|---|---|---|---|
| oracle (knows the true rate) | 0.00 | 26,114 | 100.0 % | 87.4 % |
| mean of same weekday, last 4 weeks | 4.39 | 26,343 | 89.3 % | 87.3 % |
| mean of same weekday, last 4 weeks + 1 agent | 4.39 | 31,143 | 100.0 % | 95.6 % |
| same weekday last week | 6.22 | 26,229 | 82.1 % | 86.6 % |
| same weekday last week + 1 agent | 6.22 | 31,029 | 100.0 % | 95.2 % |
| yesterday | 20.16 | 26,000 | 77.4 % | 77.9 % |
| yesterday + 1 agent | 20.16 | 30,800 | 85.7 % | 85.0 % |

![Figure 18.10](images/fig18_callc.png)

*Figure 18.10 — left: forecast and staffing for one Monday; right: cost against reliability for the policies.*

**Reading.**

* The 4-week weekday average (RMSE 4.4 calls/h) misses the target in 11 % of hours; using only last week's value (RMSE 6.2) misses 18 %; using yesterday (RMSE 20) misses 23 %, since weekends and weekdays differ.
* Buying reliability by adding one agent to every hour makes **all** hours meet the target (for the two better forecasts) at 18 % higher staffing cost, whereas staffing from the true rate meets every hour at ₹26 114 per day — cheaper than both. The gap between the first two policies and the oracle is the price of forecast error; the decision-maker's cost-versus-reliability trade-off is exactly what a DSS should expose.
* The service level is computed with a steady-state formula per hour; transient effects and abandonment are ignored (see the simulation methods of Chapter 17).

### Example 18.9 — Holt's method by hand

Data $`x=100,\,108,\,115,\,119,\,128,\,135`$; $`\alpha=0.5`$, $`\beta=0.3`$; initial level $`\ell_0=100`$, trend $`b_0=8`$.

**Step 1 — Rules.** Forecast $`\hat x_t=\ell_{t-1}+b_{t-1}`$; then $`\ell_t=\alpha x_t+(1-\alpha)(\ell_{t-1}+b_{t-1})`$ and $`b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}`$.

**Step 2 — First period in full.** $`\hat x_1=100+8=108`$, error $`x_1-\hat x_1=100-108=-8`$; $`\ell_1=0.5(100)+0.5(108)=104`$; $`b_1=0.3(104-100)+0.7(8)=1.2+5.6=6.8`$.

**Step 3 — All periods.**

| $`t`$ | $`x_t`$ | forecast $`\ell_{t-1}+b_{t-1}`$ | error | level $`\ell_t`$ | trend $`b_t`$ |
|---|---|---|---|---|---|
| 1 | 100 | 108.000 | -8.000 | 104.000 | 6.800 |
| 2 | 108 | 110.800 | -2.800 | 109.400 | 6.380 |
| 3 | 115 | 115.780 | -0.780 | 115.390 | 6.263 |
| 4 | 119 | 121.653 | -2.653 | 120.327 | 5.865 |
| 5 | 128 | 126.192 | +1.808 | 127.096 | 6.136 |
| 6 | 135 | 133.232 | +1.768 | 134.116 | 6.402 |

**Step 4 — Forecasts from the last state** ($`\ell_6=134.116`$, $`b_6=6.402`$): $`\hat x_{7}=\ell_6+b_6=140.52`$, $`\hat x_8=146.92`$, $`\hat x_9=153.32`$ — a straight line with the current slope.

> **Result.** The trend estimate falls from the initial 8 to about 6.4 because the data grow by about 7 per period; the sum of squared one-step errors is 85.9.

### Example 18.10 — One Holt–Winters update by hand

First observation of the demand series: $`x_1=927.034`$. Initial states from the first year (Section 4.4): level $`\ell_0=1029.061`$, trend $`b_0=3.403`$, seasonal index of month 1 $`s_{1-12}=-83.310`$; parameters $`\alpha=0.0815,\ \beta=0.001,\ \gamma=0.2377`$.

**Step 1 — One-step forecast.** $`\hat x_1=\ell_0+b_0+s_{1-12}=1029.061+3.403+(-83.310)=949.154`$.

**Step 2 — Error.** $`x_1-\hat x_1=927.034-949.154=-22.120`$.

**Step 3 — Level.** $`\ell_1=\alpha(x_1-s_{1-12})+(1-\alpha)(\ell_0+b_0)=0.0815(927.034++83.310)+0.9185(1032.464)=1030.661`$.

**Step 4 — Trend.** $`b_1=\beta(\ell_1-\ell_0)+(1-\beta)b_0=0.001(1.600)+0.999(3.403)=3.4012`$ (almost unchanged: $`\beta`$ is tiny).

**Step 5 — Seasonal index.** $`s_1=\gamma(x_1-\ell_0-b_0)+(1-\gamma)s_{1-12}=0.2377(-105.429)+0.7623(-83.310)=-88.567`$ — the index of month 1 moves down by 5.26 because the month was lower than forecast.

> **Result.** After one observation: $`\ell_1=1030.661`$, $`b_1=3.4012`$, $`s_1=-88.567`$. The same three lines, repeated 84 times, give the fit of Example 18.3.

### Example 18.11 — The refinery crude-slate LP solved by hand

For forecast demand $`(D_g,D_d)=(33,41)`$ kbbl/day (Example 18.7): $`\max\ 975x_A+1215x_B`$ s.t. $`x_A+x_B\le100`$, $`x_A\le70`$, $`0.40x_A+0.25x_B\le33`$, $`0.35x_A+0.45x_B\le41`$, $`x\ge0`$.

**Step 1 — Vertices** (intersections of pairs of constraint lines that satisfy all constraints) and the objective in ₹ thousand per day (111 900 means ₹111.9 million per day):

| Vertex $`(x_A,x_B)`$ | binding constraints | objective (₹ thousand/day) |
|---|---|---|
| (40.00, 60.00) | capacity, diesel demand | 111,900 |
| (0.00, 91.11) | diesel demand, $`x_A=0`$ | 110,700 |
| (53.33, 46.67) | capacity, gasoline demand | 108,700 |
| (70.00, 20.00) | crude A limit, gasoline demand | 92,550 |
| (70.00, 0.00) | crude A limit, $`x_B=0`$ | 68,250 |
| (0.00, 0.00) | $`x_A=0`$, $`x_B=0`$ | 0 |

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
--- Example 18.1 moving average and simple exponential smoothing
series [52.0, 48.0, 55.0, 60.0, 58.0, 63.0]  SES alpha=0.3 one-step forecasts [52.0, 52.0, 50.8, 52.06, 54.442, 55.5094]  next forecast 57.7566
SSE by alpha: {'0.1': 214.77, '0.3': 165.45, '0.5': 134.83, '0.7': 120.13, '0.9': 117.24}
MA(3) forecast of the next value: 60.333333333333336
--- Example 18.2 trend:  SES versus Holt
SES alpha 0.523 Holt (alpha,beta) [0.065, 0.999]  forecasts 1,6,12 ahead: SES 1351.0  Holt [1372.8, 1407.5, 1449.1]  truth [1360, 1390, 1426]
--- Example 18.3 Holt-Winters
params (alpha, beta, gamma): [0.0815, 0.001, 0.2377]  residual sd 32.56  level, trend at origin 1316.33 3.405
max |fitted - statsmodels fitted| = 2.2737367544323206e-13 ; forecast difference by step: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 6.771] (steps 1-11 agree; step 12 differs by a statsmodels indexing convention, see text)
12-month hold-out: RMSE 34.88  MAE 30.37  MAPE % 2.24  bias 22.58
--- Example 18.4 AR(1) and ARIMA
OLS: c = 1.2858  phi = 0.5495  sigma2 = 0.2718  statsmodels AutoReg: [1.2858, 0.5495]  forecast 3.099  process mean 2.8539
ARIMA(1,1,1) params (ar, ma, sigma2): [0.41, -0.207, 2429.384]  AIC 888.6  | SARIMA(1,1,1)(0,1,1)12 params: [0.0543, -0.9995, -0.9985, 689.2212]  AIC 702.3
--- Example 18.5 rolling-origin accuracy (25 origins from t=60, horizons 1-12)
naive                    RMSE h=1,3,6,12: [51.7, 99.5, 141.6, 65.0]  bias h=1,12: 6.2 51.5  MAE 88.1  MASE 1.83
seasonal naive           RMSE h=1,3,6,12: [61.4, 61.6, 66.1, 65.0]  bias h=1,12: 45.8 51.5  MAE 54.7  MASE 1.13
moving average (12)      RMSE h=1,3,6,12: [73.5, 74.8, 87.9, 102.8]  bias h=1,12: 21.8 67.1  MAE 74.0  MASE 1.53
SES                      RMSE h=1,3,6,12: [51.7, 99.5, 141.5, 65.0]  bias h=1,12: 6.2 51.5  MAE 88.1  MASE 1.83
Holt                     RMSE h=1,3,6,12: [53.2, 108.5, 166.0, 75.8]  bias h=1,12: 2.4 6.1  MAE 103.9  MASE 2.15
Holt-Winters             RMSE h=1,3,6,12: [30.9, 29.7, 31.9, 31.1]  bias h=1,12: 5.5 12.4  MAE 24.9  MASE 0.52
SARIMA(1,1,1)(0,1,1)12   RMSE h=1,3,6,12: [29.9, 28.7, 29.4, 29.3]  bias h=1,12: 2.9 5.2  MAE 23.3  MASE 0.48
tracking signal of seasonal-naive 1-step errors: first |TS|>4 at origin index 5  final TS 22.4
--- Example 18.6 forecast -> newsvendor and (Q,R)
{'price': 120, 'cost': 70, 'salvage': 40, 'mu': 1100.0, 'cr': 0.625, 'z': 0.31863936396437514, 'L': 2}
naive                    sigma 51.7  Q* 1116.5  expected cost formula 1567.2  Monte Carlo 1569.3 +- 1.9  safety stock (L=2) 120.2  reorder point 2320.2
seasonal naive           sigma 61.4  Q* 1119.6  expected cost formula 1861.6  Monte Carlo 1859.4 +- 2.3  safety stock (L=2) 142.8  reorder point 2342.8
SES                      sigma 51.7  Q* 1116.5  expected cost formula 1567.5  Monte Carlo 1568.3 +- 1.9  safety stock (L=2) 120.2  reorder point 2320.2
Holt-Winters             sigma 30.9  Q* 1109.9  expected cost formula 938.6  Monte Carlo 937.7 +- 1.1  safety stock (L=2) 72.0  reorder point 2272.0
SARIMA(1,1,1)(0,1,1)12   sigma 29.9  Q* 1109.5  expected cost formula 906.3  Monte Carlo 906.5 +- 1.1  safety stock (L=2) 69.5  reorder point 2269.5
--- Example 18.7 refinery
{'oracle': {'mean_per_day': 116.116, 'annual': 42382.209}, 'naive': {'mean_per_day': 113.948, 'annual': 41591.139, 'rmse': [1.679, 2.221]}, 'seasonal naive': {'mean_per_day': 112.459, 'annual': 41047.674, 'rmse': [1.647, 1.993]}, 'Holt-Winters': {'mean_per_day': 113.995, 'annual': 41608.278, 'rmse': [1.386, 1.472]}, 'plan_example': {'x': [40.0, 60.0], 'profit': 111.9, 'margins': [975.0, 1215.0]}}
--- Example 18.8 call centre
oracle (knows the true rate)                   cost/day 26114  hours meeting target 1.000  mean SL 0.874  forecast RMSE 0.00
mean of same weekday, last 4 weeks             cost/day 26343  hours meeting target 0.893  mean SL 0.873  forecast RMSE 4.39
mean of same weekday, last 4 weeks + 1 agent   cost/day 31143  hours meeting target 1.000  mean SL 0.956  forecast RMSE 4.39
same weekday last week                         cost/day 26229  hours meeting target 0.821  mean SL 0.866  forecast RMSE 6.22
same weekday last week + 1 agent               cost/day 31029  hours meeting target 1.000  mean SL 0.952  forecast RMSE 6.22
yesterday                                      cost/day 26000  hours meeting target 0.774  mean SL 0.779  forecast RMSE 20.16
yesterday + 1 agent                            cost/day 30800  hours meeting target 0.857  mean SL 0.850  forecast RMSE 20.16
--- Problems P18.8 / P18.9
interval coverage of HW +-1.96 sigma (nominal 0.95): {'1': 0.959, '3': 0.929, '6': 0.927, '12': 0.921} {'1': 750, '3': 750, '6': 750, '12': 750}
best method agrees between single split and rolling origin in 26 of 30 series
seasonal naive   mean RMSE single 73.2 rolling 70.6; median |single-rolling|/rolling = 11.5 %
SES              mean RMSE single 161.3 rolling 120.0; median |single-rolling|/rolling = 29.6 %
Holt-Winters     mean RMSE single 45.1 rolling 49.7; median |single-rolling|/rolling = 13.8 %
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

**(a)** $`(22+28+26)/3=25.33`$.

**(b)** $`\ell_t=0.4x_t+0.6\ell_{t-1}`$: levels 20.000, 21.600, 21.760, 24.256, 24.954 for $`t=1,\dots,5`$, e.g. $`\ell_2=0.4(24)+0.6(20)=21.6`$. The forecast of period 6 is $`\ell_5=`$ **24.954**.

**Check:** the SES forecast (24.95) is below the moving average (25.33) because SES keeps weight on the older, lower values.

</details>

#### P18.2 — Accuracy measures

Actual demand 100, 110, 105, 120; forecasts 98, 115, 100, 118. Compute bias, MAE, RMSE and MAPE.

<details><summary><b>Show solution</b></summary>

**Errors** (actual − forecast): +2, -5, +5, +2.

**Bias** $`=(+2, -5, +5, +2)/4=1.00`$; **MAE** $`=(2+5+5+2)/4=3.50`$; **RMSE** $`=\sqrt{(4+25+25+4)/4}=3.808`$; **MAPE** $`=\frac{100}4\left(\frac2{100}+\frac5{110}+\frac5{105}+\frac2{120}\right)=3.24\,\%`$.

**Check:** RMSE ≥ MAE ✓ (RMSE penalises the two errors of 5).

</details>

#### P18.3 — One Holt update

At the end of period $`t-1`$: level $`\ell=100`$, trend $`b=5`$; α = 0.4, β = 0.2. The observation is 112. Update and forecast one and two periods ahead.

<details><summary><b>Show solution</b></summary>

**Step 1 — Forecast made earlier:** $`\ell+b=105`$, error $`112-105=+7`$.

**Step 2 — Level:** $`\ell_t=0.4(112)+0.6(105)=107.80`$.

**Step 3 — Trend:** $`b_t=0.2(107.8-100)+0.8(5)=5.560`$.

**Step 4 — Forecasts:** $`\hat x_{t+1}=\ell_t+b_t=113.36`$, $`\hat x_{t+2}=\ell_t+2b_t=118.92`$.

**Check:** the trend estimate rose from 5 to 5.56 because the observation exceeded the forecast.

</details>

### Level B — examination

#### P18.4 — AR(1) by least squares

Series $`z=10,12,13,11,9,10,12,14`$. Estimate $`c`$ and $`\phi`$ by least squares, forecast the next two values and give the long-run mean.

<details><summary><b>Show solution</b></summary>

**Step 1 — Pairs** $`(z_{t-1},z_t)`$ for $`t=2,\dots,8`$ (7 pairs): means $`\bar x=11.0000`$, $`\bar y=11.5714`$.

**Step 2 — Sums:** $`S_{xy}=5.0000`$, $`S_{xx}=12.0000`$.

**Step 3 — Coefficients:** $`\hat\phi=S_{xy}/S_{xx}=0.4167`$, $`\hat c=\bar y-\hat\phi\bar x=6.9881`$.

**Step 4 — Forecasts:** $`\hat z_9=\hat c+\hat\phi(14)=12.821`$; $`\hat z_{10}=\hat c+\hat\phi\hat z_9=12.330`$; mean $`\hat c/(1-\hat\phi)=11.980`$.

**Check:** the forecasts move from 14 towards the mean, as the geometric decay predicts.

</details>

#### P18.5 — Newsvendor with a forecast of known accuracy

Expected demand 500, forecast-error standard deviation 40, price ₹90, cost ₹50, salvage ₹20. (a) Optimal order and expected cost. (b) What if a better method brings σ down to 25?

<details><summary><b>Show solution</b></summary>

**(a)** $`C_u=40`$, $`C_o=30`$, critical ratio $`40/70=0.5714`$, $`z=0.1800`$. $`Q^*=500+0.1800(40)=507.2`$. Expected cost $`=(C_u+C_o)\sigma\varphi(z)=70\times40\times0.3925=`$ **₹1099.1**.

**(b)** $`Q^*=504.5`$, expected cost ₹686.9: **₹412.2 lower** per period.

**Check:** cost is proportional to σ: $`25/40=0.625`$ and $`686.9/1099.1=0.625`$ ✓; the order quantity changes by only about 3 units.

</details>

#### P18.6 — Tracking signal

Forecast errors in six successive periods: 2, 3, 4, 5, 6, 7. Compute the tracking signal and say when it first exceeds 4 in absolute value.

<details><summary><b>Show solution</b></summary>

| t | error | cumulative error | MAD | tracking signal |
|---|---|---|---|---|
| 1 | 2 | 2 | 2.00 | 1.00 |
| 2 | 3 | 5 | 2.50 | 2.00 |
| 3 | 4 | 9 | 3.00 | 3.00 |
| 4 | 5 | 14 | 3.50 | 4.00 |
| 5 | 6 | 20 | 4.00 | 5.00 |
| 6 | 7 | 27 | 4.50 | 6.00 |

The tracking signal is the cumulative error divided by the mean absolute deviation so far. It equals exactly 4.0 at period 4 and first exceeds the threshold 4 at period **5**, and then continues to rise: all errors have the same sign, so the forecasts are persistently too low.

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

| Method | mean RMSE, one hold-out | mean RMSE, rolling origin | series won (hold-out) | series won (rolling) | median absolute difference / rolling RMSE |
|---|---|---|---|---|---|
| seasonal naive | 73.2 | 70.6 | 1 | 3 | 11.5 % |
| SES | 161.3 | 120.0 | 0 | 0 | 29.6 % |
| Holt-Winters | 45.1 | 49.7 | 29 | 27 | 13.8 % |

Both evaluations pick the same best method in **26 of 30** series.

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

| Horizon (months) | coverage of nominal 95 % interval |
|---|---|
| 1 | 95.9 % |
| 3 | 92.9 % |
| 6 | 92.7 % |
| 12 | 92.1 % |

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
