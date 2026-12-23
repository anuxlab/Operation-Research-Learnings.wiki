import sys, re, os, json, math, subprocess; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import norm
from fc_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
from handwritten_cards import card, RECORD
from numerical_steps import steps_md
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "images"); W = os.path.join(HERE, "..")
def save(n): plt.savefig(os.path.join(OUT, n), bbox_inches="tight", facecolor="white"); plt.close()
L = lambda n: json.load(open(os.path.join(W, "code", "ch18_results", n + ".json")))
R = {}; f = lambda x, d=2: f"{x:.{d}f}"
def tab(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|"*len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
ser, roll, val, ref, cal, mul = (L(n) for n in ("series", "roll", "value", "refinery", "callc", "multi")); Y = np.array(ser["y"]); SIG = np.array(ser["sig"]); hw = ser["hw"]
COL = {"naive": GREY, "seasonal naive": ORANGE, "moving average (12)": "#94a3b8", "SES": BLUE, "Holt": PURPLE, "Holt-Winters": GREEN, "SARIMA(1,1,1)(0,1,1)12": RED}
# ============================================================ Fig 18.1 the demand series
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1]}); t = np.arange(96); ax[0].plot(t, Y, color=BLUE, lw=1.4, label="monthly demand"); ax[0].plot(t, SIG, color=GREY, lw=1, ls="--", label="noise-free signal (known only because we generated it)"); ax[0].axvspan(84, 95, color="#fef3c7", label="held-out final year"); ax[0].set_xlabel("month"); ax[0].set_ylabel("units"); ax[0].legend(fontsize=8, loc="upper left"); ax[0].set_title("Trend + yearly seasonality + noise")
ax[1].bar(range(1, 13), SEAS, color=ORANGE); ax[1].set_xlabel("month of year"); ax[1].set_ylabel("seasonal effect (units)"); ax[1].set_title("The seasonal pattern used"); fig.suptitle("Figure 18.1 — the demand series used in this chapter (8 years)"); save("fig18_series.png")
# ============================================================ Fig 18.2 SES / MA on a level shift
rng = np.random.default_rng(1805); xs = np.concatenate([100 + rng.normal(0, 5, 30), 120 + rng.normal(0, 5, 30)]); fig, ax = plt.subplots(figsize=(8.4, 4.2)); ax.plot(xs, "o", color="k", ms=3, label="observations (level shifts 100 → 120 at t = 30)")
for a_, col in ((0.1, BLUE), (0.5, GREEN), (0.9, RED)): ax.plot(ses(xs, a_)[0], color=col, lw=1.8, label=f"SES α = {a_}")
ma, _ = moving_average(xs, 5); ax.plot(ma, color=ORANGE, lw=1.4, ls="--", label="moving average (5)"); ax.set_xlabel("t"); ax.set_ylabel("value"); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Figure 18.2 — small α: smooth but slow; large α: quick but noisy", fontsize=11); save("fig18_ses.png")
# ============================================================ Fig 18.3 trend
tr = ser["trend"]; xt = np.array(tr["x"]); fig, ax = plt.subplots(figsize=(8.4, 4.2)); ax.plot(np.arange(72), xt, "o", color="k", ms=3, label="observations (train 0–59, future 60–71)"); ax.axhline(tr["ses_fc"], xmin=0.8, xmax=1, color=BLUE, lw=3)
ax.plot(range(60, 72), [tr["ses_fc"]] * 12, color=BLUE, lw=2.5, label=f"SES forecast (flat, α = {tr['alpha']:.2f})"); ax.plot(range(60, 72), tr["holt_fc"], color=GREEN, lw=2.5, label="Holt forecast (level + trend)"); ax.plot(range(60, 72), [1000 + 6 * k for k in range(60, 72)], color=GREY, ls="--", label="true trend line"); ax.axvline(59.5, color=GREY, ls=":"); ax.set_xlabel("t"); ax.set_ylabel("demand"); ax.legend(fontsize=8, loc="upper left"); ax.set_title("Figure 18.3 — a flat forecast cannot follow a trend", fontsize=11); save("fig18_trend.png")
# ============================================================ Fig 18.4 Holt-Winters forecast
fig, ax = plt.subplots(figsize=(10, 4.4)); Fh = np.array(hw["fitted"]); fc = np.array(hw["fc"]); sd = hw["sigma"]; ax.plot(np.arange(96), Y, color="k", lw=1, label="demand"); ax.plot(np.arange(84), Fh, color=GREEN, lw=1.4, label="Holt–Winters one-step fits"); ax.plot(np.arange(84, 96), fc, color=RED, lw=2.2, label="12-month forecast"); ax.fill_between(np.arange(84, 96), fc - 1.96 * sd, fc + 1.96 * sd, color=RED, alpha=.15, label="± 1.96 σ̂ band (σ̂ = in-sample one-step sd)")
ax.axvline(83.5, color=GREY, ls=":"); ax.set_xlabel("month"); ax.set_ylabel("units"); ax.legend(fontsize=8, loc="upper left"); ax.set_title(f"Figure 18.4 — additive Holt–Winters (α={hw['params'][0]:.3f}, β={hw['params'][1]:.3f}, γ={hw['params'][2]:.3f})", fontsize=11); save("fig18_hw.png")
# ============================================================ Fig 18.5 AR(1)
a = ser["ar1"]; z = np.array(a["z"]); fig, ax = plt.subplots(1, 2, figsize=(10, 4)); ax[0].plot(range(1, 11), z, "o-", color=BLUE); ax[0].axhline(a["mean"], color=GREY, ls="--", label=f"process mean {a['mean']:.2f}"); ax[0].set_xlabel("t"); ax[0].set_ylabel("$z_t$"); ax[0].legend(); ax[0].set_title("The series")
ax[1].scatter(z[:-1], z[1:], color=BLUE, s=45); xx = np.linspace(1.5, 3.7, 10); ax[1].plot(xx, a["c"] + a["phi"] * xx, color=RED, lw=2, label=f"$z_t={a['c']:.3f}+{a['phi']:.3f}\\,z_{{t-1}}$"); ax[1].plot(xx, xx, color=GREY, ls=":", label="$z_t=z_{t-1}$"); ax[1].set_xlabel("$z_{t-1}$"); ax[1].set_ylabel("$z_t$"); ax[1].legend(fontsize=8); ax[1].set_title("AR(1) is a regression of $z_t$ on $z_{t-1}$"); fig.suptitle("Figure 18.5 — fitting an AR(1) model by least squares"); save("fig18_ar.png")
# ============================================================ Fig 18.6 rolling origin
names = [n for n in roll if n not in ("origins", "mase_scale")]; fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); hs = np.arange(1, 13)
for n in names: E = np.array(roll[n]["E"]); ax[0].plot(hs, np.sqrt((E ** 2).mean(0)), color=COL[n], lw=2, marker="o", ms=3, label=n)
ax[0].set_xlabel("forecast horizon (months)"); ax[0].set_ylabel("RMSE (units)"); ax[0].legend(fontsize=7); ax[0].set_title("Error against horizon (25 forecast origins)")
bias = [np.array(roll[n]["E"]).mean() for n in names]; ax[1].barh(range(len(names)), bias, color=[COL[n] for n in names]); ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names, fontsize=8); ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlabel("mean error (bias), all horizons (actual − forecast)"); ax[1].set_title("Bias")
fig.suptitle("Figure 18.6 — rolling-origin evaluation of seven forecasting methods"); fig.tight_layout(); save("fig18_roll.png")
# ============================================================ Fig 18.7 value of accuracy
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); sg = np.linspace(0, 70, 100); pr = val["params"]; ax[0].plot(sg, [(pr["price"] - pr["salvage"]) * s_ * norm.pdf(pr["z"]) for s_ in sg], color=GREY, lw=2, label="theory $(C_u+C_o)\\,\\sigma\\,\\phi(z)$")
for n in ("naive", "seasonal naive", "Holt-Winters", "SARIMA(1,1,1)(0,1,1)12"): ax[0].scatter([val[n]["sigma"]], [val[n]["mc_cost"]], color=COL[n], s=70, zorder=4, label=n)
ax[0].set_xlabel("forecast error σ (units)"); ax[0].set_ylabel("expected newsvendor cost per period (Rs)"); ax[0].legend(fontsize=7); ax[0].set_title("Expected cost is proportional to σ")
ax[1].plot(sg, 1.645 * sg * math.sqrt(pr["L"]), color=GREY, lw=2)
for n in ("naive", "seasonal naive", "Holt-Winters", "SARIMA(1,1,1)(0,1,1)12"): ax[1].scatter([val[n]["sigma"]], [val[n]["safety_stock"]], color=COL[n], s=70, zorder=4)
ax[1].set_xlabel("forecast error σ (units)"); ax[1].set_ylabel("safety stock, 95 % cycle service, L = 2 months"); ax[1].set_title("Safety stock is proportional to σ")
fig.suptitle("Figure 18.7 — what better forecasts are worth (Example 18.6)"); save("fig18_value.png")
# ============================================================ Fig 18.8 DSS architecture
fig, ax = plt.subplots(figsize=(11, 5.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
def box(x, y, w, h, txt, col, fs=9): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=col, ec="#334155", lw=1.2)); ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2, txt=""): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#334155")); ax.text((x1 + x2)/2, (y1 + y2)/2 + .12, txt, ha="center", fontsize=8, color="#475569")
box(0.2, 3.4, 2.4, 1.4, "DATA\nERP, sales history,\nsensors, market data\n(clean, store, update)", "#dbeafe"); box(4.0, 3.4, 3.0, 1.4, "MODELS\nforecasting (Ch. 18) · optimisation\n(Ch. 3–14) · simulation (Ch. 17)\nheuristics (Ch. 16)", "#dcfce7"); box(8.2, 3.4, 2.6, 1.4, "INTERFACE\ndashboards, what-if,\nscenario comparison,\nreports", "#fef3c7")
box(4.0, 0.6, 3.0, 1.3, "DECISION-MAKER\nplanner, manager\n(judgement, constraints, politics)", "#fce7f3"); box(0.2, 0.6, 2.6, 1.3, "FEEDBACK\nactual outcomes → accuracy\nmonitoring, model updating", "#e2e8f0"); box(8.2, 0.6, 2.6, 1.3, "ACTION\nplan, order, schedule,\nroster (executed)", "#e2e8f0")
arr(2.6, 4.1, 4.0, 4.1, "inputs"); arr(7.0, 4.1, 8.2, 4.1, "results"); arr(9.5, 3.4, 7.0, 1.9, "views / asks"); arr(5.5, 1.9, 5.5, 3.4, "what-if\nquestions"); arr(7.0, 1.25, 8.2, 1.25, "decides"); arr(8.2, 0.9, 2.8, 0.9, ""); arr(1.5, 1.9, 1.5, 3.4, "new data"); ax.text(5.5, 5.05, "Figure 18.8 — architecture of a decision support system (data – model – interface)", ha="center", fontsize=11, fontweight="bold"); save("fig18_dss.png")
# ============================================================ Fig 18.9 refinery
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); pols = ["naive", "seasonal naive", "Holt-Winters"]; loss = [(ref["oracle"]["annual"] - ref[p]["annual"]) for p in pols]; ax[0].bar(pols, loss, color=[COL[p] for p in pols]); ax[0].set_ylabel("profit lost against perfect foresight (Rs million per year)"); ax[0].set_title("Cost of forecast error")
for p, l_ in zip(pols, loss): ax[0].text(p, l_ + 15, f"{l_:,.0f}", ha="center", fontsize=9)
ax[1].bar(np.arange(3) - .2, [ref[p]["rmse"][0] for p in pols], .4, color=BLUE, label="gasoline"); ax[1].bar(np.arange(3) + .2, [ref[p]["rmse"][1] for p in pols], .4, color=ORANGE, label="diesel"); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(pols); ax[1].set_ylabel("one-month-ahead forecast RMSE (kbbl/day)"); ax[1].legend(); ax[1].set_title("Forecast accuracy")
fig.suptitle("Figure 18.9 — refinery planning DSS: forecasts drive the crude-slate LP (12 test months)"); save("fig18_refinery.png")
# ============================================================ Fig 18.10 call centre
d = cal["day"]; fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); hh = np.arange(8, 20); ax[0].plot(hh, d["actual"], "o-", color="k", label="actual call rate (calls/h)"); ax[0].plot(hh, d["forecast"], "s--", color=BLUE, label="forecast (mean of same weekday, 4 weeks)"); ax2 = ax[0].twinx(); ax2.step(hh, d["c_fc"], where="mid", color=GREEN, lw=2, label="agents scheduled from forecast"); ax2.step(hh, d["c_or"], where="mid", color=RED, lw=1.2, ls=":", label="agents needed (true rate)"); ax2.set_ylabel("agents"); ax[0].set_xlabel("hour of day"); ax[0].set_ylabel("calls per hour"); h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax[0].legend(h1 + h2, l1 + l2, fontsize=7, loc="lower center"); ax[0].set_title("One Monday: forecast, actual and staffing")
keys = [k for k, v in cal.items() if isinstance(v, dict) and "cost" in v]; cols = {"oracle": GREY, "mean": GREEN, "same": ORANGE, "yesterday": RED}
for k in keys:
    c_ = [col for pre, col in cols.items() if k.startswith(pre)][0]; ax[1].scatter([cal[k]["cost_per_day"] / 1000], [cal[k]["hours_ok"] * 100], color=c_, s=70, marker="^" if "+ 1" in k else "o", zorder=4)
ax[1].set_xlabel("staffing cost (Rs '000 per day)"); ax[1].set_ylabel("hours meeting the 80/30 target (%)"); ax[1].set_title("Cost versus service (triangles: +1 agent every hour)"); import matplotlib.lines as ml; ax[1].legend(handles=[ml.Line2D([], [], color=c_, marker="o", ls="", label=k) for k, c_ in (("oracle", GREY), ("4-week weekday mean", GREEN), ("same weekday last week", ORANGE), ("yesterday", RED))], fontsize=7, loc="lower right")
fig.suptitle("Figure 18.10 — call-centre staffing DSS (80 % of calls answered within 30 s, 7 test days × 12 hours)"); save("fig18_callc.png")
# ============================================================ Fig 18.11 calibration + single vs rolling
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); hz = ["1", "3", "6", "12"]; ax[0].bar(hz, [mul["cover"][h] * 100 for h in hz], color=GREEN); ax[0].axhline(95, color="k", ls="--"); ax[0].set_ylim(85, 100); ax[0].set_xlabel("forecast horizon (months)"); ax[0].set_ylabel("coverage of ±1.96 σ̂ intervals (%)"); ax[0].set_title("Interval coverage (30 series × 25 origins = 750 per horizon)")
S, Rr = mul["single"], mul["rolling"]; ax[1].scatter([r_["Holt-Winters"] for r_ in Rr], [s_["Holt-Winters"] for s_ in S], color=GREEN, s=28, label="Holt–Winters"); ax[1].scatter([r_["SES"] for r_ in Rr], [s_["SES"] for s_ in S], color=BLUE, s=28, label="SES"); lim = 400; ax[1].plot([0, lim], [0, lim], color=GREY, ls="--"); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("RMSE, rolling origin (25 origins)"); ax[1].set_ylabel("RMSE, one 12-month hold-out"); ax[1].legend(fontsize=8); ax[1].set_title("One split versus many origins")
fig.suptitle("Figure 18.11 — Problems P18.8 and P18.9"); save("fig18_calib.png")
# ============================================================ cards
sm = ser["ses_small"]; x = sm["x"]; F = sm["F"]
c1 = [("given", r"Data $x=52,\,48,\,55,\,60,\,58,\,63$;   SES with $\alpha=0.3$ and starting level $\ell_0=x_1=52$"), ("step", r"Step 1 — recursion  $\ell_t=\alpha x_t+(1-\alpha)\ell_{t-1}$,   forecast of $x_{t+1}$ is $\ell_t$"),
      ("eq", r"$\ell_1=52$,   $\ell_2=0.3(48)+0.7(52)=50.80$,   $\ell_3=0.3(55)+0.7(50.80)=52.06$"), ("eq", r"$\ell_4=0.3(60)+0.7(52.06)=54.442$,   $\ell_5=0.3(58)+0.7(54.442)=55.509$"), ("eq", r"$\ell_6=0.3(63)+0.7(55.509)=57.757$"),
      ("step", "Step 2 — errors of the one-step forecasts (actual − forecast)"), ("eq", r"$e_2=-4.0,\ e_3=4.2,\ e_4=7.94,\ e_5=3.558,\ e_6=7.491$,   SSE $=" + f"{sm['sse']['0.3']:.2f}" + r"$"),
      ("ok", r"errors are mostly positive: the data trend up, so SES lags  $\checkmark$"), ("box", r"forecast of $x_7$  $=57.76$   (SSE at $\alpha=0.9$ is only " + f"{sm['sse']['0.9']:.1f}" + ")")]
card("fig18_card_ses.png", "Ex 18.1 — Exponential smoothing, by hand", c1, OUT)
zz = np.array(a["z"]); xp, yp = zz[:-1], zz[1:]; xm, ym = xp.mean(), yp.mean(); sxy = ((xp - xm) * (yp - ym)).sum(); sxx = ((xp - xm) ** 2).sum(); phi_, c_ = sxy / sxx, ym - sxy / sxx * xm; assert abs(phi_ - a["phi"]) < 1e-9
c2 = [("given", r"Series $z=2.0,\,2.6,\,3.1,\,3.4,\,2.8,\,2.1,\,1.7,\,2.2,\,2.9,\,3.3$   (10 values, 9 pairs $(z_{t-1},z_t)$)"), ("step", "Step 1 — means of the 9 pairs"), ("eq", rf"$\bar x=\overline{{z_{{t-1}}}}={xm:.4f}$,   $\bar y=\overline{{z_t}}={ym:.4f}$"),
      ("step", "Step 2 — sums of products"), ("eq", rf"$S_{{xy}}=\sum(x-\bar x)(y-\bar y)={sxy:.4f}$,   $S_{{xx}}=\sum(x-\bar x)^2={sxx:.4f}$"), ("step", "Step 3 — least-squares coefficients"), ("eq", rf"$\hat\phi=S_{{xy}}/S_{{xx}}={phi_:.4f}$,   $\hat c=\bar y-\hat\phi\bar x={c_:.4f}$"),
      ("step", "Step 4 — forecast"), ("eq", rf"$\hat z_{{11}}=\hat c+\hat\phi\,z_{{10}}={c_:.4f}+{phi_:.4f}(3.3)={c_+phi_*3.3:.3f}$"), ("ok", r"matches statsmodels AutoReg exactly  $\checkmark$"), ("box", rf"$\hat\phi={phi_:.3f}$,  forecast of $z_{{11}}={c_+phi_*3.3:.2f}$")]
card("fig18_card_ar.png", "Ex 18.4 — AR(1) by least squares, by hand", c2, OUT)
# ============================================================ tables / values
R['VERIFIED'] = subprocess.run([sys.executable, os.path.join(W, "code", "ch18_examples.py")], capture_output=True, text=True, cwd=os.path.join(W, "code")).stdout.strip()
R['SES_SSE'] = tab(["$`\\alpha`$", "SSE of one-step errors (t = 2…6)"], [(k, f(v, 2)) for k, v in sm["sse"].items()]); R['SES_NEXT'] = f(sm["last"], 2)
rows = [("SES", f"{tr['alpha']:.3f}", "—", f(tr["ses_fc"], 1), f(tr["ses_fc"], 1), f(tr["ses_fc"], 1)), ("Holt", f"{tr['holt'][0]:.3f}", f"{tr['holt'][1]:.3f}", *[f(tr["holt_fc"][k], 1) for k in (0, 5, 11)]), ("true trend line", "", "", *[str(1000 + 6 * (60 + k)) for k in (0, 5, 11)])]
R['TREND_TAB'] = tab(["Method", "α", "β", "forecast 1 month ahead", "6 months", "12 months"], rows)
ho = np.array(hw["holdout"]); fch = np.array(hw["fc"]); er = ho - fch; R['HW_PAR'] = f"α = {hw['params'][0]:.4f}, β = {hw['params'][1]:.4f}, γ = {hw['params'][2]:.4f}"; R['HW_STATE'] = f"level {hw['level']:.1f}, trend {hw['trend']:.3f} per month"
R['HW_TAB'] = tab(["Month", "actual", "forecast", "error"], [(k + 1, f(ho[k], 1), f(fch[k], 1), f(er[k], 1)) for k in range(12)])
R['HW_ACC'] = f"RMSE {math.sqrt((er**2).mean()):.1f}, MAE {np.abs(er).mean():.1f}, MAPE {100*np.mean(np.abs(er)/ho):.2f} %, bias {er.mean():+.1f}"
R['HW_DIFF'] = f(hw["fc_diff"][11], 2)
R['AR_PAR'] = f"c = {a['c']:.4f}, φ = {a['phi']:.4f}, σ² = {a['s2']:.4f}"; R['AR_FC'] = f(a["fc"][0], 3); R['AR_MEAN'] = f(a["mean"], 3)
ar1111 = ser["arima111"]["params"]; sar = ser["sarima"]["params"]; R['ARIMA_TXT'] = f"ARIMA(1,1,1) on the raw series: AR coefficient {ar1111[0]:.3f}, MA coefficient {ar1111[1]:.3f}, AIC {ser['arima111']['aic']:.1f}; SARIMA(1,1,1)(0,1,1)$_{{12}}$: AR {sar[0]:.3f}, MA {sar[1]:.4f}, seasonal MA {sar[2]:.4f}, AIC {ser['sarima']['aic']:.1f}"
sc = roll["mase_scale"]; rows = []
for n in names: E = np.array(roll[n]["E"]); rows.append((n, *[f(float(np.sqrt((E[:, k] ** 2).mean())), 1) for k in (0, 2, 5, 11)], f(float(np.abs(E).mean()), 1), f(float(100 * 0 + np.abs(E).mean() / sc), 2), f"{E.mean():+.1f}"))
R['ROLL_TAB'] = tab(["Method", "RMSE h=1", "h=3", "h=6", "h=12", "MAE (all h)", "MASE", "bias"], rows); R['MASE_SCALE'] = f(sc, 1)
ts = tracking_signal(np.array(roll["seasonal naive"]["E"])[:, 0]); R['TS_FIRST'] = str(int(np.argmax(np.abs(ts) > 4)) + 1); R['TS_FINAL'] = f(float(ts[-1]), 1)
rows = [(n, f(val[n]["sigma"], 1), f(val[n]["Q"], 1), f(val[n]["exp_cost"], 0), f"{val[n]['mc_cost']:.0f} ± {val[n]['mc_se']:.0f}", f(val[n]["safety_stock"], 0), f(val[n]["reorder"], 0)) for n in ("naive", "seasonal naive", "SES", "Holt-Winters", "SARIMA(1,1,1)(0,1,1)12")]
R['VAL_TAB'] = tab(["Forecast method", "σ (h=1 RMSE)", "optimal order $`Q^*`$", "expected cost, formula (Rs)", "expected cost, Monte Carlo (Rs)", "safety stock", "reorder point $`R`$"], rows); R['VAL_CR'] = f(val["params"]["cr"], 3); R['VAL_Z'] = f(val["params"]["z"], 4)
R['VAL_SAVE'] = f(val["naive"]["exp_cost"] - val["Holt-Winters"]["exp_cost"], 0); R['VAL_SAVE_PCT'] = f(100 * (1 - val["Holt-Winters"]["exp_cost"] / val["naive"]["exp_cost"]), 0); R['VAL_SS'] = f(val["naive"]["safety_stock"] - val["Holt-Winters"]["safety_stock"], 0)
rows = [(p_, f"{ref[p_]['mean_per_day']:.2f}", f"{ref[p_]['annual']:,.0f}", "—" if p_ == "oracle" else f"{ref['oracle']['annual'] - ref[p_]['annual']:,.0f}", "—" if p_ == "oracle" else f"{ref[p_]['rmse'][0]:.2f} / {ref[p_]['rmse'][1]:.2f}") for p_ in ("oracle", "naive", "seasonal naive", "Holt-Winters")]
R['REF_TAB'] = tab(["Demand forecast used to plan", "profit (Rs million/day)", "per year (Rs million)", "loss vs perfect foresight (Rs million/yr)", "forecast RMSE gasoline / diesel (kbbl/d)"], rows); pe = ref["plan_example"]; R['REF_X'] = f"({pe['x'][0]:.0f}, {pe['x'][1]:.0f})"; R['REF_PROFIT'] = f(pe["profit"], 1)
rows = []
for k in keys: v_ = cal[k]; rows.append((k, f"{v_['rmse']:.2f}", f"{v_['cost_per_day']:,.0f}", f"{v_['hours_ok']*100:.1f} %", f"{v_['mean_sl']*100:.1f} %"))
R['CALL_TAB'] = tab(["Staffing based on", "forecast RMSE (calls/h)", "cost per day (Rs)", "hours meeting 80/30", "mean service level"], rows)
R['CALL_EXTRA'] = f"{(cal['mean of same weekday, last 4 weeks + 1 agent']['cost_per_day'] / cal['mean of same weekday, last 4 weeks']['cost_per_day'] - 1) * 100:.0f}"
R['COV_TAB'] = tab(["Horizon (months)", "coverage of nominal 95 % interval"], [(h, f"{mul['cover'][h]*100:.1f} %") for h in hz])
wins = {m_: 0 for m_ in S[0]}; winr = {m_: 0 for m_ in S[0]}
for s_, r_ in zip(S, Rr): wins[min(s_, key=s_.get)] += 1; winr[min(r_, key=r_.get)] += 1
agree = sum(min(s_, key=s_.get) == min(r_, key=r_.get) for s_, r_ in zip(S, Rr)); rows = []
for m_ in S[0]: rel = [abs(s_[m_] - r_[m_]) / r_[m_] for s_, r_ in zip(S, Rr)]; rows.append((m_, f"{np.mean([s_[m_] for s_ in S]):.1f}", f"{np.mean([r_[m_] for r_ in Rr]):.1f}", f"{wins[m_]}", f"{winr[m_]}", f"{100*np.median(rel):.1f} %"))
R['MULTI_TAB'] = tab(["Method", "mean RMSE, one hold-out", "mean RMSE, rolling origin", "series won (hold-out)", "series won (rolling)", "median absolute difference / rolling RMSE"], rows); R['MULTI_AGREE'] = str(agree)
# hand problems
x1 = np.array([20, 24, 22, 28, 26.]); l_ = x1[0]; ls_ = [l_]
for v in x1[1:]: l_ = .4 * v + .6 * l_; ls_.append(l_)
R['P181_MA'] = f(x1[-3:].mean(), 2); R['P181_SES'] = f(l_, 3); R['P181_STEPS'] = ", ".join(f"{v:.3f}" for v in ls_)
ac = np.array([100, 110, 105, 120.]); fo = np.array([98, 115, 100, 118.]); acc = accuracy(ac, fo); R['P182_E'] = ", ".join(f"{v:+.0f}" for v in ac - fo); R['P182_BIAS'] = f(acc["bias"], 2); R['P182_MAE'] = f(acc["mae"], 2); R['P182_RMSE'] = f(acc["rmse"], 3); R['P182_MAPE'] = f(acc["mape"], 2)
l, b, al, be, obs = 100., 5., .4, .2, 112.; fch1 = l + b; ln = al * obs + (1 - al) * (l + b); bn = be * (ln - l) + (1 - be) * b; R['P183'] = f"forecast {fch1:.0f}, error {obs - fch1:+.0f}, new level {ln:.2f}, new trend {bn:.3f}, next forecast {ln + bn:.2f}, two steps ahead {ln + 2 * bn:.2f}"; R['P183_L'] = f(ln, 2); R['P183_B'] = f(bn, 3); R['P183_F1'] = f(ln + bn, 2); R['P183_F2'] = f(ln + 2 * bn, 2)
z4 = np.array([10, 12, 13, 11, 9, 10, 12, 14.]); c4, p4, s4, r4 = ar1_ols(z4); R['P184'] = dict(c=c4, phi=p4, s2=s4)
xp4, yp4 = z4[:-1], z4[1:]; R['P184_MX'] = f(xp4.mean(), 4); R['P184_MY'] = f(yp4.mean(), 4); R['P184_SXY'] = f(((xp4 - xp4.mean()) * (yp4 - yp4.mean())).sum(), 4); R['P184_SXX'] = f(((xp4 - xp4.mean()) ** 2).sum(), 4); R['P184_PHI'] = f(p4, 4); R['P184_C'] = f(c4, 4); R['P184_FC'] = f(c4 + p4 * z4[-1], 3); R['P184_FC2'] = f(c4 + p4 * (c4 + p4 * z4[-1]), 3); R['P184_MEAN'] = f(c4 / (1 - p4), 3)
nv1 = newsvendor_normal(500, 40, 90, 50, 20); nv2 = newsvendor_normal(500, 25, 90, 50, 20); R['P185'] = dict(); R['P185_CR'] = f(nv1["cr"], 4); R['P185_Z'] = f(nv1["z"], 4); R['P185_Q1'] = f(nv1["Q"], 1); R['P185_C1'] = f(nv1["exp_cost"], 1); R['P185_Q2'] = f(nv2["Q"], 1); R['P185_C2'] = f(nv2["exp_cost"], 1); R['P185_PHI'] = f(norm.pdf(nv1["z"]), 4); R['P185_SAVE'] = f(nv1["exp_cost"] - nv2["exp_cost"], 1)
e6 = np.array([2, 3, 4, 5, 6, 7.]); tsv = tracking_signal(e6); R['P186_TAB'] = tab(["t", "error", "cumulative error", "MAD", "tracking signal"], [(i + 1, f"{e6[i]:.0f}", f"{e6[:i+1].sum():.0f}", f(np.abs(e6[:i+1]).mean(), 2), f(tsv[i], 2)) for i in range(6)])
R['P186_FIRST'] = str(int(np.argmax(np.abs(tsv) > 4)) + 1)
for k in ("P184", "P185"): R.pop(k, None)
R['REF_HW_SN'] = f"{ref['Holt-Winters']['annual'] - ref['seasonal naive']['annual']:,.0f}"; R['REF_HW_NAIVE'] = f"{ref['Holt-Winters']['annual'] - ref['naive']['annual']:,.0f}"; R['REF_LOSS_HW_DAY'] = f(ref['oracle']['mean_per_day'] - ref['Holt-Winters']['mean_per_day'], 2); R['REF_LOSS_HW_PCT'] = f(100 * (1 - ref['Holt-Winters']['mean_per_day'] / ref['oracle']['mean_per_day']), 1)
# ---- supplementary hand-worked numericals
xh = np.array([100, 108, 115, 119, 128, 135.]); l_, b_ = 100., 8.; rows = []; sse_ = 0.
for t_, xv in enumerate(xh, 1):
    fcv = l_ + b_; er = xv - fcv; ln_ = .5 * xv + .5 * fcv; bn_ = .3 * (ln_ - l_) + .7 * b_; rows.append((t_, f"{xv:.0f}", f"{fcv:.3f}", f"{er:+.3f}", f"{ln_:.3f}", f"{bn_:.3f}")); sse_ += er ** 2; l_, b_ = ln_, bn_
R['HOLT_TAB'] = tab(["$`t`$", "$`x_t`$", "forecast $`\\ell_{t-1}+b_{t-1}`$", "error", "level $`\\ell_t`$", "trend $`b_t`$"], rows); R['HOLT_L'] = f"{l_:.3f}"; R['HOLT_B'] = f"{b_:.3f}"; R['HOLT_F1'] = f"{l_ + b_:.2f}"; R['HOLT_F2'] = f"{l_ + 2*b_:.2f}"; R['HOLT_F3'] = f"{l_ + 3*b_:.2f}"; R['HOLT_SSE'] = f"{sse_:.1f}"
l0_, b0_, s0_ = hw_init(Y[:84], 12); al_, be_, ga_ = .0815, .001, .2377; x1_ = Y[0]; F1_ = l0_ + b0_ + s0_[0]; L1_ = al_ * (x1_ - s0_[0]) + (1 - al_) * (l0_ + b0_); B1_ = be_ * (L1_ - l0_) + (1 - be_) * b0_; S1_ = ga_ * (x1_ - l0_ - b0_) + (1 - ga_) * s0_[0]
R.update(HW1_X=f"{x1_:.3f}", HW1_L0=f"{l0_:.3f}", HW1_B0=f"{b0_:.3f}", HW1_S0=f"{s0_[0]:.3f}", HW1_S0N=f"{-s0_[0]:+.3f}".replace("+", "+"), HW1_F=f"{F1_:.3f}", HW1_E=f"{x1_ - F1_:.3f}", HW1_LB=f"{l0_ + b0_:.3f}", HW1_L1=f"{L1_:.3f}", HW1_DL=f"{L1_ - l0_:.3f}", HW1_B1=f"{B1_:.4f}", HW1_RES=f"{x1_ - l0_ - b0_:.3f}", HW1_S1=f"{S1_:.3f}", HW1_DS=f"{abs(S1_ - s0_[0]):.2f}")
from mo_tools import lp_vertices
Aq = np.array([[1, 1], [1, 0], [.4, .25], [.35, .45]]); bq = np.array([100, 70, 33, 41.]); mq = np.array([975, 1215.]); Vq = lp_vertices(Aq, bq)
def _bind(v):
    names = [nm for nm, row, rhs in zip(["capacity", "crude A limit", "gasoline demand", "diesel demand"], Aq, bq) if abs(row @ v - rhs) < 1e-7] + [nm for nm, val in zip(["$`x_A=0`$", "$`x_B=0`$"], v) if abs(val) < 1e-7]
    return ", ".join(names)
R['REF_VERT'] = tab(["Vertex $`(x_A,x_B)`$", "binding constraints", "objective (₹ thousand/day)"], [(f"({abs(v[0]) if abs(v[0])<5e-7 else v[0]:.2f}, {abs(v[1]) if abs(v[1])<5e-7 else v[1]:.2f})", _bind(v), f"{mq @ v:,.0f}") for v in sorted(Vq, key=lambda v: -mq @ v)])
for k_, (t_, l_) in RECORD.items(): R['STEPS_' + k_[:-4]] = steps_md(t_, l_)
tpl = open(os.path.join(HERE, "ch18_template.md")).read()
for k, v_ in R.items(): tpl = tpl.replace("{{" + k + "}}", str(v_))
print("unfilled:", re.findall(r"\{\{(\w+)\}\}", tpl)); open(os.path.join(W, "Ch18-Forecasting-and-DSS.md"), "w").write(tpl)
