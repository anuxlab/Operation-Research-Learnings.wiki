"""Verified numbers for Chapter 18 (run: python code/ch18_examples.py). Reads cached experiments in code/ch18_results/ (python ch18_experiment.py series|roll|value|refinery|callc|multi)."""
import os, json, math, numpy as np
from fc_tools import *
HERE = os.path.dirname(os.path.abspath(__file__)); L = lambda n: json.load(open(os.path.join(HERE, "ch18_results", n + ".json")))
print("--- Example 18.1 moving average and simple exponential smoothing")
s = L("series"); d = s["ses_small"]; print("series", d["x"], " SES alpha=0.3 one-step forecasts", np.round(d["F"], 4).tolist(), " next forecast", round(d["last"], 4)); print("SSE by alpha:", {k: round(v, 2) for k, v in d["sse"].items()})
x = np.array(d["x"]); print("MA(3) forecast of the next value:", x[-3:].mean())
print("--- Example 18.2 trend:  SES versus Holt"); t = s["trend"]; print("SES alpha", round(t["alpha"], 3), "Holt (alpha,beta)", np.round(t["holt"], 3).tolist(), " forecasts 1,6,12 ahead: SES", round(t["ses_fc"], 1), " Holt", [round(t["holt_fc"][k], 1) for k in (0, 5, 11)], " truth", [1000 + 6 * (60 + k) for k in (0, 5, 11)])
print("--- Example 18.3 Holt-Winters"); h = s["hw"]; print("params (alpha, beta, gamma):", np.round(h["params"], 4).tolist(), " residual sd", round(h["sigma"], 2), " level, trend at origin", round(h["level"], 2), round(h["trend"], 3))
print("max |fitted - statsmodels fitted| =", h["max_fit_diff"], "; forecast difference by step:", np.round(h["fc_diff"], 3).tolist(), "(steps 1-11 agree; step 12 differs by a statsmodels indexing convention, see text)")
ho = np.array(h["holdout"]); fc = np.array(h["fc"]); print("12-month hold-out: RMSE", round(float(np.sqrt(((ho - fc) ** 2).mean())), 2), " MAE", round(float(np.abs(ho - fc).mean()), 2), " MAPE %", round(float(100 * np.mean(np.abs(ho - fc) / ho)), 2), " bias", round(float((ho - fc).mean()), 2))
print("--- Example 18.4 AR(1) and ARIMA"); a = s["ar1"]; print("OLS: c =", round(a["c"], 4), " phi =", round(a["phi"], 4), " sigma2 =", round(a["s2"], 4), " statsmodels AutoReg:", np.round(a["sm_params"], 4).tolist(), " forecast", round(a["fc"][0], 4), " process mean", round(a["mean"], 4))
print("ARIMA(1,1,1) params (ar, ma, sigma2):", np.round(s["arima111"]["params"], 3).tolist(), " AIC", round(s["arima111"]["aic"], 1), " | SARIMA(1,1,1)(0,1,1)12 params:", np.round(s["sarima"]["params"], 4).tolist(), " AIC", round(s["sarima"]["aic"], 1))
print("--- Example 18.5 rolling-origin accuracy (25 origins from t=60, horizons 1-12)"); r = L("roll"); sc = r["mase_scale"]
for n, v in r.items():
    if n in ("origins", "mase_scale"): continue
    E = np.array(v["E"]); print(f"{n:24s} RMSE h=1,3,6,12:", [round(float(np.sqrt((E[:, k] ** 2).mean())), 1) for k in (0, 2, 5, 11)], " bias h=1,12:", round(float(E[:, 0].mean()), 1), round(float(E[:, 11].mean()), 1), " MAE", round(float(np.abs(E).mean()), 1), " MASE", round(float(np.abs(E).mean() / sc), 2))
E1 = np.array(r["seasonal naive"]["E"])[:, 0]; ts = tracking_signal(E1); print("tracking signal of seasonal-naive 1-step errors: first |TS|>4 at origin index", int(np.argmax(np.abs(ts) > 4)) + 1, " final TS", round(float(ts[-1]), 2))
print("--- Example 18.6 forecast -> newsvendor and (Q,R)"); v = L("value"); print(v["params"])
for k, dd in v.items():
    if k != "params": print(f"{k:24s} sigma {dd['sigma']:.1f}  Q* {dd['Q']:.1f}  expected cost formula {dd['exp_cost']:.1f}  Monte Carlo {dd['mc_cost']:.1f} +- {dd['mc_se']:.1f}  safety stock (L=2) {dd['safety_stock']:.1f}  reorder point {dd['reorder']:.1f}")
print("--- Example 18.7 refinery"); f = L("refinery"); print({k: {a: (round(b, 3) if not isinstance(b, list) else np.round(b, 3).tolist()) for a, b in dd.items()} for k, dd in f.items() if isinstance(dd, dict)})
print("--- Example 18.8 call centre"); c = L("callc")
for k, dd in c.items():
    if isinstance(dd, dict) and "cost" in dd: print(f"{k:46s} cost/day {dd['cost_per_day']:.0f}  hours meeting target {dd['hours_ok']:.3f}  mean SL {dd['mean_sl']:.3f}  forecast RMSE {dd['rmse']:.2f}")
print("--- Problems P18.8 / P18.9"); m = L("multi"); print("interval coverage of HW +-1.96 sigma (nominal 0.95):", {k: round(v, 3) for k, v in m["cover"].items()}, m["cover_n"])
S, Rr = m["single"], m["rolling"]; print("best method agrees between single split and rolling origin in", sum(min(a, key=a.get) == min(b, key=b.get) for a, b in zip(S, Rr)), "of 30 series")
for mname in S[0]: rel = [abs(a[mname] - b[mname]) / b[mname] for a, b in zip(S, Rr)]; print(f"{mname:16s} mean RMSE single {np.mean([a[mname] for a in S]):.1f} rolling {np.mean([b[mname] for b in Rr]):.1f}; median |single-rolling|/rolling = {100*np.median(rel):.1f} %")
