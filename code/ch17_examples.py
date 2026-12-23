"""Verified numbers for Chapter 17 (run: python code/ch17_examples.py). Reads the cached experiments in code/ch17_results/ (python ch17_experiment.py mc|des|fit|warm|crn|cover|cost|pert)."""
import os, json, math, numpy as np
from sim_tools import *
HERE = os.path.dirname(os.path.abspath(__file__)); L = lambda n: json.load(open(os.path.join(HERE, "ch17_results", n + ".json")))
LAM, MU = 1 / 90, 1 / 240
print("--- Example 17.1  Monte Carlo")
m = L("mc"); print("pi: rmse vs 1.642/sqrt(n):", [(n, round(r, 5), round(t, 5)) for n, r, t in m["pi_rmse"]])
P = np.array(m["card_pts"]); ins = (P ** 2).sum(1) <= 1; print("hand example: 8 points, inside =", int(ins.sum()), "-> pi_hat =", 4 * ins.sum() / 8)
print("--- Example 17.2  variance reduction for integral of e^x on [0,1] =", round(math.e - 1, 6)); v = m["vr"]
print({k: v[k] for k in ("n", "R", "var_plain", "th_plain", "var_anti", "th_anti", "var_cv", "th_cv", "cstar", "rho2")}); print("variance ratios: antithetic", round(v["var_plain"] / v["var_anti"], 1), " control", round(v["var_plain"] / v["var_cv"], 1))
print("--- Example 17.3  discrete-event engine"); d = L("des"); print("max |DES - Kiefer-Wolfowitz| waiting time, c=4 / c=5 (20 000 customers):", d["identical_c4"], d["identical_c5"]); print("hand trace waits:", d["hand"]["waits"], " second hand example:", d["hand2"])
for c in (4, 5):
    T = mmc_theory(LAM, MU, c); r = d[f"rep_c{c}"]; print(f"c={c} theory Wq {T['Wq']:.2f} s, P(wait>0) {T['C']:.4f}, P(W<=30s) {T['service_level'](30):.4f} | 30 replications: Wq {r['mean'][0]:.2f} {np.round(r['ci'][0], 2).tolist()}, P(wait>0) {r['mean'][1]:.4f}, P(W<=30) {r['mean'][2]:.4f}")
print("one DES run c=4: time-average queue length", round(d["des_c4"]["avg_queue"], 3), "(theory", round(mmc_theory(LAM, MU, 4)["Lq"], 3), "), utilisation", round(d["des_c4"]["util"], 3))
print("--- Example 17.4  input modelling"); f = L("fit"); print(f["summary"]); [print(k, {a: round(b, 4) if not isinstance(b, list) else [round(z, 3) for z in b] for a, b in v.items()}) for k, v in f["fits"].items()]
print({k: (round(v["mean"], 2), round(v["se"], 2)) for k, v in f["sim"].items()}, " Allen-Cunneen:", round(f["ac"], 2))
print("--- Example 17.5  output analysis (c=3, rho=0.889)"); w = L("warm"); print({k: v for k, v in w.items() if k not in ("ma", "ma_x")})
cv = L("cover")
for k, v in cv.items(): print(k, "coverage", v["coverage"], "mean width", {a: round(b, 1) for a, b in v["width"].items()})
print("--- Example 17.6  common random numbers"); c = L("crn"); print({k: v for k, v in c.items() if k not in ("ind", "crn", "similar")}); print("similar systems:", c["similar"])
print("--- Example 17.7  Chapter 14 plans under continuous demand"); o = L("cost"); print("demand mean/sd:", np.round(o["demand_mean"], 2), np.round(o["demand_sd"], 2))
for k, v in o["plans"].items(): print(k, {a: round(b, 3) if not isinstance(b, (dict, list)) else b for a, b in v.items() if a not in ("hist", "cost")})
print("independent-sampling se of a cost difference would be", round(o["indep_se_diff"], 3))
print("--- Example 17.8  PERT merge bias"); p = L("pert"); print({k: v for k, v in p.items() if k != "hist"})
print("--- small hand problems")
u = np.array([.12, .85, .67, .23, .91, .77, .45, .58, .30, .96]).reshape(-1, 2); print("P17.1 inside:", ((u ** 2).sum(1) <= 1).tolist())
print("P17.2 n for half-width 0.01 on pi:", math.ceil((1.96 * 4 * math.sqrt(math.pi / 4 * (1 - math.pi / 4)) / 0.01) ** 2))
x = np.array([.4, .9, 1.5, 2.6, 3.1, 5.0]); F = 1 - np.exp(-x / 2); n = len(x); print("P17.5 KS D+ D- :", np.round(np.arange(1, n + 1) / n - F, 4).tolist(), np.round(F - np.arange(0, n) / n, 4).tolist(), "D =", round(ks_stat(x, lambda z: 1 - np.exp(-z / 2)), 4), " 5% critical (n=6) = 0.521")
