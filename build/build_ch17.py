import sys, re, os, json, math, subprocess; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sim_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
from handwritten_cards import card, RECORD
from numerical_steps import steps_md
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "images"); W = os.path.join(HERE, "..")
def save(n): plt.savefig(os.path.join(OUT, n), bbox_inches="tight", facecolor="white"); plt.close()
L = lambda n: json.load(open(os.path.join(W, "code", "ch17_results", n + ".json")))
R = {}; f = lambda x, d=2: f"{x:.{d}f}"
def tab(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|"*len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
LAM, MU = 1 / 90, 1 / 240
mc, des, fit, warm, crn, cover, cost, pert = (L(n) for n in ("mc", "des", "fit", "warm", "crn", "cover", "cost", "pert"))
# ============================================================ Fig 17.1 pi
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6)); P = np.array(mc["pi_points"]); ins = (P ** 2).sum(1) <= 1; th_ = np.linspace(0, math.pi / 2, 200)
ax[0].scatter(P[ins, 0], P[ins, 1], s=9, color=GREEN); ax[0].scatter(P[~ins, 0], P[~ins, 1], s=9, color=RED); ax[0].plot(np.cos(th_), np.sin(th_), color="k", lw=1.2); ax[0].set_aspect("equal"); ax[0].set_title(f"400 random points: {ins.sum()} inside → $\\hat\\pi={4*ins.mean():.3f}$"); ax[0].set_xlabel("$u_1$"); ax[0].set_ylabel("$u_2$")
rm = np.array(mc["pi_rmse"]); ax[1].loglog(rm[:, 0], rm[:, 1], "o-", color=BLUE, label="measured RMSE of $\\hat\\pi$"); ax[1].loglog(rm[:, 0], rm[:, 2], "--", color=GREY, label="theory $1.642/\\sqrt{n}$"); ax[1].set_xlabel("sample size n"); ax[1].set_ylabel("root-mean-square error"); ax[1].legend(); ax[1].set_title("Error falls like $1/\\sqrt{n}$: 100× the work for 10× the accuracy")
fig.suptitle("Figure 17.1 — Monte Carlo estimation of π"); save("fig17_pi.png")
# ============================================================ Fig 17.2 variance reduction
v = mc["vr"]; fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); bins = np.linspace(1.70, 1.74, 60)
for key, col, lab in (("sample_plain", GREY, "plain"), ("sample_anti", ORANGE, "antithetic"), ("sample_cv", GREEN, "control variate")): ax[0].hist(mc["vr"][key], bins=bins, alpha=.6, color=col, label=lab)
ax[0].axvline(v["exact"], color="k", ls="--", lw=1); ax[0].set_xlabel("estimate of $\\int_0^1e^xdx$ (1 000 evaluations each)"); ax[0].set_ylabel("count of 600 repetitions"); ax[0].legend(); ax[0].set_title("Same work, much tighter estimates")
names = ["plain", "antithetic", "control variate"]; meas = [v["var_plain"], v["var_anti"], v["var_cv"]]; thy = [v["th_plain"], v["th_anti"], v["th_cv"]]; x = np.arange(3)
ax[1].bar(x - .18, meas, .36, color=BLUE, label="measured (4 000 repetitions)"); ax[1].bar(x + .18, thy, .36, color=GREY, label="exact theory"); ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels(names); ax[1].set_ylabel("variance of the estimator"); ax[1].legend(); ax[1].set_title("Variance: theory and experiment agree")
fig.suptitle("Figure 17.3 — variance reduction for $\\int_0^1e^x\\,dx=e-1$"); save("fig17_vr.png")
# ============================================================ Fig 17.3 DES path
pth = np.array(des["path"]); fig, ax = plt.subplots(figsize=(9, 3.8)); ax.step(pth[:, 0] / 60, pth[:, 1], where="post", color=BLUE); ax.axhline(4, color=RED, ls="--", label="4 agents: above this line calls wait"); ax.set_xlabel("time (minutes)"); ax.set_ylabel("calls in system"); ax.legend(loc="upper right"); ax.set_title("Figure 17.2 — one simulated sample path of the 4-agent call centre (first 3 hours)", fontsize=11); save("fig17_des.png")
# ============================================================ Fig 17.4 fit
data = np.array(fit["data"]); fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); xs = np.linspace(0, data.max(), 400); ax[0].hist(data, bins=18, density=True, color="#cbd5e1", label="200 service times")
cols = {"exponential": RED, "gamma": GREEN, "lognormal": PURPLE}
for fam, col in cols.items():
    p = fit["fits"][fam]["params"]; ax[0].plot(xs, (stats.expon.pdf(xs, scale=p[1]) if fam == "exponential" else stats.gamma.pdf(xs, p[0], scale=p[1]) if fam == "gamma" else stats.lognorm.pdf(xs, p[0], scale=p[1])), color=col, lw=2, label=fam)
ax[0].set_xlabel("service time (s)"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8); ax[0].set_title("Fitted densities")
xs_ = np.sort(data); ax[1].step(xs_, np.arange(1, 201) / 200, color="k", where="post", label="empirical CDF")
for fam, col in cols.items(): ax[1].plot(xs, cdf_family(fam, fit["fits"][fam]["params"])(xs), color=col, lw=1.6, label=f"{fam}: KS={fit['fits'][fam]['ks']:.3f}")
ax[1].set_xlabel("service time (s)"); ax[1].set_ylabel("CDF"); ax[1].legend(fontsize=8, loc="lower right"); ax[1].set_title("Empirical CDF and fitted CDFs")
fig.suptitle("Figure 17.4 — input modelling: which distribution describes the service times?"); save("fig17_fit.png")
# ============================================================ Fig 17.5 warm-up
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.plot(warm["ma_x"], warm["ma"], color=BLUE, lw=2, label="mean waiting time of customer i (1 000 replications, 100-customer window)"); ax.axhline(warm["theory"], color=RED, ls="--", label=f"steady-state theory {warm['theory']:.0f} s"); ax.axvline(500, color=GREEN, ls=":", label="deletion point 500")
ax.set_xlabel("customer number i"); ax.set_ylabel("mean wait (s)"); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Figure 17.5 — the start-up transient (3 agents, ρ = 0.889, system starts empty)", fontsize=11); save("fig17_warm.png")
# ============================================================ Fig 17.6 CRN
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2)); I = np.array(crn["ind"]); C = np.array(crn["crn"])
for a_, Z, ttl, col in ((ax[0], I, f"independent streams (corr {crn['corr_ind']:.2f})", GREY), (ax[1], C, f"common random numbers (corr {crn['corr_crn']:.2f})", GREEN)): a_.scatter(Z[:, 0], Z[:, 1], s=14, color=col); a_.set_xlabel("mean wait, 4 agents (s)"); a_.set_ylabel("mean wait, 5 agents (s)"); a_.set_title(ttl)
for a_ in ax: a_.set_xlim(30, 140); a_.set_ylim(5, 45)
fig.suptitle("Figure 17.6 — 80 paired replications of the two staffing levels"); save("fig17_crn.png")
# ============================================================ Fig 17.7 cost distributions
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); edges = np.linspace(500, 2200, 61); mid = (edges[:-1] + edges[1:]) / 2; colp = [BLUE, ORANGE, GREEN]
for (k, v_), col in zip(cost["plans"].items(), colp): h = np.array(v_["hist"]); ax[0].step(mid, h / h.sum() / (edges[1] - edges[0]), where="mid", color=col, lw=1.6, label=k)
ax[0].set_xlabel("net cost (₹)"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8); ax[0].set_title("Distribution of net cost (200 000 demand draws)")
nm = list(cost["plans"]); ax[1].bar(np.arange(3) - .2, [cost["plans"][k]["mean"] for k in nm], .4, color=BLUE, label="mean"); ax[1].bar(np.arange(3) + .2, [cost["plans"][k]["cvar95"] for k in nm], .4, color=RED, label="CVaR 95 % (mean of worst 5 %)")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(nm, fontsize=8); ax[1].set_ylabel("₹"); ax[1].legend(fontsize=8); ax[1].set_title("Average versus tail")
fig.suptitle("Figure 17.7 — simulating the three Chapter 14 production plans"); save("fig17_cost.png")
# ============================================================ Fig 17.8 PERT
h = np.array(pert["hist"]); ed = np.linspace(14, 28, 51); md = (ed[:-1] + ed[1:]) / 2; fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
ax[0].bar(md, h / h.sum() / (ed[1] - ed[0]), width=ed[1] - ed[0], color="#bfdbfe", label="simulated project duration"); xs = np.linspace(14, 28, 300); ax[0].plot(xs, stats.norm.pdf(xs, 19, math.sqrt(11 / 9)), color=RED, lw=2, label="PERT normal (critical path only)"); ax[0].axvline(21, color="k", ls=":"); ax[0].set_xlabel("project duration (days)"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8); ax[0].set_title("Right-skewed, mean above 19")
cr = pert["crit"]; ks = list(cr); ax[1].bar(ks, [cr[k] for k in ks], color=ORANGE); ax[1].set_ylabel("probability on the critical path"); ax[1].set_xlabel("activity"); ax[1].set_title("Criticality index")
fig.suptitle("Figure 17.8 — PERT network of Chapter 9, 200 000 simulated projects"); save("fig17_pert.png")
# ============================================================ Fig 17.9 coverage
fig, ax = plt.subplots(figsize=(8.6, 4.2)); keys = ["n5000_c4", "n5000_c3", "n50000_c4", "n50000_c3"]; lab = ["5 000 cust.\nρ=0.67", "5 000 cust.\nρ=0.89", "50 000 cust.\nρ=0.67", "50 000 cust.\nρ=0.89"]
for j, (m_, col) in enumerate((("naive", RED), ("batch", BLUE), ("repdel", GREEN))): ax.bar(np.arange(4) + (j - 1) * .26, [cover[k]["coverage"][m_] for k in keys], .26, color=col, label={"naive": "naive i.i.d. CI", "batch": "batch means (20)", "repdel": "replication/deletion (10)"}[m_])
ax.axhline(.95, color="k", ls="--", lw=1); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylabel("coverage of the true mean wait"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Figure 17.9 — Problem P17.9: do 95 % intervals cover 95 % of the time?", fontsize=11); save("fig17_cover.png")
# ============================================================ cards
Pc = np.array(mc["card_pts"]); ins8 = (Pc ** 2).sum(1) <= 1; s2 = (Pc ** 2).sum(1); assert int(ins8.sum()) == 4
def pl(i): return f"({Pc[i,0]:.2f}, {Pc[i,1]:.2f}): ${Pc[i,0]**2:.3f}+{Pc[i,1]**2:.3f}={s2[i]:.3f}$ " + ("inside" if ins8[i] else "outside")
c1 = [("given", r"Estimate $\pi$ from $n=8$ random points $(u_1,u_2)$ in the unit square"), ("step", "Step 1 — a point is inside the quarter circle if $u_1^2+u_2^2\\leq1$")]
for i in range(0, 8, 2): c1.append(("eq", pl(i) + r";   " + pl(i + 1)))
c1 += [("step", "Step 2 — the area ratio gives the estimate"), ("eq", r"$\hat\pi=4\times\frac{\mathrm{inside}}{n}=4\times\frac{4}{8}=2.0$"), ("ok", r"standard error $\approx4\sqrt{0.25/8}=0.71$: with 8 points the estimate is only a rough guess"), ("box", r"$\hat\pi=2.0$  (true value 3.14159)")]
card("fig17_card_pi.png", "Ex 17.1 — Monte Carlo by hand", c1, OUT)
c2 = [("given", r"One agent. Arrival times 2, 3, 6, 7, 11 min; service times 3, 2, 1, 4, 2 min"), ("step", "Step 1 — process the event list in time order"),
      ("eq", r"t=2 A1: idle, start, D1 at 5.   t=3 A2: busy, queue [2]"), ("eq", r"t=5 D1: C2 starts, wait 2, D2 at 7.   t=6 A3: queue [3]"), ("eq", r"t=7 A4: queue [3,4];  D2: C3 starts, wait 1, D3 at 8"),
      ("eq", r"t=8 D3: C4 starts, wait 1, D4 at 12.   t=11 A5: queue [5]"), ("eq", r"t=12 D4: C5 starts, wait 1, D5 at 14.   t=14 D5: idle"),
      ("step", "Step 2 — summarise"), ("eq", r"waits $=(0,2,1,1,1)$,   mean $=5/5=1.0$ min"), ("ok", "the same numbers come out of the Python engine in code/sim_tools.py  $\\checkmark$"), ("box", r"mean wait $=1.0$ min,  server busy 12 of 14 min")]
assert des["hand"]["waits"] == [0, 2, 1, 1, 1]
card("fig17_card_des.png", "Ex 17.3 — Event list by hand", c2, OUT)
# ============================================================ tables / values
R['VERIFIED'] = subprocess.run([sys.executable, os.path.join(W, "code", "ch17_examples.py")], capture_output=True, text=True, cwd=os.path.join(W, "code")).stdout.strip()
R['PI_TAB'] = tab(["$`n`$", "measured RMSE", "theory $`1.642/\\sqrt n`$"], [(f"{n:,}", f(r, 5), f(t, 5)) for n, r, t in mc["pi_rmse"]])
R['VR_TAB'] = tab(["Estimator (1 000 evaluations of $`e^x`$)", "measured variance", "exact variance", "reduction vs plain"], [("plain", f"{v['var_plain']:.3e}", f"{v['th_plain']:.3e}", "1×"), ("antithetic (500 pairs)", f"{v['var_anti']:.3e}", f"{v['th_anti']:.3e}", f"{v['var_plain']/v['var_anti']:.1f}×"), (f"control variate $`U`$ ($`c^*={v['cstar']:.4f}`$)", f"{v['var_cv']:.3e}", f"{v['th_cv']:.3e}", f"{v['var_plain']/v['var_cv']:.1f}×")])
R['RHO2'] = f(v['rho2'], 4); R['CSTAR'] = f(v['cstar'], 4)
rows = []
for c in (4, 5):
    T = mmc_theory(LAM, MU, c); r = des[f"rep_c{c}"]
    for j, nm in enumerate(["mean wait $`W_q`$ (s)", "$`P(\\text{wait}>0)`$", "$`P(\\text{wait}\\le30\\,\\text{s})`$"]):
        th_ = [T["Wq"], T["C"], T["service_level"](30)][j]; ci = r["ci"][j]; d = 2 if j == 0 else 4; rows.append((c, nm, f(th_, d), f(r["mean"][j], d), f"[{ci[0]:.{d}f}, {ci[1]:.{d}f}]", "yes" if ci[0] <= th_ <= ci[1] else "no"))
R['DES_TAB'] = tab(["Agents", "Measure", "Erlang C theory", "Simulation (30 replications)", "95 % CI", "theory inside CI?"], rows)
rows = [(k, ", ".join(f"{p:.3f}" for p in fit["fits"][k]["params"][(0 if k != "exponential" else 1):]), f(fit["fits"][k]["loglik"], 1), f(fit["fits"][k]["aic"], 1), f(fit["fits"][k]["ks"], 4), f(fit["fits"][k]["p_naive"], 4), f(fit["fits"][k]["p_boot"], 3)) for k in ("exponential", "gamma", "lognormal")]
R['FIT_TAB'] = tab(["Family", "fitted parameters (shape/σ, scale)", "log-likelihood", "AIC", "KS statistic $`D`$", "p (textbook table, invalid)", "p (parametric bootstrap, valid)"], rows)
R['FIT_SUM'] = f"mean {fit['summary']['mean']:.1f} s, standard deviation {fit['summary']['sd']:.1f} s, squared coefficient of variation {fit['summary']['cv2']:.3f}"
sm = fit["sim"]; R['FIT_SIM'] = tab(["Service-time model (same mean 240 s)", "mean wait $`W_q`$, 4 agents (30 replications)"], [(k, f"{v_['mean']:.2f} s ± {v_['se']:.2f} (SE)") for k, v_ in sm.items()]); R['AC'] = f(fit["ac"], 1)
R['WARM_TAB'] = tab(["Observations deleted", "mean of replication means (s)", "standard error", "bias relative to theory"], [(k[3:] or "0", f(warm[k]["mean"], 1), f(warm[k]["se"], 1), f"{warm[k]['bias']:+.2f} %") for k in ("del0", "del500", "del1000", "del2000")])
R['WARM_TH'] = f(warm["theory"], 1); R['WARM_BATCH'] = f"{warm['batch']['mean']:.1f} s with 95 % CI [{warm['batch']['ci'][0]:.1f}, {warm['batch']['ci'][1]:.1f}]"
nm_ = {"naive": "naive i.i.d. CI", "batch": "batch means (20 batches)", "repdel": "replication/deletion (10 runs)"}; rows = []
for k in keys:
    cv_ = cover[k]; rows.append((f"{cv_['n']:,}", f(cv_['rho'], 2), *[f"{cv_['coverage'][m_]*100:.1f} %" for m_ in ("naive", "batch", "repdel")], *[f"{cv_['width'][m_]:.1f}" for m_ in ("naive", "batch")]))
R['COVER_TAB'] = tab(["customers per run", "$`\\rho`$", "coverage: naive", "coverage: batch means", "coverage: replication/deletion", "mean width: naive (s)", "mean width: batch means (s)"], rows)
R['CRN_TAB'] = tab(["Comparison (200 replications of 5 000 customers)", "true difference (s)", "independent streams: mean ± SE", "common random numbers: mean ± SE", "SE reduction"], [("4 agents versus 5 agents", f(crn["theory"], 2), f"{crn['ind_mean']:.2f} ± {crn['ind_se']:.2f}", f"{crn['crn_mean']:.2f} ± {crn['crn_se']:.2f}", f"{crn['ind_se']/crn['crn_se']:.1f}×"), ("4 agents, service 240 s versus 228 s (5 % faster)", f(crn["similar"]["theory"], 2), f"{crn['similar']['ind_mean']:.2f} ± {crn['similar']['ind_se']:.2f}", f"{crn['similar']['crn_mean']:.2f} ± {crn['similar']['crn_se']:.2f}", f"{crn['similar']['ind_se']/crn['similar']['crn_se']:.1f}×")])
rows = []
for k, p in cost["plans"].items(): rows.append((k, f"{p['mean']:.1f} ± {p['se']:.1f}", f(p["sd"], 1), f(p["q95"], 0), f(p["cvar95"], 0), f"{p['p1500']*100:.1f} %", "—" if k.startswith("RP") else f"{p['diff_vs_RP']['mean']:.2f} ± {p['diff_vs_RP']['se']:.2f}"))
R['COST_TAB'] = tab(["Plan $`(x_1,x_2)`$", "expected cost (₹)", "std. dev.", "95th percentile", "CVaR 95 %", "$`P(\\text{cost}>1500)`$", "difference to RP (CRN)"], rows); R['COST_INDSE'] = f(cost["indep_se_diff"], 2); R['COST_CRNSE'] = f(cost["plans"]["EEV (100, 80)"]["diff_vs_RP"]["se"], 2)
R['PERT_TAB'] = tab(["Quantity", "PERT (critical path only)", "Simulation (200 000 projects)", "Chapter 9 table"], [("mean duration (days)", "19.000", f"{pert['mean']:.3f} ± {pert['se']:.3f}", "19.163"), ("standard deviation", "1.1055", f(pert["sd"], 4), "1.281"), ("$`P(T\\le19)`$", "0.500", f(pert["p19"], 4), "0.4525"), ("$`P(T\\le21)`$", "0.9648", f"{pert['p21']:.4f} ± {pert['p21_se']:.4f}", "0.9218"), ("95th percentile (days)", "20.82", f(pert["q95"], 2), "—")])
R['PERT_CRIT'] = tab(["Activity"] + list(cr), [("criticality index",) + tuple(f"{cr[k]:.3f}" for k in cr)])
wc, wi = pert["whatif_crn"], pert["whatif_ind"]; R['PERT_WHATIF'] = f"{wc['mean']:.3f} days (SE {wc['se']:.4f} with common random numbers, {wi['se']:.4f} with independent samples: {wi['se']/wc['se']:.1f}× larger)"
vr2 = L("vr2"); rows = []
for k, d in vr2.items(): rows.append((k.replace("sin^2(2 pi u)", "$`\\sin^2(2\\pi u)`$").replace("sin(2 pi u)", "$`\\sin(2\\pi u)`$").replace("e^u", "$`e^u`$").replace("u^2", "$`u^2`$"), f"{d['var_plain']:.2e}", f"{d['var_anti']:.2e}", ("0 (to rounding)" if d['var_anti'] < 1e-30 else f"{d['var_plain']/d['var_anti']:.2f}×"), f"{d['var_strat']:.2e}", f"{d['var_plain']/d['var_strat']:,.0f}×"))
R['VR2_TAB'] = tab(["Integrand on $`[0,1]`$", "plain variance", "antithetic variance", "plain / antithetic", "stratified variance", "plain / stratified"], rows)
# hand problems
R['P175_D'] = "0.2275"
# ---- Example 17.11: one simulated PERT project by hand
ACT_ = {"A": (2, 3, 4, []), "B": (2, 3, 4, []), "C": (1, 2, 3, ["A"]), "D": (3, 5, 7, ["A"]), "E": (2, 4, 6, ["B"]), "F": (2, 3, 4, ["C", "D"]), "G": (4, 6, 8, ["D", "E"]), "H": (1, 2, 3, ["F", "G"]), "I": (3, 4, 5, ["E"]), "J": (2, 3, 4, ["H", "I"])}
U_ = {"A": .5, "B": .9, "C": .5, "D": .85, "E": .95, "F": .5, "G": .2, "H": .5, "I": .5, "J": .5}; dur_ = {k: float(tri_inv(np.array([U_[k]]), *ACT_[k][:3])[0]) for k in ACT_}; ES_ = {}; EF_ = {}
for k in ACT_: ES_[k] = max([EF_[p_] for p_ in ACT_[k][3]], default=0.0); EF_[k] = ES_[k] + dur_[k]
path_ = ["J"]
while ACT_[path_[-1]][3]:
    pr = [p_ for p_ in ACT_[path_[-1]][3] if abs(EF_[p_] - ES_[path_[-1]]) < 1e-9]; path_.append(pr[0])
R['PERT_DRAW_TAB'] = tab(["Activity", "predecessors", "$`(a,m,b)`$", "$`u`$", "duration", "ES", "EF"], [(k, ", ".join(ACT_[k][3]) or "–", f"({ACT_[k][0]}, {ACT_[k][1]}, {ACT_[k][2]})", f"{U_[k]:.2f}", f"{dur_[k]:.3f}", f"{ES_[k]:.3f}", f"{EF_[k]:.3f}") for k in ACT_]); R['PERT_DRAW_T'] = f"{EF_['J']:.3f}"; R['PERT_DRAW_PATH'] = "–".join(path_[::-1])
for k_, (t_, l_) in RECORD.items(): R['STEPS_' + k_[:-4]] = steps_md(t_, l_)
tpl = open(os.path.join(HERE, "ch17_template.md")).read()
for k, v_ in R.items(): tpl = tpl.replace("{{" + k + "}}", str(v_))
print("unfilled:", re.findall(r"\{\{(\w+)\}\}", tpl)); open(os.path.join(W, "Ch17-Simulation.md"), "w").write(tpl)
