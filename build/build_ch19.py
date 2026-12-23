import sys, re, os, json, math, subprocess; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy import stats
from meta_tools import profile, held_karp, random_instance, euclid
from exp_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
from handwritten_cards import card, RECORD
from numerical_steps import steps_md
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "images"); W = os.path.join(HERE, ".."); C19 = os.path.join(W, "code", "ch19_results"); C16 = os.path.join(W, "code", "ch16_results")
def save(n): plt.savefig(os.path.join(OUT, n), bbox_inches="tight", facecolor="white"); plt.close()
L = lambda n, d=C19: json.load(open(os.path.join(d, n + ".json")))
R = {}; f = lambda x, d=2: f"{x:.{d}f}"
def tab(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|"*len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
cap = L("capstone_a"); cga = L("capstone_ga"); tests = L("tests"); repro = L("repro"); seeds = L("seeds"); S16 = L("study", C16); P16 = L("profile", C16)
METH = ["multistart 2-opt", "simulated annealing", "tabu search", "VNS", "genetic algorithm"]; COL = {"multistart 2-opt": GREY, "simulated annealing": RED, "tabu search": PURPLE, "VNS": ORANGE, "genetic algorithm": GREEN}
inst = cap["instances"]
for rec, g in zip(inst, cga): rec["methods"]["genetic algorithm"] = g
def pinst(rec, m): v = np.array(rec["methods"][m]["len"]); return dict(mean=v.mean(), gap=100 * (v.mean() - rec["opt"]) / rec["opt"], succ=float(np.mean(v <= rec["opt"] + 1e-6)), time=float(np.mean(rec["methods"][m]["time"])))
G = np.array([[pinst(r, m)["gap"] for m in METH] for r in inst]); SU = np.array([[pinst(r, m)["succ"] for m in METH] for r in inst]); TM = np.array([[pinst(r, m)["time"] for m in METH] for r in inst])
# ============================================================ Fig 19.1 workflow
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
steps = ["1 Question\n& hypothesis", "2 Design\n(instances, factors,\nbudget, seeds)", "3 Implement\n& verify\n(exact check)", "4 Pilot run\n(tune on separate\ninstances)", "5 Main run\n(logged, seeded)", "6 Analyse\n(tests, effect sizes,\nprofiles)", "7 Report\n& archive"]
for i, s in enumerate(steps):
    x = 0.1 + i * 1.55; ax.add_patch(FancyBboxPatch((x, 1.2), 1.35, 1.4, boxstyle="round,pad=0.04", fc=["#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3", "#e2e8f0", "#dbeafe", "#dcfce7"][i], ec="#334155")); ax.text(x + .675, 1.9, s, ha="center", va="center", fontsize=8)
    if i < 6: ax.add_patch(FancyArrowPatch((x + 1.37, 1.9), (x + 1.55, 1.9), arrowstyle="-|>", mutation_scale=12, color="#334155"))
ax.add_patch(FancyArrowPatch((6.0, 1.15), (3.0, 1.15), arrowstyle="-|>", mutation_scale=12, color=RED, connectionstyle="arc3,rad=-0.35")); ax.text(4.5, 0.35, "bug or surprise → go back, fix, and re-run everything (never patch results)", ha="center", color=RED, fontsize=9)
ax.text(5.5, 3.3, "Figure 19.1 — the workflow of a computational experiment", ha="center", fontsize=11, fontweight="bold"); save("fig19_workflow.png")
# ============================================================ Fig 19.2 power
fig, ax = plt.subplots(figsize=(7.6, 4.2)); dd = np.linspace(1.5, 14, 100); ax.plot(dd, [n_per_group(seeds["sd"], d) for d in dd], color=BLUE, lw=2); ax.axhline(30, color=RED, ls="--"); ax.text(8.2, 36, "30 runs per method (Chapter 16)", color=RED, fontsize=9)
for d_, n_ in seeds["rows"]: ax.scatter([d_], [n_], color=BLUE, zorder=4); ax.annotate(f"{n_:.0f}", (d_, n_), (d_ + .2, n_ + 6), fontsize=8)
ax.set_yscale("log"); ax.set_xlabel("difference in mean tour length to detect (units)"); ax.set_ylabel("runs needed per method"); ax.set_title(f"Figure 19.2 — runs per group for 80 % power, α = 0.05 (σ = {seeds['sd']:.2f}, 40-city SA)", fontsize=10); save("fig19_power.png")
# ============================================================ Fig 19.3 multiple comparisons (capstone pairwise)
pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]; pw = []
for i, j in pairs:
    d = G[:, i] - G[:, j]
    pw.append(1.0 if np.allclose(d, 0) else float(stats.wilcoxon(G[:, i], G[:, j]).pvalue))
pw = np.array(pw); ph = holm(pw); pb = bonferroni(pw); pbh = benjamini_hochberg(pw); o = np.argsort(pw)
fig, ax = plt.subplots(figsize=(10, 4.4)); xs = np.arange(10); ax.plot(xs, pw[o], "o-", color="k", label="raw p"); ax.plot(xs, pb[o], "s--", color=RED, label="Bonferroni"); ax.plot(xs, ph[o], "^--", color=ORANGE, label="Holm"); ax.plot(xs, pbh[o], "d--", color=GREEN, label="Benjamini–Hochberg")
ax.axhline(.05, color=GREY, ls=":"); ax.set_xticks(xs); ax.set_xticklabels([f"{METH[pairs[k][0]][:5]}–{METH[pairs[k][1]][:5]}" for k in o], rotation=40, ha="right", fontsize=8); ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5); ax.set_ylabel("p-value (log scale)"); ax.legend(fontsize=8); ax.set_title("Figure 19.3 — 10 pairwise Wilcoxon tests on the capstone: raw and adjusted p-values (dotted: 0.05)", fontsize=10); save("fig19_multi.png")
# ============================================================ Fig 19.4 master seed
mg = [v["mean_gap"] for v in repro["master"].values()]; fig, ax = plt.subplots(figsize=(8, 3.8)); ax.scatter(range(20), mg, color=BLUE, s=45, zorder=3, label="mean gap of 30 SA runs, one master seed each"); ax.axhline(np.mean(mg), color=GREY, ls="--", label=f"average over master seeds {np.mean(mg):.2f} %"); ax.axhline(1.12, color=RED, lw=2, label="value reported in Chapter 16 (seeds 0–29): 1.12 %")
ax.set_xlabel("master seed"); ax.set_ylabel("mean gap to the optimum (%)"); ax.legend(fontsize=8, loc="upper right"); ax.set_ylim(0.8, 2.9); ax.set_title("Figure 19.4 — the same experiment with 20 different master seeds (40-city instance)", fontsize=10); save("fig19_seeds.png")
# ============================================================ Fig 19.5 runtimes
sc = {n: L(f"scaling_{n}") for n in (20, 25, 30, 35, 40)}; ns = sorted(set(r["n"] for r in inst)); fig, ax = plt.subplots(figsize=(8.4, 4.4))
hk = [np.mean([r["t_hk"] for r in inst if r["n"] == n]) for n in ns]; mi = [np.mean([r["t_milp"] for r in inst if r["n"] == n]) for n in ns]
ax.plot(ns, hk, "o-", color=BLUE, label="Held–Karp DP (4 instances per size)"); ax.plot(ns + [20, 25, 30, 35, 40], mi + [sc[n]["milp"]["time"] for n in (20, 25, 30, 35, 40)], "s-", color=RED, label="MTZ integer program (HiGHS)")
ax.plot(ns, [np.mean([TM[k, 1] for k, r in enumerate(inst) if r["n"] == n]) for n in ns], "^-", color=GREEN, label="simulated annealing, 10 000 evaluations"); ax.set_yscale("log"); ax.set_xlabel("number of cities"); ax.set_ylabel("seconds per run"); ax.legend(fontsize=8); ax.set_title("Figure 19.5 — exact methods grow quickly; the heuristic costs a fixed budget", fontsize=10); save("fig19_runtime.png")
# ============================================================ Fig 19.6 profile
ratios = 1 + G / 100; taus = np.linspace(1, 1.10, 301); rho = profile(ratios, taus); fig, ax = plt.subplots(figsize=(7.4, 4.3))
for s_, m in enumerate(METH): ax.step(taus, rho[s_], where="post", color=COL[m], lw=2, label=m)
ax.set_xlabel("τ  (mean tour length relative to the optimum)"); ax.set_ylabel("fraction of the 20 instances"); ax.set_ylim(0, 1.03); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Figure 19.6 — performance profile against the exact optimum (capstone)", fontsize=10); save("fig19_profile.png")
# ============================================================ Fig 19.7 test size and power
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); scen = [k for k in tests]; lab = ["normal", "skewed\n(invalid null)", "heavy tails\n(t, 3 df)", "contaminated\nnormal"]; x = np.arange(4)
for a_, dlt, ttl in ((ax[0], "0.0", "Rejection rate when there is NO effect (target 5 %)"), (ax[1], "0.5", "Rejection rate when the shift is 0.5 sd (power)")):
    a_.bar(x - .2, [tests[k][dlt]["t"] * 100 for k in scen], .4, color=BLUE, label="paired t-test"); a_.bar(x + .2, [tests[k][dlt]["wilcoxon"] * 100 for k in scen], .4, color=ORANGE, label="Wilcoxon signed-rank"); a_.set_xticks(x); a_.set_xticklabels(lab, fontsize=8); a_.set_ylabel("%"); a_.set_title(ttl, fontsize=10)
ax[0].axhline(5, color="k", ls="--", lw=1); ax[0].legend(fontsize=8); fig.suptitle("Figure 19.7 — Problem P19.8: 12 paired differences, 5 000 simulated experiments per bar"); save("fig19_tests.png")
# ============================================================ Fig 19.8 success heatmap
fig, ax = plt.subplots(figsize=(7.4, 3.8)); H = np.array([[100 * SU[[k for k, r in enumerate(inst) if r["n"] == n], j].mean() for n in ns] for j in range(5)]); im = ax.imshow(H, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto"); ax.set_xticks(range(len(ns))); ax.set_xticklabels(ns); ax.set_yticks(range(5)); ax.set_yticklabels(METH, fontsize=8); ax.set_xlabel("number of cities")
for j in range(5):
    for i in range(len(ns)): ax.text(i, j, f"{H[j,i]:.0f}", ha="center", va="center", fontsize=9)
plt.colorbar(im, label="% of runs reaching the exact optimum"); ax.set_title("Figure 19.8 — success rate of each method (4 instances × 20 seeds per cell)", fontsize=10); save("fig19_success.png")
# ============================================================ cards
d8 = np.array([3.1, -0.4, 2.2, 5.0, -1.5, 0.9, 2.8, 4.1]); rk = stats.rankdata(np.abs(d8)); wm = rk[d8 < 0].sum(); wp = rk[d8 > 0].sum(); pw8 = float(stats.wilcoxon(d8).pvalue)
c1 = [("given", r"8 paired differences  $d_i$ = (method A) − (method B) in tour length:  $3.1,\,-0.4,\,2.2,\,5.0,\,-1.5,\,0.9,\,2.8,\,4.1$"), ("step", "Step 1 — rank the absolute values (smallest = 1)"), ("eq", r"$|d|$ sorted: 0.4(1)  0.9(2)  1.5(3)  2.2(4)  2.8(5)  3.1(6)  4.1(7)  5.0(8)"),
      ("step", "Step 2 — add the ranks of the negative and of the positive differences"), ("eq", rf"$W^-=1+3={wm:.0f}$,   $W^+=2+4+5+6+7+8={wp:.0f}$   (check: $36$ total)"), ("step", "Step 3 — compare the smaller sum with the exact distribution"),
      ("eq", rf"only 7 of the $2^8=256$ sign patterns give $W\leq4$  $\Rightarrow$  two-sided $p=2\times7/256={7/128:.4f}$"), ("ok", rf"scipy.stats.wilcoxon gives $p={pw8:.4f}$  $\checkmark$"), ("box", rf"$W=4$,  $p={pw8:.3f}>0.05$: not significant (borderline)")]
assert abs(pw8 - 7 / 128) < 1e-9
card("fig19_card_wilcoxon.png", "Ex 19.4 — Wilcoxon signed-rank, by hand", c1, OUT)
pv = np.array([0.001, 0.011, 0.014, 0.030, 0.045]); hb, bo, bh = holm(pv), bonferroni(pv), benjamini_hochberg(pv)
c2 = [("given", r"$m=5$ tests with sorted raw p-values  $0.001,\ 0.011,\ 0.014,\ 0.030,\ 0.045$,   $\alpha=0.05$"), ("step", "Step 1 — Bonferroni: multiply every p by m = 5"), ("eq", "adjusted:  " + ", ".join(f"{v:.3f}" for v in bo) + "   =>  only the first is below 0.05"),
      ("step", "Step 2 — Holm: multiply the k-th smallest by (m − k + 1), keep the running maximum"), ("eq", r"$5(0.001)=0.005,\ 4(0.011)=0.044,\ 3(0.014)=0.042\to0.044,\ 2(0.030)=0.060,\ 0.045\to0.060$"), ("eq", "Holm adjusted:  " + ", ".join(f"{v:.3f}" for v in hb) + "   =>  three below 0.05"),
      ("step", "Step 3 — Benjamini–Hochberg (controls the false-discovery rate)"), ("eq", "adjusted:  " + ", ".join(f"{v:.4f}" for v in bh) + "   =>  all five below 0.05"), ("box", "reject:  Bonferroni 1,  Holm 3,  Benjamini–Hochberg 5  (of the 5 hypotheses)")]
card("fig19_card_holm.png", "Ex 19.3 — Multiple-comparison corrections, by hand", c2, OUT)
# ============================================================ tables & values
R['VERIFIED'] = subprocess.run([sys.executable, os.path.join(W, "code", "ch19_examples.py")], capture_output=True, text=True, cwd=os.path.join(W, "code")).stdout.strip()
R['HOLM_TAB'] = tab(["Hypothesis (sorted)", "raw p", "Bonferroni", "Holm", "Benjamini–Hochberg"], [(f"H{i+1}", f"{pv[i]:.3f}", f"{bo[i]:.3f}", f"{hb[i]:.3f}", f"{bh[i]:.4f}") for i in range(5)])
R['SEEDS_TAB'] = tab(["difference to detect (tour-length units)", "as % of the optimum (≈ 508.5)", "runs needed per method"], [(d_, f"{100*d_/508.52:.2f} %", f"{n_:.0f}") for d_, n_ in seeds["rows"]]); R['SEEDS_SD'] = f(seeds["sd"], 2); R['SEEDS_D30'] = f(2.8016 * seeds["sd"] * math.sqrt(2 / 30), 2)
# Example 19.3 on Ch16 data (C40, independent runs)
sa_ = np.array(S16["C40"]["simulated annealing"]["len"]); others = ["multistart 2-opt", "tabu search", "VNS", "genetic algorithm"]; mw = np.array([stats.mannwhitneyu(sa_, S16["C40"][m]["len"], alternative="two-sided").pvalue for m in others]); tt = np.array([stats.ttest_ind(sa_, S16["C40"][m]["len"], equal_var=False).pvalue for m in others])
rows = [(f"SA vs {m}", f"{mw[i]:.1e}", f"{tt[i]:.1e}", f"{vargha_delaney_a12(sa_, S16['C40'][m]['len']):.3f}", f"{cliffs_delta(sa_, S16['C40'][m]['len']):+.3f}", f"{holm(mw)[i]:.1e}") for i, m in enumerate(others)]
R['EX193_TAB'] = tab(["Comparison (40 cities, 30 runs each)", "Mann–Whitney p", "Welch t p", "Vargha–Delaney $`A_{12}`$", "Cliff's $`\\delta`$", "Holm-adjusted p"], rows)
vns_ = np.array(S16["C40"]["VNS"]["len"]); dmed = np.median(sa_) - np.median(vns_); ci = bootstrap_ci(sa_ - 0, np.median, 5000, rng=np.random.default_rng(1)); rng_ = np.random.default_rng(2); bs = np.array([np.median(rng_.choice(sa_, 30)) - np.median(rng_.choice(vns_, 30)) for _ in range(5000)])
R['EX193_DMED'] = f(dmed, 2); R['EX193_CI'] = f"[{np.quantile(bs, .025):.2f}, {np.quantile(bs, .975):.2f}]"
# Example 19.4: paired across 12 instances (Ch16 profile data)
names = list(next(iter(P16.values())).keys()); M = np.array([[np.mean(P16[k][m]) for m in names] for k in sorted(P16, key=int)]); fr = stats.friedmanchisquare(*[M[:, j] for j in range(5)]); sai = names.index("simulated annealing")
w_ = np.array([stats.wilcoxon(M[:, sai], M[:, names.index(m)]).pvalue for m in others]); t_ = np.array([stats.ttest_rel(M[:, sai], M[:, names.index(m)]).pvalue for m in others]); rows = [(f"SA vs {m}", f"{t_[i]:.4f}", f"{w_[i]:.4f}", f"{holm(w_)[i]:.4f}") for i, m in enumerate(others)]
R['EX194_TAB'] = tab(["Paired comparison over 12 instances", "paired t p", "Wilcoxon p", "Holm-adjusted Wilcoxon p"], rows); R['EX194_FRI'] = f"χ² = {fr.statistic:.2f}, p = {fr.pvalue:.1e}"
ranks = stats.rankdata(M, axis=1); R['EX194_RANKS'] = tab(["Method", "mean rank over 12 instances (1 = shortest tours)"], [(m, f(ranks[:, j].mean(), 2)) for j, m in enumerate(names)]); R['W8'] = f"{wm:.0f}"; R['W8P'] = f"{pw8:.4f}"
# Example 19.5 shifted geometric mean
tm = np.array([r["t_milp"] for r in inst]); tm40 = np.array([sc[n]["milp"]["time"] for n in (20, 25, 30, 35, 40)]); alltm = np.concatenate([tm, tm40])
R['SGM_TAB'] = tab(["Summary of the 25 MILP solution times (s)", "value"], [("arithmetic mean", f(alltm.mean(), 2)), ("geometric mean (no shift)", f(float(np.exp(np.log(alltm).mean())), 3)), ("shifted geometric mean, shift 1 s", f(shifted_geomean(alltm, 1.0), 2)), ("shifted geometric mean, shift 10 s", f(shifted_geomean(alltm, 10.0), 2)), ("median", f(float(np.median(alltm)), 2)), ("maximum", f(float(alltm.max()), 1))])
thk = np.array([r["t_hk"] for r in inst]); rr_ = np.vstack([thk, tm]).T; rr_ = rr_ / rr_.min(1, keepdims=True); R['HK_WINS'] = str(int((rr_[:, 0] <= 1 + 1e-12).sum())); R['MILP_WINS'] = str(int((rr_[:, 1] <= 1 + 1e-12).sum()))
# Example 19.6
R['MASTER_RANGE'] = f"{min(mg):.2f} % to {max(mg):.2f} %"; R['MASTER_SD'] = f(np.std(mg, ddof=1), 2); R['MASTER_MEAN'] = f(np.mean(mg), 2); R['MASTER_BELOW'] = str(sum(1 for v in mg if v < 2.53))
tol_rows = [(r_["mip_rel_gap"], r_["time_limit"], "optimal" if r_["status"] == 0 else ("time limit, incumbent" if r_["length"] else "time limit, no tour"), "—" if r_["length"] is None else f(r_["length"], 2), "—" if r_["length"] is None else f"{100*(r_['length']-486.2692)/486.2692:.2f} %", "—" if r_["gap"] is None else f"{100*r_['gap']:.1f} %", f(r_["time"], 1)) for r_ in repro["milp_tol"]]
R['TOL_TAB'] = tab(["`mip_rel_gap`", "time limit (s)", "solver status", "tour length", "above true optimum", "reported gap", "time (s)"], tol_rows)
R['MANIFEST'] = json.dumps(repro["manifest"], indent=2); R['HASH_TAB'] = tab(["Instance (n, k)", "SHA-256 of coordinates (first 16 hex)", "optimum"], [(f"({r['n']}, {r['k']})", f"`{r['hash']}`", f(r["opt"], 3)) for r in inst[:4]])
# Example 19.7 capstone
rows = []
for n in ns:
    ii = [k for k, r in enumerate(inst) if r["n"] == n]; rows.append((n, f(np.mean([inst[k]["t_hk"] for k in ii]), 3), f(np.mean([inst[k]["t_milp"] for k in ii]), 2), *[f"{max(G[ii, j].mean(), 0):.2f} % / {100*SU[ii, j].mean():.0f} %" for j in range(5)]))
R['CAP_TAB'] = tab(["cities", "Held–Karp (s)", "MILP (s)"] + [f"{m}: gap / optimum found" for m in METH], rows)
R['CAP_ALL'] = tab(["Method", "mean gap over 20 instances", "median gap", "runs reaching the optimum (1 600 per... see text)", "mean time per run (s)"], [(m, f"{max(G[:, j].mean(), 0):.2f} %", f"{max(np.median(G[:, j]), 0):.2f} %", f"{100*SU[:, j].mean():.1f} %", f(TM[:, j].mean(), 3)) for j, m in enumerate(METH)])
R['CAP_ALL'] = R['CAP_ALL'].replace("runs reaching the optimum (1 600 per... see text)", "runs reaching the optimum (400 per method)")
R['FRI_CAP'] = f"χ² = {stats.friedmanchisquare(*[G[:, j] for j in range(5)]).statistic:.1f}, p = {stats.friedmanchisquare(*[G[:, j] for j in range(5)]).pvalue:.1e}"
R['PAIR_TAB'] = tab(["Pair", "Wilcoxon p (raw)", "Holm", "Benjamini–Hochberg", "mean difference in gap (points)"], [(f"{METH[i]} vs {METH[j]}", f"{pw[k]:.1e}", f"{ph[k]:.1e}", f"{pbh[k]:.1e}", f"{round(float((G[:, i] - G[:, j]).mean()), 2) + 0.0:+.2f}") for k, (i, j) in enumerate(pairs)])
rows = [(n, f(sc[n]["milp"]["length"], 2), f(sc[n]["milp"]["time"], 1), *[f"{100*(np.mean(sc[n]['methods'][m]['len']) - sc[n]['milp']['length'])/sc[n]['milp']['length']:.2f} % / {100*np.mean(np.array(sc[n]['methods'][m]['len']) <= sc[n]['milp']['length'] + 1e-6):.0f} %" for m in METH[:4]]) for n in (20, 25, 30, 35, 40)]
R['SCALE_TAB'] = tab(["cities", "optimum (MILP)", "MILP time (s)"] + [f"{m}: gap / optimum found" for m in METH[:4]], rows)
# C40 verification
R['C40_OPT'] = "508.52"
# hand problems
d6 = np.array([1.2, -0.5, 2.0, 0.8, 3.1, 1.7]); R['P192_P'] = f(float(stats.wilcoxon(d6).pvalue), 4); R['P192_RANKS'] = ", ".join(f"{v:.0f}" for v in stats.rankdata(np.abs(d6)))
t3 = np.array([2., 30., 600.]); R['P193_AM'] = f(t3.mean(), 1); R['P193_GM'] = f(float(np.exp(np.log(t3).mean())), 1); R['P193_SGM'] = f(shifted_geomean(t3, 10), 1); R['P193_LN'] = ", ".join(f"{math.log(v+10):.4f}" for v in t3); R['P193_MLN'] = f(float(np.mean(np.log(t3 + 10))), 4)
p4 = np.array([0.003, 0.012, 0.020, 0.040]); R['P194_HOLM'] = ", ".join(f"{v:.3f}" for v in holm(p4)); R['P194_BON'] = ", ".join(f"{v:.3f}" for v in bonferroni(p4)); R['P194_BH'] = ", ".join(f"{v:.4f}" for v in benjamini_hochberg(p4))
R['P195_72'] = f(n_per_group(seeds["sd"], 3), 0); R['P195_Z'] = f(stats.norm.ppf(.975) + stats.norm.ppf(.8), 4); R['P195_D30'] = f((stats.norm.ppf(.975) + stats.norm.ppf(.8)) * seeds["sd"] * math.sqrt(2 / 30), 2)
C6 = np.array([[10, 12, 30], [20, 18, 20], [5, 5, 10], [8, 16, 8.]]); r6 = C6 / C6.min(1, keepdims=True); R['P196_RATIOS'] = tab(["problem", "solver 1", "solver 2", "solver 3"], [(f"P{i+1}", *[f(v, 2) for v in r6[i]]) for i in range(4)]); R['P196_RHO'] = tab(["τ", "ρ₁(τ)", "ρ₂(τ)", "ρ₃(τ)"], [(t_, *[f(float(np.mean(r6[:, s] <= t_ + 1e-12)), 2) for s in range(3)]) for t_ in (1.0, 1.5, 2.0, 3.0)])
# P19.9 mini-paper numbers: success rates of the five methods with Wilson intervals
rows = []
for j, m in enumerate(METH):
    k = int(round(SU[:, j].sum() * 20)); lo, hi = wilson_ci(k, 400); rows.append((m, f"{k}/400", f"{100*k/400:.1f} %", f"[{100*lo:.1f}, {100*hi:.1f}] %", f"{max(G[:, j].mean(), 0):.3f} %"))
R['MP_TAB'] = tab(["Method", "runs reaching the optimum", "success rate", "95 % Wilson interval", "mean gap"], rows)
fr4 = stats.friedmanchisquare(*[G[:, j] for j in (0, 1, 2, 3)]); R['MP_FRI4'] = f"χ² = {fr4.statistic:.2f}, p = {fr4.pvalue:.2f}"; R['MP_FRI5'] = R['FRI_CAP']
R['MP_HOLM_GA'] = ", ".join(f"{ph[k]:.4f}" for k, (i, j) in enumerate(pairs) if 4 in (i, j)); R['MP_HOLM_OTHER'] = f"{min(ph[k] for k, (i, j) in enumerate(pairs) if 4 not in (i, j)):.2f}"
R['TESTS_TAB'] = tab(["Distribution of the paired differences", "t-test: size / power", "Wilcoxon: size / power"], [(k, f"{100*v['0.0']['t']:.1f} % / {100*v['0.5']['t']:.1f} %", f"{100*v['0.0']['wilcoxon']:.1f} % / {100*v['0.5']['wilcoxon']:.1f} %") for k, v in tests.items()])
for k_, (t_, l_) in RECORD.items(): R['STEPS_' + k_[:-4]] = steps_md(t_, l_)
tpl = open(os.path.join(HERE, "ch19_template.md")).read()
for k, v_ in R.items(): tpl = tpl.replace("{{" + k + "}}", str(v_))
print("unfilled:", re.findall(r"\{\{(\w+)\}\}", tpl)); open(os.path.join(W, "Ch19-Computational-Experiments.md"), "w").write(tpl)
