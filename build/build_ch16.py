import sys, re, os, json, math, subprocess, itertools; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu
from meta_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE
from handwritten_cards import card, RECORD
from numerical_steps import steps_md
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "images"); W = os.path.join(HERE, ".."); RES = os.path.join(W, "code", "ch16_results")
def save(n): plt.savefig(os.path.join(OUT, n), bbox_inches="tight", facecolor="white"); plt.close()
load = lambda n: json.load(open(os.path.join(RES, n + ".json")))
R = {}; f = lambda x, d=2: f"{x:.{d}f}"
def tab(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|"*len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
COL = {"multistart 2-opt": GREY, "simulated annealing": RED, "tabu search": PURPLE, "VNS": ORANGE, "genetic algorithm": GREEN}
# =============================================================== data
P6 = [(10, 0), (6, 3), (1, 18), (20, 1), (8, 18), (7, 3)]; D6 = euclid(P6, rnd=True); nn6 = nearest_neighbour(D6); opt6 = [0, 5, 1, 2, 4, 3]
S = load("study"); ex15 = held_karp(euclid(random_instance(15, 1)))[0]; D40 = euclid(random_instance(40, 2)); lb40 = one_tree_bound(D40)
allC = [min(v["len"]) for v in S["C40"].values()]
for fn in ("sens_sa", "sens_ga_pm", "sens_ga_pop"):
    for grp in load(fn).values():
        for runs in grp.values(): allC.append(min(runs))
for m_, d_ in load("budget").items():
    for runs in d_.values(): allC.append(min(runs["len"]))
bk40 = min(allC); methods = list(S["C40"].keys())
# =============================================================== Fig 16.1 landscape
g = lambda x: 0.05*(x - 6)**2 + 2*np.sin(2*x); xs = np.linspace(0, 12, 1200); gm = xs[np.argmin(g(xs))]
x = 1.0
while True:                                                               # hill climbing with step 0.05
    nb = [x - .05, x + .05]; nb = [v for v in nb if 0 <= v <= 12]; b_ = min(nb, key=g)
    if g(b_) < g(x) - 1e-12: x = b_
    else: break
hc = x; rng = np.random.default_rng(3); x = 1.0; best = x; path = [x]
for k in range(20000):
    T = 2.0*(0.01/2.0)**(k/19999); y = min(12, max(0, x + rng.normal(0, .5)))
    if g(y) <= g(x) or rng.random() < math.exp(-(g(y) - g(x))/T): x = y
    path.append(x); best = x if g(x) < g(best) else best
assert abs(best - gm) < .2, (best, gm)
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]}); ax[0].plot(xs, g(xs), color=GREY, lw=2)
ax[0].scatter([1], [g(1)], color=BLUE, s=70, zorder=5); ax[0].annotate("start", (1, g(1)), (1.3, g(1) + .3), color=BLUE); ax[0].scatter([hc], [g(hc)], color=ORANGE, s=110, marker="s", zorder=5, label=f"hill climbing stops (x={hc:.2f}, f={g(hc):.2f})")
ax[0].scatter([best], [g(best)], color=RED, s=140, marker="*", zorder=6, label=f"annealing best (x={best:.2f}, f={g(best):.2f})"); ax[0].set_xlabel("x"); ax[0].set_ylabel("f(x)"); ax[0].legend(fontsize=8, loc="upper center"); ax[0].set_title("A bumpy objective: local descent gets stuck")
ax[1].plot(g(np.array(path)), color=RED, lw=.4, label="current"); ax[1].plot(np.minimum.accumulate(g(np.array(path))), color="k", lw=1.2, label="best so far"); ax[1].axhline(g(gm), color=GREEN, ls="--", label=f"global minimum {g(gm):.2f}"); ax[1].axhline(g(hc), color=ORANGE, ls=":", label="local minimum"); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("f(current)"); ax[1].legend(fontsize=8); ax[1].set_title("Annealing accepts uphill moves early, then freezes")
fig.suptitle("Figure 16.1 — why local search needs help"); save("fig16_landscape.png")
# =============================================================== Fig 16.2 2-opt move
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4)); Pp = np.array(P6, float)
for a_, t_, ttl, rem, add in ((ax[0], nn6, f"nearest-neighbour tour, length {tour_len(D6, nn6):.0f}", [(1, 3), (2, 0)], []), (ax[1], opt6, f"after the 2-opt move, length {tour_len(D6, opt6):.0f}", [], [(1, 2), (3, 0)])):
    for u, v in zip(t_, t_[1:] + t_[:1]): a_.plot(*zip(Pp[u], Pp[v]), color=GREY, lw=2)
    for u, v in rem: a_.plot(*zip(Pp[u], Pp[v]), color=RED, lw=3.5)
    for u, v in add: a_.plot(*zip(Pp[u], Pp[v]), color=GREEN, lw=3.5)
    for i_, (px, py) in enumerate(Pp): a_.scatter([px], [py], color=BLUE, s=90, zorder=4); a_.annotate(str(i_ + 1), (px, py), (px + .6, py + .8), fontsize=11, fontweight="bold")
    a_.set_title(ttl); a_.set_aspect("equal"); a_.set_xlim(-1, 23); a_.set_ylim(-3, 21)
ax[0].text(11, 8.5, "remove 2–4 (14) and 3–1 (20)", color=RED, fontsize=9, ha="center"); ax[1].text(11, 8.5, "add 2–3 (16) and 4–1 (10)", color=GREEN, fontsize=9, ha="center")
fig.suptitle("Figure 16.2 — a 2-opt move: delete two edges, reconnect the other way (Δ = 26 − 34 = −8)"); save("fig16_2opt.png")
# =============================================================== Fig 16.3 cooling
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); k = np.arange(1000)
for kind, col in (("geometric", RED), ("linear", BLUE), ("log", ORANGE)): ax[0].plot(k, [temperature(i, 1000, 0.1, 0.02, kind) for i in k], color=col, label=kind)
ax[0].set_xlabel("iteration k"); ax[0].set_ylabel("temperature (× mean distance)"); ax[0].legend(); ax[0].set_title("Three cooling schedules, $T_0=0.1$, $T_f=0.02$")
dl = np.linspace(0, 15, 200)
for T_, col in ((5, RED), (2, ORANGE), (.5, BLUE)): ax[1].plot(dl, np.exp(-dl/T_), color=col, label=f"T = {T_}")
ax[1].set_xlabel("uphill step Δ"); ax[1].set_ylabel("acceptance probability $e^{-\\Delta/T}$"); ax[1].legend(); ax[1].set_title("The Metropolis rule")
fig.suptitle("Figure 16.3 — cooling and acceptance"); save("fig16_cooling.png")
# =============================================================== Fig 16.4 convergence on C40
grid = np.unique(np.geomspace(200, 20000, 120).astype(int)); fig, ax = plt.subplots(figsize=(7.4, 4.6))
for m_ in methods:
    curves = []
    for tr in S["C40"][m_]["trace"]:
        e = np.array([a for a, _ in tr]); b = np.array([bb for _, bb in tr]); curves.append([b[np.searchsorted(e, g_, side="right") - 1] if g_ >= e[0] else np.nan for g_ in grid])
    med = np.nanmedian(np.array(curves), 0); ax.plot(grid, med, color=COL[m_], lw=2, label=m_)
ax.axhline(lb40, color=BLUE, ls=":", label=f"lower bound {lb40:.1f}"); ax.axhline(bk40, color="k", ls="--", lw=.8, label=f"best known {bk40:.1f}"); ax.set_xscale("log"); ax.set_ylim(480, 800); ax.set_xlabel("evaluations"); ax.set_ylabel("median best tour length (30 runs)"); ax.legend(fontsize=8); ax.set_title("Figure 16.4 — convergence, 40-city instance", fontsize=11); save("fig16_converge.png")
# =============================================================== Fig 16.5 tours
P40 = random_instance(40, 2); nn40 = nearest_neighbour(D40); sat = S["C40"]["simulated annealing"]["tour"]
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a_, t_, ttl in ((ax[0], nn40, f"nearest neighbour: {tour_len(D40, nn40):.1f}"), (ax[1], sat, f"best simulated-annealing run: {tour_len(D40, sat):.1f}")):
    q = P40[t_ + t_[:1]]; a_.plot(q[:, 0], q[:, 1], color=BLUE, lw=1.6); a_.scatter(P40[:, 0], P40[:, 1], color=RED, s=22, zorder=3); a_.set_title(ttl); a_.set_aspect("equal"); a_.set_xticks([]); a_.set_yticks([])
fig.suptitle(f"Figure 16.5 — 40 random cities (lower bound {lb40:.1f}, best known {bk40:.1f})"); save("fig16_tours.png")
# =============================================================== Fig 16.6 boxplot
fig, ax = plt.subplots(figsize=(8, 4.4)); data = [[gap(L, bk40) for L in S["C40"][m_]["len"]] for m_ in methods]
bp = ax.boxplot(data, patch_artist=True, showfliers=True)
for patch, m_ in zip(bp["boxes"], methods): patch.set_facecolor(COL[m_]); patch.set_alpha(.5)
ax.set_xticklabels([m_.replace(" ", "\n") for m_ in methods], fontsize=8); ax.set_ylabel("gap to best known (%)"); ax.set_yscale("symlog", linthresh=5); ax.set_title("Figure 16.6 — 30 runs per method, 20 000 evaluations, 40 cities", fontsize=11); save("fig16_box.png")
# =============================================================== Fig 16.7 sensitivity
SA_ = load("sens_sa"); GP_ = load("sens_ga_pm"); GO_ = load("sens_ga_pop"); fig, ax = plt.subplots(2, 2, figsize=(10.5, 7))
def band(a, d, ttl, xl, col):
    ks = sorted(d, key=float); mu = [np.mean([gap(v, bk40) for v in d[k_]]) for k_ in ks]; sd = [np.std([gap(v, bk40) for v in d[k_]], ddof=1) for k_ in ks]; xv = [float(k_) for k_ in ks]
    a.errorbar(xv, mu, yerr=sd, color=col, marker="o", capsize=3); a.set_xscale("log"); a.set_title(ttl, fontsize=10); a.set_xlabel(xl); a.set_ylabel("mean gap ± sd (%)")
band(ax[0, 0], SA_["sa_T0"], "SA: initial temperature", "$T_0$ (× mean distance)", RED); band(ax[0, 1], SA_["sa_Tf"], "SA: final temperature ($T_0=0.1$)", "$T_f$ (× mean distance)", RED)
band(ax[1, 0], GP_["ga_pm"], "GA: mutation probability", "$p_m$", GREEN); band(ax[1, 1], GO_["ga_pop"], "GA: population size (same budget)", "population", GREEN)
fig.suptitle("Figure 16.7 — parameter sensitivity, 40 cities, 30 runs per setting"); fig.tight_layout(); save("fig16_sens.png")
# =============================================================== Fig 16.8 budget
B = load("budget"); fig, ax = plt.subplots(figsize=(7.2, 4.4))
for m_ in B: ks = sorted(B[m_], key=int); ax.plot([int(k_) for k_ in ks], [np.mean(B[m_][k_]["len"]) for k_ in ks], marker="o", color=COL[m_], label=m_)
ax.axhline(bk40, color="k", ls="--", lw=.8, label="best known"); ax.set_xscale("log"); ax.set_xlabel("evaluation budget"); ax.set_ylabel("mean tour length (30 runs)"); ax.legend(fontsize=8); ax.set_title("Figure 16.8 — what more computing buys", fontsize=11); save("fig16_budget.png")
# =============================================================== Fig 16.9 performance profile
Pf = load("profile"); names = list(next(iter(Pf.values())).keys()); M = np.array([[np.mean(Pf[k_][m_]) for m_ in names] for k_ in sorted(Pf, key=int)]); Rr = M / M.min(1, keepdims=True)
taus = np.linspace(1, 1.15, 301); rho = profile(Rr, taus); fig, ax = plt.subplots(figsize=(7.2, 4.4))
for s_, m_ in enumerate(names): ax.step(taus, rho[s_], where="post", color=COL[m_], lw=2, label=m_)
ax.set_xlabel("τ  (allowed ratio to the best method on the instance)"); ax.set_ylabel("fraction of instances solved within τ"); ax.set_ylim(0, 1.03); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Figure 16.9 — Dolan–Moré performance profile, 12 instances × 10 runs", fontsize=11); save("fig16_profile.png")
# =============================================================== cards
cur = opt6[:]; i_, j_ = 0, 4; dl_ = delta2(D6, cur, i_, j_); new = cur[:]; apply2(new, i_, j_); pr = math.exp(-dl_/5)
assert dl_ == 6 and tour_len(D6, new) == 65
c1 = [("given", r"Given: current tour 1-6-2-3-5-4 (length 59),  temperature $T=5$"),
      ("step", "Step 1 — propose a random 2-opt move"), ("eq", r"remove edges 1–6 (4) and 5–4 (21),  add 1–5 (18) and 6–4 (13)"),
      ("step", "Step 2 — change in length"), ("eq", r"$\Delta=(18+13)-(4+21)=+6$   (uphill: new tour 1-5-3-2-6-4 has length 65)"),
      ("step", "Step 3 — acceptance probability"), ("eq", r"$p=e^{-\Delta/T}=e^{-6/5}=" + f"{pr:.3f}" + r"$"),
      ("step", "Step 4 — draw a random number"), ("eq", r"$u=0.25<p=" + f"{pr:.3f}" + r"$  $\Rightarrow$ ACCEPT the worse tour  (if $u=0.60$: reject)"),
      ("ok", r"cooling: $T\leftarrow0.9\,T=4.5$;  best-so-far stays 59  $\checkmark$"),
      ("box", r"new current tour 1-5-3-2-6-4, length 65 (best stays 59)")]
card("fig16_card_sa.png", "Ex 16.2 — One annealing step, by hand", c1, OUT)
ch = order_crossover([1, 2, 3, 4, 5, 6, 7, 8], [3, 7, 5, 1, 6, 8, 2, 4], 2, 4); assert ch == [1, 6, 3, 4, 5, 8, 2, 7]
c2 = [("given", r"Parents  $p_1=(1\,2\,3\,4\,5\,6\,7\,8)$,   $p_2=(3\,7\,5\,1\,6\,8\,2\,4)$,  cut positions 3 to 5"),
      ("step", "Step 1 — copy the segment of $p_1$"), ("eq", r"child $=(\_\ \_\ 3\ 4\ 5\ \_\ \_\ \_)$"),
      ("step", "Step 2 — list $p_2$ starting after the segment"), ("eq", r"$8\ 2\ 4\ 3\ 7\ 5\ 1\ 6$"),
      ("step", "Step 3 — delete cities already in the child"), ("eq", r"$8\ 2\ 7\ 1\ 6$"),
      ("step", "Step 4 — fill from position 6 onwards, wrapping round"), ("eq", r"positions 6, 7, 8, 1, 2  get  $8,\,2,\,7,\,1,\,6$"),
      ("ok", r"every city appears exactly once  $\checkmark$"),
      ("box", r"child $=(1\ 6\ 3\ 4\ 5\ 8\ 2\ 7)$")]
card("fig16_card_ox.png", "Ex 16.4 — Order crossover, by hand", c2, OUT)
# =============================================================== values / tables
R['VERIFIED'] = subprocess.run([sys.executable, os.path.join(W, "code", "ch16_examples.py")], capture_output=True, text=True, cwd=os.path.join(W, "code")).stdout.strip()
R['LB40'] = f(lb40, 1); R['BK40'] = f(bk40, 1); R['EX15'] = f(ex15, 2); R['GAPLB'] = f(gap(bk40, lb40), 1)
cool = [(T_, f(math.exp(-3/T_), 3), f(math.exp(-10/T_), 4)) for T_ in (5, 2, .5)]; R['EX162_ACC'] = tab(["Temperature $`T`$", "$`p`$ for $`\\Delta=+3`$", "$`p`$ for $`\\Delta=+10`$"], cool)
rows = []
for inst, ref in (("B15", ex15), ("C40", bk40)):
    for m_ in methods:
        L = np.array(S[inst][m_]["len"]); rows.append((inst, m_, f(gap(L.mean(), ref)) + " %", f(gap(np.median(L), ref)) + " %", f(gap(L.min(), ref)) + " %", f(gap(L.max(), ref)) + " %", f(L.std(ddof=1), 1), f"{int(np.sum(L <= ref + 1e-6))}/30", f(np.mean(S[inst][m_]["time"]), 3)))
R['EX166_TAB'] = tab(["Instance", "Method", "mean gap", "median gap", "best", "worst", "sd of length", "optimum / best-known hit", "time per run (s)"], rows)
sa_ = np.array(S["C40"]["simulated annealing"]["len"]); R['EX166_MW'] = tab(["Comparison on the 40-city instance (30 runs each)", "Mann–Whitney p"], [(f"SA vs {m_}", f"{mannwhitneyu(sa_, S['C40'][m_]['len'], alternative='two-sided').pvalue:.1e}") for m_ in methods if m_ != "simulated annealing"])
R['EX166_LB'] = f(gap(sa_.mean(), lb40), 1)
K = load("knap"); rows = []
for name, d in K.items(): rows.append((name, d["n"], d["W"], d["opt"], d["greedy"], f(np.mean(d["sa"]), 1), f"{int(np.sum(np.array(d['sa']) == d['opt']))}/30", f(np.mean(d["ga"]), 1), f"{int(np.sum(np.array(d['ga']) == d['opt']))}/30"))
R['EX165_TAB'] = tab(["Instance", "$`n`$", "capacity", "exact (DP)", "greedy", "SA mean", "SA optimal", "GA mean", "GA optimal"], rows)
rows = []
for m_ in B:
    for k_ in sorted(B[m_], key=int): rows.append((m_, k_, f(np.mean(B[m_][k_]["len"]), 1), f(gap(np.mean(B[m_][k_]["len"]), bk40)) + " %", f(np.mean(B[m_][k_]["time"]), 3)))
R['BUDGET_TAB'] = tab(["Method", "evaluations", "mean length", "mean gap to best known", "time per run (s)"], rows)
def sens_tab(d, name): return tab([name, "mean gap", "sd of gap"], [(k_, f(np.mean([gap(v, bk40) for v in d[k_]])) + " %", f(np.std([gap(v, bk40) for v in d[k_]], ddof=1))) for k_ in sorted(d, key=lambda z: float(z) if z[0].isdigit() else 0)])
R['SENS_T0'] = sens_tab(SA_["sa_T0"], "$`T_0`$"); R['SENS_TF'] = sens_tab(SA_["sa_Tf"], "$`T_f`$ ($`T_0=0.1`$)"); R['SENS_PM'] = sens_tab(GP_["ga_pm"], "$`p_m`$"); R['SENS_POP'] = sens_tab(GO_["ga_pop"], "population")
R['SENS_SCHED'] = tab(["Schedule", "mean gap", "sd of gap"], [(k_, f(np.mean([gap(v, bk40) for v in SA_["sa_sched"][k_]])) + " %", f(np.std([gap(v, bk40) for v in SA_["sa_sched"][k_]], ddof=1))) for k_ in ("geometric", "linear", "log")])
rows = [(f"{t:.2f}", *[f"{rho[s_][np.searchsorted(taus, t)]:.2f}" for s_ in range(5)]) for t in (1.0, 1.01, 1.02, 1.05, 1.10)]
R['PROFILE_TAB'] = tab(["τ"] + names, rows); R['PROFILE_WINS'] = ", ".join(f"{n_}: {int(w_)}" for n_, w_ in zip(names, (Rr <= 1 + 1e-12).sum(0)))
R['PROFILE_MEAN'] = ", ".join(f"{n_}: {v:.4f}" for n_, v in zip(names, Rr.mean(0))); sai = names.index("simulated annealing")
R['WILC_TAB'] = tab(["Paired comparison over 12 instances", "Wilcoxon signed-rank p"], [(f"SA vs {m_}", f"{wilcoxon(M[:, sai], M[:, names.index(m_)]).pvalue:.4f}") for m_ in names if m_ != "simulated annealing"])
# local-optima census numbers (same seeds as the examples script)
cens = {}
for name, Pn in (("B15", random_instance(15, 1)), ("C40", random_instance(40, 2))):
    Dn = euclid(Pn); rng_ = np.random.default_rng(16); Ls = np.array([tour_len(Dn, two_opt(Dn, random_tour(len(Dn), rng_))) for _ in range(300 if name == "C40" else 2000)]); ref = ex15 if name == "B15" else bk40
    cens[name] = (len(set(np.round(Ls, 6))), np.mean(Ls <= ref + 1e-6), gap(Ls.mean(), ref), gap(Ls.max(), ref))
R['CENS_B'] = f"{cens['B15'][0]} distinct local optima, {cens['B15'][1]*100:.1f} % of starts reach the optimum, mean gap {cens['B15'][2]:.2f} %, worst {cens['B15'][3]:.2f} %"
R['CENS_C'] = f"{cens['C40'][0]} distinct local optima among 300 starts, {cens['C40'][1]*100:.1f} % reach the best known, mean gap {cens['C40'][2]:.2f} %, worst {cens['C40'][3]:.2f} %"
# ---- practice problems
P5 = [(0, 0), (4, 0), (4, 3), (0, 3), (2, 5)]; D5 = euclid(P5, rnd=False); t5 = [0, 2, 1, 3, 4]; R['P161_LEN'] = f(tour_len(D5, t5), 2)
mv5 = sorted(((delta2(D5, t5, i, j), i, j) for (i, j) in moves(5)), key=lambda z: z[0]); bd5, bi, bj = mv5[0]; t5n = t5[:]; apply2(t5n, bi, bj)
R['P161_MOVES'] = tab(["move (i, j)", "edges removed", "edges added", "Δ"], [(f"({i},{j})", f"{t5[i]+1}–{t5[i+1]+1}, {t5[j]+1}–{t5[(j+1)%5]+1}", f"{t5[i]+1}–{t5[j]+1}, {t5[i+1]+1}–{t5[(j+1)%5]+1}", f(d, 2)) for d, i, j in mv5])
R['P161_BEST'] = f"{bi},{bj}"; R['P161_NEW'] = "-".join(str(c+1) for c in t5n); R['P161_NEWLEN'] = f(tour_len(D5, t5n), 2); R['P161_EX'] = f(brute_force(D5)[0], 2)
# P16.4 tabu by hand, full neighbourhood, six cities, tenure 2
t = nn6[:]; tabu_until = {}; rows = []; cur = tour_len(D6, t); mv6 = moves(6)
for it in range(1, 5):
    cand = []
    for (i, j) in mv6:
        d = delta2(D6, t, i, j); a, b, c, e = t[i], t[i+1], t[j], t[(j+1) % 6]; tb = tabu_until.get((min(a, c), max(a, c)), 0) >= it or tabu_until.get((min(b, e), max(b, e)), 0) >= it
        if tb and not (cur + d < 59 - 1e-9): continue
        cand.append((d, i, j, a, b, c, e))
    d, i, j, a, b, c, e = min(cand, key=lambda z: (z[0], z[1], z[2])); apply2(t, i, j); cur += d
    for u, v in ((a, b), (c, e)): tabu_until[(min(u, v), max(u, v))] = it + 2
    rows.append((it, f"({i},{j})", f"{a+1}–{b+1}, {c+1}–{e+1}", f"{d:+.0f}", "-".join(str(x+1) for x in t), f"{cur:.0f}"))
R['P164_TAB'] = tab(["iteration", "move", "edges removed (now tabu)", "Δ", "tour", "length"], rows)
kv, kw, kW = [60, 100, 120], [10, 20, 30], 50; R['P165_GREEDY'] = str(knap_greedy(kv, kw, kW)[0]); R['P165_OPT'] = str(knap_dp(kv, kw, kW)[0])
T0_ = -12/math.log(.8); Tf_ = -1/math.log(.01); R['P166_T0'] = f(T0_, 1); R['P166_TF'] = f(Tf_, 3); R['P166_ALPHA'] = f"{(Tf_/T0_)**(1/4999):.6f}"; R['P166_ALPHA_K'] = f(math.log(Tf_/T0_)/math.log(0.99), 0)
p1_, p2_ = [1, 2, 3, 4, 5, 6, 7], [4, 6, 2, 7, 1, 3, 5]; R['P163_CHILD'] = "(" + " ".join(map(str, order_crossover(p1_, p2_, 1, 3))) + ")"; R['P163_FILL'] = " ".join(map(str, [c for c in (p2_[4:] + p2_[:4]) if c not in p1_[1:4]]))
b20 = np.mean(B["simulated annealing"]["20000"]["len"]); b100 = np.mean(B["simulated annealing"]["100000"]["len"]); R['BUDGET_NOTE'] = f"{gap(b20, bk40):.2f} % to {gap(b100, bk40):.2f} %"
R['SA_C40_GAP'] = f(gap(np.mean(S["C40"]["simulated annealing"]["len"]), bk40)); R['P166_RATIO'] = f(T0_/Tf_, 0)
Kk = K["K3 (n=60, correlated)"]; rngk = np.random.default_rng(7); w3 = rngk.integers(5, 51, 60); v3 = (w3 + 10 + rngk.integers(-3, 4, 60)).astype(int); W3 = int(0.4*w3.sum())
R['SA_KNAP50K'] = f(np.mean([knap_sa(list(map(int, v3)), list(map(int, w3)), W3, np.random.default_rng(s), 50000, T0=0.3, Tf=0.01)[0] for s in range(6)]), 1)
D15_ = euclid(random_instance(15, 1)); aco15 = [aco(D15_, np.random.default_rng(s), ants=10, iters=100)[0] for s in range(10)]; aco6 = [aco(D6, np.random.default_rng(s), ants=10, iters=50)[0] for s in range(10)]
R['ACO_TXT'] = f"on S6 the optimum 59 was found in {sum(1 for v in aco6 if v <= 59 + 1e-9)}/10 runs; on B15 the best tour length was {min(aco15):.2f} (exact {ex15:.2f}), mean {np.mean(aco15):.2f}, optimum found in {sum(1 for v in aco15 if v <= ex15 + 1e-6)}/10 runs."
# fill template
# ---- Example 16.8: 1-tree with node penalties on the 4-city instance
import itertools
D4 = np.array([[0, 5, 20, 10], [5, 0, 16, 14], [20, 16, 0, 25], [10, 14, 25, 0.]])
def onetree_detail(D, pi):
    n = len(D); Wm = D + pi[:, None] + pi[None]; es = sorted((Wm[i, j], i, j) for i in range(1, n) for j in range(i + 1, n)); par = list(range(n)); tree = []
    def fnd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for w_, i, j in es:
        if fnd(i) != fnd(j): par[fnd(i)] = fnd(j); tree.append((i + 1, j + 1, w_))
    two = sorted((Wm[0, j], j) for j in range(1, n))[:2]; wt = sum(t[2] for t in tree) + sum(t[0] for t in two); return Wm, tree, two, wt, wt - 2 * pi.sum()
bestpi = (0, None)
for pi_ in itertools.product(range(-3, 4), repeat=4):
    b_ = onetree_detail(D4, np.array(pi_, float))[4]
    if b_ > bestpi[0] + 1e-9: bestpi = (b_, pi_)
pi_b = np.array(bestpi[1], float); Wm, tree, two, wt, bnd = onetree_detail(D4, pi_b); assert bnd <= 56 + 1e-9
R['OT_PI'] = "$`(" + ", ".join(f"{v:.0f}" for v in pi_b) + ")`$"; R['OT_TAB'] = tab(["", "1", "2", "3", "4"], [(f"**{i+1}**", *["–" if i == j else f"{Wm[i, j]:.0f}" for j in range(4)]) for i in range(4)])
R['OT_MST'] = ", ".join(f"{a}–{b} ({w:.0f})" for a, b, w in tree); R['OT_C1'] = ", ".join(f"1–{j+1} ({w:.0f})" for w, j in two); R['OT_W'] = f"{wt:.0f}"; R['OT_SUM'] = f"{2*pi_b.sum():.0f}"; R['OT_BOUND'] = f"{bnd:.0f}"
for k_, (t_, l_) in RECORD.items(): R['STEPS_' + k_[:-4]] = steps_md(t_, l_)
tpl = open(os.path.join(HERE, "ch16_template.md")).read()
for k_, v_ in R.items(): tpl = tpl.replace("{{" + k_ + "}}", str(v_))
print("unfilled:", re.findall(r"\{\{(\w+)\}\}", tpl)); open(os.path.join(W, "Ch16-Heuristics-Metaheuristics.md"), "w").write(tpl)
