import sys, re, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np, matplotlib, subprocess; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from mo_tools import *
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE, feasible_polygon
from handwritten_cards import card, RECORD
from numerical_steps import steps_md
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "images"); W = os.path.join(HERE, "..")
def save(n): plt.savefig(os.path.join(OUT, n), bbox_inches="tight", facecolor="white"); plt.close()
R = {}; f = lambda x, d=2: f"{x:.{d}f}"
def tab(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|"*len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
LIGHT = "#dbeafe"
# =============================================================== data: workshop LP
C = np.array([[3, 1], [1, 3.]]); A = np.array([[1, 1], [2, 1.]]); b = np.array([40, 60.])
V = lp_vertices(A, b); pt = payoff_table(C, A, b)
assert np.allclose(pt, [[90, 30], [40, 120]])
def front_f1(f2): return np.where(f2 <= 80, 90 - (f2 - 30)/5, 160 - f2)
# =============================================================== Fig 15.1 two spaces
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
poly = np.array([[0, 0], [30, 0], [20, 20], [0, 40]]); ax[0].add_patch(Polygon(poly, fc=LIGHT, ec=BLUE, lw=1.5))
ax[0].plot([30, 20, 0], [0, 20, 40], color=GREEN, lw=4, solid_capstyle="round", label="efficient set (two edges)")
for (x1, x2), lab in zip(poly, ["O (0,0)", "B (30,0)", "C (20,20)", "D (0,40)"]): ax[0].scatter([x1], [x2], color=BLUE, zorder=4); ax[0].annotate(lab, (x1, x2), (x1 + 1.2, x2 + (2 if lab[0] != "O" else -4)), fontsize=9)
ax[0].set_xlim(-3, 38); ax[0].set_ylim(-7, 46); ax[0].set_xlabel("$x_1$ tables"); ax[0].set_ylabel("$x_2$ stools"); ax[0].set_title("Decision space: $x_1+x_2\\leq40$, $2x_1+x_2\\leq60$"); ax[0].legend(loc="upper right", fontsize=8)
img = np.array([[0, 0], [90, 30], [80, 80], [40, 120]]); ax[1].add_patch(Polygon(img, fc=LIGHT, ec=BLUE, lw=1.5))
ax[1].plot([90, 80, 40], [30, 80, 120], color=GREEN, lw=4, solid_capstyle="round", label="Pareto front")
for (a_, b_), lab in zip(img, ["O' (0,0)", "B' (90,30)", "C' (80,80)", "D' (40,120)"]): ax[1].scatter([a_], [b_], color=BLUE, zorder=4); ax[1].annotate(lab, (a_, b_), (a_ + 3, b_ + (3 if lab[0] != "O" else -9)), fontsize=9)
ax[1].scatter([90], [120], marker="*", s=220, color=ORANGE, zorder=5, label="ideal (90, 120)"); ax[1].scatter([40], [30], marker="s", s=70, color=RED, zorder=5, label="nadir (40, 30)")
ax[1].plot([90, 90, 40, 40, 90], [120, 30, 30, 120, 120], color=GREY, ls=":", lw=1)
ax[1].set_xlim(-5, 105); ax[1].set_ylim(-42, 132); ax[1].set_xlabel("$f_1$ profit (Rs '000)"); ax[1].set_ylabel("$f_2$ employment (worker-days)"); ax[1].set_title("Objective space: image of the feasible set"); ax[1].legend(loc="lower center", fontsize=8, ncol=3)
fig.suptitle("Figure 15.1 — the same problem seen in decision space and in objective space"); save("fig15_spaces.png")
# =============================================================== Fig 15.2 dominance on 8 discrete points
P = [(1, 10), (2, 6), (4, 5), (5, 3), (8, 2), (3, 8), (6, 6), (9, 1)]; PA = np.array(P, float)
nd = pareto_filter(P); sup = supported_indices(P); missed = [i for i in nd if i not in sup]
assert [i+1 for i in nd] == [1, 2, 3, 4, 5, 8] and [i+1 for i in sup] == [1, 2, 4, 8] and [i+1 for i in missed] == [3, 5]
fig, ax = plt.subplots(figsize=(6.4, 5))
ax.add_patch(Polygon([[4, 5], [11, 5], [11, 12], [4, 12]], fc="#fee2e2", ec="none", alpha=.6, label="region dominated by $P_3$ (4,5)"))
for i, (u, v) in enumerate(P): ax.scatter([u], [v], s=70, color=GREEN if i in nd else GREY, zorder=4); ax.annotate(f"$P_{i+1}$", (u, v), (u + .2, v + .25), fontsize=10)
o = sorted(nd, key=lambda i: PA[i, 0]); ax.step(PA[o, 0], PA[o, 1], where="post", color=GREEN, lw=1.3, alpha=.7)
ax.set_xlim(0, 10.5); ax.set_ylim(0, 11.5); ax.set_xlabel("$f_1$ (minimise)"); ax.set_ylabel("$f_2$ (minimise)"); ax.legend(loc="upper right", fontsize=8)
ax.set_title("Figure 15.2 — dominance among 8 plans\ngreen = non-dominated, grey = dominated", fontsize=11); save("fig15_dominance.png")
# =============================================================== Fig 15.3 weighted sum
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax[0].fill(img[:, 0], img[:, 1], color=LIGHT); ax[0].plot([90, 80, 40], [30, 80, 120], color=GREEN, lw=3)
for w1, col, lab in ((.95, ORANGE, "$w=(0.95,0.05)$"), (.7, PURPLE, "$w=(0.7,0.3)$"), (.3, RED, "$w=(0.3,0.7)$")):
    x, fv = weighted_sum_lp(C, A, b, [w1, 1 - w1]); w = np.array([w1, 1 - w1]); k = w @ fv; xs = np.array([20, 105])
    ax[0].plot(xs, (k - w1*xs)/(1 - w1), color=col, ls="--", lw=1.3, label=lab); ax[0].scatter([fv[0]], [fv[1]], color=col, s=60, zorder=5)
ax[0].set_xlim(30, 100); ax[0].set_ylim(20, 130); ax[0].set_xlabel("$f_1$"); ax[0].set_ylabel("$f_2$"); ax[0].set_title("Sliding a line $w_1f_1+w_2f_2=k$ outward until it last touches"); ax[0].legend(loc="upper right", fontsize=8)
for lo, hi, col, lab in ((0, .5, RED, "D (0,40)"), (.5, 5/6, PURPLE, "C (20,20)"), (5/6, 1, ORANGE, "B (30,0)")): ax[1].barh([0], [hi - lo], left=lo, color=col, height=.5); ax[1].text((lo + hi)/2, 0, lab, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
ax[1].set_xlim(0, 1); ax[1].set_ylim(-.6, .6); ax[1].set_yticks([]); ax[1].set_xticks([0, .5, 5/6, 1]); ax[1].set_xticklabels(["0", "1/2", "5/6", "1"]); ax[1].set_xlabel("weight $w_1$ on profit  ($w_2=1-w_1$)"); ax[1].set_title("Which vertex wins for which weight")
fig.suptitle("Figure 15.3 — weighted-sum method on the workshop problem"); save("fig15_weighted.png")
# =============================================================== Fig 15.4 eps-constraint
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].add_patch(Polygon(poly, fc=LIGHT, ec=BLUE, lw=1.5)); xx = np.linspace(0, 40, 50)
for e, col in ((50, ORANGE), (60, PURPLE), (100, RED)): ax[0].plot(xx, (e - xx)/3, color=col, ls="--", lw=1.2, label=f"$f_2=x_1+3x_2={e}$")
for e, col in ((50, ORANGE), (60, PURPLE), (100, RED)): x, fv = eps_constraint_lp(C, A, b, 0, {1: e}); ax[0].scatter([x[0]], [x[1]], color=col, s=60, zorder=5); ax[0].annotate(f"({x[0]:.0f},{x[1]:.0f})", (x[0], x[1]), (x[0] + 1, x[1] + 1.5), fontsize=9)
ax[0].set_xlim(-2, 36); ax[0].set_ylim(-4, 46); ax[0].set_xlabel("$x_1$"); ax[0].set_ylabel("$x_2$"); ax[0].set_title("Decision space: maximise $f_1$ subject to $f_2\\geq\\varepsilon$"); ax[0].legend(fontsize=8, loc="upper right")
ax[1].fill(img[:, 0], img[:, 1], color=LIGHT); ax[1].plot([90, 80, 40], [30, 80, 120], color=GREEN, lw=3)
for e, col in ((50, ORANGE), (60, PURPLE), (100, RED)): ax[1].axhline(e, color=col, ls="--", lw=1); x, fv = eps_constraint_lp(C, A, b, 0, {1: e}); ax[1].scatter([fv[0]], [fv[1]], color=col, s=60, zorder=5); ax[1].annotate(f"({fv[0]:.0f},{fv[1]:.0f})", (fv[0], fv[1]), (fv[0] + 2, fv[1] - 8), fontsize=9)
ax[1].set_xlim(-5, 105); ax[1].set_ylim(-5, 130); ax[1].set_xlabel("$f_1$"); ax[1].set_ylabel("$f_2$"); ax[1].set_title("Objective space: a horizontal cut at height $\\varepsilon$")
fig.suptitle("Figure 15.4 — ε-constraint method: it reaches points inside the edges, not only vertices"); save("fig15_eps.png")
# =============================================================== Fig 15.5 non-convex
xg = np.linspace(0, 1, 100001)
def zdt(kind): return (xg, 1 - xg**2) if kind == 2 else (xg, 1 - np.sqrt(xg))
def ws_points(kind, N):
    f1, f2 = zdt(kind); pts = set()
    for w in np.linspace(0, 1, N): pts.add(int(np.argmin(w*f1 + (1 - w)*f2)))
    return sorted(pts)
def eps_points(kind, N):
    f1, f2 = zdt(kind); pts = set()
    for e in np.linspace(0, 1, N):
        idx = np.where(f1 <= e + 1e-12)[0]; pts.add(int(idx[np.argmin(f2[idx])]))
    return sorted(pts)
def hv(kind, idx):
    f1, f2 = zdt(kind); p = sorted((f1[i], f2[i]) for i in idx); p = [q for q in p]; nd_ = []; best = np.inf
    for u, v in p:
        if v < best: nd_.append((u, v)); best = v
    area = 0.
    for k, (u, v) in enumerate(nd_): nxt = nd_[k+1][0] if k + 1 < len(nd_) else 1.0; area += (nxt - u)*(1 - v)
    return area
EXP = {}
for kind, name, hv_true in ((1, "convex front (ZDT1-type: $f_2=1-\\sqrt{f_1}$)", 2/3), (2, "non-convex front (ZDT2-type: $f_2=1-f_1^2$)", 1/3)):
    for N in (11, 21, 51):
        wi, ei = ws_points(kind, N), eps_points(kind, N); EXP[(kind, N)] = (len(wi), len(ei), hv(kind, wi), hv(kind, ei), hv_true)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
f1_, f2_ = zdt(2); ax[0].plot(f1_, f2_, color=GREY, lw=1.5, label="true front (non-convex)")
wi = ws_points(2, 21); ei = eps_points(2, 21); ax[0].scatter(f1_[ei], f2_[ei], color=GREEN, s=28, label=f"ε-constraint, 21 runs → {len(ei)} points", zorder=3); ax[0].scatter(f1_[wi], f2_[wi], color=RED, s=110, marker="x", lw=2.5, label=f"weighted sum, 21 runs → {len(wi)} points", zorder=4)
ax[0].set_xlabel("$f_1$"); ax[0].set_ylabel("$f_2$"); ax[0].legend(fontsize=8, loc="lower left"); ax[0].set_title("A non-convex front: weights reach only the two ends")
Q = PA; ax[1].scatter(Q[:, 0], Q[:, 1], color=GREY, s=50); 
for i in nd: ax[1].scatter([Q[i, 0]], [Q[i, 1]], color=GREEN if i in sup else RED, s=90, zorder=4)
hull = sorted(sup, key=lambda i: Q[i, 0]); ax[1].plot(Q[hull, 0], Q[hull, 1], color=BLUE, ls="--", lw=1.2, label="lower convex hull")
for i in missed: ax[1].annotate(f"$P_{i+1}$ Pareto but never chosen\nby any weight", (Q[i, 0], Q[i, 1]), (Q[i, 0] + .4, Q[i, 1] + 1.6), fontsize=8, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
ax[1].set_xlabel("$f_1$"); ax[1].set_ylabel("$f_2$"); ax[1].set_title("Discrete case: unsupported Pareto points"); ax[1].legend(fontsize=8, loc="upper right")
fig.suptitle("Figure 15.5 — where the weighted-sum method fails"); save("fig15_nonconvex.png")
# =============================================================== Fig 15.6 goal programming
Ag = [[8, 4], [900, 400], [1, 1]]; tg = [160, 15000, 28]; sense = [">=", "<=", "<="]; Ah = [[0, 1]]; bh = [40]
solP = goal_programming(Ag, tg, sense, Ah, bh, priorities=[[0], [1], [2]]); solW1 = goal_programming(Ag, tg, sense, Ah, bh, weights=[10, .01, .5]); solW2 = goal_programming(Ag, tg, sense, Ah, bh, weights=[10, .01, 2]); solT = goal_programming(Ag, tg, sense, Ah, bh, weights=[10, .01, 1])
assert np.allclose(solP[0], [0, 40], atol=1e-6) and np.allclose(solW1[0], [0, 40], atol=1e-6) and np.allclose(solW2[0], [12, 16], atol=1e-6)
fig, ax = plt.subplots(figsize=(7.2, 5.2)); x1 = np.linspace(0, 30, 100)
ax.plot(x1, (160 - 8*x1)/4, color=BLUE, lw=2, label="goal 1: hours $8x_1+4x_2=160$ (want ≥)"); ax.plot(x1, (15000 - 900*x1)/400, color=ORANGE, lw=2, label="goal 2: cost $900x_1+400x_2=15\\,000$ (want ≤)"); ax.plot(x1, 28 - x1, color=PURPLE, lw=2, label="goal 3: heads $x_1+x_2=28$ (want ≤)")
ax.axhline(40, color=GREY, ls=":", label="hard limit $x_2\\leq40$"); ax.set_xlim(0, 25); ax.set_ylim(0, 46)
ax.scatter([0], [40], color=RED, s=110, zorder=5); ax.annotate("preemptive / low $w_3$:\n(0,40)  $d_2^+=1000,\\ d_3^+=12$", (0, 40), (2.5, 41.5), fontsize=9, color=RED)
ax.scatter([12], [16], color=GREEN, s=110, zorder=5); ax.annotate("high $w_3$: (12,16)\n$d_2^+=2200$, all else met", (12, 16), (13.5, 20), fontsize=9, color=GREEN, arrowprops=dict(arrowstyle="->", color=GREEN))
ax.plot([20, 0], [0, 40], color=BLUE, lw=0); ax.fill_between(x1, (160 - 8*x1)/4, 46, color=LIGHT, alpha=.5)
ax.set_xlabel("$x_1$ full-time agents"); ax.set_ylabel("$x_2$ part-time agents"); ax.legend(fontsize=8, loc="upper right"); ax.set_title("Figure 15.6 — goals as lines; deviations are distances from them\n(shaded: goal 1 satisfied)", fontsize=11); save("fig15_gp.png")
# =============================================================== Fig 15.7 compromise programming
ideal = np.array([90, 120.]); scale = np.array([50, 90.]); cp = {}
for p in (1, 2, np.inf): cp[p] = compromise_lp(C, A, b, p, ideal, scale)
fig, ax = plt.subplots(figsize=(6.6, 5)); ax.fill(img[:, 0], img[:, 1], color=LIGHT); ax.plot([90, 80, 40], [30, 80, 120], color=GREEN, lw=3)
th = np.linspace(0, 2*np.pi, 300)
for r_, ls in ((.55, ":"), (.75, "--")): ax.plot(ideal[0] - scale[0]*r_*np.abs(np.cos(th))*np.sign(np.cos(th))**0 , ideal[1] - scale[1]*r_*np.abs(np.sin(th)), color=PURPLE, ls=ls, lw=.9)
for p_, col, lab in ((1, ORANGE, "$L_1$"), (2, PURPLE, "$L_2$"), (np.inf, RED, "$L_\\infty$")): fv = cp[p_][1]; ax.scatter([fv[0]], [fv[1]], color=col, s=70, zorder=5, label=f"{lab} → ({fv[0]:.1f}, {fv[1]:.1f})")
ax.scatter([90], [120], marker="*", s=220, color=ORANGE, zorder=6, label="ideal point"); ax.set_xlim(30, 100); ax.set_ylim(20, 128); ax.set_xlabel("$f_1$"); ax.set_ylabel("$f_2$"); ax.legend(fontsize=8, loc="lower left"); ax.set_title("Figure 15.7 — compromise solutions closest to the ideal point\n(dotted: $L_2$ contours in normalised units)", fontsize=11); save("fig15_compromise.png")
# =============================================================== Fig 15.8 portfolio
mu = np.array([.11, .15, .07]); sd = np.array([.16, .25, .14]); Rm = np.array([[1, .7, .1], [.7, 1, .05], [.1, .05, 1]]); S = np.outer(sd, sd) * Rm
rng = np.random.default_rng(15); Wt = rng.dirichlet(np.ones(3), 20000); rt = Wt @ mu; sg = np.sqrt(np.einsum("ij,jk,ik->i", Wt, S, Wt))
xg_, vg_ = min_var_given_return(mu, S, 0.0); gmv_sd, gmv_ret = float(np.sqrt(vg_)), float(mu @ xg_)
ts = np.linspace(gmv_ret, .15, 41); fr_ = [min_var_given_return(mu, S, t) for t in ts]; fs = np.array([np.sqrt(v) for _, v in fr_])
fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(sg*100, rt*100, s=3, color="#cbd5e1", label="20 000 random portfolios")
ax.plot(fs*100, ts*100, color=GREEN, lw=2.5, label="efficient frontier (ε-constraint QPs)")
for nm, m_, s_ in (("Index", .11, .16), ("Mid-cap", .15, .25), ("Gold", .07, .14)): ax.scatter([s_*100], [m_*100], color=RED, s=60, zorder=5); ax.annotate(nm, (s_*100, m_*100), (s_*100 + .4, m_*100 - .5), fontsize=9)
for t, col in ((.09, ORANGE), (.11, PURPLE), (.13, BLUE)): x, v = min_var_given_return(mu, S, t); ax.scatter([np.sqrt(v)*100], [t*100], color=col, s=70, zorder=6)
ax.scatter([gmv_sd*100], [gmv_ret*100], marker="D", color=GREY, s=50, zorder=6, label=f"minimum-risk portfolio ({gmv_sd*100:.2f} %, {gmv_ret*100:.2f} %)")
ax.set_xlabel("risk $\\sigma$ (%)"); ax.set_ylabel("expected return (%)"); ax.set_xlim(8, 27); ax.set_ylim(6, 16); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Figure 15.8 — risk versus return (Chapter 13 data)", fontsize=11); save("fig15_portfolio.png")
# =============================================================== Fig 15.9 coverage experiment
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); Ns = [11, 21, 51]; wd = .35
for j, (kind, ttl) in enumerate(((1, "convex front"), (2, "non-convex front"))):
    wv = [EXP[(kind, N)][2]/EXP[(kind, N)][4] for N in Ns]; ev = [EXP[(kind, N)][3]/EXP[(kind, N)][4] for N in Ns]
    ax[j].bar(np.arange(3) - wd/2, wv, wd, color=RED, label="weighted sum"); ax[j].bar(np.arange(3) + wd/2, ev, wd, color=GREEN, label="ε-constraint")
    ax[j].set_xticks(range(3)); ax[j].set_xticklabels([f"N = {N}" for N in Ns]); ax[j].set_ylim(0, 1.08); ax[j].set_ylabel("hypervolume / true hypervolume"); ax[j].set_title(ttl); ax[j].legend(fontsize=8, loc="lower right")
fig.suptitle("Figure 15.9 — Problem P15.8: coverage of the two methods"); save("fig15_coverage.png")
# =============================================================== Handwritten cards
x, fv = eps_constraint_lp(C, A, b, 0, {1: 60})
Lc = [("given", r"Given: max $f_1=3x_1+x_2$  s.t.  $x_1+x_2\leq40$,  $2x_1+x_2\leq60$,  and  $f_2=x_1+3x_2\geq\varepsilon=60$"),
      ("step", "Step 1 — guess which constraints bind"), ("eq", r"$f_2=60$ and machine $2x_1+x_2=60$  (profit pushes $x_1$ up)"),
      ("step", "Step 2 — solve the pair"), ("eq", r"$2(x_1+3x_2=60)-(2x_1+x_2=60)\Rightarrow 5x_2=60$,   $x_2=12$,   $x_1=24$"),
      ("step", "Step 3 — check the other constraint"), ("eq", r"wood: $24+12=36\leq40$  $\checkmark$"),
      ("step", "Step 4 — read off the objectives"), ("eq", r"$f_1=3(24)+12=" + f"{fv[0]:.0f}" + r"$,   $f_2=24+3(12)=" + f"{fv[1]:.0f}" + r"$"),
      ("ok", r"trade-off rate $=\frac{1}{5}$: raising $\varepsilon$ by 1 costs ₹200 of profit  $\checkmark$  (matches $f_1=90-\frac{\varepsilon-30}{5}$)"),
      ("box", r"Pareto point $(f_1,f_2)=(84,60)$  at  $x=(24,12)$")]
card("fig15_card_eps.png", "Ex 15.2 — ε-constraint, by hand", Lc, OUT)
Lg = [("given", r"Given: goals $8x_1+4x_2\geq160$,  $900x_1+400x_2\leq15000$,  $x_1+x_2\leq28$;   hard: $x_2\leq40$"),
      ("step", "Step 1 — add deviation variables"), ("eq", r"$8x_1+4x_2+d_1^--d_1^+=160$,   $900x_1+400x_2+d_2^--d_2^+=15000$,   $x_1+x_2+d_3^--d_3^+=28$"),
      ("step", "Step 2 — keep only the unwanted ones"), ("eq", r"under-cover $d_1^-$,  over-cost $d_2^+$,  over-staff $d_3^+$"),
      ("step", "Step 3 — priority 1: min $d_1^-$"), ("eq", r"$d_1^-=0$ is possible (e.g. $x=(20,0)$)  $\Rightarrow$ freeze it: hours $=160$ exactly"),
      ("step", "Step 4 — priority 2: min $d_2^+$"), ("eq", r"on the hours line cost $=18000-50x_2$  $\Rightarrow$  push $x_2$ to its limit 40:  cost 16000,  $d_2^+=1000$"),
      ("step", "Step 5 — priority 3: min $d_3^+$"), ("eq", r"nothing left to move:  heads $=0+40=40$,  $d_3^+=12$"),
      ("box", r"$x=(0,40)$,   $d_1^-=0$,   $d_2^+=1000$,   $d_3^+=12$")]
card("fig15_card_gp.png", "Ex 15.4 — Goal programming, by hand", Lg, OUT)
# =============================================================== Values
def vec(x, d=0): return "(" + ", ".join(f"{abs(v) if abs(v) < 5e-7 else v:.{d}f}" for v in x) + ")"
R['VERIFIED'] = subprocess.run([sys.executable, os.path.join(W, "code", "ch15_examples.py")], capture_output=True, text=True, cwd=os.path.join(W, "code")).stdout.strip()
R['EX151_VERT'] = tab(["Vertex", "$`x=(x_1,x_2)`$", "$`f_1=3x_1+x_2`$", "$`f_2=x_1+3x_2`$", "Status"], [("O", "(0, 0)", 0, 0, "dominated by every other vertex"), ("B", "(30, 0)", 90, 30, "efficient — best for $`f_1`$"), ("C", "(20, 20)", 80, 80, "efficient"), ("D", "(0, 40)", 40, 120, "efficient — best for $`f_2`$")])
R['EX151_WS'] = tab(["Weights $`(w_1,w_2)`$", "Weighted-sum optimum", "Objectives $`(f_1,f_2)`$"], [(f"({w1}, {f(1-w1)})", vec(weighted_sum_lp(C, A, b, [w1, 1-w1])[0]), vec(weighted_sum_lp(C, A, b, [w1, 1-w1])[1])) for w1 in (.95, .8, .6, .45, .2)])
rows = []
for e in (30, 50, 60, 80, 100, 120): x, fv_ = eps_constraint_lp(C, A, b, 0, {1: e}); rows.append((e, vec(x), vec(fv_), f(90 - (e - 30)/5 if e <= 80 else 160 - e, 0)))
R['EX152_TAB'] = tab(["$`\\varepsilon`$ (min employment)", "Optimal plan $`x`$", "$`(f_1,f_2)`$", "Formula $`f_1(\\varepsilon)`$"], rows)
Pr = [(i+1, P[i][0], P[i][1]) for i in range(8)]; fr = nondominated_sort(P); cdv = crowding_distance(P, fr[0])
R['EX153_PTS'] = tab(["Plan", "$`f_1`$", "$`f_2`$", "Dominated by", "Pareto?", "Found by a weighted sum?"], [(f"$`P_{i+1}`$", P[i][0], P[i][1], (", ".join(f"$`P_{j+1}`$" for j in range(8) if dominates(P[j], P[i])) or "—"), "yes" if i in nd else "no", ("yes" if i in sup else "**never**") if i in nd else "—") for i in range(8)])
R['EX153_CD'] = tab(["Plan (front 1)", "$`f_1`$", "$`f_2`$", "Crowding distance"], [(f"$`P_{i+1}`$", P[i][0], P[i][1], "∞ (boundary)" if not np.isfinite(cdv[i]) else f(cdv[i], 3)) for i in sorted(fr[0], key=lambda i: P[i][0])])
sol = lambda s: (vec(s[0]), vec(s[1], 0), vec(s[2], 0))
R['EX154_TAB'] = tab(["Method", "Plan $`(x_1,x_2)`$", "$`(d_1^-, d_2^-, d_3^-)`$", "$`(d_1^+, d_2^+, d_3^+)`$"], [("preemptive P1≻P2≻P3", *sol(solP)), ("weighted, $`w=(10,\\,0.01,\\,0.5)`$", *sol(solW1)), ("weighted, $`w=(10,\\,0.01,\\,1)`$ (tie)", *sol(solT)), ("weighted, $`w=(10,\\,0.01,\\,2)`$", *sol(solW2))])
R['EX155_TAB'] = tab(["Norm", "Solution $`x`$", "$`(f_1,f_2)`$", "Distance"], [(lab, vec(cp[p_][0], 3), vec(cp[p_][1], 2), f(d_, 4)) for p_, lab, d_ in ((1, "$`L_1`$", None), (2, "$`L_2`$", None), (np.inf, "$`L_\\infty`$", None)) for d_ in [ (np.sum((ideal - cp[p_][1])/scale) if p_ == 1 else np.sqrt(np.sum(((ideal - cp[p_][1])/scale)**2)) if p_ == 2 else np.max((ideal - cp[p_][1])/scale)) ]])
prow = [("none (global minimum risk)", vec(xg_*100, 1) + " %", f"{gmv_sd*100:.2f} %", f"{gmv_ret*100:.2f} %")]
for t in (.09, .11, .13, .15): x, v = min_var_given_return(mu, S, t); prow.append((f"{t*100:g} %", vec(x*100, 1) + " %", f"{np.sqrt(v)*100:.2f} %", f"{(mu @ x)*100:.2f} %"))
R['EX156_TAB'] = tab(["Return target", "Weights (index, mid-cap, gold)", "Risk $`\\sigma`$", "Achieved return"], prow)
R['GMV_SD'] = f"{gmv_sd*100:.2f}"; R['GMV_RET'] = f"{gmv_ret*100:.2f}"
x11, v11 = min_var_given_return(mu, S, .11); R['P11_SD'] = f"{np.sqrt(v11)*100:.2f}"
# ---- practice-problem numbers
# P15.1 dominance list
Q1 = [(3, 7), (4, 4), (6, 2), (5, 5), (2, 9), (7, 3)]; nd1 = pareto_filter(Q1); R['P151_ND'] = ", ".join(f"({Q1[i][0]},{Q1[i][1]})" for i in nd1)
# P15.2 / P15.3 : max f1=2x1+x2, max f2=x1+2x2  s.t. x1+x2<=8, x1<=6, x2<=6
C2 = np.array([[2, 1], [1, 2.]]); A2 = np.array([[1, 1], [1, 0], [0, 1.]]); b2 = np.array([8, 6, 6.]); pt2 = payoff_table(C2, A2, b2); V2 = lp_vertices(A2, b2)
R['P152_VERT'] = "; ".join(f"{vec(v)}→{vec(C2 @ v)}" for v in V2[np.argsort(V2[:, 0])]); R['P152_PAY'] = f"ideal {vec(pt2.diagonal())}, nadir {vec([pt2[1, 0], pt2[0, 1]])}"
x_, f_ = weighted_sum_lp(C2, A2, b2, [.7, .3]); R['P152_W55'] = f"{vec(x_)} with {vec(f_)}"
e_x, e_f = eps_constraint_lp(C2, A2, b2, 0, {1: 12}); R['P153_X'] = vec(e_x, 2); R['P153_F'] = vec(e_f, 2)
for key, ee in (("P153_E10", 10),): xx_, ff_ = eps_constraint_lp(C2, A2, b2, 0, {1: ee}); R[key + "X"] = vec(xx_, 2); R[key + "F"] = vec(ff_, 2)
# P15.4 GP (small): goals 2x1+x2>=10 ; x1+3x2<=9 ; x1<=3 hard : priorities
Ag4 = [[2, 1], [1, 3], [1, 1]]; tg4 = [12, 9, 5]; s4 = [">=", "<=", "<="]; Ah4 = [[1, 0], [0, 1]]; bh4 = [4, 6]
g4a = goal_programming(Ag4, tg4, s4, Ah4, bh4, priorities=[[0], [1], [2]]); g4b = goal_programming(Ag4, tg4, s4, Ah4, bh4, priorities=[[1], [0], [2]]); g4c = goal_programming(Ag4, tg4, s4, Ah4, bh4, priorities=[[2], [1], [0]])
R['P154_A'] = f"x={vec(g4a[0], 3)}, d⁻={vec(g4a[1], 3)}, d⁺={vec(g4a[2], 3)}"; R['P154_B'] = f"x={vec(g4b[0], 3)}, d⁻={vec(g4b[1], 3)}, d⁺={vec(g4b[2], 3)}"; R['P154_C'] = f"x={vec(g4c[0], 3)}, d⁻={vec(g4c[1], 3)}, d⁺={vec(g4c[2], 3)}"
# P15.5 compromise on workshop with other normalisation
cp_unn = {p_: compromise_lp(C, A, b, p_, ideal, np.ones(2)) for p_ in (1, np.inf)}
R['P155_INF_UNN_RANGE'] = 'ranges 50 and 90'; R['P155_INF_UNN'] = vec(cp_unn[np.inf][1], 2); R['P155_INF_UNN_X'] = vec(cp_unn[np.inf][0], 2); R['P155_L1_UNN'] = vec(cp_unn[1][1], 2)
# P15.6 lexicographic / nadir pitfall: max f1 = x1+x2, max f2 = x1  s.t. x1+x2<=6, x1<=4
C6 = np.array([[1, 1], [1, 0.]]); A6 = np.array([[1, 1], [1, 0.]]); b6 = np.array([6, 4.])
xl, fl, vl = lexicographic_lp(C6, A6, b6, [0, 1]); R['P156_LEX'] = f"{vec(xl, 2)} with {vec(fl, 2)}"
pt6 = payoff_table(C6, A6, b6); R['P156_PAY'] = vec(pt6[0], 2)
V6 = lp_vertices(A6, b6); R['P156_V'] = "; ".join(f"{vec(v)}→{vec(C6 @ v)}" for v in V6[np.argsort(V6[:, 0])])
# P15.8 experiment table
rows = []
for kind, name in ((1, "convex"), (2, "non-convex")):
    for N in (11, 21, 51): nw, ne, hw, he, ht = EXP[(kind, N)]; rows.append((name, N, nw, ne, f(hw, 4), f(he, 4), f(ht, 4), f"{hw/ht*100:.1f} %", f"{he/ht*100:.1f} %"))
R['P158_TAB'] = tab(["Front", "Runs $`N`$", "distinct pts (WS)", "distinct pts (ε)", "HV (WS)", "HV (ε)", "HV true", "WS / true", "ε / true"], rows)
# P15.9 scale sensitivity
rows = []
for s_ in (0.01, 0.1, 0.5, 2, 10, 100):
    C_s = np.array([[3, 1], [s_*1, s_*3.]]); x_, fv_ = weighted_sum_lp(C_s, A, b, [.5, .5]); ideal_s = payoff_table(C_s, A, b).diagonal(); nad_s = np.array([payoff_table(C_s, A, b)[1, 0], payoff_table(C_s, A, b)[0, 1]])
    xc, _ = compromise_lp(C_s, A, b, np.inf, ideal_s, ideal_s - nad_s); xe, _ = eps_constraint_lp(C_s, A, b, 0, {1: 60*s_})
    rows.append((s_, vec(x_), vec(xc, 2), vec(xe, 0)))
R['P159_TAB'] = tab(["Scale $`s`$ ($`f_2=s(x_1+3x_2)`$)", "Equal-weight WS plan", "Normalised $`L_\\infty`$ plan", "ε-constraint with $`\\varepsilon=60s`$"], rows)
# fill template
for k_, (t_, l_) in RECORD.items(): R['STEPS_' + k_[:-4]] = steps_md(t_, l_)
tpl = open(os.path.join(HERE, "ch15_template.md")).read()
for k, v in R.items(): tpl = tpl.replace("{{" + k + "}}", str(v))
print("unfilled:", re.findall(r"\{\{(\w+)\}\}", tpl)); open(os.path.join(W, "Ch15-Multiobjective-Optimisation.md"), "w").write(tpl)
