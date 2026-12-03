"""Generate every figure used in the OR wiki (Chapters 1-3, draft 1).
Run:  python generate_figures.py   ->  ../images/*.png
Requires: numpy, scipy, matplotlib
"""
import os, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from scipy.optimize import linprog

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#2563eb", "#f59e0b", "#16a34a", "#dc2626", "#6b7280", "#7c3aed"
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})
def save(name): plt.savefig(os.path.join(OUT, name)); plt.close()

# ---------- Ch1: timeline ----------
def fig_timeline():
    ev = [(1937, "Bawdsey radar\noperational studies (UK)"), (1939, "Kantorovich:\nLP for production"),
          (1947, "Dantzig:\nsimplex method"), (1952, "ORSA founded\n(US)"),
          (1956, "Ford-Fulkerson\nmax-flow"), (1957, "Bellman:\ndynamic programming"),
          (1958, "CPM / PERT\nproject scheduling"), (1960, "Land-Doig:\nbranch & bound"),
          (1961, "Little's law\n(queues)"), (1984, "Karmarkar:\ninterior point")]
    fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axhline(0, color=GREY, lw=2)
    for i, (y, t) in enumerate(ev):
        up = 1 if i % 2 == 0 else -1; h = (0.9 if (i//2) % 2 == 0 else 1.5) * up
        ax.plot([y, y], [0, h*.8], color=BLUE, lw=1); ax.scatter([y], [0], color=ORANGE, zorder=3, s=40)
        ax.text(y, h*.85, f"{y}\n{t}", ha="center", va="bottom" if up > 0 else "top", fontsize=8)
    ax.set_ylim(-2.7, 2.7); ax.set_xlim(1930, 1992); ax.set_yticks([]); ax.grid(False)
    ax.spines[["left"]].set_visible(False); ax.set_title("Milestones in the development of Operations Research")
    save("fig01_or_timeline.png")

# ---------- Ch1: OR process flow ----------
def box(ax, x, y, w, h, txt, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#1f2937", lw=1))
    ax.text(x+w/2, y+h/2, txt, ha="center", va="center", fontsize=8.5)
def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="#1f2937", **kw))
def fig_process():
    fig, ax = plt.subplots(figsize=(11, 3.8)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.8)
    labels = ["1. Define the\nproblem", "2. Collect\ndata", "3. Build the\nmodel", "4. Solve\nthe model", "5. Validate\n& test", "6. Implement\n& monitor"]
    cols = ["#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3", "#ede9fe", "#ccfbf1"]
    xs = [0.1 + i*1.8 for i in range(6)]
    for x, l, c in zip(xs, labels, cols): box(ax, x, 1.7, 1.5, 1.0, l, c)
    for i in range(5): arrow(ax, (xs[i]+1.52, 2.2), (xs[i+1]-0.02, 2.2))
    arrow(ax, (xs[4]+.75, 1.68), (xs[2]+.75, 1.68), connectionstyle="arc3,rad=-0.55")
    ax.text((xs[2]+xs[4])/2+.75, 0.75, "model inadequate → revise", ha="center", fontsize=8.5, color=RED)
    arrow(ax, (xs[5]+.75, 2.72), (xs[0]+.75, 2.72), connectionstyle="arc3,rad=0.28")
    ax.text(5.5, 3.55, "new conditions → redefine the problem", ha="center", fontsize=8.5, color=GREEN)
    ax.set_title("The iterative OR project cycle", y=1.0); save("fig01_or_process.png")

# ---------- Ch1: bakery enumeration ----------
def fig_enum():
    pts = [(a, b) for a in range(7) for b in range(7) if 2*a+3*b <= 12 and a+b <= 5]
    fig, ax = plt.subplots(figsize=(6, 5))
    A = np.linspace(0, 6, 200)
    ax.fill([0, 5, 3, 0], [0, 0, 2, 4], color=BLUE, alpha=.12, label="LP feasible region")
    ax.plot(A, (12-2*A)/3, color=BLUE, label=r"oven: $2A+3B\leq 12$"); ax.plot(A, 5-A, color=GREEN, label=r"labour: $A+B\leq 5$")
    ax.scatter(*zip(*pts), color=GREY, zorder=3, label="18 feasible integer plans")
    ax.scatter([3], [2], color=RED, s=110, zorder=4, label="optimal plan (3,2): profit 22")
    for z, ls in [(12, ":"), (17, ":"), (22, "-")]: ax.plot(A, (z-4*A)/5, color=ORANGE, ls=ls, lw=1.2)
    ax.text(0.05, 4.55, "profit lines 4A+5B = 12, 17, 22", color=ORANGE, fontsize=8)
    ax.set_xlim(-.2, 6.2); ax.set_ylim(-.2, 5.2); ax.set_xlabel("A (units of product A)"); ax.set_ylabel("B")
    ax.set_title("Feasible vs optimal decisions"); ax.legend(fontsize=7.5, loc="upper right"); save("fig01_feasible_vs_optimal.png")

# ---------- Ch1: EOQ sub-optimisation ----------
def fig_eoq():
    q = np.linspace(60, 1300, 400); D, S, h = 1200, 200, 2
    s, hc = D/q*S, q/2*h
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(q, s, color=BLUE, label="setup cost (production wants few runs)"); ax.plot(q, hc, color=GREEN, label="holding cost (stores want small lots)")
    ax.plot(q, s+hc, color=RED, lw=2.3, label="total cost (the system view)")
    ax.scatter([1200], [1400], color=BLUE, zorder=4); ax.annotate("Production's choice q=1200\ntotal = 1400", (1200, 1400), (700, 2100), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.scatter([489.9], [979.8], color=RED, zorder=4); ax.annotate("System optimum q≈490\ntotal ≈ 980", (489.9, 979.8), (700, 300), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.set_ylim(0, 2800); ax.set_xlabel("lot size q (units)"); ax.set_ylabel("annual cost"); ax.legend(fontsize=7.5)
    ax.set_title("Sub-optimisation: each department's best is not the firm's best"); save("fig01_suboptimisation.png")

# ---------- Ch1: facility location ----------
def fig_facility():
    x = np.array([0, 2, 5, 9, 12]); w = np.array([30, 50, 20, 40, 10]); p = np.linspace(-1, 13, 600)
    f = np.array([(w*abs(x-pp)).sum() for pp in p])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(p, f, color=BLUE, lw=2); ax.scatter(x, [ (w*abs(x-xx)).sum() for xx in x], color=GREY, zorder=3)
    ax.scatter([2], [500], color=RED, s=100, zorder=4, label="weighted median x=2: 500 call-km")
    ax.scatter([4.533], [525.3], color=ORANGE, s=80, zorder=4, label="centroid x=4.53: 525.3 call-km")
    for xx, ww in zip(x, w): ax.axvline(xx, color=GREY, lw=.6, ls=":"); ax.text(xx, 1190, f"w={ww}", ha="center", fontsize=7.5)
    ax.set_xlabel("ambulance base position (km)"); ax.set_ylabel("total weighted distance (call-km/day)"); ax.legend(fontsize=8)
    ax.set_title("Piecewise-linear convex objective: the optimum sits at a demand point"); save("fig01_facility_location.png")

# ---------- Ch2: nonlinear -> piecewise-linear ----------
def fig_piecewise():
    q = np.linspace(0, 100, 400); cost = 40*np.sqrt(q)*1.2
    bp = np.array([0, 20, 50, 100]); ax_ = plt.subplots(figsize=(7, 4))
    fig, ax = ax_
    ax.plot(q, cost, color=BLUE, lw=2, label=r"true cost $C(q)=48\sqrt{q}$ (economies of scale)")
    ax.plot(bp, 48*np.sqrt(bp), "o--", color=RED, label="piecewise-linear approximation (3 segments)")
    ax.set_xlabel("quantity q"); ax.set_ylabel("cost"); ax.legend(fontsize=8); ax.set_title("Approximating a concave cost by line segments"); save("fig02_piecewise_linear.png")

# ---------- Ch2: model validation ----------
def fig_validation():
    o = np.array([120,135,128,150,160,155,170,165,180,190]); p = np.array([118,130,133,146,158,162,168,172,176,185]); e = o-p
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(p, o, color=BLUE); lim = [110, 200]; ax[0].plot(lim, lim, color=RED, ls="--", label="perfect model y=x")
    ax[0].set_xlabel("model prediction"); ax[0].set_ylabel("observed"); ax[0].legend(fontsize=8); ax[0].set_title("Predicted vs observed (R²≈0.953)")
    ax[1].bar(range(1, 11), e, color=[GREEN if v >= 0 else RED for v in e]); ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_xlabel("week"); ax[1].set_ylabel("error = observed − predicted"); ax[1].set_title("Residuals show no strong pattern (bias = 0.5)")
    save("fig02_validation.png")

# ---------- Ch2: tornado ----------
def solve_m1(c, b):
    A = [[2,1,3],[1,2,2],[3,2,1]]; r = linprog(-np.array(c), A_ub=A, b_ub=b, method="highs"); return -r.fun
def fig_tornado():
    c0, b0 = [22,18,28], [80,60,90]; base = solve_m1(c0, b0); items = []
    for i, nm in enumerate(["profit c1","profit c2","profit c3"]):
        lo, hi = c0.copy(), c0.copy(); lo[i] *= .9; hi[i] *= 1.1; items.append((nm, solve_m1(lo, b0)-base, solve_m1(hi, b0)-base))
    for i, nm in enumerate(["machine hrs","labour hrs","material kg"]):
        lo, hi = b0.copy(), b0.copy(); lo[i] *= .9; hi[i] *= 1.1; items.append((nm, solve_m1(c0, lo)-base, solve_m1(c0, hi)-base))
    items.sort(key=lambda t: abs(t[2]-t[1])); fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, (nm, lo, hi) in enumerate(items):
        ax.barh(k, lo, color=RED, alpha=.8); ax.barh(k, hi, color=GREEN, alpha=.8)
        ax.text(lo-3, k, f"{lo:+.0f}", ha="right", va="center", fontsize=8); ax.text(hi+3, k, f"{hi:+.0f}", va="center", fontsize=8)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([t[0] for t in items]); ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel(f"change in optimal profit (base = {base:.0f}) for a ±10% change"); ax.set_title("One-at-a-time sensitivity (tornado) of the product-mix LP")
    ax.set_xlim(-120, 120); save("fig02_tornado.png")

# ---------- Ch2: multi-period plan ----------
def fig_plan():
    dem = [60,80,100,70]; reg = np.array([80,80,80,70]); inv = np.array([20,20,0,0]); t = np.arange(1, 5)
    fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(t, reg, color=BLUE, label="regular production"); ax.plot(t, dem, "o-", color=RED, lw=2, label="demand")
    ax2 = ax.twinx(); ax2.bar(t+.28, inv, width=.25, color=ORANGE, alpha=.8, label="end inventory"); ax2.set_ylim(0, 120); ax2.set_ylabel("inventory"); ax2.grid(False)
    ax.set_xticks(t); ax.set_xlabel("period"); ax.set_ylabel("units"); ax.set_ylim(0, 120)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1+h2, l1+l2, fontsize=8, loc="upper left")
    ax.set_title("Optimal 4-period plan: build ahead in cheap periods (cost 3160)"); save("fig02_multiperiod_plan.png")

# ---------- Ch3: helper for 2-D LPs ----------
def feasible_polygon(rows, box=200):
    """rows: list of (a1,a2,b) meaning a1*x+a2*y <= b ; includes x,y>=0. Returns ordered vertices."""
    allr = rows + [(-1,0,0), (0,-1,0)]; V = []
    for (a1,a2,b1),(c1,c2,b2) in itertools.combinations(allr, 2):
        M = np.array([[a1,a2],[c1,c2]], float)
        if abs(np.linalg.det(M)) < 1e-9: continue
        p = np.linalg.solve(M, [b1,b2])
        if all(r[0]*p[0]+r[1]*p[1] <= r[2]+1e-9 for r in allr): V.append(tuple(float(t)+0.0 for t in np.round(p, 9)))
    V = sorted(set(V)); cx, cy = np.mean(V, axis=0); V.sort(key=lambda p: np.arctan2(p[1]-cy, p[0]-cx)); return V

def fig_graphical():
    rows = [(2,1,100),(1,1,80),(1,0,40)]; V = feasible_polygon(rows)
    fig, ax = plt.subplots(figsize=(7.2, 6)); T = np.linspace(0, 60, 300)
    ax.add_patch(Polygon(V, color=BLUE, alpha=.15, label="feasible region")); ax.plot(T, 100-2*T, color=BLUE, label="carpentry 2T+C=100"); ax.plot(T, 80-T, color=GREEN, label="finishing T+C=80"); ax.axvline(40, color=PURPLE, label="demand T=40")
    for z in (1500, 2500, 3400): ax.plot(T, (z-50*T)/40, color=ORANGE, ls="--" if z < 3400 else "-", lw=1.2)
    ax.text(1, 40, "Z=1500", color=ORANGE, fontsize=8, rotation=-32); ax.text(26, 28, "Z=2500", color=ORANGE, fontsize=8, rotation=-32); ax.text(2, 84, "Z=3400", color=ORANGE, fontsize=8, rotation=-32)
    for v in V: ax.scatter(*v, color=GREY, zorder=3); ax.annotate(f"({v[0]:.0f},{v[1]:.0f})\nZ={50*v[0]+40*v[1]:.0f}", v, (v[0]+1.5, v[1]+2.5), fontsize=8)
    ax.scatter([20], [60], color=RED, s=130, zorder=4, label="optimum (20,60)")
    ax.arrow(5, 5, 5, 4, head_width=1.2, color=RED); ax.text(11, 9, "∇Z=(50,40)", color=RED, fontsize=8)
    ax.set_xlim(-2, 60); ax.set_ylim(-2, 100); ax.set_xlabel("T (tables)"); ax.set_ylabel("C (chairs)"); ax.legend(fontsize=7.5, loc="upper right"); ax.set_title("Graphical solution: maximise Z = 50T + 40C"); save("fig03_graphical_max.png")

def fig_min():
    fig, ax = plt.subplots(figsize=(7, 5.4)); x = np.linspace(0, 16, 300)
    V = [(0,10),(3,4),(15,0)]; ax.fill([0,3,15,16,16,0],[10,4,0,0,12,12], color=BLUE, alpha=.13, label="feasible region (unbounded)")
    ax.plot(x, 10-2*x, color=BLUE, label="2x₁+x₂=10"); ax.plot(x, (15-x)/3, color=GREEN, label="x₁+3x₂=15")
    for z, ls in [(17,"-"),(30,"--"),(45,":")]: ax.plot(x, (z-3*x)/2, color=ORANGE, ls=ls, lw=1.2)
    ax.text(6.8, 0.2, "Z=17", color=ORANGE, fontsize=8); ax.text(9, 1.6, "Z=30", color=ORANGE, fontsize=8)
    for v in V: ax.scatter(*v, color=GREY, zorder=3); ax.annotate(f"({v[0]},{v[1]})  Z={3*v[0]+2*v[1]}", v, (v[0]+.4, v[1]+.5), fontsize=8)
    ax.scatter([3],[4], color=RED, s=120, zorder=4, label="minimum (3,4)"); ax.set_xlim(-.5, 16); ax.set_ylim(-.5, 12)
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.legend(fontsize=8); ax.set_title("Minimisation: slide the iso-cost line toward the origin"); save("fig03_graphical_min.png")

def fig_special():
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.5)); x = np.linspace(0, 12, 200)
    ax = axs[0,0]; ax.fill([2,12,12,0,0],[0,10,12,12,0] , alpha=0); ax.fill_between(x, np.maximum(x-2, 0), 12, where=x>=0, color=BLUE, alpha=.15)
    ax.plot(x, x-2, color=BLUE); ax.annotate("", (11, 11), (6, 6), arrowprops=dict(arrowstyle="->", color=RED, lw=2)); ax.text(6, 9, "improving\ndirection (1,1)", color=RED, fontsize=8)
    ax.set_title("(a) Unbounded: max x₁+x₂, x₁−x₂≤2"); ax.set_xlim(0, 12); ax.set_ylim(0, 12)
    ax = axs[0,1]; ax.fill_between(x, 0, np.clip(4-x, 0, None), color=BLUE, alpha=.15); ax.fill_between(x, np.clip(6-x, 0, None), 12, color=GREEN, alpha=.15)
    ax.plot(x, 4-x, color=BLUE, label="x₁+x₂≤4"); ax.plot(x, 6-x, color=GREEN, label="x₁+x₂≥6"); ax.legend(fontsize=8); ax.text(5, 9, "no common point\n→ infeasible", color=RED, ha="center")
    ax.set_title("(b) Infeasible"); ax.set_xlim(0, 12); ax.set_ylim(0, 12)
    ax = axs[0,2]; V = feasible_polygon([(2,1,100),(1,1,80),(1,0,40)]); ax.add_patch(Polygon(V, color=BLUE, alpha=.15)); T = np.linspace(0, 50, 100)
    ax.plot(T, 100-2*T, color=ORANGE, lw=4, alpha=.6, label="optimal edge"); ax.plot([20,40],[60,20], color=RED, lw=2); ax.scatter([20,40],[60,20], color=RED, zorder=4)
    ax.set_title("(c) Alternate optima: max 2T+C"); ax.set_xlim(-2, 50); ax.set_ylim(-2, 100); ax.text(24, 20, "Z=100 along\nthe whole edge", fontsize=8, color=RED)
    ax = axs[1,0]; V = feasible_polygon([(2,1,100),(1,1,80),(1,0,40),(1,2,300)]); ax.add_patch(Polygon(V, color=BLUE, alpha=.15)); ax.plot(T, (300-T)/2, color=GREY, ls="--", label="T+2C≤300 (redundant)")
    ax.plot(T, 100-2*T, color=BLUE); ax.plot(T, 80-T, color=GREEN); ax.axvline(40, color=PURPLE); ax.legend(fontsize=8)
    ax.set_title("(d) Redundant constraint"); ax.set_xlim(-2, 50); ax.set_ylim(-2, 110)
    ax = axs[1,1]; V = feasible_polygon([(2,1,100),(1,1,80),(1,0,40),(4,1,140)]); ax.add_patch(Polygon(V, color=BLUE, alpha=.15))
    ax.plot(T, 100-2*T, color=BLUE); ax.plot(T, 80-T, color=GREEN); ax.plot(T, 140-4*T, color=ORANGE, label="4T+C≤140"); ax.scatter([20],[60], color=RED, s=100, zorder=4)
    ax.text(22, 66, "3 lines meet at\n(20,60): degenerate", fontsize=8, color=RED); ax.legend(fontsize=8); ax.set_title("(e) Degenerate vertex"); ax.set_xlim(-2, 50); ax.set_ylim(-2, 110)
    ax = axs[1,2]; ax.axis("off")
    ax.text(0, .95, "Outcome of any LP", fontsize=12, weight="bold", va="top")
    ax.text(0, .8, "1. Infeasible  → no solution\n2. Unbounded   → objective → ±∞\n3. Optimal unique → one vertex\n4. Optimal alternate → a face\n\nSide effects:\n• redundant constraints do not\n  change the region\n• degeneracy can stall the simplex", va="top", fontsize=10, family="monospace")
    for a in axs.flat[[0,1,2,3,4]]: a.set_xlabel("x₁ / T"); a.set_ylabel("x₂ / C")
    fig.subplots_adjust(hspace=0.45, wspace=0.28); save("fig03_special_cases.png")

def fig_convex():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6)); th = np.linspace(0, 2*np.pi, 200)
    ax = axs[0]; ax.fill(np.cos(th)*2, np.sin(th)*1.2, color=BLUE, alpha=.2); ax.plot([-1,1.2],[-.6,.7], "o-", color=RED); ax.set_title("Convex: segment stays inside")
    ax = axs[1]; P = np.array([[0,0],[4,0],[4,1],[1,1],[1,3],[0,3]]); ax.add_patch(Polygon(P, color=ORANGE, alpha=.25)); ax.plot([3.5,.5],[.5,2.5], "o-", color=RED); ax.set_title("Non-convex (L-shape): segment exits")
    ax = axs[2]; V = feasible_polygon([(2,1,100),(1,1,80),(1,0,40)]); ax.add_patch(Polygon(V, color=BLUE, alpha=.2))
    for v in V: ax.scatter(*v, color=RED, zorder=3); 
    ax.set_title("Polyhedral set: 5 extreme points (red)")
    for a in axs: a.set_aspect("equal", "datalim"); a.grid(False); a.set_xticks([]); a.set_yticks([])
    save("fig03_convex_sets.png")

def fig_ranging():
    ratios = np.linspace(.3, 3, 200); cC = 40; V = [(0,0),(0,80),(20,60),(40,20),(40,0)]; best = []
    for r in ratios: z = [r*cC*v[0]+cC*v[1] for v in V]; best.append(V[int(np.argmax(z))])
    idx = {v: i for i, v in enumerate(V)}; fig, ax = plt.subplots(figsize=(7, 3.6)); ax.step(ratios, [idx[b] for b in best], color=BLUE, lw=2)
    ax.set_yticks(range(5)); ax.set_yticklabels([str(v) for v in V]); ax.axvspan(1, 2, color=GREEN, alpha=.15); ax.axvline(1.25, color=RED, ls="--"); ax.text(1.27, .3, "current\n50/40=1.25", color=RED, fontsize=8)
    ax.set_xlabel("profit ratio  c_T / c_C"); ax.set_ylabel("optimal vertex (T,C)"); ax.set_title("Objective ranging: (20,60) stays optimal for 1 ≤ c_T/c_C ≤ 2"); save("fig03_objective_ranging.png")

def fig_pivot_path():
    V = feasible_polygon([(2,1,100),(1,1,80),(1,0,40)]); fig, ax = plt.subplots(figsize=(5.8, 5)); ax.add_patch(Polygon(V, color=BLUE, alpha=.13))
    path = [(0,0),(40,0),(40,20),(20,60)]
    for a, b in zip(path[:-1], path[1:]): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, color=RED, lw=2))
    for p in path: ax.scatter(*p, color=GREY, zorder=3); ax.annotate(f"({p[0]},{p[1]}) Z={50*p[0]+40*p[1]}", p, (p[0]+2, p[1]+3), fontsize=8)
    ax.scatter(*(0,80), color=GREY); ax.annotate("(0,80) Z=3200", (0,80), (2, 83), fontsize=8)
    ax.set_xlim(-3, 60); ax.set_ylim(-3, 95); ax.set_xlabel("T"); ax.set_ylabel("C"); ax.set_title("Moving vertex-to-vertex (what pivoting does)"); save("fig03_vertex_walk.png")

if __name__ == "__main__":
    for f in [fig_timeline, fig_process, fig_enum, fig_eoq, fig_facility, fig_piecewise, fig_validation, fig_tornado, fig_plan,
              fig_graphical, fig_min, fig_special, fig_convex, fig_ranging, fig_pivot_path]:
        f(); print("ok", f.__name__)
