"""Figures for Chapter 7 (integer programming). Imports helpers from generate_figures.py and ilp_tools.py."""
import itertools, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from scipy.optimize import linprog
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE, save, feasible_polygon
from ilp_tools import branch_and_bound

def lattice():
    fig, ax = plt.subplots(figsize=(6.4, 5.2)); V = feasible_polygon([(1,1,6),(9,5,45)]); ax.add_patch(Polygon(V, color=BLUE, alpha=.12, label="LP relaxation"))
    pts = [(a, b) for a in range(7) for b in range(7) if a+b <= 6 and 9*a+5*b <= 45]; ax.scatter(*zip(*pts), color=GREY, s=18, zorder=3, label="integer feasible points")
    hull = [(0,0),(5,0),(3,3),(0,6)]; ax.add_patch(Polygon(hull, fill=False, ec=GREEN, lw=2, label="convex hull of integer points"))
    ax.scatter([3.75], [2.25], color=ORANGE, s=110, zorder=4, label="LP optimum (3.75, 2.25) Z=41.25"); ax.scatter([5], [0], color=RED, s=110, zorder=4, label="ILP optimum (5, 0) Z=40")
    ax.annotate("rounding (4,2)\nis infeasible", (4, 2), (4.7, 2.6), arrowprops=dict(arrowstyle="->"), fontsize=8, color=RED); ax.scatter([4], [2], marker="x", color=RED, zorder=4)
    ax.set_xlim(-.3, 7); ax.set_ylim(-.3, 7); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.legend(fontsize=7.5, loc="upper right"); ax.set_title("Example 7.1: LP relaxation vs integer solutions"); save("fig07_lattice_lp.png")

def bb_tree(log, fname, title):
    ch = {}
    for l in log: ch.setdefault(l["parent"], []).append(l["id"])
    depth = {}; 
    for l in log: depth[l["id"]] = 0 if l["parent"] is None else depth[l["parent"]]+1
    xs = {}; cnt = [0]
    def place(i):
        k = ch.get(i, [])
        if not k: xs[i] = cnt[0]; cnt[0] += 1
        else:
            for c in k: place(c)
            xs[i] = np.mean([xs[c] for c in k])
    place(log[0]["id"]); D = max(depth.values()); fig, ax = plt.subplots(figsize=(1.9*max(cnt[0], 3), 1.5*(D+1)+.6)); byid = {l["id"]: l for l in log}
    for l in log:
        if l["parent"] is not None: ax.plot([xs[l["parent"]], xs[l["id"]]], [-depth[l["parent"]], -depth[l["id"]]], color=GREY, zorder=1); ax.text((xs[l["parent"]]+xs[l["id"]])/2, -(depth[l["parent"]]+depth[l["id"]])/2+.08, l["branch"], fontsize=7.5, ha="center", color=PURPLE)
    for l in log:
        st = l["status"]; col = "#dcfce7" if "incumbent" in st else ("#fee2e2" if ("infeasible" in st or "fathomed" in st) else "#dbeafe")
        txt = f"#{l['id']}\n" + ("infeasible" if l["x"] is None else "(" + ", ".join(f"{v:.3g}" for v in l["x"]) + f")\nZ={l['z']:.4g}")
        ax.text(xs[l["id"]], -depth[l["id"]], txt, ha="center", va="center", fontsize=8, bbox=dict(boxstyle="round", fc=col, ec="k"), zorder=3)
    ax.axis("off"); ax.set_xlim(-.7, cnt[0]-.3); ax.set_ylim(-D-.6, .6); ax.set_title(title+"   (green = integer/incumbent, red = pruned, blue = branched)", fontsize=9); save(fname)

def gomory_fig(A, b, c, cuts, lp, ilp, fname, title, xmax):
    fig, ax = plt.subplots(figsize=(6.2, 5.2)); rows = [(A[0][0], A[0][1], b[0]), (A[1][0], A[1][1], b[1])]; V = feasible_polygon(rows); ax.add_patch(Polygon(V, color=BLUE, alpha=.12, label="LP relaxation"))
    pts = [(i, j) for i in range(0, 12) for j in range(0, 12) if all(r[0]*i+r[1]*j <= r[2] for r in rows)]; ax.scatter(*zip(*pts), color=GREY, s=18, zorder=3, label="integer points")
    xs = np.linspace(0, xmax, 100)
    for k, (a1, a2, rhs) in enumerate(cuts, 1): ax.plot(xs, (rhs-a1*xs)/a2, color=[RED, PURPLE, GREEN][k-1], lw=2, label=f"Gomory cut {k}: {a1}x₁+{a2}x₂ ≤ {rhs}")
    ax.scatter(*lp, color=ORANGE, s=110, zorder=4, label=f"LP optimum ({lp[0]:.2f}, {lp[1]:.2f})"); ax.scatter(*ilp, color=RED, s=110, zorder=4, label=f"integer optimum {ilp}")
    ax.set_xlim(-.3, xmax); ax.set_ylim(-.3, max(p[1] for p in pts)+1.5); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.legend(fontsize=7.5); ax.set_title(title); save(fname)

def facility_gap():
    fig, ax = plt.subplots(figsize=(6.2, 3.8)); v = [63.25, 83, 83]; l = ["weak LP bound\n(aggregated big-M)", "strong LP bound\n(x_ij ≤ y_i)", "integer optimum"]
    ax.bar(l, v, color=[RED, GREEN, BLUE]); [ax.text(i, x+1, f"{x:g}", ha="center") for i, x in enumerate(v)]; ax.set_ylim(0, 95); ax.set_ylabel("cost"); ax.set_title("Example 7.4: a tighter formulation closes the gap"); save("fig07_facility_gap.png")

def tsp(P, D, opt, nn, fname, title, two=None):
    fig, axs = plt.subplots(1, 2 if two is None else 3, figsize=(5*(2 if two is None else 3), 4.4))
    tours = [(nn[1], f"Nearest neighbour: {nn[0]}", ORANGE)]+([two] if two else [])+[(opt[1], f"Optimal: {opt[0]}", GREEN)]
    for ax, (t, lab, col) in zip(axs, tours):
        ax.scatter(*zip(*P), s=260, color="#dbeafe", edgecolor="k", zorder=3)
        for k, p in enumerate(P): ax.text(p[0], p[1], str(k+1), ha="center", va="center", fontsize=9, zorder=4)
        for a, b in zip(t[:-1], t[1:]): ax.annotate("", P[b], P[a], arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.set_title(lab, fontsize=10); ax.axis("equal"); ax.axis("off")
    fig.suptitle(title); save(fname)

def cutting(pats, sol, w, L, fname):
    fig, ax = plt.subplots(figsize=(8, 3.4)); cols = [BLUE, ORANGE, GREEN, PURPLE]
    for r, (p, k) in enumerate(sol):
        x = 0
        for i, cnt in enumerate(p):
            for _ in range(cnt): ax.add_patch(Rectangle((x, r), w[i], .7, fc=cols[i], ec="k")); ax.text(x+w[i]/2, r+.35, str(w[i]), ha="center", va="center", color="white", fontsize=9); x += w[i]
        if x < L: ax.add_patch(Rectangle((x, r), L-x, .7, fc="#e5e7eb", ec="k", hatch="//")); ax.text(x+(L-x)/2, r+.35, f"waste {L-x}", ha="center", va="center", fontsize=8)
        ax.text(L+2, r+.35, f"× {k} rolls", va="center")
    ax.set_xlim(0, L+25); ax.set_ylim(-.2, len(sol)+.2); ax.set_yticks([]); ax.set_xlabel("roll length (100)"); ax.set_title("Example 7.7: the three cutting patterns of the optimal plan (32 rolls)"); save(fname)

def setcover(Ac, chosen, fname):
    fig, ax = plt.subplots(figsize=(5.2, 4.4)); ax.imshow(Ac, cmap="Blues", vmin=0, vmax=1.6)
    for i in range(Ac.shape[0]):
        for j in range(Ac.shape[1]): ax.text(j, i, int(Ac[i, j]), ha="center", va="center")
    ax.set_xticks(range(6)); ax.set_xticklabels([f"S{j+1}" for j in range(6)]); ax.set_yticks(range(6)); ax.set_yticklabels([f"town {i+1}" for i in range(6)]); ax.grid(False)
    for j in chosen: ax.add_patch(Rectangle((j-.5, -.5), 1, 6, fill=False, ec=RED, lw=3))
    ax.set_title("P7.4  stations S1, S2, S4 (red) cover every town"); save(fname)

def experiment():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6)); ax[0].bar(["weak", "strong"], [47.2, 0.0], color=[RED, GREEN]); ax[0].set_ylabel("LP gap at the root (%)"); ax[0].set_title("Root LP gap")
    ax[1].bar(["weak", "strong"], [30.7, 1.0], color=[RED, GREEN]); ax[1].set_ylabel("branch-and-bound nodes (mean)"); ax[1].set_title("Search effort"); save("fig_p7_8.png")
