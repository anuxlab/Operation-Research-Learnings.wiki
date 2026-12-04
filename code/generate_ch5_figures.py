"""Figures for Chapter 5 (transportation, assignment, bounded variables)."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE, save
def bip(ax, S, D, X, cost, title, snames=None, dnames=None):
    m, n = X.shape; ax.axis("off"); ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.6, max(m, n)+.2)
    ys = np.linspace(max(m, n)-.5, .5, m) if m > 1 else [max(m, n)/2]; yd = np.linspace(max(m, n)-.5, .5, n)
    for i in range(m):
        for j in range(n):
            if X[i, j] > 0:
                ax.plot([0.4, 2.6], [ys[i], yd[j]], color=BLUE, lw=0.5+X[i, j]/10, alpha=.7); ax.text(0.4+0.28*2.2, ys[i]+(yd[j]-ys[i])*0.28+.06, f"{int(X[i,j])}", ha="center", fontsize=8, color=RED, bbox=dict(fc="white", ec="none", pad=.5))
    for i in range(m): ax.text(0.2, ys[i], f"{(snames or ['S'+str(k+1) for k in range(m)])[i]}\nsupply {S[i]}", ha="center", va="center", bbox=dict(boxstyle="round", fc="#dbeafe"), fontsize=8)
    for j in range(n): ax.text(2.8, yd[j], f"{(dnames or ['D'+str(k+1) for k in range(n)])[j]}\ndemand {D[j]}", ha="center", va="center", bbox=dict(boxstyle="round", fc="#dcfce7"), fontsize=8)
    ax.set_title(title)
def f_network():
    X = np.array([[0,50,20,0],[30,0,20,0],[0,0,0,40]]); fig, ax = plt.subplots(figsize=(7.5, 4.6)); bip(ax, [70,50,40], [30,50,40,40], X, None, "Optimal shipping plan (cost 1230) — line width ∝ quantity"); save("fig05_transport_network.png")
def f_compare():
    fig, ax = plt.subplots(figsize=(6.5, 3.8)); v = [1320, 1270, 1230, 1230]; l = ["North-West\nCorner", "Least\nCost", "Vogel\n(VAM)", "Optimal\n(MODI / LP)"]
    ax.bar(l, v, color=[GREY, ORANGE, BLUE, GREEN]); [ax.text(i, x+4, str(x), ha="center") for i, x in enumerate(v)]; ax.set_ylim(1150, 1350); ax.set_ylabel("total cost"); ax.set_title("Initial BFS quality (Example 5.1–5.3)"); save("fig05_initial_methods.png")
def f_hung():
    mats = [("original", [[30,22,26,35],[29,17,27,25],[8,7,28,18],[25,16,12,10]]), ("after row reduction", [[8,0,4,13],[12,0,10,8],[1,0,21,11],[15,6,2,0]]),
            ("after column reduction", [[7,0,2,13],[11,0,8,8],[0,0,19,11],[14,6,0,0]]), ("after adjustment (δ=2)", [[5,0,0,11],[9,0,6,6],[0,2,19,11],[14,8,0,0]])]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6)); sol = {(0,2),(1,1),(2,0),(3,3)}
    for ax, (t, M) in zip(axs, mats):
        M = np.array(M); ax.imshow(M == 0, cmap="Greens", vmin=0, vmax=1.6)
        for i in range(4):
            for j in range(4): ax.text(j, i, M[i, j], ha="center", va="center", fontsize=11, weight="bold" if M[i, j] == 0 else None)
        ax.set_xticks(range(4)); ax.set_xticklabels(["M1","M2","M3","M4"]); ax.set_yticks(range(4)); ax.set_yticklabels(["J1","J2","J3","J4"]); ax.set_title(t, fontsize=10); ax.grid(False)
        if t.startswith("after adj"):
            for (i, j) in sol: ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, ec=RED, lw=3))
    fig.suptitle("Hungarian method — green = zeros; red boxes = optimal assignment (cost 61)"); save("fig05_hungarian_steps.png")
def f_bounded():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); Z = [0, 30, 42, 45]; kinds = ["start", "flip x3→upper", "pivot: x1 in, s2 out", "pivot: x2 in, s1 out"]
    ax[0].plot(range(4), Z, "o-", color=BLUE); [ax[0].annotate(k, (i, z), (i-.35, z+2.2), fontsize=8) for i, (z, k) in enumerate(zip(Z, kinds))]; ax[0].set_ylim(-3, 55); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("Z"); ax[0].set_title("Bounded simplex: a flip needs no pivot")
    names = ["x1", "x2", "x3"]; val = [3, 1, 6]; ub = [4, 5, 6]; ax[1].bar(names, ub, color="#e5e7eb", label="upper bound"); ax[1].bar(names, val, color=GREEN, label="optimal value")
    ax[1].legend(); ax[1].set_title("Optimum: x3 sits at its upper bound"); save("fig05_bounded.png")
def f_p5():
    X = np.array([[5,10,20,0],[0,20,0,25],[20,0,0,0]]); fig, ax = plt.subplots(figsize=(7.5, 4.4)); bip(ax, [35,45,20], [25,30,20,25], X, None, "P5.1  optimal plan (cost 800)"); save("fig_p5_1.png")
    X = np.array([[0,60,0,0],[0,0,40,30],[50,0,0,0]]); fig, ax = plt.subplots(figsize=(7.5, 4.4)); bip(ax, [60,70,50], [50,60,40,30], X, None, "Unbalanced problem: D4 is the dummy (cost 880)", dnames=["D1","D2","D3","dummy"]); save("fig_p5_3.png")
def f_heur():
    fig, ax = plt.subplots(figsize=(6, 3.8)); v = [208.3, 29.6, 12.0]; ax.bar(["NWC", "Least cost", "VAM"], v, color=[GREY, ORANGE, BLUE]); [ax.text(i, x+3, f"{x:.1f}%", ha="center") for i, x in enumerate(v)]
    ax.set_ylabel("mean gap to optimum (%)"); ax.set_title("P5.9: 100 random 10×10 instances"); save("fig_p5_9.png")
def f_assign2():
    P = np.array([[16,10,14,11],[14,11,15,15],[15,15,13,12],[13,12,14,15]]); fig, ax = plt.subplots(figsize=(5, 4)); ax.imshow(P, cmap="Blues")
    for i in range(4):
        for j in range(4): ax.text(j, i, P[i, j], ha="center", va="center")
    for (i, j) in [(0,0),(1,2),(2,1),(3,3)]: ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, ec=RED, lw=3))
    ax.set_xticks(range(4)); ax.set_xticklabels(["M1","M2","M3","M4"]); ax.set_yticks(range(4)); ax.set_yticklabels(["J1","J2","J3","J4"]); ax.grid(False); ax.set_title("P5.5 maximise profit: total 61"); save("fig_p5_5.png")
if __name__ == "__main__":
    for f in [f_network, f_compare, f_hung, f_bounded, f_p5, f_heur, f_assign2]: f(); print("ok", f.__name__)
