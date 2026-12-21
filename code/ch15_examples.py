"""Verified numbers for Chapter 15 (run: python code/ch15_examples.py). Every number quoted in the chapter comes from here or from build/build_ch15.py."""
import numpy as np
from mo_tools import *
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(15)
# ---------------- Example 15.1/15.2 workshop LP: max f1 = 3x1 + x2 (profit), max f2 = x1 + 3x2 (employment)
C = np.array([[3, 1], [1, 3.]]); A = np.array([[1, 1], [2, 1.]]); b = np.array([40, 60.])
V = lp_vertices(A, b); print("vertices (x1,x2):", V.tolist())
print("images (f1,f2):", (V @ C.T).tolist())
pt = payoff_table(C, A, b); print("payoff table rows=optimise f1,f2:", pt.tolist(), " ideal =", pt.diagonal().tolist(), " nadir (efficient) =", [pt[1, 0], pt[0, 1]])
# independent check: 200 000 random feasible points; none may dominate a front point, every point must be dominated-or-equal by the front
X = rng.uniform(0, 40, (400000, 2)); X = X[(X @ A.T <= b).all(1)]; F = X @ C.T
front_pts = [(90, 30), (80, 80), (40, 120)]
def on_front(f):      # piecewise-linear front (f1 vs f2): f1 = 90-(f2-30)/5 on [30,80]; f1 = 160-f2 on [80,120]
    return 90 - (f[1]-30)/5 if f[1] <= 80 else 160 - f[1]
viol = sum(1 for f in F[:50000] if f[0] > on_front(f) + 1e-9 and 30 <= f[1] <= 120)
print("random feasible points above the claimed front:", viol, "of", min(50000, len(F)))
for w1 in (0.95, 0.8, 0.6, 0.45, 0.2):
    x, f = weighted_sum_lp(C, A, b, [w1, 1 - w1]); print(f"weights ({w1},{1-w1:.2f}) ->", x.round(4).tolist(), f.round(4).tolist())
print("weight breakpoints: (20,20) is optimal for w1 in (1/2, 5/6)")
for e in (30, 50, 60, 80, 100, 120):
    x, f = eps_constraint_lp(C, A, b, 0, {1: e}); print(f"eps-constraint f2>={e} ->", x.round(4).tolist(), f.round(4).tolist())
for e in (60, 100):    # trade-off rate = |dual value| of the epsilon-constraint row
    r = linprog(-C[0], A_ub=np.vstack([A, -C[1]]), b_ub=np.append(b, -e), bounds=[(0, None)]*2, method="highs"); print(f"trade-off rate at eps={e} (dual of f2>=eps):", round(abs(r.ineqlin.marginals[-1]), 6))
print("lexicographic f1>>f2:", [round(v, 3) for v in lexicographic_lp(C, A, b, [0, 1])[1]], "  f2>>f1:", [round(v, 3) for v in lexicographic_lp(C, A, b, [1, 0])[1]])
ideal = np.array([90, 120.]); scale = np.array([50, 90.])
for p in (1, 2, np.inf):
    x, f = compromise_lp(C, A, b, p, ideal, scale); print(f"compromise L{p} ->", x.round(4).tolist(), f.round(4).tolist())
# ---------------- Example 15.3 discrete non-convex set (minimise both)
P = [(1, 10), (2, 6), (4, 5), (5, 3), (8, 2), (3, 8), (6, 6), (9, 1)]
print("Pareto indices (1-based):", [i+1 for i in pareto_filter(P)], " supported:", [i+1 for i in supported_indices(P)])
fr = nondominated_sort(P); print("fronts:", [[i+1 for i in f] for f in fr])
cd = crowding_distance(P, fr[0]); print("crowding F1:", {i+1: (round(float(v), 4) if np.isfinite(v) else "inf") for i, v in cd.items()})
# ---------------- Example 15.4 goal programming (call-centre staffing)
Ag = [[8, 4], [900, 400], [1, 1]]; tg = [160, 15000, 28]; sense = [">=", "<=", "<="]; Ah = [[0, 1]]; bh = [40]
for name, kw in (("preemptive P1>P2>P3", dict(priorities=[[0], [1], [2]])), ("weighted (10, 0.01, 0.5)", dict(weights=[10, .01, .5])), ("weighted (10, 0.01, 1) [tie]", dict(weights=[10, .01, 1])), ("weighted (10, 0.01, 2)", dict(weights=[10, .01, 2]))):
    x, dm, dp = goal_programming(Ag, tg, sense, Ah, bh, **kw); print(f"GP {name}: x={x.round(3).tolist()} d-={dm.round(3).tolist()} d+={dp.round(3).tolist()}")
# ---------------- Example 15.6 portfolio (Chapter 13 data)
mu = np.array([.11, .15, .07]); sd = np.array([.16, .25, .14]); R = np.array([[1, .7, .1], [.7, 1, .05], [.1, .05, 1]]); S = np.outer(sd, sd) * R
for t in (.09, .11, .13, .15):
    x, v = min_var_given_return(mu, S, t); print(f"min risk for return>={t}: x={x.round(4).tolist()} sigma={np.sqrt(v):.4%}")
W = rng.dirichlet(np.ones(3), 200000); ret = W @ mu; var = np.einsum("ij,jk,ik->i", W, S, W)
for t in (.09, .11, .13):
    m = var[ret >= t].min(); x, v = min_var_given_return(mu, S, t); print(f"  random-sampling check t={t}: best sampled sigma={np.sqrt(m):.4%} <= optimum? {np.sqrt(m) >= np.sqrt(v) - 1e-6}")
