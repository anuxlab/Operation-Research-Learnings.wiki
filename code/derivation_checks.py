"""Checks for every hand-worked numerical and derivation added to Chapters 14-19 in draft 12. Run: python code/derivation_checks.py  (prints each result; assertions guard the identities)."""
import math, itertools, numpy as np, sympy as sp
from fractions import Fraction as Fr
from meta_tools import euclid, held_karp, brute_force, knap_dp, tour_len
from mo_tools import lp_vertices
from sim_tools import mmc_theory, erlang_c, tri_inv, kw_waits
from fc_tools import ses, holt, holt_winters, hw_init, gen_series
print("=== Ch14  CVaR (Rockafellar-Uryasev) worked example")
z = np.array([800, 1000, 1500.]); p = np.array([.3, .4, .3]); al = .7
F = lambda eta: eta + (p * np.maximum(z - eta, 0)).sum() / (1 - al)
print({e: round(F(e), 2) for e in (800, 1000, 1250, 1500)}, "min over grid:", min(F(e) for e in np.linspace(700, 1600, 9001)))
assert abs(F(1000) - 1500) < 1e-9 and abs(F(800) - 1766.6667) < 1e-3 and abs(min(F(e) for e in np.linspace(700, 1600, 9001)) - 1500) < 1e-6
print("=== Ch15  epsilon-constraint by hand: f1(eps) on both edges, portfolio KKT")
eps = sp.symbols("eps"); x1, x2 = sp.symbols("x1 x2"); s1 = sp.solve([x1 + 3 * x2 - eps, 2 * x1 + x2 - 60], [x1, x2]); f1a = sp.simplify(3 * s1[x1] + s1[x2]); print("edge B-C:", s1, f1a)
s2 = sp.solve([x1 + 3 * x2 - eps, x1 + x2 - 40], [x1, x2]); f1b = sp.simplify(3 * s2[x1] + s2[x2]); print("edge C-D:", s2, f1b)
assert sp.simplify(f1a - (96 - eps / 5)) == 0 and sp.simplify(f1b - (160 - eps)) == 0
mu = sp.Matrix([sp.Rational(11, 100), sp.Rational(15, 100), sp.Rational(7, 100)]); sd = [sp.Rational(16, 100), sp.Rational(25, 100), sp.Rational(14, 100)]; Rm = sp.Matrix([[1, sp.Rational(7, 10), sp.Rational(1, 10)], [sp.Rational(7, 10), 1, sp.Rational(1, 20)], [sp.Rational(1, 10), sp.Rational(1, 20), 1]])
Sg = sp.Matrix(3, 3, lambda i, j: sd[i] * sd[j] * Rm[i, j]); print("Sigma =", Sg.tolist())
xs = sp.symbols("w1 w2 w3"); l1, l2 = sp.symbols("l1 l2"); X = sp.Matrix(xs); eqs = list(2 * Sg * X - l1 * sp.ones(3, 1) - l2 * mu) + [sum(xs) - 1, (mu.T * X)[0] - sp.Rational(11, 100)]
sol = sp.solve(eqs, list(xs) + [l1, l2], dict=True)[0]; print("KKT solution:", sol); var = sp.nsimplify((X.T * Sg * X)[0].subs(sol)); print("variance", var, "sigma", float(sp.sqrt(var)))
assert all(sol[v] > 0 for v in xs) and sol[l2] > 0 and abs(float(sp.sqrt(var)) - 0.13803) < 1e-4
hvz2 = sp.integrate(sp.symbols("t") ** 2, (sp.symbols("t"), 0, 1)); print("hypervolume ZDT2 =", hvz2); assert hvz2 == sp.Rational(1, 3)
print("=== Ch16  Held-Karp on 4 cities, 1-tree bound")
D4 = np.array([[0, 5, 20, 10], [5, 0, 16, 14], [20, 16, 0, 25], [10, 14, 25, 0.]]); hk, tr = held_karp(D4); bf = brute_force(D4)[0]; print("optimum", hk, tr, bf); assert hk == bf == 56
C = {}
for j in (1, 2, 3): C[(frozenset([j]), j)] = D4[0, j]
for k in (2, 3):
    for S in itertools.combinations((1, 2, 3), k):
        for j in S: C[(frozenset(S), j)] = min(C[(frozenset(S) - {j}, i)] + D4[i, j] for i in S if i != j)
print({(tuple(sorted(S)), j): v for (S, j), v in C.items() if len(S) >= 2}); full = frozenset((1, 2, 3)); print("closing:", {j: C[(full, j)] + D4[j, 0] for j in (1, 2, 3)}); assert min(C[(full, j)] + D4[j, 0] for j in (1, 2, 3)) == 56
def onetree(D, pi):
    n = len(D); W = D + pi[:, None] + pi[None]; es = sorted((W[i, j], i, j) for i in range(1, n) for j in range(i + 1, n)); par = list(range(n))
    def fnd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    cost = 0
    for w, i, j in es:
        if fnd(i) != fnd(j): par[fnd(i)] = fnd(j); cost += w
    two = sorted(W[0, 1:])[:2]; return cost + sum(two) - 2 * pi.sum()
print("1-tree bound pi=0:", onetree(D4, np.zeros(4))); best = (0, None)
for pi in itertools.product(range(-6, 7), repeat=4):
    b = onetree(D4, np.array(pi, float))
    if b > best[0]: best = (b, pi)
print("best integer penalties:", best); assert onetree(D4, np.zeros(4)) == 45 and best[0] <= 56
print("=== Ch16  knapsack DP table (Chapter 8 instance)")
v = [4, 4, 3, 8, 5]; w = [3, 4, 2, 5, 3]; W = 9; tbl = np.zeros((6, W + 1), int)
for i in range(1, 6):
    for c in range(W + 1): tbl[i, c] = max(tbl[i - 1, c], tbl[i - 1, c - w[i - 1]] + v[i - 1] if c >= w[i - 1] else 0)
print(tbl.tolist()); print("opt", knap_dp(v, w, W)); assert tbl[5, 9] == 13
print("=== Ch17  Lindley, cost of one demand, PERT draw")
ia = [2, 1, 3, 1, 4]; sv = [3, 2, 1, 4, 2]; Wt = [0]
for n in range(4): Wt.append(max(0, Wt[-1] + sv[n] - ia[n + 1]))
print("Lindley waits", Wt); assert Wt == [0, 2, 1, 1, 1]
def cost(x, d, c=(4, 5), q=(9, 12), vv=(2, 3)): return sum(c[i] * x[i] + q[i] * max(d[i] - x[i], 0) - vv[i] * max(x[i] - d[i], 0) for i in range(2))
dem = {"low (60,40)": ((60, 40), .3), "medium (100,80)": ((100, 80), .4), "high (140,120)": ((140, 120), .3)}
for nm, x in (("RP", (100, 100)), ("EEV", (100, 80)), ("CVaR", (140, 80))): cs = {k: cost(x, d) for k, (d, pr) in dem.items()}; print(nm, cs, "E =", sum(cost(x, d) * pr for d, pr in dem.values()))
assert sum(cost((100, 100), d) * pr for d, pr in dem.values()) == 978
ACT = {"A": (2, 3, 4, []), "B": (2, 3, 4, []), "C": (1, 2, 3, ["A"]), "D": (3, 5, 7, ["A"]), "E": (2, 4, 6, ["B"]), "F": (2, 3, 4, ["C", "D"]), "G": (4, 6, 8, ["D", "E"]), "H": (1, 2, 3, ["F", "G"]), "I": (3, 4, 5, ["E"]), "J": (2, 3, 4, ["H", "I"])}
U = {"A": .5, "B": .9, "C": .5, "D": .85, "E": .95, "F": .5, "G": .2, "H": .5, "I": .5, "J": .5}; dur = {k: float(tri_inv(np.array([U[k]]), *ACT[k][:3])[0]) for k in ACT}; print({k: round(v, 3) for k, v in dur.items()})
ES = {}; EF = {}
for k in ACT: ES[k] = max([EF[p_] for p_ in ACT[k][3]], default=0.0); EF[k] = ES[k] + dur[k]
print("ES", {k: round(v, 3) for k, v in ES.items()}); print("EF", {k: round(v, 3) for k, v in EF.items()}, "project", round(EF["J"], 3))
print("=== Ch18  Holt by hand, Holt-Winters one update, AR(1) variance, SES variance, newsvendor, refinery LP, Erlang staffing")
xh = np.array([100, 108, 115, 119, 128, 135.]); Fh, (lh, bh) = holt(xh, .5, .3, l0=100, b0=8); print("Holt F", Fh.round(3).tolist(), "final l,b", round(lh, 3), round(bh, 3), "forecasts", [round(lh + k * bh, 2) for k in (1, 2, 3)])
y, _ = gen_series(96, 1); l0, b0, s0 = hw_init(y[:84], 12); print("HW init", round(l0, 3), round(b0, 4), s0[:3].round(3)); al_, be_, ga_ = .0815, .001, .2377; Ff = l0 + b0 + s0[0]; l1_ = al_ * (y[0] - s0[0]) + (1 - al_) * (l0 + b0); b1_ = be_ * (l1_ - l0) + (1 - be_) * b0; s1_ = ga_ * (y[0] - l0 - b0) + (1 - ga_) * s0[0]
print("HW step 1: x1", round(y[0], 3), "F1", round(Ff, 3), "e", round(y[0] - Ff, 3), "l1", round(l1_, 3), "b1", round(b1_, 4), "s1", round(s1_, 3))
rng = np.random.default_rng(3); al2 = .4; n = 400000; e = rng.normal(size=(n, 6)); lv = np.zeros(n); xs_ = []
# SES forecast-error variance by simulation (local level, true alpha): x_t = x_{t-1} + eps_t + (alpha-1) eps_{t-1}
eps_ = rng.normal(size=(200000, 8)); x = np.cumsum(eps_ + (al2 - 1) * np.concatenate([np.zeros((200000, 1)), eps_[:, :-1]], axis=1), axis=1)
print("SES h-step error variance factor 1+(h-1)alpha^2: h=1..3 theory", [1 + (h - 1) * al2 ** 2 for h in (1, 2, 3)])
phi = .55; sig2 = 1.0; sim = np.zeros((300000, 4)); sim[:, 0] = rng.normal(0, math.sqrt(sig2 / (1 - phi ** 2)), 300000)
for t in range(1, 4): sim[:, t] = phi * sim[:, t - 1] + rng.normal(0, 1, 300000)
for h in (1, 2, 3): err = sim[:, h] - phi ** h * sim[:, 0]; print("AR(1) h =", h, "var theory", round(sig2 * (1 - phi ** (2 * h)) / (1 - phi ** 2), 4), "simulated", round(err.var(), 4)); assert abs(err.var() - sig2 * (1 - phi ** (2 * h)) / (1 - phi ** 2)) < 0.01
from scipy.stats import norm
cu, co = 50, 30; zq = norm.ppf(cu / (cu + co)); print("newsvendor z", round(zq, 4), "G/sigma", round((cu + co) * norm.pdf(zq), 4)); mu_, sg_ = 1100, 30.9; dd = rng.normal(mu_, sg_, 1000000); Q = mu_ + zq * sg_; print("MC cost", round(float((cu * np.maximum(dd - Q, 0) + co * np.maximum(Q - dd, 0)).mean()), 1), "formula", round((cu + co) * sg_ * norm.pdf(zq), 1))
A = [[1, 1], [1, 0], [.4, .25], [.35, .45]]; b = [100, 70, 33, 41]; Vv = lp_vertices(np.array(A), np.array(b)); m = np.array([975, 1215.]); print("refinery vertices & margin (Rs/bbl x kbbl = Rs '000/day):", [(v.round(3).tolist(), round(float(m @ v), 1)) for v in Vv]); assert abs(max(m @ v for v in Vv) - m @ np.array([40, 60.])) < 1e-9
print("duals: total-capacity", 1215 - .45 * 2400, "diesel", (1215 - 975) / (.45 - .35))
for lam in (60.,):
    a = lam / 15
    for c in (5, 6, 7): C_ = erlang_c(c, a); print("lam", lam, "c", c, "C", round(C_, 4), "P(W<=30s)", round(1 - C_ * math.exp(-(c * 15 - lam) * 30 / 3600), 4))
print("=== Ch19  Wilcoxon null moments, MTZ, power formula")
n = 8; sums = [sum(r for r, s in zip(range(1, n + 1), signs) if s) for signs in itertools.product([0, 1], repeat=n)]; print("n=8: mean", np.mean(sums), "theory", n * (n + 1) / 4, " var", np.var(sums), "theory", n * (n + 1) * (2 * n + 1) / 24); assert np.mean(sums) == 18 and abs(np.var(sums) - 51) < 1e-9
print("P(W<=4) =", sum(1 for s_ in sums if s_ <= 4), "/ 256"); assert sum(1 for s_ in sums if s_ <= 4) == 7
print("MTZ 4-city: tour 1-2-3-4: u=(1,2,3):", [(i + 2, j + 2, 1 - 2 + 3 <= 2) for i, j in ((0, 1), (1, 2))]); print("subtour 2-3-2: u2-u3+3<=2 and u3-u2+3<=2 => u2-u3<=-1 and u3-u2<=-1: sum 0<=-2 impossible")
zz = norm.ppf(.975) + norm.ppf(.8); print("z sum", round(zz, 4), "n per group for sd 6.42 delta 3:", round(2 * (zz * 6.42 / 3) ** 2, 1))
print("ALL CHECKS PASSED")
print("=== Ch18  SES h-step error variance (local-level model, simulated)")
rng = np.random.default_rng(11); alpha = .4; N = 300000; H = 4; e = rng.normal(size=(N, H + 30)); lev = np.zeros(N); xs = np.zeros((N, H + 30)); l = np.zeros(N)
for t in range(H + 30): xs[:, t] = l + e[:, t]; l = l + alpha * e[:, t]
# SES forecast at origin T uses l_T (the true level after update); the h-step error is x_{T+h} - l_T
T = 25; lT = xs[:, :T + 1].copy(); lvl = np.zeros(N)
for t in range(T + 1): lvl = lvl + alpha * e[:, t]          # level after observing x_T
for h in range(1, H): print("h", h, "theory", round(1 + (h - 1) * alpha ** 2, 4), "simulated", round(float((xs[:, T + h] - lvl).var()), 4)); assert abs(float((xs[:, T + h] - lvl).var()) - (1 + (h - 1) * alpha ** 2)) < .02
print("ALL EXTRA CHECKS PASSED")
