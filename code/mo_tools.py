"""Multiobjective optimisation tools for Chapter 15 (NumPy/SciPy only).
Conventions: LP feasible set is {x >= 0 : A x <= b}; objectives are rows of C (2 x n) and are MAXIMISED
unless a function says otherwise. Discrete helpers take points as (f1, f2) to be MINIMISED."""
import itertools, numpy as np
from scipy.optimize import linprog, minimize

# ------------------------------------------------------------------ dominance (minimisation)
def dominates(a, b, tol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all(a <= b + tol) and np.any(a < b - tol))

def pareto_filter(P):
    """indices of non-dominated points (minimisation)"""
    return [i for i, p in enumerate(P) if not any(dominates(q, p) for j, q in enumerate(P) if j != i)]

def nondominated_sort(P):
    """fast non-dominated sorting (NSGA-II): list of fronts (lists of indices)"""
    n = len(P); S = [[] for _ in range(n)]; cnt = [0]*n; fronts = [[]]
    for p in range(n):
        for q in range(n):
            if dominates(P[p], P[q]): S[p].append(q)
            elif dominates(P[q], P[p]): cnt[p] += 1
        if cnt[p] == 0: fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0: nxt.append(q)
        i += 1; fronts.append(nxt)
    return fronts[:-1]

def crowding_distance(P, front):
    P = np.asarray(P, float); d = {i: 0.0 for i in front}
    for k in range(P.shape[1]):
        order = sorted(front, key=lambda i: P[i, k]); rng = P[order[-1], k] - P[order[0], k]
        d[order[0]] = d[order[-1]] = np.inf
        for t in range(1, len(order) - 1):
            if rng > 0: d[order[t]] += (P[order[t+1], k] - P[order[t-1], k]) / rng
    return d

def supported_indices(P):
    """indices of points that minimise some strictly positive weighted sum (found on the lower-left convex hull)"""
    P = np.asarray(P, float); out = set()
    for th in np.linspace(1e-6, np.pi/2 - 1e-6, 20001):
        w = np.array([np.cos(th), np.sin(th)]); v = P @ w; m = v.min()
        out.update(np.where(v <= m + 1e-12)[0].tolist())
    return sorted(out)

# ------------------------------------------------------------------ LP machinery
def lp_vertices(A, b):
    """all vertices of {x>=0, Ax<=b} in the plane / small dimension, by intersecting constraint pairs"""
    A = np.asarray(A, float); b = np.asarray(b, float); n = A.shape[1]
    G = np.vstack([A, -np.eye(n)]); h = np.concatenate([b, np.zeros(n)]); V = []
    for idx in itertools.combinations(range(len(G)), n):
        M = G[list(idx)]
        if abs(np.linalg.det(M)) < 1e-12: continue
        x = np.linalg.solve(M, h[list(idx)])
        if np.all(G @ x <= h + 1e-9) and not any(np.allclose(x, v) for v in V): V.append(x)
    return np.array(V)

def weighted_sum_lp(C, A, b, w):
    C = np.asarray(C, float); r = linprog(-(np.asarray(w, float) @ C), A_ub=A, b_ub=b, bounds=[(0, None)]*C.shape[1], method="highs")
    return r.x, C @ r.x

def eps_constraint_lp(C, A, b, k, eps):
    """maximise f_k  s.t.  f_j >= eps_j (j != k).  eps: dict {j: value}"""
    C = np.asarray(C, float); Au = [list(r) for r in A]; bu = list(b)
    for j, e in eps.items(): Au.append(list(-C[j])); bu.append(-e)
    r = linprog(-C[k], A_ub=Au, b_ub=bu, bounds=[(0, None)]*C.shape[1], method="highs")
    return (r.x, C @ r.x) if r.status == 0 else (None, None)

def payoff_table(C, A, b):
    C = np.asarray(C, float); rows = []
    for k in range(C.shape[0]):
        x, _ = weighted_sum_lp(C, A, b, np.eye(C.shape[0])[k]); rows.append(C @ x)
    return np.array(rows)

def lexicographic_lp(C, A, b, order, tol=1e-9):
    """maximise objectives in the given priority order, freezing each optimum as a constraint"""
    C = np.asarray(C, float); Au = [list(r) for r in A]; bu = list(b); x = None; vals = []
    for k in order:
        r = linprog(-C[k], A_ub=Au, b_ub=bu, bounds=[(0, None)]*C.shape[1], method="highs"); x = r.x; vals.append(-r.fun)
        Au.append(list(-C[k])); bu.append(-(-r.fun) + tol)
    return x, C @ x, vals

def goal_programming(Ag, tg, sense, A_hard, b_hard, weights=None, priorities=None, ub=None):
    """Goals:  Ag_i x + d-_i - d+_i = tg_i.  sense_i in {'>=','<=','='}: which deviation is unwanted
    (>=: under-achievement d-, <=: over-achievement d+, '=': both).
    weights: list of per-goal weights (weighted GP, one LP).  priorities: list of lists of goal indices (preemptive, sequential LPs).
    returns x, d-, d+."""
    Ag = np.asarray(Ag, float); m, n = Ag.shape; N = n + 2*m
    Aeq = np.hstack([Ag, np.eye(m), -np.eye(m)]); beq = np.asarray(tg, float)
    Aub = np.hstack([np.asarray(A_hard, float), np.zeros((len(b_hard), 2*m))]); bub = np.asarray(b_hard, float)
    bounds = [(0, ub[j] if ub else None) for j in range(n)] + [(0, None)]*(2*m)
    def pen(i):
        v = np.zeros(N)
        if sense[i] in (">=", "="): v[n+i] = 1
        if sense[i] in ("<=", "="): v[n+m+i] = 1
        return v
    if weights is not None:
        c = sum(weights[i]*pen(i) for i in range(m)); r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
        z = r.x
    else:
        Ae, be = Aeq, beq
        for level in priorities:
            c = sum(pen(i) for i in level); r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Ae, b_eq=be, bounds=bounds, method="highs")
            z = r.x; Ae = np.vstack([Ae, c]); be = np.append(be, r.fun)      # freeze this level's total deviation
    return z[:n], z[n:n+m], z[n+m:]

def compromise_lp(C, A, b, p, ideal, scale=None, eps=None):
    """min  L_p distance to the ideal point for maximised objectives. p in {1, 2, inf}."""
    C = np.asarray(C, float); K, n = C.shape; ideal = np.asarray(ideal, float)
    s = np.ones(K) if scale is None else np.asarray(scale, float)           # s_k = f_k^ideal - f_k^nadir  (normaliser)
    g = lambda x: (ideal - C @ x) / s                                          # normalised shortfalls, >= 0 on feasible set
    if p == 1:
        r = linprog(-(C / s[:, None]).sum(0), A_ub=A, b_ub=b, bounds=[(0, None)]*n, method="highs"); x = r.x
    elif p == np.inf:
        c = np.zeros(n+1); c[-1] = 1; Au = [list(row) + [0] for row in A]; bu = list(b)
        for k in range(K): Au.append(list(-C[k]/s[k]) + [-1]); bu.append(-ideal[k]/s[k])     # (ideal-f)/s <= t
        r = linprog(c, A_ub=Au, b_ub=bu, bounds=[(0, None)]*n + [(0, None)], method="highs"); x = r.x[:n]
    else:
        cons = [{"type": "ineq", "fun": (lambda x, i=i: b[i] - A[i] @ x)} for i in range(len(b))]
        x0 = linprog(np.zeros(n), A_ub=A, b_ub=b, bounds=[(0, None)]*n, method="highs").x
        r = minimize(lambda x: np.sum(g(x)**2), x0, constraints=cons, bounds=[(0, None)]*n, method="SLSQP", options={"ftol": 1e-14, "maxiter": 500}); x = r.x
    return x, C @ x

# ------------------------------------------------------------------ portfolio (Chapter 13 data)
def min_var_given_return(mu, S, target):
    n = len(mu); x0 = np.ones(n)/n
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1}, {"type": "ineq", "fun": lambda x: mu @ x - target}]
    r = minimize(lambda x: x @ S @ x, x0, jac=lambda x: 2*S @ x, bounds=[(0, 1)]*n, constraints=cons, method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    return r.x, float(r.x @ S @ r.x)

def max_return_given_var(mu, S, vmax):
    n = len(mu); x0 = np.ones(n)/n
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1}, {"type": "ineq", "fun": lambda x: vmax - x @ S @ x}]
    r = minimize(lambda x: -mu @ x, x0, jac=lambda x: -mu, bounds=[(0, 1)]*n, constraints=cons, method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    return r.x, float(mu @ r.x)
