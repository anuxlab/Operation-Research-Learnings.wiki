"""Stochastic and robust optimisation toolkit for Chapter 14.
Two-stage recourse LP (extensive form), wait-and-see / EEV / VSS / EVPI, CVaR (Rockafellar-Uryasev) LP,
normal chance-constraint equivalent, box / budget / ellipsoidal robust counterparts, sample-average approximation."""
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.stats import norm

# ---------------------------------------------------------------- two-stage production problem
# first stage: x_i >= 0 (made before demand is known), cost c_i, capacity  a.x <= cap
# second stage (demand d_s): shortfall u_i bought at q_i, leftover w_i salvaged at v_i:  x_i + u_i - w_i = d_si
def recourse(x, d, q, v):
    x = np.asarray(x, float); d = np.asarray(d, float)
    return float((q * np.maximum(d - x, 0)).sum() - (v * np.maximum(x - d, 0)).sum())

def total_cost(x, d, c, q, v): return float(np.dot(c, x)) + recourse(x, d, q, v)

def two_stage(c, q, v, a, cap, D, P, cvar_alpha=None, lam=0.0):
    """Extensive-form LP. D: S x n demands, P: S probabilities. Minimises  c.x + E[recourse]  (+ lam*CVaR_alpha of total cost if given).
    Returns x, objective, scenario costs."""
    D = np.asarray(D, float); P = np.asarray(P, float); S, n = D.shape
    nv = n + 2*n*S + (1 + S if cvar_alpha is not None else 0)
    ix = lambda i: i; iu = lambda s, i: n + s*2*n + i; iw = lambda s, i: n + s*2*n + n + i; it = n + 2*n*S; ik = lambda s: it + 1 + s
    obj = np.zeros(nv); obj[:n] = c
    for s in range(S):
        for i in range(n): obj[iu(s, i)] = P[s]*q[i]; obj[iw(s, i)] = -P[s]*v[i]
    Aeq = []; beq = []
    for s in range(S):
        for i in range(n):
            r = np.zeros(nv); r[ix(i)] = 1; r[iu(s, i)] = 1; r[iw(s, i)] = -1; Aeq.append(r); beq.append(D[s, i])
    Aub = [np.concatenate([a, np.zeros(nv - n)])]; bub = [cap]
    bounds = [(0, None)]*(nv)
    if cvar_alpha is not None:
        bounds[it] = (None, None)
        # CVaR_alpha(cost) = t + 1/(1-alpha) sum p_s k_s,  k_s >= cost_s - t
        obj = (1 - lam)*obj
        obj[it] += lam
        for s in range(S): obj[ik(s)] = lam*P[s]/(1 - cvar_alpha)
        for s in range(S):
            r = np.zeros(nv); r[:n] = c
            for i in range(n): r[iu(s, i)] = q[i]; r[iw(s, i)] = -v[i]
            r[it] = -1; r[ik(s)] = -1; Aub.append(r); bub.append(0)
    res = linprog(obj, A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq, bounds=bounds, method="highs")
    x = res.x[:n]; costs = np.array([total_cost(x, D[s], c, q, v) for s in range(S)])
    return x, float(P @ costs), costs

def wait_and_see(c, q, v, a, cap, D, P):
    """Solve each scenario separately (x may adapt to the scenario) and average."""
    vals = []; xs = []
    for d in np.asarray(D, float):
        x, o, _ = two_stage(c, q, v, a, cap, [d], [1.0]); vals.append(o); xs.append(x)
    return float(np.dot(P, vals)), np.array(vals), np.array(xs)

def cvar(costs, P, alpha):
    """CVaR of a discrete distribution (Rockafellar-Uryasev), exact by LP-free sorting."""
    idx = np.argsort(costs)[::-1]; tail = 1 - alpha; acc = 0.0; mass = 0.0
    for i in idx:
        m = min(P[i], tail - mass)
        if m <= 0: break
        acc += m*costs[i]; mass += m
    return acc/tail

# ---------------------------------------------------------------- chance constraints (normal)
def normal_chance_rhs(mu, sd, alpha): return mu + norm.ppf(alpha)*sd   # P(b >= t) >= alpha  <=>  t <= mu - z sd  (use  mu - z*sd for capacity)

# ---------------------------------------------------------------- robust counterparts for  max c.x  s.t.  a.x <= b  (a in uncertainty set), other rows certain
def robust_box(c, abar, ahat, b, A2=None, b2=None, ub=None):
    n = len(c); A = [np.asarray(abar) + np.asarray(ahat)]; B = [b]       # x >= 0  =>  worst case is abar + ahat
    if A2 is not None: A += list(A2); B += list(b2)
    r = linprog(-np.asarray(c, float), A_ub=np.array(A), b_ub=B, bounds=[(0, u) for u in (ub or [None]*n)], method="highs"); return r.x, -r.fun

def robust_budget(c, abar, ahat, b, Gamma, A2=None, b2=None, ub=None):
    """Bertsimas-Sim: abar x + Gamma z + sum p_j <= b,  z + p_j >= ahat_j x_j, z,p >= 0."""
    n = len(c); nv = n + 1 + n; obj = np.zeros(nv); obj[:n] = -np.asarray(c, float)
    Aub = []; bub = []; r = np.zeros(nv); r[:n] = abar; r[n] = Gamma; r[n+1:] = 1; Aub.append(r); bub.append(b)
    for j in range(n): r = np.zeros(nv); r[j] = ahat[j]; r[n] = -1; r[n+1+j] = -1; Aub.append(r); bub.append(0)
    if A2 is not None:
        for row, bb in zip(A2, b2): r = np.zeros(nv); r[:n] = row; Aub.append(r); bub.append(bb)
    bounds = [(0, u) for u in (ub or [None]*n)] + [(0, None)]*(1 + n)
    res = linprog(obj, A_ub=np.array(Aub), b_ub=bub, bounds=bounds, method="highs"); return res.x[:n], -res.fun

def robust_ellipsoid(c, abar, Sig, Omega, b, A2=None, b2=None, ub=None, x0=None):
    """a = abar + Sig u, ||u||<=Omega  =>  abar.x + Omega ||Sig x|| <= b (second-order cone). Solved with SLSQP (convex)."""
    c = np.asarray(c, float); n = len(c); Sig = np.asarray(Sig, float)
    cons = [{"type": "ineq", "fun": lambda x: b - abar @ x - Omega*np.linalg.norm(Sig @ x)}]
    if A2 is not None:
        for row, bb in zip(A2, b2): cons.append({"type": "ineq", "fun": lambda x, row=row, bb=bb: bb - np.dot(row, x)})
    r = minimize(lambda x: -c @ x, np.ones(n)*0.5 if x0 is None else x0, constraints=cons, bounds=[(0, u) for u in (ub or [None]*n)], method="SLSQP", options={"ftol": 1e-12, "maxiter": 500}); return r.x, -r.fun

def violation_prob(x, abar, ahat, b, n=400000, seed=0):
    rng = np.random.default_rng(seed); a = abar + ahat*rng.uniform(-1, 1, (n, len(abar))); return float((a @ x > b + 1e-9).mean())
