"""Experiment-methodology tools for Chapter 19: exact TSP by MILP (MTZ), multiple-comparison corrections, effect sizes, bootstrap, power,
shifted geometric mean, reproducibility helpers. NumPy/SciPy only."""
import hashlib, platform, sys, math, json, numpy as np
from scipy import stats
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

# ------------------------------------------------------------------ exact TSP: Miller-Tucker-Zemlin formulation solved with HiGHS (scipy.optimize.milp)
def tsp_mtz(D, time_limit=60.0, mip_rel_gap=0.0):
    """min sum d_ij x_ij; each city left and entered once; MTZ subtour elimination u_i - u_j + (n-1) x_ij <= n-2. Returns dict(status, length, bound, gap, tour)."""
    n = len(D); idx = {}; k = 0
    for i in range(n):
        for j in range(n):
            if i != j: idx[(i, j)] = k; k += 1
    nx = k; nv = nx + n - 1; c = np.zeros(nv)
    for (i, j), v in idx.items(): c[v] = D[i, j]
    A = lil_matrix((2 * n + (n - 1) * (n - 2), nv)); lb = []; ub = []; r = 0
    for i in range(n):
        for j in range(n):
            if i != j: A[r, idx[(i, j)]] = 1
        lb.append(1); ub.append(1); r += 1
    for j in range(n):
        for i in range(n):
            if i != j: A[r, idx[(i, j)]] = 1
        lb.append(1); ub.append(1); r += 1
    for i in range(1, n):
        for j in range(1, n):
            if i != j: A[r, nx + i - 1] = 1; A[r, nx + j - 1] = -1; A[r, idx[(i, j)]] = n - 1; lb.append(-np.inf); ub.append(n - 2); r += 1
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=np.concatenate([np.ones(nx), np.zeros(n - 1)]),
               bounds=Bounds(np.concatenate([np.zeros(nx), np.ones(n - 1)]), np.concatenate([np.ones(nx), np.full(n - 1, n - 1)])), options=dict(time_limit=time_limit, mip_rel_gap=mip_rel_gap))
    out = dict(status=int(res.status), message=res.message, length=None if res.x is None else float(res.fun), bound=getattr(res, "mip_dual_bound", None), gap=getattr(res, "mip_gap", None), tour=None)
    if res.x is not None:
        succ = {i: j for (i, j), v in idx.items() if res.x[v] > 0.5}; t = [0]
        while len(t) < n: t.append(succ[t[-1]])
        out["tour"] = t
    return out

# ------------------------------------------------------------------ multiple comparisons (p-value adjustment)
def bonferroni(p): p = np.asarray(p, float); return np.minimum(1, p * len(p))
def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(o): run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj
def benjamini_hochberg(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)[::-1]; adj = np.empty(m); run = 1.0
    for rank, i in enumerate(o): k = m - rank; run = min(run, p[i] * m / k); adj[i] = run
    return adj

# ------------------------------------------------------------------ effect sizes and resampling
def vargha_delaney_a12(x, y):
    """P(X > Y) + 0.5 P(X = Y).  For minimisation, A12 < 0.5 means X (smaller values) is better."""
    x = np.asarray(x, float); y = np.asarray(y, float); gt = (x[:, None] > y[None]).sum(); eq = (x[:, None] == y[None]).sum(); return float((gt + 0.5 * eq) / (len(x) * len(y)))
def cliffs_delta(x, y): return 2 * vargha_delaney_a12(x, y) - 1
def bootstrap_ci(x, stat=np.mean, B=5000, conf=0.95, rng=None):
    rng = rng or np.random.default_rng(0); x = np.asarray(x); s = np.array([stat(rng.choice(x, len(x))) for _ in range(B)]); a = (1 - conf) / 2; return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))
def wilson_ci(k, n, conf=0.95):
    z = stats.norm.ppf((1 + conf) / 2); p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
def n_per_group(sd, delta, alpha=0.05, power=0.8): z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power); return 2 * (z * sd / delta) ** 2
def shifted_geomean(t, shift=10.0): t = np.asarray(t, float); return float(np.exp(np.mean(np.log(t + shift))) - shift)

# ------------------------------------------------------------------ reproducibility
def spawn_seeds(master, n): return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(master).spawn(n)]
def sha256_array(a): a = np.ascontiguousarray(np.asarray(a, dtype=np.float64)); return hashlib.sha256(a.tobytes()).hexdigest()
def environment_manifest():
    import scipy
    m = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__)
    try: import statsmodels; m["statsmodels"] = statsmodels.__version__
    except Exception: pass
    try: import matplotlib; m["matplotlib"] = matplotlib.__version__
    except Exception: pass
    return m
