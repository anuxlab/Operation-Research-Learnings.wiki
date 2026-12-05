"""P7.8: weak (aggregated big-M) vs strong (x_ij <= y_i) facility-location formulations: LP bound quality and MIP effort. SciPy milp (HiGHS)."""
import numpy as np, time
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
def build(f, C, strong):
    m, n = C.shape; nv = m+m*n; c = np.concatenate([f, C.ravel()]); Aeq = []; Aub = []
    for j in range(n): r = np.zeros(nv); r[[m+i*n+j for i in range(m)]] = 1; Aeq.append(r)
    for i in range(m):
        if strong:
            for j in range(n): r = np.zeros(nv); r[m+i*n+j] = 1; r[i] = -1; Aub.append(r)
        else: r = np.zeros(nv); r[m+i*n:m+(i+1)*n] = 1; r[i] = -n; Aub.append(r)
    return c, np.array(Aub), np.array(Aeq), m, n, nv
rng = np.random.default_rng(5); rows = {False: [], True: []}
for t in range(10):
    m, n = 12, 40; P = rng.uniform(0, 100, (m, 2)); Q = rng.uniform(0, 100, (n, 2)); C = np.round(np.linalg.norm(P[:, None]-Q[None], axis=2)/4); f = rng.integers(60, 120, m).astype(float)
    for strong in (False, True):
        c, Aub, Aeq, m_, n_, nv = build(f, C, strong); rl = linprog(c, A_ub=Aub, b_ub=np.zeros(len(Aub)), A_eq=Aeq, b_eq=np.ones(n), bounds=[(0, 1)]*nv, method="highs")
        t0 = time.perf_counter(); r = milp(c, constraints=[LinearConstraint(Aub, -np.inf, 0), LinearConstraint(Aeq, 1, 1)], integrality=[1]*m_+[0]*(m_*n_), bounds=Bounds(0, 1)); dt = time.perf_counter()-t0
        rows[strong].append((100*(r.fun-rl.fun)/r.fun, getattr(r, "mip_node_count", -1), dt, r.fun))
for strong in (False, True):
    a = np.array(rows[strong]); print("strong" if strong else "weak  ", "LP gap %.1f%% (max %.1f%%) | nodes mean %.1f (max %d) | time %.3fs" % (a[:, 0].mean(), a[:, 0].max(), a[:, 1].mean(), a[:, 1].max(), a[:, 2].mean()))
print("same optimum on every instance:", all(abs(a[3]-b[3]) < 1e-6 for a, b in zip(rows[False], rows[True])))
