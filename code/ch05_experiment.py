"""P5.10: heuristic gaps and assignment-vs-LP timing (seed 11)."""
import numpy as np, time
from scipy.optimize import linprog, linear_sum_assignment
from transport import nwc, least_cost, vam, total
def lp(cost, S, D):
    m, n = len(S), len(D); Aeq = []
    for i in range(m): r = np.zeros(m*n); r[i*n:(i+1)*n] = 1; Aeq.append(r)
    for j in range(n): r = np.zeros(m*n); r[j::n] = 1; Aeq.append(r)
    return linprog(np.array(cost, float).ravel(), A_eq=Aeq, b_eq=list(S)+list(D), method="highs").fun
rng = np.random.default_rng(11); gaps = {"NWC": [], "LCM": [], "VAM": []}
for t in range(100):
    m = n = 10; C = rng.integers(1, 50, (m, n)); S = rng.integers(5, 30, m); D = rng.multinomial(int(S.sum()), np.ones(n)/n); opt = lp(C, S, D)
    gaps["NWC"].append(100*(total(C, nwc(list(S), list(D))[0])-opt)/opt); gaps["LCM"].append(100*(total(C, least_cost(C, list(S), list(D))[0])-opt)/opt); gaps["VAM"].append(100*(total(C, vam(C, list(S), list(D))[0])-opt)/opt)
print({k: (round(float(np.mean(v)), 1), round(float(np.max(v)), 1)) for k, v in gaps.items()})
for n in (50, 100, 200):
    C = rng.integers(1, 100, (n, n)); t0 = time.perf_counter(); r, c = linear_sum_assignment(C); t1 = time.perf_counter()
    A = np.zeros((2*n, n*n))
    for i in range(n): A[i, i*n:(i+1)*n] = 1
    for j in range(n): A[n+j, j::n] = 1
    r2 = linprog(C.ravel().astype(float), A_eq=A, b_eq=np.ones(2*n), method="highs"); t2 = time.perf_counter()
    print(n, C[r, c].sum(), round(r2.fun), "assignment %.4fs, LP %.4fs" % (t1-t0, t2-t1))
