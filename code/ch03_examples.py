"""Chapter 3 worked examples: graphical LP, BFS enumeration, pivoting, sensitivity, PuLP model."""
import itertools
import numpy as np
from scipy.optimize import linprog
import pulp
np.set_printoptions(precision=4, suppress=True)

# ---- LC-1: furniture problem with SciPy/HiGHS
c = np.array([50, 40.]); A = np.array([[2,1],[1,1],[1,0]], float); b = np.array([100, 80, 40.])
r = linprog(-c, A_ub=A, b_ub=b, method="highs")
print("SciPy: x* =", r.x, " Z* =", -r.fun, " slack =", r.slack, " shadow prices =", -r.ineqlin.marginals)

# ---- same model in PuLP (modelling layer + CBC)
m = pulp.LpProblem("furniture", pulp.LpMaximize)
T = pulp.LpVariable("T", lowBound=0); C = pulp.LpVariable("C", lowBound=0)
m += 50*T + 40*C
m += 2*T + C <= 100, "carpentry"; m += T + C <= 80, "finishing"; m += T <= 40, "demand"
m.solve(pulp.PULP_CBC_CMD(msg=0))
print("PuLP :", pulp.LpStatus[m.status], T.value(), C.value(), pulp.value(m.objective), {k: v.pi for k, v in m.constraints.items()})

# ---- LC-3: enumerate all basic solutions of the standard form
As = np.array([[2,1,1,0,0],[1,1,0,1,0],[1,0,0,0,1]], float); bs = np.array([100,80,40.]); cs = np.array([50,40,0,0,0.])
names = ["T","C","s1","s2","s3"]
print("\nBasis          solution (T,C,s1,s2,s3)        status      Z")
for B in itertools.combinations(range(5), 3):
    M = As[:, B]
    if abs(np.linalg.det(M)) < 1e-9: print([names[i] for i in B], "singular"); continue
    x = np.zeros(5); x[list(B)] = np.linalg.solve(M, bs)
    print("%-14s %-30s %-10s %6.0f" % ([names[i] for i in B], x, "feasible" if x.min() >= -1e-9 else "infeasible", cs@x))

# ---- LC-4: two pivots on the augmented matrix [A | b]
def pivot(Tb, r, k):
    Tb = Tb.copy(); Tb[r] /= Tb[r, k]
    for i in range(Tb.shape[0]):
        if i != r: Tb[i] -= Tb[i, k]*Tb[r]
    return Tb
Tb = np.hstack([As, bs.reshape(-1,1)]); print("\nstart\n", Tb)
Tb = pivot(Tb, 2, 0); print("pivot (row3, T)\n", Tb)
Tb = pivot(Tb, 0, 1); print("pivot (row1, C)\n", Tb)

# ---- LC-2: minimisation example
r = linprog([3,2], A_ub=[[-2,-1],[-1,-3]], b_ub=[-10,-15], method="highs")
print("\nmin problem x* =", r.x, "Z* =", r.fun, "duals =", -r.ineqlin.marginals)
