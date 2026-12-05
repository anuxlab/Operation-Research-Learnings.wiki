"""Chapter 7 verification: B&B, knapsack, logic constraints, facility location, Gomory, TSP, cutting stock, set covering (SciPy milp)."""
import itertools, numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
np.set_printoptions(precision=4, suppress=True)
def solve_milp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, integrality=None, bounds=None, maximize=False):
    n = len(c); cons = []
    if A_ub is not None: cons.append(LinearConstraint(np.array(A_ub, float), -np.inf, np.array(b_ub, float)))
    if A_eq is not None: cons.append(LinearConstraint(np.array(A_eq, float), np.array(b_eq, float), np.array(b_eq, float)))
    sg = -1 if maximize else 1
    r = milp(sg*np.array(c, float), constraints=cons, integrality=np.array(integrality if integrality is not None else [1]*n), bounds=bounds if bounds is not None else Bounds(0, np.inf))
    return r, sg*r.fun

# 7.1 Winston B&B problem
r, z = solve_milp([8,5], A_ub=[[1,1],[9,5]], b_ub=[6,45], maximize=True); print("Ex7.1 ILP:", r.x.round(6), z)
# 7.3 capital budgeting with logic
npv = [14, 11, 9, 8, 6, 5]; cost = [6, 5, 4, 3, 2, 2]; B = 14
best = []
for s in itertools.product([0,1], repeat=6):
    if sum(c*x for c, x in zip(cost, s)) > B: continue
    if s[0] + s[1] > 1: continue            # P1, P2 mutually exclusive
    if s[2] > s[0]: continue                 # P3 requires P1
    if sum(s) > 4: continue                  # at most 4 projects
    best.append((sum(v*x for v, x in zip(npv, s)), s))
best.sort(reverse=True); print("Ex7.3 top plans:", best[:4], "| feasible plans:", len(best))
A_ub = [cost, [1,1,0,0,0,0], [-1,0,1,0,0,0], [1,1,1,1,1,1]]; b_ub = [B, 1, 0, 4]
r, z = solve_milp(npv, A_ub=A_ub, b_ub=b_ub, bounds=Bounds(0, 1), maximize=True); print("   milp:", r.x.round(6), z)
rl = linprog([-v for v in npv], A_ub=A_ub, b_ub=b_ub, bounds=[(0,1)]*6, method="highs"); print("   LP relaxation:", rl.x.round(4), -rl.fun)
# 7.4 facility location, 3 sites, 4 customers
f = [20, 25, 18]; cij = np.array([[10, 14, 22, 30], [24, 12, 11, 16], [28, 25, 9, 12]]); m, n = 3, 4
def fl(strong):
    nv = m + m*n; c = list(f) + list(cij.ravel()); Aeq = []; beq = []; Aub = []; bub = []
    for j in range(n): r_ = np.zeros(nv); r_[[m+i*n+j for i in range(m)]] = 1; Aeq.append(r_); beq.append(1)
    if strong:
        for i in range(m):
            for j in range(n): r_ = np.zeros(nv); r_[m+i*n+j] = 1; r_[i] = -1; Aub.append(r_); bub.append(0)
    else:
        for i in range(m): r_ = np.zeros(nv); r_[m+i*n:m+(i+1)*n] = 1; r_[i] = -n; Aub.append(r_); bub.append(0)
    return c, Aub, bub, Aeq, beq, nv
for strong in (False, True):
    c, Aub, bub, Aeq, beq, nv = fl(strong); rl = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=[(0,1)]*nv, method="highs")
    r, z = solve_milp(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, integrality=[1]*m+[0]*(m*n), bounds=Bounds(0, 1))
    print("Ex7.4", "strong" if strong else "weak  ", "LP bound %.3f" % rl.fun, "| MIP %.1f" % z, "open:", r.x[:m].round(), "assign:", r.x[m:].reshape(m, n).round().astype(int).tolist())
best = min((sum(f[i] for i in S)+sum(min(cij[i, j] for i in S) for j in range(n)), S) for k in range(1, 4) for S in itertools.combinations(range(3), k)); print("   enumeration:", best)
# 7.6 TSP, 6 cities
P = [(10,0),(6,3),(1,18),(20,1),(8,18),(7,3)]; D = np.array([[round(((a[0]-b[0])**2+(a[1]-b[1])**2)**.5) for b in P] for a in P])
tours = []
for p in itertools.permutations(range(1, 6)):
    if p[0] < p[-1]:
        t = (0,)+p+(0,); tours.append((sum(D[t[i], t[i+1]] for i in range(6)), t))
tours.sort(); print("Ex7.6 best tours:", tours[:3], "count", len(tours))
def nn(s):
    t = [s]
    while len(t) < 6: t.append(min((j for j in range(6) if j not in t), key=lambda j: D[t[-1], j]))
    t.append(s); return sum(D[t[i], t[i+1]] for i in range(6)), t
print("   nearest neighbour from 0:", nn(0))
# MTZ MILP
nc = 6; idx = {(i, j): k for k, (i, j) in enumerate([(i, j) for i in range(nc) for j in range(nc) if i != j])}; nx_ = len(idx); nv = nx_+nc
c = [D[i, j] for (i, j) in idx]+[0]*nc; Aeq = []; beq = []; Aub = []; bub = []
for i in range(nc): r_ = np.zeros(nv); [r_.__setitem__(idx[(i, j)], 1) for j in range(nc) if j != i]; Aeq.append(r_); beq.append(1)
for j in range(nc): r_ = np.zeros(nv); [r_.__setitem__(idx[(i, j)], 1) for i in range(nc) if i != j]; Aeq.append(r_); beq.append(1)
for i in range(1, nc):
    for j in range(1, nc):
        if i != j: r_ = np.zeros(nv); r_[nx_+i] = 1; r_[nx_+j] = -1; r_[idx[(i, j)]] = nc-1; Aub.append(r_); bub.append(nc-2)
lb = [0]*nx_+[0]+[1]*(nc-1); ub = [1]*nx_+[0]+[nc-1]*(nc-1)
r, z = solve_milp(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, integrality=[1]*nx_+[0]*nc, bounds=Bounds(lb, ub)); print("   MTZ MILP optimum:", z)
ra = linprog(c[:nx_], A_eq=[r_[:nx_] for r_ in Aeq], b_eq=beq, bounds=[(0,1)]*nx_, method="highs"); print("   assignment relaxation (subtours allowed):", ra.fun)
# 7.7 cutting stock
L = 100; w = [45, 36, 31, 14]; dem = [20, 30, 25, 15]
pats = [p for p in itertools.product(*[range(L//wi+1) for wi in w]) if 0 < sum(a*b for a, b in zip(p, w)) <= L and all(sum(a*b for a, b in zip(tuple(p[k]+(1 if k == j else 0) for k in range(4)), w)) > L for j in range(4))]
Pm = np.array(pats).T; rl = linprog(np.ones(len(pats)), A_ub=-Pm, b_ub=-np.array(dem), method="highs"); print("Ex7.7 patterns", len(pats), "LP", rl.fun, "bound", np.ceil(rl.fun-1e-9))
r, z = solve_milp(np.ones(len(pats)), A_ub=-Pm, b_ub=-np.array(dem)); print("   ILP rolls:", z, [(pats[k], int(round(v))) for k, v in enumerate(r.x) if v > .5])
# set covering
cover = {1: [1,2], 2: [2,3,4], 3: [1,4,5], 4: [3,5,6], 5: [2,6], 6: [4,5,6]}
Ac = np.zeros((6, 6))
for i, T in cover.items():
    for j in T: Ac[j-1, i-1] = 1
r, z = solve_milp(np.ones(6), A_ub=-Ac, b_ub=-np.ones(6), bounds=Bounds(0, 1)); print("P7.4 set cover stations:", z, np.where(r.x > .5)[0]+1)
