"""Chapter 2 worked examples: product mix, diet, multi-period planning, |.| linearisation, validation, sensitivity."""
import numpy as np
from scipy.optimize import linprog
np.set_printoptions(precision=4, suppress=True)

# Ex 2.1 product mix
c = np.array([22, 18, 28]); A = np.array([[2,1,3],[1,2,2],[3,2,1]]); b = np.array([80, 60, 90])
r = linprog(-c, A_ub=A, b_ub=b, method="highs")
print("Ex2.1 x* =", r.x, "Z* =", -r.fun, "slack =", r.slack, "duals =", -r.ineqlin.marginals)
print("      dual certificate y=(6,4,2): A^T y =", A.T @ np.array([6,4,2]), ">= c =", c, "; b.y =", b @ np.array([6,4,2]))
print("      tornado (±10%):")
def Z(cc, bb): return -linprog(-np.array(cc), A_ub=A, b_ub=bb, method="highs").fun
for i, nm in enumerate(["c1", "c2", "c3"]):
    lo, hi = list(c), list(c); lo[i] *= .9; hi[i] *= 1.1; print("       ", nm, "%+.1f %+.1f" % (Z(lo, b)-900, Z(hi, b)-900))
for i, nm in enumerate(["b1", "b2", "b3"]):
    lo, hi = list(b), list(b); lo[i] *= .9; hi[i] *= 1.1; print("       ", nm, "%+.1f %+.1f" % (Z(c, lo)-900, Z(c, hi)-900))

# Ex 2.2 diet (food costs 2, 3.5, 1.5; nutrient content rows; requirements 60, 50, 20)
N = np.array([[10,20,5],[8,4,12],[2,6,1]]); req = np.array([60,50,20]); cost = [2.0, 3.5, 1.5]
r = linprog(cost, A_ub=-N, b_ub=-req, method="highs"); print("\nEx2.2 diet x* =", r.x, "cost =", round(r.fun, 4), "surplus =", r.slack)

# Ex 2.3 multi-period production
dem = [60, 80, 100, 70]; Tn = 4; n = 12
cc = [10]*4 + [14]*4 + [1.5]*4            # regular, overtime, inventory
Aeq, beq = [], []
for t in range(Tn):
    row = np.zeros(n); row[t] = 1; row[4+t] = 1; row[8+t] = -1
    if t > 0: row[8+t-1] = 1
    Aeq.append(row); beq.append(dem[t])
r = linprog(cc, A_eq=Aeq, b_eq=beq, bounds=[(0,80)]*4 + [(0,30)]*4 + [(0,None)]*4, method="highs")
print("\nEx2.3 regular/overtime/inventory:\n", r.x.reshape(3,4), "\n      cost =", r.fun, "| marginal cost of demand =", r.eqlin.marginals)

# Ex 2.4 absolute-value linearisation
r = linprog([0,0,1,1,1,1], A_eq=[[1,1,0,0,0,0],[1,0,-1,1,0,0],[0,1,0,0,-1,1]], b_eq=[7,4,6], method="highs")
print("\nEx2.4 x =", r.x[:2], "min sum|dev| =", r.fun)

# Ex 2.5 validation metrics
o = np.array([120,135,128,150,160,155,170,165,180,190]); p = np.array([118,130,133,146,158,162,168,172,176,185]); e = o - p
print("\nEx2.5 bias=%.2f MAE=%.2f RMSE=%.3f MAPE=%.2f%% R2=%.4f SSE=%d SST=%.1f" % (e.mean(), abs(e).mean(), np.sqrt((e**2).mean()), (abs(e)/o).mean()*100, 1-(e**2).sum()/((o-o.mean())**2).sum(), (e**2).sum(), ((o-o.mean())**2).sum()))

# practice: piecewise approximation
bp = np.array([0,20,50,100.]); C = 48*np.sqrt(bp); print("\nPW values", C, "slopes", np.diff(C)/np.diff(bp))
q = 10; print("error at q=10:", 48*np.sqrt(q), np.interp(q, bp, C), 48*np.sqrt(q)-np.interp(q, bp, C))
