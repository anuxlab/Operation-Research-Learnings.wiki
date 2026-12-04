"""Chapter 4 verification: duals, explicit dual LP, new product, new constraint, ranging via B^-1."""
import numpy as np, sympy as sp
from scipy.optimize import linprog
np.set_printoptions(precision=4, suppress=True)
c = np.array([50, 40.]); A = np.array([[2,1],[1,1],[1,0]], float); b = np.array([100, 80, 40.])
r = linprog(-c, A_ub=A, b_ub=b, method="highs"); print("primal:", r.x, -r.fun, "duals", -r.ineqlin.marginals)
d = linprog(b, A_ub=-A.T, b_ub=-c, method="highs"); print("dual  :", d.x, d.fun)
r2 = linprog([-50,-40,-45], A_ub=[[2,1,1],[1,1,1],[1,0,0]], b_ub=[100,80,40], method="highs"); print("stool 45:", r2.x, -r2.fun)
r3 = linprog(-c, A_ub=np.vstack([A,[1,3]]), b_ub=[100,80,40,170], method="highs"); print("T+3C<=170:", r3.x, -r3.fun)
# P4.6 ranging
A3 = sp.Matrix([[2,1,3],[1,2,2],[3,2,1]]); b3 = sp.Matrix([80,60,90]); Bi = A3.inv(); xb = Bi*b3; y = sp.Matrix([[22,18,28]])*Bi
print("B^-1*11 =", (11*Bi).tolist(), " xB =", list(xb), " y =", list(y))
for i in range(3):
    col = Bi[:, i]; lo = max(-xb[k]/col[k] for k in range(3) if col[k] > 0); hi = min(-xb[k]/col[k] for k in range(3) if col[k] < 0)
    print("b%d: delta in [%s, %s] -> b in [%.2f, %.2f]" % (i+1, lo, hi, float(b3[i]+lo), float(b3[i]+hi)))
for j in range(3):
    row = Bi[j, :]; lo = max(-y[i]/row[i] for i in range(3) if row[i] > 0); hi = min(-y[i]/row[i] for i in range(3) if row[i] < 0)
    cj = [22,18,28][j]; print("c%d: delta in [%.2f, %.2f] -> c in [%.2f, %.2f]" % (j+1, float(lo), float(hi), cj+float(lo), cj+float(hi)))
