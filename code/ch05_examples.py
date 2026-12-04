"""Chapter 5 verification: transportation heuristics + MODI, assignment, bounded LP."""
import numpy as np
from scipy.optimize import linprog, linear_sum_assignment
from transport import nwc, least_cost, vam, modi, total
cost = np.array([[8,6,10,9],[9,12,13,7],[14,9,16,5]]); S = [70,50,40]; D = [30,50,40,40]; m, n = cost.shape
A_eq = []
for i in range(m): r = np.zeros(m*n); r[i*n:(i+1)*n] = 1; A_eq.append(r)
for j in range(n): r = np.zeros(m*n); r[j::n] = 1; A_eq.append(r)
res = linprog(cost.ravel(), A_eq=np.array(A_eq), b_eq=S+D, method="highs"); print("LP optimum:", res.fun); print(res.x.reshape(m, n).round(6))
C = np.array([[30,22,26,35],[29,17,27,25],[8,7,28,18],[25,16,12,10]]); r, c = linear_sum_assignment(C); print("assignment:", list(zip((r+1).tolist(), (c+1).tolist())), "cost", C[r, c].sum())
X1, b1 = nwc(S, D); X2, b2, _ = least_cost(cost, S, D); X3, b3, _ = vam(cost, S, D); Xo, st = modi(cost, X1, b1)
print("NWC", total(cost, X1), "| LCM", total(cost, X2), "| VAM", total(cost, X3), "| MODI from NWC ->", total(cost, Xo))
rb = linprog([-4,-3,-5], A_ub=[[1,1,1],[2,0,1]], b_ub=[10,12], bounds=[(0,4),(0,5),(0,6)], method="highs"); print("bounded LP (HiGHS):", rb.x, -rb.fun)
