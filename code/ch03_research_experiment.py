"""Research-style experiment (P3.8): iteration counts of HiGHS dual simplex on random LPs vs size,
and a Klee-Minty cube (worst case for Dantzig's rule, NOT necessarily for modern solvers)."""
import numpy as np, time
from scipy.optimize import linprog
rng = np.random.default_rng(42)

print("Random dense LPs  max c.x  s.t. Ax<=b, x>=0   (A,c,b ~ U(0,1)... b = 1)")
print(" m=n   mean iterations (20 instances)   mean time (ms)")
for n in (10, 20, 40, 80):
    its, ts = [], []
    for _ in range(20):
        A = rng.uniform(0, 1, (n, n)); c = rng.uniform(0, 1, n); b = np.ones(n)
        t0 = time.perf_counter(); r = linprog(-c, A_ub=A, b_ub=b, method="highs-ds", options={"presolve": False}); ts.append(1e3*(time.perf_counter()-t0)); its.append(r.nit)
    print(" %3d   %6.1f   %8.2f" % (n, np.mean(its), np.mean(ts)))

print("\nKlee-Minty cube: max sum 2^(n-j) x_j  s.t. 2*sum_{j<i} 2^(i-j) x_j + x_i <= 5^i")
for n in (3, 5, 8, 10):
    c = np.array([2.0**(n-j) for j in range(1, n+1)]); A = np.zeros((n, n)); b = np.array([5.0**i for i in range(1, n+1)])
    for i in range(1, n+1):
        for j in range(1, i): A[i-1, j-1] = 2.0**(i-j+1)
        A[i-1, i-1] = 1.0
    r = linprog(-c, A_ub=A, b_ub=b, method="highs-ds", options={"presolve": False})
    print(" n=%2d  optimum = %.0f (expected 5^n = %.0f)   iterations = %d   (2^n - 1 = %d)" % (n, -r.fun, 5.0**n, r.nit, 2**n-1))

print("\nDegeneracy check: bases representing vertex (20,60) in the model with the extra row 4T+C<=140")
import itertools
As = np.array([[2,1,1,0,0,0],[1,1,0,1,0,0],[1,0,0,0,1,0],[4,1,0,0,0,1]], float); bs = np.array([100,80,40,140.])
nm = ["T","C","s1","s2","s3","s4"]; cnt = 0
for B in itertools.combinations(range(6), 4):
    M = As[:, B]
    if abs(np.linalg.det(M)) < 1e-9: continue
    x = np.zeros(6); x[list(B)] = np.linalg.solve(M, bs)
    if x.min() >= -1e-9 and abs(x[0]-20) < 1e-9 and abs(x[1]-60) < 1e-9: cnt += 1; print("  basis", [nm[i] for i in B], x)
print("  number of bases at the degenerate vertex:", cnt)
