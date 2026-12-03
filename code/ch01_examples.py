"""Chapter 1 worked examples: enumeration, sub-optimisation (EOQ), facility location."""
import numpy as np
from scipy.optimize import linprog

# Ex 1.1  max 4A+5B  s.t. 2A+3B<=12, A+B<=5, A,B integer >= 0
plans = [(a, b) for a in range(7) for b in range(7) if 2*a+3*b <= 12 and a+b <= 5]
best = max(plans, key=lambda p: 4*p[0] + 5*p[1])
print("Ex1.1 feasible integer plans:", len(plans), "| best:", best, "profit", 4*best[0] + 5*best[1])
lp = linprog([-4, -5], A_ub=[[2, 3], [1, 1]], b_ub=[12, 5], method="highs")
print("      LP relaxation:", lp.x, -lp.fun)

# Ex 1.2  EOQ / sub-optimisation  D=1200, S=200, h=2
D, S, h = 1200, 200, 2
cost = lambda q: D/q*S + h*q/2
q_star = np.sqrt(2*D*S/h)
print("\nEx1.2 EOQ q* = %.2f, cost(q*) = %.2f, cost(1200) = %.2f" % (q_star, cost(q_star), cost(1200)))
for q in (1200, 600, 490, 300, 100):
    print("      q=%4d runs=%.3f setup=%7.2f hold=%7.2f total=%7.2f" % (q, D/q, D/q*S, h*q/2, cost(q)))

# Ex 1.3  weighted median facility location
x = np.array([0, 2, 5, 9, 12]); w = np.array([30, 50, 20, 40, 10])
f = lambda p: float((w*abs(x-p)).sum())
print("\nEx1.3 cost at demand points:", [f(p) for p in x], "| centroid %.3f -> %.2f" % (x@w/w.sum(), f(x@w/w.sum())))
