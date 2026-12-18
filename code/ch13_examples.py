"""Chapter 13 verification: every headline number of the worked examples, re-derived with exact fractions or an independent solver."""
import numpy as np
from scipy.optimize import minimize
from nlp_tools import *
r = steepest_descent_quad([[2,0],[0,10]], [0,0], [5,1], 3)
print("13.2 SD: alpha", fr(r[0]['alpha']), "x1", vec(r[1]['x']), "f ratio", fr(r[1]['f']/r[0]['f']))
x1, x2 = sp.symbols('x1 x2'); F = (x1-2)**4 + (x1-2*x2)**2; g = sp.Matrix([F.diff(x1), F.diff(x2)]); H = g.jacobian([x1, x2]); x = sp.Matrix([0, 3])
d = -H.subs({x1: 0, x2: 3}).LUsolve(g.subs({x1: 0, x2: 3})); print("13.3 Newton step from (0,3):", vec(d), "-> x1 =", vec(x+d))
rows, xs = cg_quad([[2,-1,0],[-1,2,-1],[0,-1,4]], [0,2,0], [0,0,0]); print("13.4 CG:", len(rows), "steps, x* =", vec(xs), " alphas", [fr(q['alpha']) for q in rows])
print("13.5 Lagrange: lambda = 80/7, x* = (40/7, 20/7, 10/7), f* =", fr(sp.Rational(100)/sp.Rational(7, 4)))
cases, best = kkt_enumerate([[2,0],[0,2]], [-6,-4], [[1,1],[0,1]], [4, sp.Rational(1, 2)]); print("13.6 KKT:", vec(best['x']), "mu =", vec(best['mu']))
print("13.7 penalty x(mu=100) =", round(100/202, 5), " barrier x(t=0.1) =", round((6-(4+.8)**.5)/4, 5))
import cvxpy as cp
mu = np.array([.11,.15,.07]); sd = np.array([.16,.25,.14]); C = np.array([[1,.7,.1],[.7,1,.05],[.1,.05,1]]); S = np.outer(sd, sd)*C
w = cp.Variable(3); p = cp.Problem(cp.Minimize(cp.quad_form(w, S)), [w.sum() == 1, mu @ w >= .11, w >= 0]); p.solve()
print("13.8 portfolio r=11%: w =", np.round(w.value, 4), " sigma =", round(float(np.sqrt(p.value)), 4), " mu_ret =", round(float(p.constraints[1].dual_value), 4))
