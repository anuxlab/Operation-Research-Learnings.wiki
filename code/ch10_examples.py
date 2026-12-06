"""Chapter 10 verification of the closed-form results (the build script adds simulations and figures)."""
import math, numpy as np
from scipy.stats import norm
from scipy.optimize import brentq, minimize
loss = lambda z: norm.pdf(z) - z*(1-norm.cdf(z))
D, S, h = 12000, 500, 20; Q = math.sqrt(2*D*S/h); TC = math.sqrt(2*D*S*h)
print("EOQ %.2f | TC %.1f | TC(1000) %.1f" % (Q, TC, D*S/1000+h*1000/2))
brk = [(0, 500, 100), (500, 1000, 96), (1000, 10**9, 92)]
print("discount best: Q=%d at price %d, cost %d" % min(((q, p, round(p*D+D*S/q+0.2*p*q/2)) for q in range(1, 3001) for lo, hi, p in brk if lo <= q < hi), key=lambda t: t[2]))
P = 36000; Qe = math.sqrt(2*D*800/(h*(1-D/P))); f = lambda x: D*S/x[0]+h*(x[0]-x[1])**2/(2*x[0])+60*x[1]**2/(2*x[0]); r = minimize(f, [800, 100])
print("EPQ %.1f | TC %.1f | backorders Q %.1f B %.1f TC %.1f" % (Qe, math.sqrt(2*D*800*h*(1-D/P)), r.x[0], r.x[1], r.fun))
Dy = 13000; Q5 = math.sqrt(2*Dy*S/h); sgL = 60*math.sqrt(2); R = 500+norm.ppf(.95)*sgL; fill = 1-sgL*loss(norm.ppf(.95))/Q5; z99 = brentq(lambda z: 1-sgL*loss(z)/Q5-.99, 0, 4)
print("(Q,R): Q %.1f  R %.1f  fill %.4f   z(99%% fill) %.3f" % (Q5, R, fill, z99))
Qn = 200+norm.ppf(60/90)*40; dd = [10, 11, 12, 13, 14, 15]; pr = [.1, .15, .25, .25, .15, .1]
ep = {q: sum(w*(70*min(d, q)+25*max(q-d, 0)-40*q) for d, w in zip(dd, pr)) for q in dd}
print("newsvendor Q* %.1f | discrete Q* %d" % (Qn, max(ep, key=ep.get)))
z = norm.ppf(.95); print("pooling: 4 separate %.1f vs central %.1f" % (4*z*30*2, z*30*2*2))
