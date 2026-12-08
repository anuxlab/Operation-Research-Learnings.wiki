"""Chapter 11 verification: formulas vs simulation."""
import math, numpy as np
from queue_tools import *
r = mm1(8, 10); m, W, S = sim_single(8, lambda g, n: g.exponential(.1, n), n=600000, seed=11)
print("M/M/1  L=%.2f Lq=%.2f W=%.0f min Wq=%.0f min | simulated Wq=%.1f min, mean sojourn %.1f min" % (r["L"], r["Lq"], r["W"]*60, r["Wq"]*60, m*60, (W+S).mean()*60))
for c in (4, 5):
    q = mmc(40, 15, c); ms, Wm, _ = sim_multi(40, lambda g, n: g.exponential(1/15, n), c, n=500000, seed=30+c)
    print("M/M/%d  P(wait)=%.4f Wq=%.1f s | simulated P(wait)=%.4f Wq=%.1f s" % (c, q["C"], q["Wq"]*3600, (Wm > 0).mean(), ms*3600))
d = machine_interference(6, .1, .5, 1); print("machine interference N=6, 1 repairman: L=%.4f availability=%.4f | Gillespie L=%.4f" % (d["L"], d["avail"], (np.arange(7)*gillespie_machines(6, .1, .5, 1, T=300000, seed=5)).sum()))
for cv2 in (0, 1, 4): print("P-K cv2=%g Wq=%.1f min" % (cv2, pk(8, .1, cv2)["Wq"]*60))
