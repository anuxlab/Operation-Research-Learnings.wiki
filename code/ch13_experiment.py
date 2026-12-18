"""P13.10 experiment: steepest descent vs conjugate gradient on ill-conditioned quadratics, and four methods on Rosenbrock (seeded)."""
import time, numpy as np
from scipy.optimize import minimize
from nlp_tools import sd_float, cg_float, gradient_descent, newton

def quad_experiment(n=100, kappas=(10, 100, 1000, 10000), seed=13, tol=1e-8):
    rng = np.random.default_rng(seed); rows = []
    for kap in kappas:
        ev = np.exp(np.linspace(0, np.log(kap), n)); rng.shuffle(ev)       # eigenvalues log-spaced in [1, kappa]
        Qm, _ = np.linalg.qr(rng.standard_normal((n, n))); Q = Qm @ np.diag(ev) @ Qm.T; Q = (Q + Q.T) / 2; b = rng.standard_normal(n)
        t0 = time.perf_counter(); xs, its = sd_float(Q, b, tol=tol, maxit=2000000); t1 = time.perf_counter(); xc, itc = cg_float(Q, b, tol=tol); t2 = time.perf_counter()
        xt = np.linalg.solve(Q, b); err = np.linalg.norm(xc - xt) / np.linalg.norm(xt)
        rate = (np.sqrt(kap) - 1) / (np.sqrt(kap) + 1); bound = int(np.ceil(np.log(2 / tol) / -np.log(rate)))
        rows.append(dict(kappa=kap, sd=its, cg=itc, cg_bound=bound, sd_rate=((kap - 1) / (kap + 1)) ** 2, sd_time=t1 - t0, cg_time=t2 - t1, cg_err=err))
    return rows

def rosen_experiment(cap=300000):
    f = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    g = lambda x: np.array([-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)])
    H = lambda x: np.array([[1200 * x[0] ** 2 - 400 * x[1] + 2, -400 * x[0]], [-400 * x[0], 200]])
    x0 = np.array([-1.2, 1.0]); out = {}
    t = time.perf_counter(); xg, k, _ = gradient_descent(f, g, x0, tol=1e-6, maxit=cap); out["Gradient descent (Armijo)"] = (k, float(np.linalg.norm(xg - 1)), time.perf_counter() - t, k >= cap - 1)
    t = time.perf_counter(); xn, k, _ = newton(f, g, H, x0, tol=1e-8, damped=True); out["Newton (damped, Armijo)"] = (k, float(np.linalg.norm(xn - 1)), time.perf_counter() - t, False)
    for name, m in (("Nonlinear CG (Polak-Ribiere, SciPy)", "CG"), ("BFGS (SciPy)", "BFGS")):
        t = time.perf_counter(); r = minimize(f, x0, jac=g, method=m, options=dict(gtol=1e-6, maxiter=100000)); out[name] = (r.nit, float(np.linalg.norm(r.x - 1)), time.perf_counter() - t, False)
    return out

if __name__ == "__main__":
    for r in quad_experiment(): print("kappa %6d  SD %7d its (rate %.4f)  CG %4d its (bound %d)  CG rel.err %.1e  SD %.2fs CG %.4fs" % (r["kappa"], r["sd"], r["sd_rate"], r["cg"], r["cg_bound"], r["cg_err"], r["sd_time"], r["cg_time"]))
    for k, v in rosen_experiment().items(): print("%-38s iterations %7d  |x-x*| %.1e  %.2fs %s" % (k, v[0], v[1], v[2], "(hit cap)" if v[3] else ""))
