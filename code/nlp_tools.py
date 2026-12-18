"""Nonlinear-optimisation toolkit for Chapter 13 (exact fractions where it helps the hand-calculation tables).
Contents: quadratic steepest descent / conjugate gradient with step logs (SymPy Rationals), Armijo backtracking,
gradient descent / Newton on general functions (NumPy), enumeration of KKT cases for convex QPs, Hessian classification."""
import itertools, math, numpy as np, sympy as sp
from sympy import Rational as Rt

def fr(v):
    """pretty exact number: 10/3, -2/3, 5"""
    v = sp.nsimplify(v); return str(v)
def vec(v): return "(" + ", ".join(fr(x) for x in v) + ")"

# ---------------------------------------------------------------- quadratics  f(x) = 1/2 x'Qx - b'x
def quad_f(Q, b, x):
    x = sp.Matrix(x); return (Rt(1, 2) * (x.T * Q * x)[0] - (b.T * x)[0])

def steepest_descent_quad(Q, b, x0, iters):
    """Exact line search: alpha = g'g / g'Qg.  Returns log rows with exact rationals."""
    Q = sp.Matrix(Q); b = sp.Matrix(b); x = sp.Matrix(x0); rows = []
    for k in range(iters):
        g = Q * x - b; gg = (g.T * g)[0]
        if gg == 0: rows.append(dict(k=k, x=x, g=g, f=quad_f(Q, b, x), alpha=None)); break
        alpha = gg / (g.T * Q * g)[0]
        rows.append(dict(k=k, x=x, g=g, f=quad_f(Q, b, x), alpha=alpha, gQg=(g.T * Q * g)[0], gg=gg))
        x = x - alpha * g
    rows.append(dict(k=len(rows), x=x, g=Q * x - b, f=quad_f(Q, b, x), alpha=None)); return rows

def cg_quad(Q, b, x0):
    """Linear conjugate gradient (Hestenes-Stiefel / Fletcher-Reeves form) in exact arithmetic; returns n steps."""
    Q = sp.Matrix(Q); b = sp.Matrix(b); x = sp.Matrix(x0); r = b - Q * x; d = r; rows = []
    for k in range(len(b)):
        Qd = Q * d; alpha = (r.T * r)[0] / (d.T * Qd)[0]; xn = x + alpha * d; rn = r - alpha * Qd
        beta = (rn.T * rn)[0] / (r.T * r)[0]; dn = rn + beta * d
        rows.append(dict(k=k, x=x, r=r, d=d, Qd=Qd, alpha=alpha, xn=xn, rn=rn, beta=beta, dn=dn, f=quad_f(Q, b, x))); x, r, d = xn, rn, dn
        if (r.T * r)[0] == 0: break
    return rows, x

def cg_float(Q, b, x0=None, tol=1e-8, maxit=100000):
    """Float CG; returns (x, iterations)."""
    n = len(b); x = np.zeros(n) if x0 is None else x0.copy(); r = b - Q @ x; d = r.copy(); rr = r @ r; nb = np.linalg.norm(b)
    for k in range(maxit):
        if np.sqrt(rr) <= tol * nb: return x, k
        Qd = Q @ d; a = rr / (d @ Qd); x += a * d; r -= a * Qd; rn = r @ r; d = r + rn / rr * d; rr = rn
    return x, maxit

def sd_float(Q, b, x0=None, tol=1e-8, maxit=1000000):
    n = len(b); x = np.zeros(n) if x0 is None else x0.copy(); nb = np.linalg.norm(b)
    for k in range(maxit):
        g = Q @ x - b
        if np.linalg.norm(g) <= tol * nb: return x, k
        x = x - (g @ g) / (g @ Q @ g) * g
    return x, maxit

# ---------------------------------------------------------------- general functions
def armijo(f, g, x, d, a0=1.0, rho=0.5, c=1e-4, maxit=60):
    fx = f(x); slope = g(x) @ d; a = a0; n = 0
    while f(x + a * d) > fx + c * a * slope and n < maxit: a *= rho; n += 1
    return a, n

def gradient_descent(f, g, x0, tol=1e-6, maxit=100000, a0=1.0):
    x = np.array(x0, float); path = [x.copy()]
    for k in range(maxit):
        gx = g(x)
        if np.linalg.norm(gx) <= tol: break
        a, _ = armijo(f, g, x, -gx, a0); x = x - a * gx; path.append(x.copy())
    return x, k, np.array(path)

def newton(f, g, H, x0, tol=1e-10, maxit=100, damped=True):
    x = np.array(x0, float); path = [x.copy()]
    for k in range(maxit):
        gx = g(x)
        if np.linalg.norm(gx) <= tol: break
        d = -np.linalg.solve(H(x), gx)
        if damped and g(x) @ d >= 0: d = -gx
        a = armijo(f, g, x, d)[0] if damped else 1.0; x = x + a * d; path.append(x.copy())
    return x, k, np.array(path)

# ---------------------------------------------------------------- classification
def classify(Hm, tol=1e-9):
    ev = np.linalg.eigvalsh(np.array(Hm, float))
    if np.all(ev > tol): return "positive definite → strict local minimum", ev
    if np.all(ev < -tol): return "negative definite → strict local maximum", ev
    if np.all(ev >= -tol): return "positive semidefinite → inconclusive (convex locally)", ev
    if np.all(ev <= tol): return "negative semidefinite → inconclusive", ev
    return "indefinite → saddle point", ev

# ---------------------------------------------------------------- KKT enumeration for convex QP  min 1/2 x'Hx + c'x  s.t. A x <= b  (and optionally E x = e)
def kkt_enumerate(H, c, A, b, E=None, e=None):
    """Try every active set W of the inequalities (equalities are always active); solve the equality-constrained KKT system
    [H  A_W' E'; A_W 0 0; E 0 0][x; mu; lam] = [-c; b_W; e]; report feasibility and multiplier signs.
    Returns (list of dicts, first accepted KKT point). Multipliers mu are for  A x <= b  (mu >= 0), lam for  E x = e (free)."""
    H = sp.Matrix(H); c = sp.Matrix(c); A = sp.Matrix(A); b = sp.Matrix(b); n, m = H.shape[0], A.shape[0]
    E = sp.zeros(0, n) if E is None else sp.Matrix(E); e = sp.zeros(0, 1) if e is None else sp.Matrix(e); q = E.shape[0]; out = []; best = None
    for r in range(m + 1):
        for W in itertools.combinations(range(m), r):
            AW = A.extract(list(W), list(range(n))) if W else sp.zeros(0, n); k = len(W)
            top = sp.Matrix.hstack(H, AW.T, E.T); mid = sp.Matrix.hstack(AW, sp.zeros(k, k + q)); bot = sp.Matrix.hstack(E, sp.zeros(q, k + q))
            K = sp.Matrix.vstack(top, mid, bot); rhs = sp.Matrix.vstack(-c, b.extract(list(W), [0]) if W else sp.zeros(0, 1), e); rec = dict(W=W)
            try: sol = K.LUsolve(rhs)
            except Exception: rec.update(status="singular system (constraints dependent)", x=None, mu=None, lam=None); out.append(rec); continue
            x = sol[:n, :]; mu = sol[n:n + k, :]; lam = sol[n + k:, :]; rec.update(x=x, mu=mu, lam=lam)
            viol = [i for i in range(m) if i not in W and (A[i, :] * x)[0] > b[i]]; neg = [W[j] for j in range(k) if mu[j] < 0]
            if viol: rec["status"] = "infeasible: violates " + ", ".join(f"g{i+1}" for i in viol)
            elif neg: rec["status"] = "multiplier < 0 for " + ", ".join(f"g{i+1}" for i in neg)
            else:
                rec["status"] = "KKT point"; best = best or rec
            out.append(rec)
    return out, best
