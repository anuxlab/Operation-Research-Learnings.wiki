"""Hungarian method with step logs (square cost matrices) and a bounded-variable simplex with logs."""
import numpy as np
from fractions import Fraction as F

def _max_matching(Z, n):
    match_c = [-1]*n
    def try_row(i, seen):
        for j in range(n):
            if Z[i][j] and not seen[j]:
                seen[j] = True
                if match_c[j] == -1 or try_row(match_c[j], seen): match_c[j] = i; return True
        return False
    for i in range(n): try_row(i, [False]*n)
    return match_c

def min_cover(Z, n):
    """Koenig: minimum set of rows+columns covering all zeros."""
    mc = _max_matching(Z, n); mr = [-1]*n
    for j, i in enumerate(mc):
        if i != -1: mr[i] = j
    # alternating BFS from unmatched rows
    visR = {i for i in range(n) if mr[i] == -1}; visC = set(); stack = list(visR)
    while stack:
        i = stack.pop()
        for j in range(n):
            if Z[i][j] and j not in visC:
                visC.add(j)
                if mc[j] != -1 and mc[j] not in visR: visR.add(mc[j]); stack.append(mc[j])
    rows_cov = [i for i in range(n) if i not in visR]; cols_cov = sorted(visC)
    return rows_cov, cols_cov, mc

def hungarian(cost, maximise=False):
    C = np.array(cost, float); n = C.shape[0]; log = []
    if maximise: C = C.max()-C; log.append(("convert", C.copy()))
    log.append(("start", C.copy()))
    C = C-C.min(axis=1, keepdims=True); log.append(("row", C.copy()))
    C = C-C.min(axis=0, keepdims=True); log.append(("col", C.copy()))
    while True:
        Z = (np.abs(C) < 1e-9); rc, cc, mc = min_cover(Z.tolist(), n); k = len(rc)+len(cc)
        log.append(("cover", C.copy(), rc, cc, k))
        if k == n: break
        mask_r = np.array([i not in rc for i in range(n)]); mask_c = np.array([j not in cc for j in range(n)])
        delta = C[np.ix_(mask_r, mask_c)].min()
        for i in range(n):
            for j in range(n):
                if mask_r[i] and mask_c[j]: C[i, j] -= delta
                elif (not mask_r[i]) and (not mask_c[j]): C[i, j] += delta
        log.append(("adjust", C.copy(), delta))
    assign = [(mc[j], j) for j in range(n)]; assign.sort()
    return assign, log

def bounded_simplex(A, b, c, ub, names, maximise=True):
    """Bounded-variable simplex for  max c x, A x = b (slack basis given by identity at the end), 0<=x<=ub. Exact fractions.
    Last len(b) columns of A must be an identity (slacks). Returns log lines."""
    import sympy as sp
    A = sp.Matrix(A); m, n = A.shape; b = sp.Matrix(b); c = [sp.nsimplify(v) for v in c]
    ub = [sp.oo if u is None else sp.nsimplify(u) for u in ub]; basis = list(range(n-m, n)); atU = {j: False for j in range(n)}; lines = []
    for it in range(30):
        B = A[:, basis]; Bi = B.inv()
        nbU = sp.Matrix([ub[j] if (j not in basis and atU[j]) else 0 for j in range(n)])
        xN = nbU; rhs = b - sum((A[:, j]*xN[j] for j in range(n) if j not in basis), sp.zeros(m, 1)); xB = Bi*rhs
        x = [0]*n
        for j in range(n):
            if j not in basis: x[j] = xN[j]
        for i, j in enumerate(basis): x[j] = xB[i]
        cb = sp.Matrix([c[j] for j in basis]).T; y = cb*Bi; z = sum(c[j]*x[j] for j in range(n))
        d = {j: c[j]-(y*A[:, j])[0] for j in range(n) if j not in basis}
        st = ", ".join(f"{names[j]}={x[j]}" for j in range(n))
        lines.append(f"Iteration {it}: basis={[names[j] for j in basis]}, values: {st}, Z={z}")
        lines.append("   reduced costs d_j = c_j - y a_j: " + ", ".join(f"{names[j]}: {d[j]} ({'at upper' if atU[j] else 'at lower'})" for j in d))
        cand = [(abs(d[j]), j) for j in d if (not atU[j] and d[j] > 0) or (atU[j] and d[j] < 0)]
        if not cand: lines.append("   no improving variable -> OPTIMAL"); break
        k = max(cand)[1]; sig = -1 if atU[k] else 1; u = Bi*A[:, k]
        t_own = ub[k]; best = (t_own, "flip", None)
        for i, j in enumerate(basis):
            rate = -sig*u[i]    # change of x_Bi per unit t
            if rate < 0: tt = x[j]/(-rate); 
            elif rate > 0 and ub[j] != sp.oo: tt = (ub[j]-x[j])/rate
            else: continue
            if tt < best[0] or (best[1] == "flip" and tt == best[0] and False): best = (tt, "pivot", i)
        t, kind, ri = best
        if t == sp.oo: lines.append("   UNBOUNDED"); break
        if kind == "flip":
            lines.append(f"   {names[k]} enters; its own bound is the tightest limit (t={t}) -> flip to {'lower' if atU[k] else 'upper'} bound, NO pivot"); atU[k] = not atU[k]
        else:
            lj = basis[ri]; rate = -sig*u[ri]; goes_upper = rate > 0
            lines.append(f"   {names[k]} enters ({'decreasing from upper' if atU[k] else 'increasing from lower'}); step t={t}; {names[lj]} leaves and goes to {'upper' if goes_upper else 'lower'} bound")
            basis[ri] = k; atU[lj] = goes_upper; atU[k] = False
    return lines
