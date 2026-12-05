"""Integer-programming helpers with step logs: LP-based branch and bound, knapsack B&B, Gomory fractional cuts (exact)."""
import math, numpy as np, sympy as sp
from scipy.optimize import linprog

def branch_and_bound(c, A, b, maximize=True, depth_first=True, tol=1e-7, max_nodes=200):
    """Max/min c.x s.t. A x <= b, x >= 0 integer. Returns best (x, z) and node log (id, parent, branch, bounds, lp_x, lp_z, status)."""
    c = np.array(c, float); n = len(c); sgn = -1 if maximize else 1; best = (None, -math.inf if maximize else math.inf); log = []; stack = [(0, None, "root", [(0, None)]*n)]; nid = 0
    better = (lambda z, zb: z > zb+tol) if maximize else (lambda z, zb: z < zb-tol)
    while stack and len(log) < max_nodes:
        _, parent, branch, bounds = stack.pop(); nid = len(log)+1
        r = linprog(sgn*c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if r.status != 0: log.append(dict(id=nid, parent=parent, branch=branch, bounds=bounds, x=None, z=None, status="infeasible")); continue
        z = sgn*r.fun; x = r.x
        if best[0] is not None and not better(z, best[1]): log.append(dict(id=nid, parent=parent, branch=branch, bounds=bounds, x=x, z=z, status="fathomed by bound")); continue
        frac = [j for j in range(n) if abs(x[j]-round(x[j])) > tol]
        if not frac:
            log.append(dict(id=nid, parent=parent, branch=branch, bounds=bounds, x=x, z=z, status="integer → new incumbent")); best = (np.round(x), z); continue
        j = max(frac, key=lambda k: abs(x[k]-round(x[k])) if False else min(x[k]-math.floor(x[k]), math.ceil(x[k])-x[k])); v = x[j]
        log.append(dict(id=nid, parent=parent, branch=branch, bounds=bounds, x=x, z=z, status=f"branch on x{j+1}={v:.4g}"))
        lo, hi = bounds[j]; down = list(bounds); down[j] = (lo, math.floor(v)); up = list(bounds); up[j] = (math.ceil(v), hi)
        items = [(nid, f"x{j+1} ≤ {math.floor(v)}", down), (nid, f"x{j+1} ≥ {math.ceil(v)}", up)]
        for it in (items[::-1] if depth_first else items): stack.append((0, it[0], it[1], it[2]))
    return best, log

def knapsack_bb(values, weights, cap):
    """Depth-first B&B with the fractional-knapsack (ratio) bound. Items are re-ordered by value/weight. Returns best, log."""
    idx = sorted(range(len(values)), key=lambda i: -values[i]/weights[i]); v = [values[i] for i in idx]; w = [weights[i] for i in idx]; n = len(v)
    def bound(k, val, room):
        for i in range(k, n):
            if w[i] <= room: val += v[i]; room -= w[i]
            else: return val+v[i]*room/w[i]
        return val
    best = [0, []]; log = []
    def rec(k, val, room, chosen, label):
        ub = bound(k, val, room); st = ""
        if ub <= best[0]+1e-9: log.append((label, val, room, ub, "pruned (bound ≤ incumbent)")); return
        if k == n: best[0], best[1] = val, list(chosen); log.append((label, val, room, ub, "leaf → new incumbent")); return
        log.append((label, val, room, ub, "branch on item "+str(idx[k]+1)))
        if w[k] <= room: rec(k+1, val+v[k], room-w[k], chosen+[idx[k]+1], label+f" / x{idx[k]+1}=1")
        rec(k+1, val, room, chosen, label+f" / x{idx[k]+1}=0")
    rec(0, 0, cap, [], "root"); return best, log, idx

def gomory(c, A, b, names, max_rounds=10):
    """Exact Gomory fractional cuts for  max c x, A x + s = b (A given for <= rows), x,s integer >= 0 (integer data). Returns list of text blocks."""
    from simplex_tableau import Tableau, run, run_dual, fmt
    m, n = len(A), len(c); Am = [list(map(sp.Rational, row))+[1 if i == k else 0 for k in range(m)] for i, row in enumerate(A)]
    nm = list(names)+[f"s{i+1}" for i in range(m)]; cc = list(c)+[0]*m; basis = list(range(n, n+m)); out = []; cuts = []
    t = Tableau(Am, b, cc, nm, basis, "max"); out.append(("simplex", "\n\n".join(run(t))))
    for rd in range(1, max_rounds+1):
        fr = [(sp.Rational(t.x[i]) - sp.floor(t.x[i]), i) for i in range(len(t.basis)) if sp.Rational(t.x[i]) != sp.floor(t.x[i])]
        if not fr: break
        f0, r = max(fr); row = [sp.Rational(t.T[r, j]) for j in range(len(nm))]
        nonb = [j for j in range(len(nm)) if j not in t.basis]; cut = {j: row[j]-sp.floor(row[j]) for j in nonb if row[j]-sp.floor(row[j]) != 0}
        cuts.append((dict((nm[j], v) for j, v in cut.items()), f0))
        eq = " + ".join(f"{fmt(v)}·{nm[j]}" for j, v in cut.items()); desc = f"Cut {rd}: source row **{nm[t.basis[r]]}** (value {fmt(t.x[r])}); fractional parts: {eq} ≥ {fmt(f0)}"
        # new slack row:  -sum frac*x_j + g = -f0
        newcol = len(nm); nm.append(f"g{rd}"); cc.append(0)
        A2 = sp.zeros(t.T.shape[0]+1, t.T.shape[1]+1)
        A2[:-1, :-1] = t.T; A2[-1, -1] = 1
        for j, v in cut.items(): A2[-1, j] = -v
        for i in range(A2.shape[0]-1): A2[i, -1] = 0
        b2 = list(t.x)+[-f0]; basis2 = list(t.basis)+[newcol]
        t = Tableau(A2.tolist(), b2, cc, nm, basis2, "max"); log = run_dual(t)
        out.append((desc, "\n\n".join(log)))
    return out, t, cuts
