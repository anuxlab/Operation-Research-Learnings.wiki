"""Transportation-problem toolkit with step logs: North-West Corner, Least Cost, Vogel's Approximation, MODI optimality test."""
import numpy as np
INF = 10**9

def nwc(supply, demand):
    s, d = list(supply), list(demand); m, n = len(s), len(d); X = np.zeros((m, n), int); i = j = 0; basic = []
    while i < m and j < n:
        q = min(s[i], d[j]); X[i, j] = q; basic.append((i, j)); s[i] -= q; d[j] -= q
        if s[i] == 0 and i < m-1 and (d[j] != 0 or j == n-1): i += 1
        elif d[j] == 0 and j < n-1: j += 1
        else: i += 1; j += 1
    return X, basic

def least_cost(cost, supply, demand):
    C = np.array(cost, float); s, d = list(supply), list(demand); m, n = C.shape; X = np.zeros((m, n), int); basic = []; log = []
    rows, cols = set(range(m)), set(range(n))
    while rows and cols:
        cells = sorted(((C[i, j], i, j) for i in rows for j in cols)); c, i, j = cells[0]
        q = min(s[i], d[j]); X[i, j] = q; basic.append((i, j)); s[i] -= q; d[j] -= q; log.append((i, j, c, q))
        if s[i] == 0 and d[j] == 0:
            if len(rows) > 1: rows.discard(i)
            else: cols.discard(j)
        elif s[i] == 0: rows.discard(i)
        else: cols.discard(j)
    return X, basic, log

def vam(cost, supply, demand):
    C = np.array(cost, float); s, d = list(supply), list(demand); m, n = C.shape; X = np.zeros((m, n), int); basic = []; log = []
    rows, cols = set(range(m)), set(range(n))
    while rows and cols:
        rp = {}; cp = {}
        for i in rows:
            v = sorted(C[i, j] for j in cols); rp[i] = (v[1]-v[0]) if len(v) > 1 else v[0]
        for j in cols:
            v = sorted(C[i, j] for i in rows); cp[j] = (v[1]-v[0]) if len(v) > 1 else v[0]
        mr = max(rp.items(), key=lambda t: (t[1], -t[0])); mc = max(cp.items(), key=lambda t: (t[1], -t[0]))
        if mr[1] >= mc[1]:
            i = mr[0]; j = min(cols, key=lambda jj: (C[i, jj], jj)); pick = f"row {i+1} (penalty {mr[1]:g})"
        else:
            j = mc[0]; i = min(rows, key=lambda ii: (C[ii, j], ii)); pick = f"column {j+1} (penalty {mc[1]:g})"
        q = min(s[i], d[j]); X[i, j] = q; basic.append((i, j)); s[i] -= q; d[j] -= q
        log.append(dict(rp={k+1: v for k, v in rp.items()}, cp={k+1: v for k, v in cp.items()}, pick=pick, cell=(i+1, j+1), q=q))
        if s[i] == 0 and d[j] == 0:
            if len(rows) > 1: rows.discard(i)
            else: cols.discard(j)
        elif s[i] == 0: rows.discard(i)
        else: cols.discard(j)
    return X, basic, log

def total(C, X): return float((np.array(C)*X).sum())

def fix_degenerate(basic, m, n):
    """Add zero-valued (epsilon) basic cells until the basis has m+n-1 cells and is a spanning tree."""
    basic = list(dict.fromkeys(basic))
    def comps():
        par = {('r', i): ('r', i) for i in range(m)}; par.update({('c', j): ('c', j) for j in range(n)})
        def f(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for i, j in basic: par[f(('r', i))] = f(('c', j))
        return f
    added = []
    while len(basic) < m+n-1:
        f = comps()
        for i in range(m):
            for j in range(n):
                if f(('r', i)) != f(('c', j)): basic.append((i, j)); added.append((i, j)); break
            else: continue
            break
    return basic, added

def potentials(C, basic, m, n):
    u = [None]*m; v = [None]*n; u[0] = 0; changed = True
    while changed:
        changed = False
        for i, j in basic:
            if u[i] is not None and v[j] is None: v[j] = C[i][j]-u[i]; changed = True
            elif v[j] is not None and u[i] is None: u[i] = C[i][j]-v[j]; changed = True
    return u, v

def find_cycle(basic, start):
    """Closed loop alternating row/column moves through basic cells, starting and ending at 'start'."""
    cells = set(basic) | {start}
    def search(path, horiz):
        last = path[-1]
        for cell in cells:
            if cell in path[1:] : continue
            if horiz and cell[0] == last[0] and cell[1] != last[1] or (not horiz) and cell[1] == last[1] and cell[0] != last[0]:
                if cell == start and len(path) >= 4 and len(path) % 2 == 0: return path
                if cell == start: continue
                r = search(path+[cell], not horiz)
                if r: return r
        return None
    return search([start], True) or search([start], False)

def modi(cost, X, basic, max_iter=20):
    C = [list(map(float, r)) for r in cost]; m, n = len(C), len(C[0]); X = X.copy(); steps = []
    basic, added = fix_degenerate(basic, m, n)
    for it in range(max_iter):
        u, v = potentials(C, basic, m, n)
        d = {(i, j): C[i][j]-u[i]-v[j] for i in range(m) for j in range(n) if (i, j) not in basic}
        z = total(C, X); rec = dict(it=it, X=X.copy(), u=u, v=v, d=d, z=z, basic=list(basic), added=added if it == 0 else [])
        k = min(d, key=lambda c: (d[c], c))
        if d[k] >= -1e-9: rec["opt"] = True; steps.append(rec); break
        cyc = find_cycle(basic, k); minus = cyc[1::2]; theta = min(X[c] for c in minus); leave = [c for c in minus if X[c] == theta][0]
        rec.update(enter=k, cycle=cyc, theta=theta, leave=leave); steps.append(rec)
        for idx, c in enumerate(cyc): X[c] += theta if idx % 2 == 0 else -theta
        basic = [c for c in basic if c != leave]+[k]
    return X, steps
