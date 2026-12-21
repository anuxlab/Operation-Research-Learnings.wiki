"""Heuristics and metaheuristics for Chapter 16 (NumPy only; every random choice comes from a numpy Generator, so runs are reproducible).
TSP tours are lists of city indices; D is a symmetric distance matrix.  Every search takes `budget` = number of objective/move evaluations
(a 2-opt move delta counts 1; a GA child evaluation counts 1) and returns (best_length, best_tour, trace) with trace = [(evals, best_length_so_far), ...]."""
import itertools, math, numpy as np

# ------------------------------------------------------------------ TSP basics
def tour_len(D, t): t = np.asarray(t); return float(D[t, np.roll(t, -1)].sum())
def euclid(P, rnd=False):
    P = np.asarray(P, float); D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); return np.round(D) if rnd else D
def random_instance(n, seed): return np.random.default_rng(seed).uniform(0, 100, (n, 2))
def nearest_neighbour(D, start=0):
    n = len(D); t = [start]; left = set(range(n)) - {start}
    while left: c = min(left, key=lambda j: (D[t[-1], j], j)); t.append(c); left.remove(c)
    return t
def delta2(D, t, i, j):
    n = len(t); a, b, c, d = t[i], t[i+1], t[j], t[(j+1) % n]; return D[a, c] + D[b, d] - D[a, b] - D[c, d]
def apply2(t, i, j): t[i+1:j+1] = t[i+1:j+1][::-1]
def moves(n): return [(i, j) for i in range(n - 1) for j in range(i + 2, n) if not (i == 0 and j == n - 1)]

def two_opt(D, t, first=True, stats=None):
    """2-opt local search to a local optimum.  stats (dict) receives passes / moves / evals."""
    t = list(t); n = len(t); mv = moves(n); passes = nm = ev = 0; improved = True
    while improved:
        improved = False; passes += 1; best = (-1e-12, None)
        for (i, j) in mv:
            d = delta2(D, t, i, j); ev += 1
            if d < best[0]:
                best = (d, (i, j))
                if first: apply2(t, *best[1]); nm += 1; improved = True; best = (-1e-12, None)
        if not first and best[1] is not None: apply2(t, *best[1]); nm += 1; improved = True
    if stats is not None: stats.update(passes=passes, moves=nm, evals=ev)
    return t

def two_opt_budget(D, t, rng, trace, ev0, budget, state):
    """first-improvement 2-opt that stops when the shared budget is used up; state = dict(ev, best, tour)"""
    t = list(t); n = len(t); mv = moves(n); cur = tour_len(D, t); improved = True
    while improved and state["ev"] < budget:
        improved = False
        for k in rng.permutation(len(mv)):
            i, j = mv[k]; d = delta2(D, t, i, j); state["ev"] += 1
            if d < -1e-12: apply2(t, i, j); cur += d; improved = True
            if cur < state["best"] - 1e-12: state["best"] = cur; state["tour"] = list(t); trace.append((state["ev"], cur))
            if state["ev"] >= budget: break
    return t, cur

# ------------------------------------------------------------------ cooling schedules
def temperature(k, K, T0, Tf, kind="geometric"):
    x = k / max(K - 1, 1)
    if kind == "geometric": return T0 * (Tf / T0) ** x
    if kind == "linear": return T0 + (Tf - T0) * x
    if kind == "log": return T0 / (1 + (T0 / Tf - 1) * math.log(1 + x * (math.e - 1)))   # logarithmic-type: slow cooling at the start
    raise ValueError(kind)

# ------------------------------------------------------------------ metaheuristics for the TSP
def random_tour(n, rng): return list(map(int, rng.permutation(n)))
def mean_dist(D): n = len(D); return float(D.sum() / (n * (n - 1)))

def multistart(D, rng, budget):
    n = len(D); state = dict(ev=0, best=np.inf, tour=None); trace = []
    while state["ev"] < budget: two_opt_budget(D, random_tour(n, rng), rng, trace, 0, budget, state)
    return state["best"], state["tour"], trace

def sa(D, rng, budget, T0=0.1, Tf=0.02, schedule="geometric", t0=None, log_every=0):
    """simulated annealing with the 2-opt neighbourhood; T0, Tf are fractions of the mean distance."""
    n = len(D); t = list(t0) if t0 is not None else random_tour(n, rng); cur = tour_len(D, t); best, bt = cur, list(t); dbar = mean_dist(D); trace = [(0, cur)]; mv = moves(n); curve = []
    for k in range(budget):
        T = temperature(k, budget, T0 * dbar, Tf * dbar, schedule); i, j = mv[int(rng.integers(len(mv)))]; d = delta2(D, t, i, j)
        if d <= 0 or rng.random() < math.exp(-d / T):
            apply2(t, i, j); cur += d
            if cur < best - 1e-12: best, bt = cur, list(t); trace.append((k + 1, best))
        if log_every and k % log_every == 0: curve.append((k, T, cur, best))
    return best, bt, (curve if log_every else trace)

def tabu(D, rng, budget, tenure=None, cand=100, start="nn"):
    """tabu search: sample `cand` 2-opt moves per iteration, take the best allowed one (even if worse); recently removed edges may not return."""
    n = len(D); tenure = tenure or 5; t = nearest_neighbour(D, int(rng.integers(n))) if start == "nn" else random_tour(n, rng); cur = tour_len(D, t); best, bt = cur, list(t); trace = [(0, cur)]; mv = moves(n); tabu_until = {}; it = 0; ev = 0
    while ev < budget:
        it += 1; pick = None; bd = np.inf
        for k in rng.integers(len(mv), size=cand):
            i, j = mv[int(k)]; d = delta2(D, t, i, j); ev += 1; a, b, c, e = t[i], t[i+1], t[j], t[(j+1) % n]
            is_tabu = tabu_until.get((min(a, c), max(a, c)), 0) > it or tabu_until.get((min(b, e), max(b, e)), 0) > it
            if is_tabu and not (cur + d < best - 1e-12): continue            # aspiration: allowed if it makes a new best
            if d < bd: bd, pick = d, (i, j, a, b, c, e)
        if pick is None: continue
        i, j, a, b, c, e = pick; apply2(t, i, j); cur += bd
        for u, v in ((a, b), (c, e)): tabu_until[(min(u, v), max(u, v))] = it + tenure
        if cur < best - 1e-12: best, bt = cur, list(t); trace.append((ev, best))
    return best, bt, trace

def vns(D, rng, budget, kmax=4):
    """basic variable neighbourhood search: shake with k random 2-opt moves, 2-opt local search, move if better (k=1) else k+=1"""
    n = len(D); mv = moves(n); state = dict(ev=0, best=np.inf, tour=None); trace = []
    t, cur = two_opt_budget(D, random_tour(n, rng), rng, trace, 0, budget, state); k = 1
    while state["ev"] < budget:
        s = list(t)
        for _ in range(k): i, j = mv[int(rng.integers(len(mv)))]; apply2(s, i, j)
        s, cs = two_opt_budget(D, s, rng, trace, 0, budget, state)
        if cs < cur - 1e-12: t, cur, k = s, cs, 1
        else: k = k + 1 if k < kmax else 1
    return state["best"], state["tour"], trace

def order_crossover(p1, p2, a, b):
    """OX: copy p1[a:b+1], fill the rest in the order they appear in p2 starting after b"""
    n = len(p1); child = [None] * n; child[a:b+1] = p1[a:b+1]; seg = set(p1[a:b+1]); fill = [c for c in (p2[b+1:] + p2[:b+1]) if c not in seg]
    pos = [(b + 1 + k) % n for k in range(n - (b - a + 1))]
    for p, c in zip(pos, fill): child[p] = c
    return child

def ga(D, rng, budget, pop=40, pc=0.9, pm=0.4, tsize=3, elite=2):
    n = len(D); P = [random_tour(n, rng) for _ in range(pop)]; F = [tour_len(D, x) for x in P]; ev = pop; best = min(F); bt = list(P[int(np.argmin(F))]); trace = [(ev, best)]
    def select():
        idx = rng.integers(pop, size=tsize); return P[int(min(idx, key=lambda i: F[i]))]
    while ev < budget:
        order = np.argsort(F); newP = [list(P[i]) for i in order[:elite]]; newF = [F[i] for i in order[:elite]]
        while len(newP) < pop and ev < budget:
            p1, p2 = select(), select()
            if rng.random() < pc: a, b = sorted(int(v) for v in rng.integers(n, size=2)); child = order_crossover(p1, p2, a, b)
            else: child = list(p1)
            if rng.random() < pm: i, j = sorted(int(v) for v in rng.integers(n, size=2)); child[i], child[j] = child[j], child[i]
            f = tour_len(D, child); ev += 1; newP.append(child); newF.append(f)
            if f < best - 1e-12: best, bt = f, list(child); trace.append((ev, best))
        P, F = newP, newF
    return best, bt, trace

def aco(D, rng, ants=10, iters=100, alpha=1.0, beta=3.0, rho=0.5, Q=None):
    """Ant System: probabilistic tour construction from pheromone tau and visibility 1/d; evaporation rho; deposit Q/L on used edges."""
    n = len(D); eta = 1 / (D + np.eye(n)); tau = np.ones((n, n)); Q = Q or tour_len(D, nearest_neighbour(D)); best, bt = np.inf, None; hist = []
    for it in range(iters):
        tours = []
        for _ in range(ants):
            s = int(rng.integers(n)); t = [s]; left = np.ones(n, bool); left[s] = False
            while left.any():
                w = (tau[t[-1]] ** alpha) * (eta[t[-1]] ** beta) * left; c = int(rng.choice(n, p=w / w.sum())); t.append(c); left[c] = False
            tours.append(t)
        L = [tour_len(D, t) for t in tours]; tau *= (1 - rho)
        for t, l in zip(tours, L):
            for a, b in zip(t, t[1:] + t[:1]): tau[a, b] += Q / l; tau[b, a] += Q / l
        m = int(np.argmin(L))
        if L[m] < best: best, bt = L[m], list(tours[m])
        hist.append(best)
    return best, bt, hist

# ------------------------------------------------------------------ exact references for the TSP
def held_karp(D):
    """exact DP, O(n^2 2^n); returns (length, tour). n <= 16."""
    n = len(D); full = 1 << (n - 1); INF = float("inf"); C = np.full((full, n - 1), INF); P = np.zeros((full, n - 1), int)
    for j in range(n - 1): C[1 << j, j] = D[0, j + 1]
    for S in range(1, full):
        for j in range(n - 1):
            if not S >> j & 1 or C[S, j] == INF: continue
            for k in range(n - 1):
                if S >> k & 1: continue
                v = C[S, j] + D[j + 1, k + 1]; S2 = S | 1 << k
                if v < C[S2, k]: C[S2, k] = v; P[S2, k] = j
    last = int(np.argmin([C[full - 1, j] + D[j + 1, 0] for j in range(n - 1)])); L = C[full - 1, last] + D[last + 1, 0]
    t = []; S = full - 1; j = last
    while S: t.append(j + 1); S2 = S & ~(1 << j); j = int(P[S, j]); S = S2
    return float(L), [0] + t[::-1]

def brute_force(D):
    n = len(D); best = (np.inf, None)
    for p in itertools.permutations(range(1, n)):
        if p[0] > p[-1]: continue
        L = tour_len(D, (0,) + p)
        if L < best[0]: best = (L, [0] + list(p))
    return best

def one_tree_bound(D, iters=300, step0=2.0, seed_ub=None):
    """Held-Karp lower bound on the optimal tour by subgradient ascent on node penalties pi (1-trees)."""
    n = len(D); pi = np.zeros(n); best = -np.inf; ub = seed_ub or tour_len(D, nearest_neighbour(D)); lam = step0
    for it in range(iters):
        W = D + pi[:, None] + pi[None]
        # Prim MST on nodes 1..n-1 starting from node 1
        in_t = {1}; key = {v: W[1, v] for v in range(2, n)}; par = {v: 1 for v in range(2, n)}; deg = np.zeros(n); cost = 0.
        while key:
            v = min(key, key=key.get); cost += key.pop(v); deg[v] += 1; deg[par[v]] += 1; in_t.add(v)
            for u in key:
                if W[v, u] < key[u]: key[u] = W[v, u]; par[u] = v
        two = np.sort(W[0, 1:])[:2]; cost += two.sum(); a = 1 + np.argsort(W[0, 1:])[:2]; deg[0] += 2
        for v in a: deg[v] += 1
        L = cost - 2 * pi.sum(); best = max(best, L); g = deg - 2
        if not np.any(g): break
        pi += (lam * (ub - L) / (g @ g)) * g
        if it % 30 == 29: lam *= 0.7
    return float(best)

# ------------------------------------------------------------------ 0-1 knapsack
def knap_dp(v, w, W):
    v = list(v); w = list(w); n = len(v); f = np.zeros((n + 1, W + 1), int)
    for i in range(1, n + 1):
        for c in range(W + 1):
            f[i, c] = f[i-1, c]
            if c >= w[i-1]: f[i, c] = max(f[i, c], f[i-1, c - w[i-1]] + v[i-1])
    c = W; x = [0] * n
    for i in range(n, 0, -1):
        if f[i, c] != f[i-1, c]: x[i-1] = 1; c -= w[i-1]
    return int(f[n, W]), x

def knap_val(v, w, W, x): x = np.asarray(x); return int(np.dot(v, x)) if int(np.dot(w, x)) <= W else -1
def knap_greedy(v, w, W):
    order = sorted(range(len(v)), key=lambda i: -v[i] / w[i]); x = [0] * len(v); cap = W
    for i in order:
        if w[i] <= cap: x[i] = 1; cap -= w[i]
    return knap_val(v, w, W, x), x

def knap_repair(v, w, W, x, rng=None):
    x = list(x); tot = sum(w[i] for i in range(len(x)) if x[i])
    for i in sorted((i for i in range(len(x)) if x[i]), key=lambda i: v[i] / w[i]):
        if tot <= W: break
        x[i] = 0; tot -= w[i]
    return x

def knap_sa(v, w, W, rng, budget, T0=0.3, Tf=0.01):
    n = len(v); vbar = float(np.mean(v)); x = knap_repair(v, w, W, list(rng.integers(0, 2, n))); cur = knap_val(v, w, W, x); best, bx = cur, list(x)
    for k in range(budget):
        T = T0 * vbar * (Tf / T0) ** (k / max(budget - 1, 1)); y = list(x); i = int(rng.integers(n)); y[i] ^= 1
        if rng.random() < 0.5:                                   # swap move: also flip a second item the other way
            j = int(rng.integers(n))
            if y[j] == x[j] and j != i: y[j] ^= 1
        val = knap_val(v, w, W, y)
        if val < 0: continue
        d = val - cur
        if d >= 0 or rng.random() < math.exp(d / T): x, cur = y, val
        if cur > best: best, bx = cur, list(x)
    return best, bx

def knap_ga(v, w, W, rng, budget, pop=30, pm=0.05, tsize=3):
    n = len(v); P = [knap_repair(v, w, W, list(rng.integers(0, 2, n))) for _ in range(pop)]; F = [knap_val(v, w, W, x) for x in P]; ev = pop; best = max(F); bx = list(P[int(np.argmax(F))])
    while ev < budget:
        newP = [list(P[int(np.argmax(F))])]
        while len(newP) < pop and ev < budget:
            a = max(rng.integers(pop, size=tsize), key=lambda i: F[i]); b = max(rng.integers(pop, size=tsize), key=lambda i: F[i]); cut = int(rng.integers(1, n))
            c = P[a][:cut] + P[b][cut:]; c = [bit ^ (rng.random() < pm) for bit in c]; c = knap_repair(v, w, W, [int(z) for z in c]); newP.append(c); ev += 1
        P = newP; F = [knap_val(v, w, W, x) for x in P]
        if max(F) > best: best = max(F); bx = list(P[int(np.argmax(F))])
    return best, bx

# ------------------------------------------------------------------ statistics helpers
def gap(L, ref): return 100.0 * (L - ref) / ref
def profile(ratios, taus):
    """Dolan-More performance profile. ratios: array (problems x solvers) of performance ratios r_ps >= 1 -> rho_s(tau) for each tau"""
    r = np.asarray(ratios); return np.array([[np.mean(r[:, s] <= t + 1e-12) for t in taus] for s in range(r.shape[1])])
