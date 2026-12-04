"""Step-logging network algorithms: Dijkstra, Bellman-Ford, Kruskal, Prim, Edmonds-Karp max-flow, successive-shortest-path min-cost flow."""
import heapq
from collections import deque, defaultdict
INF = float("inf")

def dijkstra_log(arcs, source):
    adj = defaultdict(list); nodes = []
    for u, v, w in arcs:
        adj[u].append((v, w))
        for x in (u, v):
            if x not in nodes: nodes.append(x)
    dist = {x: INF for x in nodes}; pred = {x: None for x in nodes}; dist[source] = 0; done = []; log = []
    while len(done) < len(nodes):
        u = min((x for x in nodes if x not in done), key=lambda x: (dist[x], nodes.index(x)))
        if dist[u] == INF: break
        done.append(u); upd = []
        for v, w in adj[u]:
            if v not in done and dist[u]+w < dist[v]: dist[v] = dist[u]+w; pred[v] = u; upd.append(v)
        log.append(dict(settled=u, dist=dict(dist), pred=dict(pred), updated=upd, done=list(done)))
    return dist, pred, log, nodes

def path_to(pred, t):
    p = [t]
    while pred[p[-1]] is not None: p.append(pred[p[-1]])
    return p[::-1]

def bellman_ford_log(arcs, source):
    nodes = []
    for u, v, w in arcs:
        for x in (u, v):
            if x not in nodes: nodes.append(x)
    dist = {x: INF for x in nodes}; dist[source] = 0; pred = {x: None for x in nodes}; log = [dict(dist)]
    for _ in range(len(nodes)-1):
        for u, v, w in arcs:
            if dist[u] != INF and dist[u]+w < dist[v]: dist[v] = dist[u]+w; pred[v] = u
        log.append(dict(dist))
        if log[-1] == log[-2]: break
    neg = any(dist[u] != INF and dist[u]+w < dist[v] for u, v, w in arcs)
    return dist, pred, log, neg, nodes

def kruskal_log(edges, nodes):
    par = {x: x for x in nodes}
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    log = []; tree = []
    for k, (u, v, w) in enumerate(sorted(edges, key=lambda e: (e[2], e[0], e[1])), 1):
        ru, rv = f(u), f(v)
        if ru != rv: par[ru] = rv; tree.append((u, v, w)); log.append((k, u, v, w, "accept"))
        else: log.append((k, u, v, w, "reject (cycle)"))
    return tree, log

def prim_log(edges, nodes, start):
    adj = defaultdict(list)
    for u, v, w in edges: adj[u].append((v, w)); adj[v].append((u, w))
    inT = [start]; tree = []; log = []
    while len(inT) < len(nodes):
        cand = sorted((w, u, v) for u in inT for v, w in adj[u] if v not in inT)
        w, u, v = cand[0]; inT.append(v); tree.append((u, v, w)); log.append((list(inT[:-1]), cand[:4], (u, v, w)))
    return tree, log

def edmonds_karp_log(cap, s, t):
    nodes = sorted({x for (u, v) in cap for x in (u, v)}); res = defaultdict(int)
    for (u, v), c in cap.items(): res[(u, v)] += c
    flow = 0; log = []
    while True:
        pred = {s: None}; q = deque([s])
        while q and t not in pred:
            u = q.popleft()
            for v in nodes:
                if v not in pred and res[(u, v)] > 0: pred[v] = u; q.append(v)
        if t not in pred: break
        path = [t]
        while pred[path[-1]] is not None: path.append(pred[path[-1]])
        path = path[::-1]; b = min(res[(path[i], path[i+1])] for i in range(len(path)-1))
        for i in range(len(path)-1): res[(path[i], path[i+1])] -= b; res[(path[i+1], path[i])] += b
        flow += b; log.append((path, b, flow))
    S = set(pred); cut = [(u, v, c) for (u, v), c in cap.items() if u in S and v not in S]
    fl = {(u, v): max(0, cap[(u, v)]-res[(u, v)]) for (u, v) in cap}
    return flow, log, S, cut, fl

def ssp_mincost_log(arcs, supply):
    """Successive shortest paths for min-cost flow.  arcs: (u, v, cost, cap); supply: node -> b (positive = supply, negative = demand).
    Uses a super source/sink and Bellman-Ford on the residual graph. Returns (flow dict, total cost, log)."""
    nodes = sorted({x for a in arcs for x in a[:2]}); E = []        # edge = [u, v, cost, residual capacity]
    def add(u, v, c, cap): E.append([u, v, c, cap]); E.append([v, u, -c, 0])
    for u, v, c, cap in arcs: add(u, v, c, cap)
    n0 = len(E)
    for n, b in supply.items():
        if b > 0: add("SRC", n, 0, b)
        elif b < 0: add(n, "SNK", 0, -b)
    allnodes = nodes+["SRC", "SNK"]; total = 0; log = []
    while True:
        dist = {x: INF for x in allnodes}; dist["SRC"] = 0; pred = {}
        for _ in range(len(allnodes)):
            ch = False
            for i, (u, v, c, cap) in enumerate(E):
                if cap > 0 and dist[u]+c < dist[v]: dist[v] = dist[u]+c; pred[v] = i; ch = True
            if not ch: break
        if dist["SNK"] == INF: break
        path = []; v = "SNK"
        while v != "SRC": i = pred[v]; path.append(i); v = E[i][0]
        path = path[::-1]; b = min(E[i][3] for i in path)
        for i in path: E[i][3] -= b; E[i ^ 1][3] += b
        total += b*dist["SNK"]
        nodes_path = [E[path[0]][1]]+[E[i][1] for i in path[1:-1]]
        rev = [(E[i][0], E[i][1]) for i in path[1:-1] if (i & 1) and i < n0]
        log.append((nodes_path, b, dist["SNK"], total, rev))
    flow = {(arcs[k][0], arcs[k][1]): E[2*k+1][3] for k in range(len(arcs))}
    return flow, total, log
