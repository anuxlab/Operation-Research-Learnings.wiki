"""Project-management algorithms with logs: CPM, PERT, time-cost crashing (LP), resource levelling, sequencing (SPT/EDD/Johnson), DSM partitioning."""
import itertools, math, numpy as np, networkx as nx
from scipy.optimize import linprog
from scipy.stats import norm

def cpm(acts):
    """acts: {name: (duration, [predecessors])}. Returns dict with ES, EF, LS, LF, TF, FF and critical path list(s)."""
    G = nx.DiGraph(); [G.add_node(a, d=d) for a, (d, p) in acts.items()]
    for a, (d, p) in acts.items():
        for q in p: G.add_edge(q, a)
    order = list(nx.topological_sort(G)); ES = {}; EF = {}
    for a in order: ES[a] = max([EF[q] for q in acts[a][1]], default=0); EF[a] = ES[a]+acts[a][0]
    T = max(EF.values()); LF = {}; LS = {}
    for a in reversed(order): LF[a] = min([LS[s] for s in G.successors(a)], default=T); LS[a] = LF[a]-acts[a][0]
    TF = {a: LS[a]-ES[a] for a in acts}; FF = {a: min([ES[s] for s in G.successors(a)], default=T)-EF[a] for a in acts}
    crit = [a for a in order if TF[a] == 0]
    H = G.subgraph(crit); srcs = [a for a in crit if not list(H.predecessors(a))]; snks = [a for a in crit if not list(H.successors(a))]
    paths = [p for u in srcs for v in snks for p in nx.all_simple_paths(H, u, v)]
    return dict(order=order, ES=ES, EF=EF, LS=LS, LF=LF, TF=TF, FF=FF, T=T, crit=crit, paths=paths, G=G)

def pert(acts3, crit_paths):
    """acts3: {name: (a, m, b, preds)}.  Returns expected durations and variances."""
    te = {k: (a+4*m+b)/6 for k, (a, m, b, p) in acts3.items()}; var = {k: ((b-a)/6)**2 for k, (a, m, b, p) in acts3.items()}
    return te, var

def crash_lp(acts, T_target):
    """acts: {name: (normal_time, crash_time, normal_cost, crash_cost, preds)}. Min crash cost to finish by T_target (LP)."""
    names = list(acts); n = len(names); idx = {a: i for i, a in enumerate(names)}
    # variables: crash amounts y_i (n), start times s_i (n), finish time of project Tn (1)
    nv = 2*n+1; c = np.zeros(nv); slope = {}
    for a in names:
        tn, tc, cn, cc, p = acts[a]; slope[a] = (cc-cn)/(tn-tc) if tn > tc else 0; c[idx[a]] = slope[a]
    Aub = []; bub = []; 
    for a in names:
        tn, tc, cn, cc, p = acts[a]; i = idx[a]
        for q in p:   # s_q + (tn_q - y_q) <= s_a
            j = idx[q]; r = np.zeros(nv); r[n+j] = 1; r[j] = -1; r[n+i] = -1; Aub.append(r); bub.append(-acts[q][0])
        r = np.zeros(nv); r[n+i] = 1; r[i] = -1; r[2*n] = -1; Aub.append(r); bub.append(-tn)     # s_a + tn - y_a <= Tn
    bounds = [(0, acts[a][0]-acts[a][1]) for a in names]+[(0, None)]*n+[(0, T_target)]
    r = linprog(c, A_ub=np.array(Aub), b_ub=bub, bounds=bounds, method="highs")
    if r.status != 0: return None
    y = {a: r.x[idx[a]] for a in names}; return r.fun, y, slope

def johnson(jobs):
    """jobs: {name: (t1, t2)}; returns Johnson sequence for the 2-machine flow shop."""
    left = sorted([j for j in jobs if jobs[j][0] <= jobs[j][1]], key=lambda j: jobs[j][0]); right = sorted([j for j in jobs if jobs[j][0] > jobs[j][1]], key=lambda j: -jobs[j][1])
    return left+right

def flowshop_schedule(jobs, seq):
    t1 = 0; t2 = 0; rows = []
    for j in seq:
        a, b = jobs[j]; s1 = t1; e1 = s1+a; s2 = max(e1, t2); e2 = s2+b; t1, t2 = e1, e2; rows.append((j, s1, e1, s2, e2))
    return rows, t2

def dsm_partition(names, deps):
    """deps: set of (i, j) meaning task i needs input from task j (i depends on j). Returns SCC blocks in feasible order."""
    G = nx.DiGraph(); G.add_nodes_from(names); G.add_edges_from([(j, i) for i, j in deps])   # information flows j -> i
    C = nx.condensation(G); order = list(nx.topological_sort(C)); return [sorted(C.nodes[c]["members"], key=names.index) for c in order]
