"""Chapter 8 verification: each DP result is re-derived by brute force / a solver."""
import itertools, numpy as np, networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds, minimize
# 8.1 shortest route
arcs = {("A","B"):3,("A","C"):5,("A","D"):4,("B","E"):8,("B","F"):5,("B","G"):7,("C","E"):4,("C","F"):3,("C","G"):5,("D","E"):5,("D","F"):1,("D","G"):6,("E","H"):2,("E","I"):5,("F","H"):7,("F","I"):4,("G","H"):4,("G","I"):4,("H","J"):4,("I","J"):5}
G = nx.DiGraph(); [G.add_edge(u, v, weight=w) for (u, v), w in arcs.items()]; print("8.1", nx.dijkstra_path(G, "A", "J"), nx.dijkstra_path_length(G, "A", "J"))
# 8.2 allocation
R = [[0,6,10,13,15,16,16],[0,4,8,12,15,17,18],[0,6,9,11,12,12,12]]
print("8.2", max((sum(R[i][x[i]] for i in range(3)), x) for x in itertools.product(range(7), repeat=3) if sum(x) == 6))
# 8.3 knapsack
items = [(3,4),(4,4),(2,3),(5,8),(3,5)]; print("8.3", max((sum(v for (w, v), x in zip(items, xs) if x), xs) for xs in itertools.product([0,1], repeat=5) if sum(w for (w, v), x in zip(items, xs) if x) <= 9))
# 8.4 replacement
P = 100; m = [10,14,20,28,38]; sv = {1:60,2:45,3:30,4:15,5:5}; best = []
for pol in itertools.product(["keep","replace"], repeat=5):
    a = 0; c = 0; ok = True
    for x in pol:
        if x == "keep":
            if a >= len(m): ok = False; break
            c += m[a]; a += 1
        else:
            if a == 0: ok = False; break
            c += P-sv[a]+m[0]; a = 1
    if ok: best.append((c-sv.get(a, 0), pol))
print("8.4", sorted(best)[:2])
# 8.5 lot sizing MILP
d = [40,60,50,70,30]; K = 100; h = 1; T = 5; nv = 3*T; c = [0]*T+[h]*T+[K]*T; Aeq = []; Aub = []
for t in range(T):
    r = np.zeros(nv); r[t] = 1; r[T+t] = -1
    if t > 0: r[T+t-1] = 1
    Aeq.append(r); r2 = np.zeros(nv); r2[t] = 1; r2[2*T+t] = -sum(d); Aub.append(r2)
res = milp(c, constraints=[LinearConstraint(np.array(Aeq), d, d), LinearConstraint(np.array(Aub), -np.inf, 0)], integrality=[1]*nv, bounds=Bounds(0, np.inf)); print("8.5", round(res.fun), res.x[:T].round())
# 8.6 continuous
r = minimize(lambda x: sum(xi**2 for xi in x), [3,3,4], constraints=[{"type":"eq","fun":lambda x: sum(x)-10}]); print("8.6", r.x.round(4), round(r.fun, 4))
# 8.7 reliability
rel = [.7,.8,.6]; cost = [3,4,2]
print("8.7", max((np.prod([1-(1-rel[i])**k[i] for i in range(3)]), k) for k in itertools.product(range(1,6), repeat=3) if sum(a*b for a, b in zip(k, cost)) <= 14))
