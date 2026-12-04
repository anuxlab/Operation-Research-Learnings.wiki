"""Chapter 6 verification with NetworkX and an explicit LP."""
import networkx as nx, numpy as np
from scipy.optimize import linprog
G = nx.DiGraph(); [G.add_edge(u, v, weight=w) for u, v, w in [("S","A",4),("S","B",2),("A","B",1),("A","C",5),("B","C",8),("B","D",10),("C","D",2),("C","T",6),("D","T",3)]]
print("shortest S-T:", nx.dijkstra_path(G, "S", "T"), nx.dijkstra_path_length(G, "S", "T"))
H = nx.DiGraph(); [H.add_edge(u, v, weight=w) for u, v, w in [("s","t",6),("s","y",7),("t","x",5),("t","y",8),("t","z",-4),("x","t",-2),("y","x",-3),("y","z",9),("z","x",7),("z","s",2)]]
print("Bellman-Ford distances:", nx.single_source_bellman_ford_path_length(H, "s"))
U = nx.Graph(); [U.add_edge(u, v, weight=w) for u, v, w in [("A","B",7),("A","D",5),("B","C",8),("B","D",9),("B","E",7),("C","E",5),("D","E",15),("D","F",6),("E","F",8),("E","G",9),("F","G",11)]]
T = nx.minimum_spanning_tree(U); print("MST weight:", T.size(weight="weight"), sorted(T.edges))
F = nx.DiGraph(); [F.add_edge(u, v, capacity=c) for (u, v), c in {("s","a"):16,("s","c"):13,("a","b"):12,("c","a"):4,("b","c"):9,("c","d"):14,("d","b"):7,("b","t"):20,("d","t"):4}.items()]
val, part = nx.minimum_cut(F, "s", "t"); print("max flow = min cut:", val, part)
M = nx.DiGraph(); arcs = [("A","B",2,15),("A","C",4,10),("B","C",1,10),("B","D",3,10),("C","D",2,15)]
[M.add_edge(u, v, weight=c, capacity=k) for u, v, c, k in arcs]; [M.add_node(n, demand=d) for n, d in {"A":-20,"B":0,"C":10,"D":10}.items()]
fl = nx.min_cost_flow(M); print("min-cost flow:", nx.cost_of_flow(M, fl), fl)
nodes = ["A","B","C","D"]; Ai = np.zeros((4, 5))
for k, (u, v, c, cap) in enumerate(arcs): Ai[nodes.index(u), k] = 1; Ai[nodes.index(v), k] = -1
r = linprog([a[2] for a in arcs], A_eq=Ai, b_eq=[20,0,-10,-10], bounds=[(0, a[3]) for a in arcs], method="highs"); print("same LP (incidence matrix):", r.fun, r.x)
