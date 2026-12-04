"""P6.8: running time of Dijkstra vs Bellman-Ford (NetworkX) on random sparse digraphs, m = 4n, weights U{1..20}."""
import time, random, networkx as nx
random.seed(3)
for n in (2000, 4000, 8000, 16000):
    G = nx.gnm_random_graph(n, 4*n, seed=n, directed=True)
    for u, v in G.edges: G[u][v]["weight"] = random.randint(1, 20)
    best = {}
    for name, f in (("dijkstra", nx.single_source_dijkstra_path_length), ("bellman-ford", nx.single_source_bellman_ford_path_length)):
        ts = []
        for _ in range(3): t0 = time.perf_counter(); f(G, 0); ts.append(time.perf_counter()-t0)
        best[name] = min(ts)
    print(n, 4*n, "dijkstra %.4fs  bellman-ford %.4fs  ratio %.1f" % (best["dijkstra"], best["bellman-ford"], best["bellman-ford"]/best["dijkstra"]))
