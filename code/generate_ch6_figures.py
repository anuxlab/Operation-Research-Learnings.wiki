"""Figures for Chapter 6 (network optimisation)."""
import matplotlib.pyplot as plt, networkx as nx
from generate_figures import BLUE, ORANGE, GREEN, RED, GREY, PURPLE, save
def draw(ax, pos, edges, directed=True, hi=(), labels=None, node_color="#dbeafe", hi_color=RED, nlab=None, cut=(), rad=0.0, title=""):
    G = nx.DiGraph() if directed else nx.Graph(); G.add_nodes_from(pos)
    for e in edges: G.add_edge(e[0], e[1])
    hi = {tuple(h) for h in hi}; hs = {tuple(sorted(h)) for h in hi} if not directed else hi
    ec = [hi_color if ((u, v) in hs or (not directed and tuple(sorted((u, v))) in hs)) else GREY for u, v in G.edges]; w = [3.2 if c == hi_color else 1.2 for c in ec]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_color, edgecolors="k", node_size=900)
    nx.draw_networkx_labels(G, pos, labels=nlab, ax=ax, font_size=9)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=ec, width=w, arrows=directed, arrowsize=16, node_size=900, connectionstyle=f"arc3,rad={rad}")
    if labels: nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax, font_size=8, label_pos=.5, bbox=dict(fc="white", ec="none", pad=.5), rotate=False)
    ax.set_title(title, fontsize=10); ax.axis("off")
def sp():
    pos = {"S": (0, 1), "A": (1.4, 2), "B": (1.4, 0), "C": (3, 2), "D": (3, 0), "T": (4.5, 1)}
    arcs = [("S","A",4),("S","B",2),("A","B",1),("A","C",5),("B","C",8),("B","D",10),("C","D",2),("C","T",6),("D","T",3)]
    fig, ax = plt.subplots(figsize=(7.5, 4)); d = {"S":0,"A":4,"B":2,"C":9,"D":11,"T":14}
    draw(ax, pos, arcs, hi=[("S","A"),("A","C"),("C","D"),("D","T")], labels={(u, v): w for u, v, w in arcs}, nlab={k: f"{k}\n[{d[k]}]" for k in pos}, title="Dijkstra from S — labels [distance]; shortest path S-A-C-D-T = 14"); save("fig06_shortest_path.png")
def bf():
    pos = {"s": (0, 1), "t": (1.6, 2), "x": (3.4, 2), "y": (1.6, 0), "z": (3.4, 0)}
    arcs = [("s","t",6),("s","y",7),("t","x",5),("t","y",8),("t","z",-4),("x","t",-2),("y","x",-3),("y","z",9),("z","x",7),("z","s",2)]
    d = {"s":0,"t":2,"x":4,"y":7,"z":-2}; fig, ax = plt.subplots(figsize=(7.5, 4.2))
    draw(ax, pos, arcs, hi=[("s","y"),("y","x"),("x","t"),("t","z")], labels={(u, v): w for u, v, w in arcs}, nlab={k: f"{k}\n[{d[k]}]" for k in pos}, rad=.12, title="Bellman–Ford: negative arcs allowed; shortest-path tree in red"); save("fig06_bellman_ford.png")
def mst():
    pos = {"A": (0, 2), "B": (1.6, 3), "C": (3.6, 3), "D": (1, .8), "E": (3, 1.5), "F": (2, -.3), "G": (4.4, .2)}
    E = [("A","B",7),("A","D",5),("B","C",8),("B","D",9),("B","E",7),("C","E",5),("D","E",15),("D","F",6),("E","F",8),("E","G",9),("F","G",11)]
    T = [("A","D"),("C","E"),("D","F"),("A","B"),("B","E"),("E","G")]; fig, ax = plt.subplots(figsize=(7.5, 4.4))
    draw(ax, pos, E, directed=False, hi=T, labels={(u, v): w for u, v, w in E}, title="Minimum spanning tree (red) — weight 5+5+6+7+7+9 = 39"); save("fig06_mst.png")
def mf():
    pos = {"s": (0, 1), "a": (1.6, 2), "b": (3.8, 2), "c": (1.6, 0), "d": (3.8, 0), "t": (5.4, 1)}
    cap = {("s","a"):16,("s","c"):13,("a","b"):12,("c","a"):4,("b","c"):9,("c","d"):14,("d","b"):7,("b","t"):20,("d","t"):4}
    fl = {("s","a"):12,("s","c"):11,("a","b"):12,("c","a"):0,("b","c"):0,("c","d"):11,("d","b"):7,("b","t"):19,("d","t"):4}
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); cutarcs = [("a","b"),("d","b"),("d","t")]
    draw(ax, pos, list(cap), hi=cutarcs, labels={k: f"{fl[k]}/{c}" for k, c in cap.items()}, title="Max flow = 23: flow/capacity; red arcs = minimum cut {s,a,c,d} | {b,t}"); save("fig06_maxflow.png")
def mc():
    pos = {"A": (0, 1), "B": (1.8, 2), "C": (1.8, 0), "D": (3.6, 1)}
    arcs = [("A","B",2,15),("A","C",4,10),("B","C",1,10),("B","D",3,10),("C","D",2,15)]; fl = {("A","B"):15,("A","C"):5,("B","C"):5,("B","D"):10,("C","D"):0}
    fig, ax = plt.subplots(figsize=(7, 3.8)); draw(ax, pos, [(u, v) for u, v, *_ in arcs], hi=[k for k, v in fl.items() if v > 0], labels={(u, v): f"flow {fl[(u,v)]} (c={c}, u={k})" for u, v, c, k in arcs}, nlab={"A": "A\n+20", "B": "B\n0", "C": "C\n−10", "D": "D\n−10"}, title="Min-cost flow, total cost 85 (labels: flow, unit cost c, capacity u)"); save("fig06_mincost.png")
def p6():
    # P6.1
    pos = {"O": (0, 1), "A": (1.4, 2), "B": (1.4, 0), "C": (3, 2), "D": (3, 0), "E": (4.5, 1)}
    a1 = [("O","A",3),("O","B",6),("A","B",2),("A","C",7),("B","C",3),("B","D",8),("C","D",2),("C","E",6),("D","E",3)]; d = {"O":0,"A":3,"B":5,"C":8,"D":10,"E":13}
    fig, ax = plt.subplots(figsize=(7.5, 4)); draw(ax, pos, a1, hi=[("O","A"),("A","B"),("B","C"),("C","D"),("D","E")], labels={(u, v): w for u, v, w in a1}, nlab={k: f"{k}\n[{d[k]}]" for k in pos}, title="P6.1  shortest path O→E = 13"); save("fig_p6_1.png")
    # P6.2
    pos = {"1": (0, 1), "2": (1.6, 2), "3": (1.6, 0), "4": (3.4, 1)}
    b2 = [("1","2",4),("1","3",5),("2","3",-3),("3","4",4),("2","4",6),("4","2",-2)]; fig, ax = plt.subplots(figsize=(6.5, 4))
    draw(ax, pos, b2, hi=[("2","3"),("3","4"),("4","2")], labels={(u, v): w for u, v, w in b2}, rad=.1, title="P6.2  negative cycle 2→3→4→2 of weight −3+4−2 = −1"); save("fig_p6_2.png")
    # P6.3
    pos = {"A": (0, 1), "B": (1.2, 2), "C": (1.2, 0), "D": (2.8, 2), "E": (2.8, 0), "F": (4, 1)}
    E = [("A","B",4),("A","C",3),("B","C",5),("B","D",6),("C","D",7),("C","E",8),("D","E",2),("D","F",9),("E","F",5)]
    fig, ax = plt.subplots(figsize=(7, 4)); draw(ax, pos, E, directed=False, hi=[("D","E"),("A","C"),("A","B"),("E","F"),("B","D")], labels={(u, v): w for u, v, w in E}, title="P6.3  minimum spanning tree, weight 20"); save("fig_p6_3.png")
    # P6.4
    pos = {"S": (0, 1), "1": (1.5, 2), "2": (1.5, 0), "3": (3.2, 2), "4": (3.2, 0), "T": (4.7, 1)}
    cap = {("S","1"):10,("S","2"):8,("1","2"):2,("1","3"):5,("2","4"):10,("3","T"):7,("4","3"):6,("4","T"):10}
    fl = {("S","1"):7,("S","2"):8,("1","2"):2,("1","3"):5,("2","4"):10,("3","T"):5,("4","3"):0,("4","T"):10}
    fig, ax = plt.subplots(figsize=(7.5, 4.2)); draw(ax, pos, list(cap), hi=[("S","2"),("1","2"),("1","3")], labels={k: f"{fl[k]}/{c}" for k, c in cap.items()}, title="P6.4  max flow 15 (flow/capacity); min cut = red arcs"); save("fig_p6_4.png")
    # P6.5
    pos = {"W1": (0, 1.6), "W2": (0, 0), "H1": (2, 1.6), "H2": (2, 0), "C1": (4, 1.6), "C2": (4, 0)}
    arcs = [("W1","H1",4,20),("W1","H2",6,15),("W2","H1",5,25),("W2","H2",3,20),("H1","C1",2,25),("H1","C2",5,15),("H2","C1",4,10),("H2","C2",1,25)]
    fl = {("W1","H1"):20,("W1","H2"):10,("W2","H1"):0,("W2","H2"):20,("H1","C1"):20,("H1","C2"):0,("H2","C1"):5,("H2","C2"):25}
    fig, ax = plt.subplots(figsize=(7.5, 4.2)); draw(ax, pos, [(u, v) for u, v, *_ in arcs], hi=[k for k, v in fl.items() if v > 0], labels={(u, v): f"{fl[(u,v)]}" for u, v, c, k in arcs}, nlab={"W1": "W1\n+30", "W2": "W2\n+20", "H1": "H1", "H2": "H2", "C1": "C1\n−25", "C2": "C2\n−25"}, title="P6.5  optimal transshipment plan, cost 285 (red = used arcs)"); save("fig_p6_5.png")
    # P6.8
    n = [2000, 4000, 8000, 16000]; dj = [0.0046, 0.0069, 0.0157, 0.0479]; bf = [0.0091, 0.0132, 0.0433, 0.1377]
    fig, ax = plt.subplots(figsize=(6.2, 3.8)); ax.loglog(n, dj, "o-", color=BLUE, label="Dijkstra"); ax.loglog(n, bf, "s-", color=RED, label="Bellman–Ford"); ax.set_xlabel("nodes n (m = 4n)"); ax.set_ylabel("seconds (best of 3)"); ax.legend(); ax.set_title("P6.8  running time on random sparse digraphs"); save("fig_p6_8.png")
if __name__ == "__main__":
    for f in [sp, bf, mst, mf, mc, p6]: f(); print("ok", f.__name__)
