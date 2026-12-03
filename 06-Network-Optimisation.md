# 06. Network Optimisation

A network is a graph \(G=(V,E)\). Arcs may carry cost, time, capacity, risk or reliability. Problems include shortest path, spanning tree, maximum flow, minimum-cost flow, matching, network design and routing.

## Dijkstra numerical
Arcs: A–B=4, A–C=2, C–B=1, B–D=5, C–D=8, C–E=10, D–E=2. Find shortest A→E.

| Step | Action | Tentative distances |
|---|---|---|
| 1 | Initialise | A=0; others=∞ |
| 2 | Relax A arcs | B=4,C=2 |
| 3 | Select C; relax C arcs | B=3,D=10,E=12 |
| 4 | Select B; relax B→D | D=8 |
| 5 | Select D; relax D→E | E=10 |
| 6 | Trace predecessors | A–C–B–D–E; length 10 |

Dijkstra requires nonnegative arc weights. Bellman–Ford supports negative edges (but not reachable negative cycles). Max-flow min-cut provides an optimality certificate for maximum flow. Applications include water, telecom, power, evacuation and data-centre networks.

## Questions
1. What does a cut represent? **Answer:** A partition of nodes; its capacity is the sum of capacities of arcs directed across the cut.
2. Name a routing problem with capacity and time windows. **Answer:** Capacitated vehicle routing problem with time windows (CVRPTW).
