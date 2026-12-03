# 17. Heuristics, Metaheuristics and Matheuristics

Exact algorithms seek proof of optimality; heuristics seek good solutions quickly. Metaheuristics provide general search frameworks: local search, tabu search, simulated annealing, genetic algorithms, variable neighbourhood search (VNS), iterated local search and large-neighbourhood search. Matheuristics combine mathematical programming and heuristic search.

## 2-opt tour numerical
Initial tour A–B–C–D–A has edges AB=10, BC=8, CD=9, DA=7. Alternative edges AC=6 and BD=5.

| Step | Operation | Tour cost |
|---|---|---:|
| 1 | Initial tour | 10+8+9+7=34 |
| 2 | Remove AB and CD | −10−9 |
| 3 | Add AC and BD | +6+5 |
| 4 | New tour A–C–B–D–A | 6+8+5+7=26 |
| 5 | Improvement | 34−26=8 (23.5%) |

Report feasibility, objective, runtime, gap, memory, seeds, stopping rule and distributions across independent runs. Compare against strong baselines and perform ablation studies.

## Questions
1. Does a heuristic usually prove optimality? **Answer:** No, unless paired with a valid bound/certificate that closes the gap.
2. Why use multiple random seeds? **Answer:** To quantify stochastic variability and avoid cherry-picking.
