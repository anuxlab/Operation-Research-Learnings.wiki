# 16. Multi-objective Optimisation and MCDM

Cost, emissions, service, risk and equity may conflict. A solution is Pareto efficient if no objective can improve without worsening another. Methods include weighted sums, epsilon-constraint, goal programming, lexicographic optimisation, AHP, TOPSIS, ELECTRE and PROMETHEE.

## Weighted-score numerical
Weights: cost 0.5, quality 0.3, reliability 0.2. Higher scores are preferred.

| Supplier | Cost | Quality | Reliability | Weighted score |
|---|---:|---:|---:|---:|
| A | 9 | 7 | 6 | 0.5×9+0.3×7+0.2×6=7.8 |
| B | 7 | 9 | 8 | 3.5+2.7+1.6=7.8 |
| C | 8 | 8 | 7 | 4.0+2.4+1.4=7.8 |

All tie under the selected weights. Check scale normalisation, stakeholder preference and sensitivity to weights; weighted scores do not automatically establish Pareto dominance.

## Questions
1. What is a Pareto front? **Answer:** The set of non-dominated feasible objective vectors.
2. Why conduct weight sensitivity? **Answer:** Rankings can change substantially with subjective weights.
