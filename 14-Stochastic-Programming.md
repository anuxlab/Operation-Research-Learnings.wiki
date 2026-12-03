# 14. Stochastic Programming

Stochastic programming models uncertain parameters using scenarios or distributions. Two-stage models choose first-stage decisions before uncertainty is observed and recourse decisions afterwards: \(\min_x c^Tx+E[Q(x,ξ)]\). Methods include scenario trees, chance constraints, CVaR, sample-average approximation, Benders decomposition and progressive hedging.

## Newsvendor scenario evaluation
Demand is 80 with probability 0.4 or 120 with probability 0.6. Purchase cost ₹5, selling price ₹10 and salvage ₹2. Evaluate Q=100.

| Step | Demand | Sales | Leftover | Profit |
|---|---:|---:|---:|---:|
| 1 | 80 | 80 | 20 | 10×80+2×20−5×100=₹740 |
| 2 | 120 | 100 | 0 | 10×100−5×100=₹500 |
| 3 | Expected | — | — | 0.4×740+0.6×500=₹596 |

This evaluates Q=100; it does not prove it is optimal. Compare candidate quantities or use the critical fractile. Applications include energy dispatch, inventory, capacity expansion, disaster response and uncertain routing.

## Questions
1. Why use scenarios? **Answer:** To approximate uncertain outcomes and their effect on decisions.
2. What is CVaR? **Answer:** A tail-risk measure based on expected loss beyond a value-at-risk threshold.
