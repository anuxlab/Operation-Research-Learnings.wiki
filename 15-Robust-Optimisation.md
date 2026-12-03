# 15. Robust Optimisation

Robust optimisation seeks decisions that perform acceptably for all parameter values in a specified uncertainty set. It is useful when bounds are credible but probability distributions are not. Robustness can be conservative, so uncertainty sets should be justified and calibrated.

## Capacity numerical
Capacity costs ₹100/unit. Demand is in [90,110]; shortage penalty ₹300/unit. Cost C(K,d)=100K+300 max(0,d−K).

| Step | Capacity | Worst case at demand 110 |
|---|---:|---:|
| 1 | K=100 | ₹10,000+₹3,000=₹13,000 |
| 2 | K=110 | ₹11,000+₹0=₹11,000 |
| 3 | Compare | K=110 is better for this worst-case criterion |

This simplified example omits capacity limits and other operating costs. Robust feasibility and worst-case objective optimisation are distinct modelling choices.

## Questions
1. How does robust optimisation differ from stochastic optimisation? **Answer:** Robust models protect against all values in an uncertainty set; stochastic models use probability distributions/scenarios.
2. What is conservatism? **Answer:** Protection against extreme cases may increase cost under typical conditions.
