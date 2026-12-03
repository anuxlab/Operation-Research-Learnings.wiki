# 08. Dynamic Programming

Bellman's optimality principle says that an optimal policy has optimal remaining decisions after any first decision. Define stages, state, decisions, transition and value function. Use forward or backward recursion.

## 0/1 knapsack numerical
Capacity 5 kg. Items A=(weight 2,value 12), B=(3,20), C=(4,25).

| Step | Choice | Total weight | Total value | Feasible? |
|---|---|---:|---:|---|
| 1 | A | 2 | 12 | yes |
| 2 | B | 3 | 20 | yes |
| 3 | C | 4 | 25 | yes |
| 4 | A+B | 5 | 32 | yes |
| 5 | A+C | 6 | 37 | no |
| 6 | B+C | 7 | 45 | no |
| 7 | A+B+C | 9 | 57 | no |

Optimal selection is A+B, value 32. Recurrence: \(V(i,w)=\max\{V(i-1,w),v_i+V(i-1,w-w_i)\}\) when item i fits; otherwise carry forward the previous value.

Applications include equipment replacement, battery scheduling, inventory, resource allocation and MDPs. State-space explosion may require aggregation, dominance, bounds or approximation.

## Questions
1. What is a state? **Answer:** A compact summary of past information sufficient to determine future transitions and costs.
2. When is DP attractive? **Answer:** When a problem has optimal substructure and manageable state/action spaces.
