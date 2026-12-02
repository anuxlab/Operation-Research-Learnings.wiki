# 08 — Dynamic Programming

## 8.1 Core idea

Dynamic programming (DP) decomposes a multistage problem into states and decisions. It is especially useful when a problem has a recursive structure and overlapping subproblems.

A DP model specifies:
- stage \(t\);
- state \(s_t\), summarizing information needed for future decisions;
- action \(a_t\);
- transition \(s_{t+1}=T_t(s_t,a_t)\);
- stage cost/reward \(g_t(s_t,a_t)\);
- terminal value.

## 8.2 Bellman's principle of optimality

An optimal policy has the property that, whatever the initial state and first decision, the remaining decisions must form an optimal policy for the state reached.

For a finite-horizon minimization problem:

$$
V_t(s)=\min_{a\in A_t(s)}
\left\{g_t(s,a)+V_{t+1}(T_t(s,a))\right\},
$$

with terminal condition \(V_{T+1}(s)=0\) (or a terminal cost).

## 8.3 Backward and forward approaches

- **Backward recursion:** start from terminal stage and calculate value functions toward the initial state. Common for finite-horizon stochastic/ deterministic DP.
- **Forward recursion:** propagate reachable states and accumulated costs from the initial condition. Useful when the reachable-state structure is sparse or path-oriented.

## 8.4 Worked example — shortest path as DP

Network arcs: A→B cost 2, A→C cost 5, B→D cost 4, C→D cost 1, B→E cost 7, D→E cost 2. Let \(V(i)\) be minimum cost from node \(i\) to E.

$$
V(E)=0,\quad V(D)=2,
$$
$$
V(B)=\min\{4+V(D),7+V(E)\}=6,
$$
$$
V(C)=1+V(D)=3,
$$
$$
V(A)=\min\{2+V(B),5+V(C)\}=\min\{8,8\}=8.
$$

Both A-B-D-E and A-C-D-E have cost 8.

## 8.5 Knapsack recurrence

For item \(i\) with value \(v_i\), weight \(w_i\), capacity \(W\), let \(F(i,w)\) be the maximum value using first \(i\) items and capacity \(w\):

$$
F(i,w)=\max\{F(i-1,w),\ v_i+F(i-1,w-w_i)\}
$$

when \(w_i\leq w\); otherwise only the first term. Complexity is \(O(nW)\), which is pseudo-polynomial because it depends on numeric capacity \(W\), not its bit-length.

## 8.6 Continuous and discrete state/action spaces

Discrete DP can enumerate states exactly if the state space is manageable. Continuous DP often requires discretization, approximation, convexity structure, or specialized methods. The curse of dimensionality occurs when state dimension or discretization resolution grows rapidly.

## Questions and solutions

**Q1. What makes a state sufficient?**  
**Answer:** It must contain all information from the past needed to determine feasible future actions, transitions, and costs.

**Q2. Solve a two-stage choice.** At stage 1 choose A (cost 3, next-state value 4) or B (cost 5, next-state value 1).  
**Solution:** A costs \(3+4=7\); B costs \(5+1=6\). Choose B.

**Q3. Why is \(O(nW)\) knapsack DP pseudo-polynomial?**  
**Answer:** \(W\) is a numeric value whose binary encoding takes \(O(\log W)\) bits; runtime is polynomial in \(W\), not in the input encoding length.

**Q4. State Bellman's principle.**  
**Answer:** Every suffix of an optimal policy is optimal for the state reached at the start of that suffix.
