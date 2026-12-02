# 05 — Project Management, Scheduling and Decision Analysis

## 5.1 PERT and CPM

A project is a directed acyclic network of activities and precedence relations.

- **CPM (Critical Path Method):** typically uses deterministic activity durations.
- **PERT (Program Evaluation and Review Technique):** models uncertain durations using three estimates.

For PERT, optimistic \(a\), most likely \(m\), pessimistic \(b\):

$$
t_e=\frac{a+4m+b}{6},\qquad
\sigma^2=\left(\frac{b-a}{6}\right)^2.
$$

The critical path is the longest-duration path through the precedence network; it determines project duration under the assumed durations.

## 5.2 Forward and backward pass

For activity \(i\):
- Earliest start \(ES_i\), earliest finish \(EF_i=ES_i+d_i\).
- Latest finish \(LF_i\), latest start \(LS_i=LF_i-d_i\).
- Total float \(TF_i=LS_i-ES_i=LF_i-EF_i\).

Activities with zero total float are critical under the current schedule. Multiple critical paths may exist.

```mermaid
flowchart LR
 A[Start] --> B[A: 3 days]
 A --> C[B: 4 days]
 B --> D[C: 5 days]
 C --> D
 D --> E[Finish]
```

In this example, the two paths are A→C→Finish and B→C→Finish; path durations must be computed using the stated network and activity durations. The diagram illustrates precedence, not a universal project template.

## 5.3 PERT probability approximation

If activity durations are independent and the critical path remains unchanged, approximate project duration as normal:

$$
\mu_P=\sum_{i\in CP}t_{e,i},\qquad
\sigma_P^2=\sum_{i\in CP}\sigma_i^2.
$$

For deadline \(T\), \(Z=(T-\mu_P)/\sigma_P\), and the completion probability is approximated by \(\Phi(Z)\). This approximation can be weak when paths are close, durations are correlated, or distributions are highly non-normal.

## 5.4 Sequencing and scheduling

Sequencing decides the order of jobs; scheduling assigns start/finish times and resources.

Common single-machine rules:
- FCFS: first come, first served.
- SPT: shortest processing time; often minimizes mean flow time when all jobs are available.
- EDD: earliest due date; minimizes maximum lateness on a single machine under standard assumptions.
- Critical ratio: \((\text{time until due})/(\text{remaining processing time})\).

For parallel machines, job shops, sequence-dependent setups, and resource constraints, simple priority rules may be heuristics rather than optimal methods.

## 5.5 Dependency Structure Matrix (DSM)

A DSM is a square matrix in which rows and columns represent activities/components; a marked cell indicates dependency. It helps expose feedback, coupling, iteration, and opportunities for parallel execution. Reordering rows/columns can reveal block structure; strongly coupled blocks may need iterative coordination.

## 5.6 M7 management and quality tools

The classic seven management/planning tools are commonly listed as:
1. affinity diagram;
2. interrelationship digraph;
3. tree diagram;
4. matrix diagram;
5. prioritization matrix;
6. process decision program chart (PDPC);
7. activity network diagram.

They support problem structuring and team decision-making. They are not optimization algorithms by themselves, but they can improve model scope, causal understanding, and implementation planning.

## 5.7 Decision analysis

Decision analysis structures choices under certainty, risk, or uncertainty.

- **Expected monetary value:** \(\sum_s p_s v(a,s)\).
- **Expected opportunity loss:** expected regret relative to the best action in each state.
- **Maximin:** conservative decision maximizing worst-case payoff.
- **Maximax:** optimistic decision maximizing best-case payoff.
- **Minimax regret:** minimize worst possible regret.
- **Value of information:** expected improvement from additional information, net of its cost.

Example: choose project A or B. Under high demand (probability 0.6), payoffs are 100 and 70; under low demand (0.4), payoffs are 20 and 50. EMV(A)=68; EMV(B)=62. Choose A by EMV, assuming risk neutrality.

## Questions and solutions

**Q1. Compute PERT expected duration for \(a=2,m=5,b=8\).**  
**Solution:** \(t_e=(2+20+8)/6=5\) days; variance \(=((8-2)/6)^2=1\) day².

**Q2. A path has expected duration 20 days and variance 9. Approximate probability of finishing within 23 days.**  
**Solution:** \(\sigma=3\), \(Z=(23-20)/3=1\), probability \(\Phi(1)\approx0.8413\), subject to PERT approximation assumptions.

**Q3. What is total float?**  
**Answer:** The amount an activity can be delayed without delaying the project completion time, under the current network schedule.

**Q4. Calculate EMV for action C with payoffs 80 and 10 under probabilities 0.25 and 0.75.**  
**Solution:** \(0.25(80)+0.75(10)=27.5\).

**Q5. Why use DSM?**  
**Answer:** To visualize and analyze dependencies, feedback, coupled work packages, and sequencing/coordination opportunities.
