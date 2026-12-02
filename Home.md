# Introduction to Optimization & Operations Research

> A structured, mathematics-first learning wiki covering Operations Research (OR), linear and integer optimization, duality, networks, project management, dynamic programming, queues, inventory, and nonlinear programming. Each chapter combines intuition, formal models, algorithms, worked examples, visual explanations, and self-assessment with solutions.

**Audience:** undergraduate and postgraduate students, engineers, analysts, and researchers who need to formulate, solve, interpret, and communicate optimization models.

![Optimization landscape](images/optimization-landscape.png)

## Learning paths

| If your goal is… | Suggested path |
|---|---|
| Understand OR as a discipline | [01 — Foundations of OR](01-Foundations-of-OR.md) |
| Learn mathematical programming | [02 — Linear Programming](02-Linear-Programming.md) → [03 — Duality](03-Duality-and-Sensitivity.md) |
| Model practical allocation and routing problems | [04 — LP Applications](04-Applications-of-LP.md) → [07 — Integer Programming](07-Integer-Programming.md) |
| Plan projects and make decisions | [05 — Project Management](05-Project-Management-and-Decision-Analysis.md) |
| Model sequential decisions | [08 — Dynamic Programming](08-Dynamic-Programming.md) |
| Analyze congestion and waiting | [09 — Queueing Models](09-Queueing-Models.md) |
| Control replenishment and stock | [10 — Inventory Management](10-Inventory-Control-and-Management.md) |
| Study smooth nonlinear models | [11 — Nonlinear Programming](11-Nonlinear-Programming.md) |

## Curriculum map

1. [Origin, scope, systems approach, OR methodology and model development](01-Foundations-of-OR.md)
2. [Linear programming: geometry, simplex, two-phase, Big-M and revised simplex](02-Linear-Programming.md)
3. [Duality, complementary slackness, dual simplex and sensitivity](03-Duality-and-Sensitivity.md)
4. [Transportation, assignment, bounded variables, DSS and game theory](04-Applications-of-LP.md)
5. [PERT/CPM, sequencing, scheduling, DSM, M7 tools and decision analysis](05-Project-Management-and-Decision-Analysis.md)
7. [Integer programming, branch-and-bound, cuts, TSP, cutting stock and network flow](07-Integer-Programming.md)
8. [Dynamic programming and Bellman's principle](08-Dynamic-Programming.md)
9. [Queueing theory: M/M/1, M/M/c, finite populations and M/G/1](09-Queueing-Models.md)
10. [Inventory theory: EOQ, reorder points, safety stock and multi-echelon systems](10-Inventory-Control-and-Management.md)
11. [Unconstrained and constrained nonlinear programming, Lagrange and KKT](11-Nonlinear-Programming.md)

> **Numbering note:** Chapter numbers intentionally follow the supplied course outline. The source outline jumps from 5 to 7; no unlisted Chapter 6 has been invented.

## How to use this wiki

- Read the concept and assumptions before applying a formula.
- Translate each word problem into **decision variables → objective → constraints → domains**.
- Work through the numerical example without looking at the solution first.
- Use the questions at the end of every chapter for retrieval practice.
- Treat solver output as evidence to interpret, not as a substitute for model validation.

## Mathematical and visual conventions

- Vectors are column vectors unless stated otherwise.
- \(x \geq 0\) means componentwise non-negativity.
- \(A^\mathsf{T}\) denotes matrix transpose.
- A feasible solution satisfies every constraint and variable-domain restriction.
- An optimum is always relative to the stated model, data, assumptions, and objective.

## Scope and academic integrity

This is a teaching resource, not a replacement for the cited textbooks or instructor guidance. Numerical values are illustrative unless explicitly attributed. Model assumptions should be stated and tested before using results in operational decisions.

## References

See [References and further reading](References-and-Further-Reading.md) for the complete bibliography and clickable source links.
