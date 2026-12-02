# 01 — Origin, Scope and Methodology of Operations Research

## 1.1 What is Operations Research?

Operations Research (OR) is the systematic application of mathematical modelling, statistics, algorithms, and scientific reasoning to support better decisions in complex systems. It asks: **given scarce resources, competing objectives, uncertainty, and operational rules, what decision performs best?**

OR is not synonymous with optimization. Optimization is a central family of methods within OR; OR also includes simulation, forecasting, queueing analysis, decision theory, project analysis, and implementation.

### Historical origin

Modern OR developed rapidly during the Second World War, when interdisciplinary teams analyzed radar deployment, convoy protection, search, logistics, and allocation of scarce military resources. After the war, these methods moved into manufacturing, transportation, energy, healthcare, finance, telecommunications, and public policy. Linear programming, game theory, inventory theory, and digital computing accelerated the discipline's growth.

The historical lesson is methodological: difficult operational decisions often require a team combining domain knowledge, mathematics, data, computing, and managerial judgment.

## 1.2 Interdisciplinary and systems approach

A system is a collection of interacting components whose joint behaviour matters. Optimizing one component independently can worsen the whole system.

Examples:
- A hospital cannot maximize operating-room utilization without considering emergency capacity and patient waiting.
- A distribution company cannot minimize vehicle distance while ignoring delivery time windows and driver hours.
- A factory cannot maximize one machine's throughput if the bottleneck is downstream.

A systems approach defines the boundary, stakeholders, flows, feedback loops, constraints, and performance measures before choosing an algorithm.

```mermaid
flowchart TD
 A[Operational situation] --> B[Stakeholders and system boundary]
 B --> C[Data and assumptions]
 C --> D[Mathematical or simulation model]
 D --> E[Analysis and solution]
 E --> F[Validation with domain experts]
 F --> G{Adequate and implementable?}
 G -- No --> C
 G -- Yes --> H[Implementation]
 H --> I[Monitor outcomes and update model]
 I --> C
```

## 1.3 Stages of an OR project

1. **Problem definition:** identify the decision, scope, objective, stakeholders, and constraints.
2. **Observation and data collection:** obtain process data; check units, timestamps, missingness, bias, and provenance.
3. **Model formulation:** define variables, objective functions, constraints, and uncertainty.
4. **Model solution:** select an analytical, optimization, simulation, or hybrid method.
5. **Verification:** check that the implementation solves the equations intended.
6. **Validation:** check whether the model represents the real system well enough for its intended use.
7. **Evaluation:** compare alternatives, conduct sensitivity/scenario analysis, and quantify trade-offs.
8. **Implementation:** translate decisions into schedules, policies, interfaces, and responsibilities.
9. **Monitoring:** compare predicted and observed outcomes; revise when conditions change.

## 1.4 Problem formulation

A generic deterministic optimization model is

$$
\begin{aligned}
\min_{x}\quad & f(x)\\
\text{s.t.}\quad & g_i(x)\leq 0,\quad i=1,\ldots,m,\\
& h_j(x)=0,\quad j=1,\ldots,p,\\
& x\in\mathcal{X}.
\end{aligned}
$$

- \(x\): decision vector.
- \(f(x)\): objective, e.g. cost, time, emissions, or negative profit.
- \(g_i,h_j\): inequality and equality restrictions.
- \(\mathcal X\): domain such as non-negative, integer, binary, or bounded variables.

**A reliable formulation checklist**

| Element | Question |
|---|---|
| Decision | What can the decision-maker control? |
| Objective | What measurable quantity is being minimized/maximized? |
| Constraints | What limits feasibility? |
| Units | Are both sides of each equation dimensionally consistent? |
| Time | Is the model single-period or multi-period? |
| Uncertainty | Are parameters known, random, or scenario-dependent? |
| Domain | Are variables continuous, integer, binary, or categorical? |

## 1.5 Developing and testing a model

A model is an abstraction, not a photograph of reality. Begin with a simple model and add detail only when it changes the decision materially.

- **Verification:** “Did we solve the model correctly?” Check code, algebra, solver status, residuals, and independent small instances.
- **Validation:** “Is this the right model for the real problem?” Compare outputs with historical behaviour, expert expectations, and observed outcomes.
- **Calibration:** estimate parameters from data.
- **Sensitivity analysis:** vary inputs to see whether decisions are robust.
- **Stress testing:** evaluate extreme but plausible conditions.

Model adequacy is purpose-dependent. A model fit for strategic capacity planning may be too coarse for minute-by-minute dispatch.

## 1.6 Basic tools for optimization

| Tool family | Typical use |
|---|---|
| Linear programming | continuous allocation with linear relationships |
| Integer/mixed-integer programming | yes/no, count, assignment, routing |
| Nonlinear programming | nonlinear objectives or constraints |
| Dynamic programming | sequential decisions with state structure |
| Network optimization | shortest path, flow, matching |
| Stochastic programming | decisions under uncertain parameters |
| Robust optimization | protection against specified uncertainty sets |
| Simulation | complex dynamics without tractable closed forms |
| Heuristics/metaheuristics | good solutions when exact optimization is impractical |

## Worked example — product mix

A workshop produces tables \(x_1\) and chairs \(x_2\). Profit is ₹500 per table and ₹300 per chair. Each table uses 4 labour hours and each chair 2; 40 labour hours are available. Wood use is 3 units per table and 2 per chair; 24 units are available.

$$
\begin{aligned}
\max\quad &500x_1+300x_2\\
\text{s.t.}\quad &4x_1+2x_2\leq40,\\
&3x_1+2x_2\leq24,\\
&x_1,x_2\geq0.
\end{aligned}
$$

The intersection of the two resource constraints gives \(x_1=8,\ x_2=4\), with profit ₹5,200. Check the axis corner points as well: \((0,12)\) gives ₹3,600 and \((10,0)\) gives ₹5,000. Thus \((8,4)\) is optimal for this LP.

## Questions and solutions

**Q1. Why is OR interdisciplinary?**  
**Answer:** Operational decisions combine technical, economic, behavioural, and organizational factors. Domain experts identify realistic constraints; analysts build models; managers assess feasibility and adoption.

**Q2. Distinguish verification and validation.**  
**Answer:** Verification checks whether the mathematical model was implemented/solved correctly. Validation checks whether the model is a sufficiently accurate representation of the real system for its intended purpose.

**Q3. Formulate a simple staffing model.** A shift needs at least 18 workers. Full-time workers cost ₹1,200 and part-time workers ₹700; at most 8 part-time workers can be hired.  
**Solution:** Let \(F,P\) be integer worker counts. Minimize \(1200F+700P\), subject to \(F+P\geq18,\ P\leq8,\ F,P\in\mathbb Z_{\geq0}\). The cheapest feasible choice is \(P=8,F=10\), costing ₹17,600.

**Q4. What does a model assumption do?**  
**Answer:** It simplifies reality so that analysis is possible. It must be explicit, justified, and tested for decision impact.
