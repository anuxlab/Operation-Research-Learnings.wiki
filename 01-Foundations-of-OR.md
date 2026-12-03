# 01. Foundations and Origin of Operations Research

## 1.1 Meaning and origins
Operations Research (OR) is the systematic use of mathematical models, statistics, algorithms and scientific reasoning to support decisions in complex systems. Its modern institutional growth is associated with interdisciplinary teams analysing logistics, resource allocation and operational decisions during the Second World War; post-war developments extended these methods to industry, government, healthcare and services.

## 1.2 Systems and interdisciplinary approach
A system contains interacting components, constraints, feedback and stakeholders. OR combines mathematics, computer science, economics, engineering, statistics and domain expertise. Local optimisation can harm system-wide performance: maximising utilisation at every station, for example, can increase queues and delay across an entire production line.

## 1.3 Stages of an OR project
1. Define the decision, decision-maker, scope and success measures.
2. Observe the system and collect/clean data.
3. Formulate a conceptual and mathematical model.
4. Verify code and test model adequacy.
5. Derive a solution using exact, approximate or simulation methods.
6. Evaluate feasibility, robustness, sensitivity and operational impact.
7. Implement, monitor and revise.

## 1.4 Basic tools
Optimisation, probability, statistics, simulation, queueing, graph theory, forecasting, decision analysis and data visualisation.

## Classroom numerical: choosing a production mix
A workshop makes tables and stools. Profit is ₹700/table and ₹300/stool. A table uses 4 carpentry hours and 1 finishing hour; a stool uses 2 carpentry hours and 2 finishing hours. Weekly capacities are 80 carpentry and 40 finishing hours. Let x,y be quantities.

| Step | Work | Result |
|---|---|---|
| 1 | Define decisions | x=tables, y=stools, x,y≥0 |
| 2 | Objective | maximise Z=700x+300y |
| 3 | Carpentry limit | 4x+2y≤80 |
| 4 | Finishing limit | x+2y≤40 |
| 5 | Intersection | 2x+y=40 and x+2y=40; hence x=y=40/3 |
| 6 | Profit at intersection | 700(40/3)+300(40/3)=₹13,333.33 |
| 7 | Axis corners | (20,0): ₹14,000; (0,20): ₹6,000 |
| 8 | Best LP corner | (20,0), profit ₹14,000 |

If products must be whole units, solve an integer model; the continuous LP answer is not automatically implementable. Validate labour standards, demand, setup times and whether contribution excludes fixed costs.

## Questions
1. Why is OR interdisciplinary? **Answer:** Decisions combine technical, economic, human and operational factors.
2. Distinguish verification from validation. **Answer:** Verification asks whether the model/code was implemented correctly; validation asks whether it adequately represents the intended real system.
