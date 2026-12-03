# 02. Mathematical Modelling

## Components
Sets and indices identify entities; parameters represent known or estimated inputs; decision variables represent controllable choices; an objective quantifies performance; constraints encode physical, logical, policy and service requirements; domains specify continuous, integer or binary decisions.

## Modelling checklist
- State the decision-maker and planning horizon.
- Define units and index sets.
- Distinguish data from decisions.
- Include all essential constraints and variable domains.
- Check dimensional consistency and extreme cases.
- Record assumptions and validate with stakeholders.

## Long classroom numerical: diet/blending model
Ingredient A costs ₹30/kg and provides 2 nutrient-P units and 1 nutrient-Q unit. Ingredient B costs ₹20/kg and provides 1 P and 2 Q. Requirements are at least 8 P and 10 Q units.

| Step | Calculation | Result |
|---|---|---|
| 1 | Variables | A,B≥0 kg |
| 2 | Objective | minimise C=30A+20B |
| 3 | Requirements | 2A+B≥8; A+2B≥10 |
| 4 | Candidate intersection | 2A+B=8; A+2B=10 |
| 5 | Eliminate A | Double second: 2A+4B=20; subtract first: 3B=12 |
| 6 | Solve | B=4; A=2 |
| 7 | Cost | 30(2)+20(4)=₹140 |
| 8 | Check | P=8; Q=10 |

Axis solutions cost ₹200 (A=0,B=10) and ₹300 (B=0,A=10), so the intersection is cheaper. This assumes ingredients are divisible and nutrient contributions are additive.

## Questions
1. Why can an objective without demand constraints yield zero production? **Answer:** If production incurs cost and no minimum output is required, zero may be cheapest.
2. Give one example of a binary variable. **Answer:** yⱼ=1 if a facility is opened, 0 otherwise.
