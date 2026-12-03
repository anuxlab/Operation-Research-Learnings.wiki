# 18. Simulation Modelling

Monte Carlo estimates quantities by random sampling. Discrete-event simulation (DES) models state changes at event times; agent-based modelling represents interacting agents; system dynamics models aggregate stocks and flows. Simulation evaluates policies but does not automatically optimise them.

## Reliability Monte Carlo
Three independent components succeed with probabilities 0.9, 0.8 and 0.95. Analytical series-system reliability is 0.9×0.8×0.95=0.684. In N replications, sample three Bernoulli variables and record system success only if all succeed. Estimate reliability as successes/N; approximate standard error is \(\sqrt{\hat p(1-\hat p)/N}\).

## DES workflow
1. Define entities, resources, queues, events and state variables.
2. Specify arrival/service/failure distributions from evidence.
3. Implement event logic and warm-up/termination rules.
4. Verify event ordering and conservation.
5. Validate outputs against observed system measures.
6. Run independent replications and confidence intervals.
7. Compare policies, potentially using common random numbers.

Avoid too few replications, warm-up bias and fitting/validating on the same data. Tools include SimPy, salabim, AnyLogic, Arena, Simul8, FlexSim and JaamSim.

## Questions
1. What is verification? **Answer:** Checking that the simulation is implemented as intended.
2. What is a warm-up period? **Answer:** Initial transient time excluded when estimating steady-state performance.
