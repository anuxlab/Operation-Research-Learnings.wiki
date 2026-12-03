# 20. Computational Experiments and Research Reproducibility

Define research questions, hypotheses, instances, baselines, metrics, hardware, software versions, parameter tuning, random seeds and statistical analysis before running experiments.

## Experimental design checklist
- Use separate tuning and test instances to avoid overfitting.
- Run repeated trials for stochastic methods; report mean, median, spread and best only as a supplement.
- Use paired comparisons when instances/runs are matched; report effect sizes and uncertainty.
- Perform ablation studies to isolate component contributions.
- Report time limits, stopping criteria, solver settings and failures.

| Problem | Useful metrics |
|---|---|
| LP/MILP | objective, feasibility, runtime, optimality gap, nodes, memory |
| Routing | distance, vehicles, constraint violations, runtime, gap |
| Scheduling | makespan, tardiness, throughput, utilisation |
| Queueing | waiting time, service level, abandonment |
| Inventory | total cost, fill rate, stockouts |
| Simulation | estimates, confidence intervals, replications |

Reproducibility record: data source/licence, preprocessing, instance IDs, code commit, environment lockfile, solver/version/options, CPU/RAM/OS, seeds, time limits, logs and raw results. Never compare a tuned new method against untuned baselines.

## Questions
1. Why publish raw results? **Answer:** They enable audit, reanalysis and independent verification.
2. What is an ablation? **Answer:** Removing or changing one method component to assess its contribution.
