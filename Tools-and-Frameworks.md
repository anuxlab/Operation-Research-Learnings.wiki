# Tools and Frameworks for OR Experiments

A modelling language expresses a problem; a solver searches for a solution. Choose by problem class, size, required features, performance, licence and reproducibility needs.

## Optimisation stack

| Tool | Typical use | How it fits |
|---|---|---|
| SciPy | LP, continuous optimisation | Numerical arrays → `linprog`/optimisers → inspect status |
| PuLP | Python LP/MILP | Variables/objective/constraints → CBC or another solver |
| Pyomo | LP/MILP/NLP and decomposition | Algebraic model → attach solver → export results |
| OR-Tools | Routing, CP-SAT, assignment, flow | Define dimensions/constraints → search/solver |
| HiGHS | Open-source LP/MIP/QP | Solver backend through Python/Julia/CLI |
| CBC / GLPK | Open-source LP/MILP | Solver backends for teaching and research |
| Gurobi / CPLEX | High-performance commercial optimisation | Native APIs or modelling interfaces; check licence terms |
| JuMP (Julia) | Algebraic optimisation modelling | Build model in Julia → attach solver |
| AMPL / GAMS | Algebraic modelling languages | Separate model/data → selected solver |
| IPOPT | Large-scale smooth NLP | Nonlinear model → interior-point solver |

## Simulation and analytics
- DES: SimPy, salabim, AnyLogic, Arena, Simul8, FlexSim, JaamSim.
- ABM: Mesa and AnyLogic.
- Graphs: NetworkX; performance-oriented graph libraries for larger cases.
- Data: pandas, Polars, NumPy.
- Statistics/forecasting: SciPy, statsmodels, scikit-learn.
- Sensitivity: SALib.
- Visualisation: Matplotlib, Plotly; Gantt charts, convergence curves and Pareto fronts.

## Reproducible SciPy LP example

```python
from scipy.optimize import linprog

# Maximise 3x + 5y; linprog minimises, so negate c.
result = linprog(
    c=[-3, -5],
    A_ub=[[1, 0], [0, 2], [3, 2]],
    b_ub=[4, 12, 18],
    bounds=[(0, None), (0, None)],
    method="highs",
)
if result.success:
    print("variables:", result.x)
    print("maximum objective:", -result.fun)
else:
    print("solver status:", result.message)
```

## Practical workflow
1. Preserve raw data and provenance; document units.
2. Write and peer-check the mathematical formulation.
3. Test a tiny hand-solvable instance.
4. Select modelling layer and solver; record version and licence.
5. Check status, feasibility residuals, objective and bounds.
6. Benchmark with controlled time/memory limits.
7. Save logs, seeds, parameters, environment and raw outputs.
8. Plot results and quantify uncertainty.
9. Compare against credible baselines.
10. Package instructions, code, data references and licence.

Official documentation: [SciPy](https://docs.scipy.org/doc/scipy/), [Pyomo](https://pyomo.readthedocs.io/), [OR-Tools](https://developers.google.com/optimization), [HiGHS](https://highs.dev/), [JuMP](https://jump.dev/), [SimPy](https://simpy.readthedocs.io/), [NetworkX](https://networkx.org/documentation/stable/).
