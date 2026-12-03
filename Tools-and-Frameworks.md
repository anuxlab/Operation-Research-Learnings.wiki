# Tools and Frameworks used in OR simulations and experiments

This page explains **which software is actually used**, **how it fits into a workflow**, and **what to be careful about**. All links go to the project's own site or documentation.

## 1. The OR software stack

```mermaid
flowchart LR
    D[(Data<br/>CSV · SQL · APIs)] --> P[Preparation<br/>pandas · R tidyverse]
    P --> M[Model layer<br/>PuLP · Pyomo · JuMP · OR-Tools · CVXPY · AMPL · GAMS]
    M --> S[Solver<br/>HiGHS · CBC · SCIP · GLPK · Gurobi · CPLEX · Xpress]
    S --> R[Results & analysis<br/>duals · sensitivity · plots]
    R --> V[Validation & experiments<br/>benchmarks · statistics]
    V --> U[Decision support<br/>dashboards · APIs · scheduled jobs]
    M -. stochastic models .-> SIM[Simulation<br/>SimPy · simmer · AnyLogic]
    SIM --> R
```

*Idea:* write the **model** once in an algebraic modelling language, hand it to any **solver**, and keep **data** separate from the model so the same code runs on new instances.

## 2. Modelling languages and libraries

| Tool | Language | Best for | Link |
|---|---|---|---|
| SciPy `linprog`, `milp` | Python | Quick LP/MILP (HiGHS inside); teaching | [docs](https://docs.scipy.org/doc/scipy/reference/optimize.html) |
| PuLP | Python | Readable LP/MIP modelling; CBC bundled | [coin-or.github.io/pulp](https://coin-or.github.io/pulp/) |
| Pyomo | Python | Large, structured, multi-solver models; stochastic/bilevel extensions | [pyomo.org](https://www.pyomo.org/) |
| Python-MIP | Python | MIP with CBC/Gurobi | [python-mip.com](https://www.python-mip.com/) |
| Google OR-Tools | Python/C++/Java | Routing, scheduling, CP-SAT, assignment, flows | [developers.google.com/optimization](https://developers.google.com/optimization) |
| CVXPY | Python | Convex optimisation (disciplined convex programming) | [cvxpy.org](https://www.cvxpy.org/) |
| JuMP | Julia | Fast, expressive modelling; research code | [jump.dev](https://jump.dev/) |
| R: lpSolve, ompr, ROI | R | LP/MIP inside statistical workflows | [lpSolve](https://cran.r-project.org/package=lpSolve) · [ompr](https://cran.r-project.org/package=ompr) · [ROI](https://cran.r-project.org/package=ROI) |
| AMPL | AMPL | Industry-standard algebraic language | [ampl.com](https://ampl.com/) |
| GAMS | GAMS | Energy, economics and process models | [gams.com](https://www.gams.com/) |

## 3. Solvers

| Solver | Type | Notes | Link |
|---|---|---|---|
| **HiGHS** | open source LP/MIP/QP | Default LP/MIP engine in SciPy | [highs.dev](https://highs.dev/) |
| CBC / CLP (COIN-OR) | open source | Bundled with PuLP | [coin-or.org](https://www.coin-or.org/) |
| SCIP | open source (academic-friendly) | MIP, MINLP, branch-cut-and-price research | [scipopt.org](https://www.scipopt.org/) |
| GLPK | open source | Small/medium LP/MIP | [gnu.org/software/glpk](https://www.gnu.org/software/glpk/) |
| Gurobi | commercial (academic licences) | State-of-the-art MIP/QP | [gurobi.com](https://www.gurobi.com/) |
| CPLEX | commercial | MIP, CP Optimizer | [ibm.com](https://www.ibm.com/products/ilog-cplex-optimization-studio) |
| FICO Xpress | commercial | MIP, nonlinear | [fico.com](https://www.fico.com/en/products/fico-xpress-optimization) |

*Rule of thumb:* develop with an open-source solver, benchmark with a commercial one when instance size demands it. Independent solver comparisons are published by [Mittelmann's benchmarks](https://plato.asu.edu/bench.html).

## 4. Network, heuristic, simulation and forecasting tools

| Purpose | Tool | Link |
|---|---|---|
| Graphs, shortest path, flows | NetworkX | [networkx.org](https://networkx.org/) |
| Genetic / evolutionary algorithms | DEAP | [deap.readthedocs.io](https://deap.readthedocs.io/) |
| Multiobjective optimisation | pymoo | [pymoo.org](https://pymoo.org/) |
| Discrete-event simulation | SimPy (Python), simmer (R) | [simpy](https://simpy.readthedocs.io/) · [simmer](https://cran.r-project.org/package=simmer) |
| Time series / statistics | statsmodels, R `forecast` | [statsmodels](https://www.statsmodels.org/) · [forecast](https://cran.r-project.org/package=forecast) |
| Notebooks & reproducibility | Jupyter, Quarto | [jupyter.org](https://jupyter.org/) |

## 5. How these are used in a real experiment (the recipe)

1. **Fix the instance data** (file + random seed). Store raw data separately from code.
2. **State the model in a modelling layer** (PuLP/Pyomo/JuMP). Unit-test it on a hand-solved instance (Ch 2, Ch 3 examples).
3. **Pick solver settings deliberately:** time limit, MIP gap, threads, presolve on/off. Record solver name and version.
4. **Run a baseline** (greedy/heuristic) so you know the optimisation is adding value.
5. **Collect metrics:** objective, bound/gap, run-time, iterations/nodes, memory.
6. **Test robustness:** perturb data (sensitivity, scenarios, Monte-Carlo), repeat with several seeds.
7. **Compare algorithms statistically** (paired tests, performance profiles — Chapter 19).
8. **Archive everything:** code, data, environment file (`requirements.txt` / `renv.lock`), seeds, version numbers.

## 6. Standard benchmark libraries

* [MIPLIB](https://miplib.zib.de/) — mixed-integer programming instances.
* [Netlib LP test set](https://www.netlib.org/lp/data/) — classic LP benchmarks.
* [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) — travelling-salesman instances.

## 7. Common pitfalls

* **Version drift** — APIs change (e.g. PuLP 2.x vs 3.x differ); pin versions.
* **Unreported tolerances** — "optimal" means within a tolerance; report them.
* **Big-M and scaling** — badly scaled coefficients cause numerical trouble.
* **Timing without controls** — compare solvers on the same machine, threads and time limit.
* **Not checking solver status** — always inspect `optimal / infeasible / unbounded / time-limit`.

*Back to [Home](Home).*
