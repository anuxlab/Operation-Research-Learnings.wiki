# Operations Research: Fundamentals to Research Practice

A structured learning wiki for students, practitioners and researchers. It moves from problem formulation to mathematical optimisation, stochastic systems, simulation and reproducible computational research.

## Learning route

| Level | Chapters | Outcome |
|---|---|---|
| Foundations | 01–03 | Formulate decisions and solve LPs |
| Classical OR | 04–12 | Duality, networks, integer models, scheduling, queues and inventory |
| Advanced | 13–17 | Nonlinear, stochastic, robust, multi-objective and heuristic methods |
| Research practice | 18–20 | Simulate, analyse and reproduce experiments |

## OR project lifecycle

```mermaid
flowchart TD
 A[Real decision problem] --> B[Scope, stakeholders and data]
 B --> C[Conceptual model and assumptions]
 C --> D[Mathematical formulation]
 D --> E[Verification and solution]
 E --> F[Validation and sensitivity]
 F --> G[Implementation and monitoring]
 G -->|new evidence| B
```

A solver proves properties of the encoded model, not that the model is a faithful representation of reality. Every study should document assumptions, units, data provenance and limitations.
