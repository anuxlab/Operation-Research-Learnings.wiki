# Introduction to Operations Research — From Foundations to Research

Welcome! This wiki teaches **Operations Research (OR)** from first principles to research practice. Every chapter has the same shape — motivation, real-world use, diagrams, mathematics, **long step-by-step worked numericals**, verified Python code, interpretation, limitations, graded practice problems with **complete solutions**, and clickable references.

> **Draft 12 status:** **All 19 chapters are complete** (195 figures, 146 worked examples, 162 practice problems — every solution sits directly under its problem). Chapters 13–19 use typeset step-by-step numericals, derivations and verified numbers (no handwriting-style images).

## How to use this wiki

```mermaid
flowchart LR
    A[Student: read §1-5 and §9-10 of each chapter] --> B[Practitioner: add §6 code and §7-8]
    B --> C[Researcher: Level-C problems, §11 references, Ch 19]
```

| You are… | Suggested path |
|---|---|
| **Undergraduate** | Ch 1 → 2 → 3 → 4 → 5 → 6 → 9 → 10 → 11; do Level A/B problems |
| **Postgraduate** | Add Ch 7, 8, 12, 13; read the proofs; do Level B/C problems |
| **Researcher / practitioner** | Ch 7, 13–19, [Tools & Frameworks](Tools-and-Frameworks), [Books & Journals](Recommended-Books-and-Journals) |

## Chapter map

| # | Chapter | Status |
|---|---|---|
| 1 | [Foundations of Operations Research](Ch01-Foundations-of-OR) | ✅ written |
| 2 | [Mathematical Modelling](Ch02-Mathematical-Modelling) | ✅ written |
| 3 | [Linear Programming: Formulation, Geometry, Graphical Method](Ch03-Linear-Programming) | ✅ written |
| 4 | [Simplex Method, Duality and Sensitivity Analysis](Ch04-Simplex-Duality-Sensitivity) | ✅ written |
| 5 | [Transportation and Assignment Problems](Ch05-Transportation-Assignment) | ✅ written |
| 6 | [Network Optimisation](Ch06-Network-Optimisation) | ✅ written |
| 7 | [Integer and Mixed-Integer Programming](Ch07-Integer-Programming) | ✅ written |
| 8 | [Dynamic Programming](Ch08-Dynamic-Programming) | ✅ written |
| 9 | [Project Management (CPM, PERT, DSM, M7 tools)](Ch09-Project-Management) | ✅ written |
| 10 | [Inventory and Supply-Chain Optimisation](Ch10-Inventory-and-Supply-Chain) | ✅ written |
| 11 | [Queueing Theory](Ch11-Queueing-Theory) | ✅ written |
| 12 | [Decision and Game Theory](Ch12-Decision-and-Game-Theory) | ✅ written |
| 13 | [Nonlinear Optimisation](Ch13-Nonlinear-Optimisation) | ✅ written |
| 14 | [Stochastic and Robust Optimisation](Ch14-Stochastic-and-Robust-Optimisation) | ✅ written |
| 15 | [Multiobjective Optimisation](Ch15-Multiobjective-Optimisation) | ✅ written |
| 16 | [Heuristics and Metaheuristics](Ch16-Heuristics-Metaheuristics) | ✅ written |
| 17 | [Simulation and Stochastic Modelling](Ch17-Simulation) | ✅ written |
| 18 | [Forecasting and Decision Support Systems](Ch18-Forecasting-and-DSS) | ✅ written |
| 19 | [Computational Experiments and Research Methodology](Ch19-Computational-Experiments) | ✅ written |

How the original course units map onto these chapters is on the [Syllabus Map](Syllabus-Map).

## Chapter dependencies

```mermaid
flowchart TD
    C1[1 Foundations] --> C2[2 Modelling] --> C3[3 Linear Programming] --> C4[4 Simplex · Duality · Sensitivity]
    C4 --> C5[5 Transportation & Assignment] --> C6[6 Networks]
    C4 --> C7[7 Integer Programming]
    C3 --> C8[8 Dynamic Programming]
    C6 --> C9[9 Project Management]
    C2 --> C10[10 Inventory] 
    C2 --> C11[11 Queueing] --> C17[17 Simulation]
    C3 --> C12[12 Decision & Game Theory]
    C4 --> C13[13 Nonlinear Optimisation]
    C13 --> C14[14 Stochastic & Robust] --> C15[15 Multiobjective]
    C7 --> C16[16 Metaheuristics]
    C10 --> C18[18 Forecasting & DSS]
    C16 --> C19[19 Computational Experiments]
    C17 --> C19
```

## Conventions

* **Maths:** GitHub-rendered LaTeX, inline math in single dollar signs, display math in math-fenced code blocks.
* **Figures:** PNGs in `images/`, each produced by `code/generate_figures.py`; captions say which function made them.
* **Citations:** inline links go straight to the DOI, publisher or documentation page; every chapter ends with a reference list. Books link to an [Open Library](https://openlibrary.org/) search so you can find an edition or library copy.
* **Practice problems:** each solution is hidden in a `<details>` block directly under its problem, written one step per line with a plot where the problem is graphical.
* **Code honesty:** Python listings were executed and their output is shown. R listings are labelled *template* when they were not executed.

## Get started

➡ [Chapter 1 — Foundations of OR](Ch01-Foundations-of-OR)
