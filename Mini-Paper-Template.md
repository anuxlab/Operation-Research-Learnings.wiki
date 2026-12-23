# Mini-Paper Template for a Computational Experiment

> Companion to [Chapter 19](Ch19-Computational-Experiments). Copy the headings, replace the guidance with your own text, and keep each section short (the whole paper should fit on 3–5 pages). A completed example is in Chapter 19, Problem P19.9.

## Title
*A specific claim or question, not a topic.* Example: "Does simulated annealing find optimal tours on 8–16-city instances within 10 000 evaluations?"

## Abstract (≤ 150 words)
Question · methods and instances · budget and number of runs · main numbers with intervals · one-sentence conclusion · one-sentence limitation.

## 1. Introduction and research question
* The problem and why it matters (2–3 sentences).
* **One** primary research question and the hypothesis it tests ("A finds the optimum more often than B at budget X").
* Exploratory analyses are declared as exploratory.

## 2. Methods
1. **Problem and instances** — generator, sizes, seeds, a hash of each instance file, and where the instances are archived. Say how the instances were chosen and which were used for tuning (tuning and test sets must be disjoint).
2. **Algorithms** — every method with all parameters, the neighbourhood or operators, and where parameters came from (tuned on which instances?).
3. **Budget and stopping rule** — evaluations or seconds; the same for every method; time limits and solver tolerances for exact methods.
4. **Runs** — number of independent runs per method and instance; how seeds were generated (`SeedSequence.spawn` from a recorded master seed).
5. **Reference values** — exact optimum (method and solver), lower bound, or best known; say which.
6. **Measures** — gap, success rate, run time (CPU or wall-clock, hardware), definition of each.
7. **Statistical analysis** — unit of analysis (instance), tests, corrections for multiple comparisons, effect sizes, α fixed in advance.
8. **Environment** — software versions, hardware, operating system (the manifest from `environment_manifest()`).

## 3. Results
* One table of the primary measure per method (mean, median, spread, success rate with a confidence interval).
* One figure that shows distributions or a performance profile — not only means.
* Test results with adjusted p-values **and** effect sizes.
* Negative and null results are reported.

## 4. Discussion
* Answer the research question in one sentence, with its uncertainty.
* Threats to validity: instance set too easy or too small (ceiling or floor effects), parameter tuning, budget choice, implementation differences, hardware.
* What would change the conclusion?

## 5. Conclusion
Two or three sentences; no claims beyond the evidence.

## Data and code availability
Repository or archive link; `run_all.sh` (or equivalent) that regenerates every table and figure; the seeds and the manifest.

## Checklist before submission
- [ ] Every number in the text is produced by code that can be re-run.
- [ ] A verified reference value exists (or the lack of one is stated).
- [ ] Budget, seeds, parameters, versions and hardware are reported.
- [ ] Tests match the design (paired vs independent), p-values are corrected, effect sizes are given.
- [ ] Claims are limited to the instance family and budget actually tested.
- [ ] Failed runs, time-outs and discarded data are listed, not silently dropped.
