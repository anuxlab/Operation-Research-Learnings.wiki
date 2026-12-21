"""Verified numbers for Chapter 16 (run: python code/ch16_examples.py). Needs the cached experiment files in code/ch16_results/ (python ch16_experiment.py study|sens_sa|sens_ga_pm|sens_ga_pop|budget|profile|knap)."""
import os, json, itertools, math, numpy as np
from scipy.stats import wilcoxon, mannwhitneyu
from meta_tools import *
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "ch16_results")
load = lambda n: json.load(open(os.path.join(RES, n + ".json")))
# ---------------- Example 16.1  six-city TSP (Chapter 7 data)
P6 = [(10, 0), (6, 3), (1, 18), (20, 1), (8, 18), (7, 3)]; D6 = euclid(P6, rnd=True)
hk, tk = held_karp(D6); bf, _ = brute_force(D6); print("six cities: exact (Held-Karp) =", hk, " brute force =", bf, " optimal tour (1-based):", [c+1 for c in tk])
nn = nearest_neighbour(D6); print("nearest neighbour:", [c+1 for c in nn], tour_len(D6, nn))
st = {}; t2 = two_opt(D6, nn, stats=st); print("2-opt from NN:", [c+1 for c in t2], tour_len(D6, t2), st)
print("improving move found: i,j =", [(i, j, delta2(D6, nn, i, j)) for (i, j) in moves(6) if delta2(D6, nn, i, j) < 0])
tours = [[0] + list(p) for p in itertools.permutations(range(1, 6)) if p[0] < p[-1]]; loc = {}
for t in tours:
    if all(delta2(D6, t, i, j) >= 0 for (i, j) in moves(6)): loc[tuple(t)] = tour_len(D6, t)
vals = sorted(set(loc.values())); print("tours:", len(tours), " 2-opt local optima:", len(loc), " lengths:", {v: sum(1 for x in loc.values() if x == v) for v in vals})
reach = {}; mx = 0
for t in tours:
    s_ = {}; r_ = two_opt(D6, t, stats=s_); reach[tour_len(D6, r_)] = reach.get(tour_len(D6, r_), 0) + 1; mx = max(mx, s_["moves"])
print("local search from all 60 tours ends at lengths:", dict(sorted(reach.items())), " max improving moves needed:", mx)
for name, Pn in (("B15", random_instance(15, 1)), ("C40", random_instance(40, 2))):      # local-optima census: 2-opt from 2000 random starts
    Dn = euclid(Pn); rng_ = np.random.default_rng(16); Ls = np.array([tour_len(Dn, two_opt(Dn, random_tour(len(Dn), rng_))) for _ in range(300 if name == "C40" else 2000)])
    ref = held_karp(Dn)[0] if name == "B15" else 508.52
    print(f"{name}: 2-opt from random starts -> {len(set(np.round(Ls, 6)))} distinct local optima; share at reference {np.mean(Ls <= ref + 1e-6):.1%}; mean gap {gap(Ls.mean(), ref):.2f} %; worst gap {gap(Ls.max(), ref):.2f} %")
# ---------------- Example 16.2 one SA iteration
cur = tk[:]; T = 5.0
for (i, j) in moves(6):
    d = delta2(D6, cur, i, j)
    if 3 <= d <= 12: print(f"SA step: from optimal tour {[c+1 for c in cur]} (59): move (i={i}, j={j}) delta=+{d:.0f}, T={T}, p=exp(-d/T)={math.exp(-d/T):.4f}"); break
for T in (5, 2, 0.5): print(f"  acceptance probability exp(-Delta/T) for Delta=+3,+10 at T={T}:", round(math.exp(-3/T), 4), round(math.exp(-10/T), 4))
print("geometric cooling T0=10, alpha=0.9: first k with T<1:", next(k for k in range(1000) if 10 * 0.9 ** k < 1))
# ---------------- Example 16.4 order crossover
p1, p2 = [1, 2, 3, 4, 5, 6, 7, 8], [3, 7, 5, 1, 6, 8, 2, 4]; print("OX(p1,p2; positions 3..5 (1-based)) =", order_crossover(p1, p2, 2, 4))
# ---------------- Example 16.5/16.6 cached experiment summaries
S = load("study"); BK = {"B15": None, "C40": None}
D15 = euclid(random_instance(15, 1)); ex15, _ = held_karp(D15); D40 = euclid(random_instance(40, 2)); lb40 = one_tree_bound(D40)
allC = [min(v["len"]) for v in S["C40"].values()]
for fname in ("sens_sa", "sens_ga_pm", "sens_ga_pop"):
    for grp in load(fname).values():
        for runs in grp.values(): allC.append(min(runs))
for m, d in load("budget").items():
    for runs in d.values(): allC.append(min(runs["len"]))
bk40 = min(allC); print(f"B15 exact (Held-Karp) = {ex15:.2f};  C40 Held-Karp 1-tree lower bound = {lb40:.2f};  best-known (best over every run) = {bk40:.2f};  gap(best-known, LB) = {gap(bk40, lb40):.2f} %")
for inst, ref in (("B15", ex15), ("C40", bk40)):
    for m, v in S[inst].items(): L = np.array(v["len"]); print(f"{inst} {m:20s} mean gap {gap(L.mean(), ref):6.2f} %  median {gap(np.median(L), ref):6.2f}  best {gap(L.min(), ref):6.2f}  worst {gap(L.max(), ref):6.2f}  sd {L.std(ddof=1):6.2f}  time {np.mean(v['time']):.3f}s  optimum found: {int(np.sum(L <= ref + 1e-6))}/30")
sa_ = np.array(S["C40"]["simulated annealing"]["len"])
for m in ("multistart 2-opt", "tabu search", "VNS", "genetic algorithm"): print(f"Mann-Whitney SA vs {m} on C40: U-test p =", f"{mannwhitneyu(sa_, S['C40'][m]['len'], alternative='two-sided').pvalue:.2e}")
Pf = load("profile"); names = list(next(iter(Pf.values())).keys()); M = np.array([[np.mean(Pf[k][m]) for m in names] for k in sorted(Pf, key=int)]); r = M / M.min(1, keepdims=True)
print("profile: wins per method (ratio=1):", dict(zip(names, (r <= 1 + 1e-12).sum(0).tolist())), " mean ratio:", dict(zip(names, r.mean(0).round(4).tolist())))
for m in ("multistart 2-opt", "tabu search", "VNS", "genetic algorithm"): print(f"Wilcoxon signed-rank (12 instances) SA vs {m}: p =", f"{wilcoxon(M[:, names.index('simulated annealing')], M[:, names.index(m)]).pvalue:.4f}")
K = load("knap")
for name, d in K.items(): print(name, "optimum", d["opt"], "greedy", d["greedy"], "SA mean", round(np.mean(d["sa"]), 1), "found opt", int(np.sum(np.array(d["sa"]) == d["opt"])), "/30; GA mean", round(np.mean(d["ga"]), 1), "found opt", int(np.sum(np.array(d["ga"]) == d["opt"])), "/30")

# ---------------- side checks quoted in the text
rngk = np.random.default_rng(7); w3 = rngk.integers(5, 51, 60); v3 = (w3 + 10 + rngk.integers(-3, 4, 60)).astype(int); W3 = int(0.4 * w3.sum())
print("knapsack K3, SA with 50 000 evaluations (6 seeds): mean", round(np.mean([knap_sa(list(map(int, v3)), list(map(int, w3)), W3, np.random.default_rng(s), 50000, T0=0.3, Tf=0.01)[0] for s in range(6)]), 1))
D6_ = D6; D15_ = euclid(random_instance(15, 1))
print("ACO on S6 (10 ants, 50 iterations, 10 seeds):", [aco(D6_, np.random.default_rng(s), ants=10, iters=50)[0] for s in range(10)])
print("ACO on B15 (10 ants, 100 iterations, 10 seeds):", [round(aco(D15_, np.random.default_rng(s), ants=10, iters=100)[0], 2) for s in range(10)])
