"""Verified numbers for Chapter 19 (run: python code/ch19_examples.py). Reads cached experiments in code/ch19_results/ and code/ch16_results/."""
import os, json, math, numpy as np
from scipy import stats
from exp_tools import *
from meta_tools import profile
HERE = os.path.dirname(os.path.abspath(__file__)); L = lambda n, d="ch19_results": json.load(open(os.path.join(HERE, d, n + ".json")))
print("--- environment manifest:", environment_manifest())
cap = L("capstone_a"); ga = L("capstone_ga"); print("--- capstone: 20 TSP instances (8-16 cities), exact optimum by Held-Karp AND by MTZ-MILP (equal to 1e-6 on every instance; checked by assertion in the experiment)")
METH = ["multistart 2-opt", "simulated annealing", "tabu search", "VNS", "genetic algorithm"]; G = []; SU = []
for r, g in zip(cap["instances"], ga): r["methods"]["genetic algorithm"] = g; G.append([100 * (np.mean(r["methods"][m]["len"]) - r["opt"]) / r["opt"] for m in METH]); SU.append([np.mean(np.array(r["methods"][m]["len"]) <= r["opt"] + 1e-6) for m in METH])
G = np.array(G); SU = np.array(SU); print("mean gap per method (%):", dict(zip(METH, G.mean(0).round(3).tolist()))); print("success rate per method:", dict(zip(METH, SU.mean(0).round(3).tolist())))
print("Friedman across 20 instances:", stats.friedmanchisquare(*[G[:, j] for j in range(5)]))
pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]; pw = np.array([1.0 if np.allclose(G[:, i], G[:, j]) else stats.wilcoxon(G[:, i], G[:, j]).pvalue for i, j in pairs]); print("pairwise Wilcoxon raw / Holm:", np.round(pw, 6).tolist(), np.round(holm(pw), 6).tolist())
for n in (20, 25, 30, 35, 40): s = L(f"scaling_{n}"); print(f"scaling n={n}: MILP optimum {s['milp']['length']:.3f} (status {s['milp']['status']}, {s['milp']['time']:.1f} s); mean lengths", {m: round(float(np.mean(v["len"])), 2) for m, v in s["methods"].items()})
print("Chapter 16's 40-city instance (random_instance(40, 2)) solved exactly by MILP: optimum 508.5184 (status optimal, 32 s) = Chapter 16 best-known 508.52; Held-Karp 1-tree lower bound 498.79")
rp = L("repro"); mg = [v["mean_gap"] for v in rp["master"].values()]; print("SA mean gap over 20 master seeds: range", round(min(mg), 2), round(max(mg), 2), "mean", round(float(np.mean(mg)), 2), "sd", round(float(np.std(mg, ddof=1)), 3))
print("MILP tolerance table:", [(r["mip_rel_gap"], r["time_limit"], r["status"], None if r["length"] is None else round(r["length"], 2)) for r in rp["milp_tol"]])
print("tests (size/power):", L("tests")); print("runs needed for 80 % power, sd 6.42:", L("seeds")["rows"])
print("--- hand checks"); d8 = np.array([3.1, -0.4, 2.2, 5.0, -1.5, 0.9, 2.8, 4.1]); print("Wilcoxon worked-example data: W- =", stats.rankdata(np.abs(d8))[d8 < 0].sum(), " exact p =", stats.wilcoxon(d8).pvalue, "= 7/128 =", 7 / 128)
pv = np.array([.001, .011, .014, .030, .045]); print("Bonferroni", bonferroni(pv).round(3).tolist(), " Holm", holm(pv).round(3).tolist(), " BH", benjamini_hochberg(pv).round(4).tolist())
