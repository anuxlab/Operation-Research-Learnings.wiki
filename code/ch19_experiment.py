"""Chapter 19 experiments. Usage: python ch19_experiment.py <part> [arg]   parts: capstone_a | capstone_ga | scaling <n> | tests | repro | seeds
Results cached in code/ch19_results/*.json (all seeds fixed)."""
import sys, os, json, time, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meta_tools import *
from exp_tools import *
from scipy import stats
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch19_results"); os.makedirs(OUT, exist_ok=True)
def dump(n, o): json.dump(o, open(os.path.join(OUT, n + ".json"), "w"))
def load(n): return json.load(open(os.path.join(OUT, n + ".json")))
SIZES = (8, 10, 12, 14, 16); PER = 4; BUDGET = 10000; NSEED = 20
FAST = {"multistart 2-opt": multistart, "simulated annealing": sa, "tabu search": tabu, "VNS": vns}
def inst(n, k): return random_instance(n, 1000 + 10 * n + k)
def run(fn, D, seed, budget, **kw):
    t0 = time.perf_counter(); L, t, tr = fn(D, np.random.default_rng(seed), budget, **kw); return float(L), time.perf_counter() - t0

def part_capstone_a():
    seeds = spawn_seeds(2024, NSEED); res = {"instances": [], "seeds": seeds, "budget": BUDGET}
    for n in SIZES:
        for k in range(PER):
            P = inst(n, k); D = euclid(P); t0 = time.perf_counter(); hk, _ = held_karp(D); thk = time.perf_counter() - t0; t0 = time.perf_counter(); ex = tsp_mtz(D, 60); tmi = time.perf_counter() - t0
            assert abs(hk - ex["length"]) < 1e-6, (n, k, hk, ex["length"])
            rec = dict(n=n, k=k, hash=sha256_array(P)[:16], opt=hk, t_hk=thk, t_milp=tmi, methods={})
            for m, fn in FAST.items():
                rr = [run(fn, D, s, BUDGET) for s in seeds]; rec["methods"][m] = dict(len=[a for a, _ in rr], time=[b for _, b in rr])
            res["instances"].append(rec); print(n, k, round(hk, 2), round(thk, 3), round(tmi, 3), flush=True)
    dump("capstone_a", res)
def part_capstone_ga():
    base = load("capstone_a"); seeds = base["seeds"]; out = []
    for rec in base["instances"]:
        D = euclid(inst(rec["n"], rec["k"])); rr = [run(ga, D, s, BUDGET) for s in seeds]; out.append(dict(len=[a for a, _ in rr], time=[b for _, b in rr]))
    dump("capstone_ga", out)
def part_scaling():
    n = int(sys.argv[2]); P = random_instance(n, 2000 + n); D = euclid(P); t0 = time.perf_counter(); ex = tsp_mtz(D, 120); tm = time.perf_counter() - t0; seeds = spawn_seeds(2025, 20); rec = dict(n=n, milp=dict(status=ex["status"], length=ex["length"], bound=ex["bound"], gap=ex["gap"], time=tm), methods={})
    for m, fn in FAST.items(): rr = [run(fn, D, s, 20000) for s in seeds]; rec["methods"][m] = dict(len=[a for a, _ in rr], time=[b for _, b in rr])
    dump(f"scaling_{n}", rec); print(n, rec["milp"], {m: round(float(np.mean(v['len'])), 1) for m, v in rec["methods"].items()}, flush=True)
def part_tests(nsim=5000, n=12):
    rng = np.random.default_rng(1901); dists = {"normal": lambda s: rng.normal(0, 1, s), "skewed, mean 0 but median below 0 (not a valid null)": lambda s: rng.lognormal(0, 1, s) - math.exp(0.5), "heavy tails (t, 3 df)": lambda s: rng.standard_t(3, s), "contaminated normal (10 % of values sd 10)": lambda s: rng.normal(0, 1, s) * np.where(rng.random(s) < 0.1, 10, 1)}; res = {}
    for name, g in dists.items():
        res[name] = {}
        for delta in (0.0, 0.5):
            rt = rw = 0
            for _ in range(nsim):
                d = g(n) + delta; rt += stats.ttest_1samp(d, 0).pvalue < .05; rw += stats.wilcoxon(d).pvalue < .05
            res[name][str(delta)] = dict(t=rt / nsim, wilcoxon=rw / nsim)
    dump("tests", res)
def part_repro():
    D = euclid(random_instance(40, 2)); res = {"master": {}}; bk = 508.5184185071663
    for master in range(20):
        sd = spawn_seeds(5000 + master, 30); L = [run(sa, D, s, 20000)[0] for s in sd]; res["master"][master] = dict(mean_gap=100 * (np.mean(L) - bk) / bk, sd=float(np.std(L, ddof=1)))
    D30 = euclid(random_instance(30, 2030)); rows = []
    for gap_, tl in ((0.0, 120), (0.01, 120), (0.05, 120), (0.20, 120), (0.0, 1.0), (0.0, 3.0)):
        t0 = time.perf_counter(); e = tsp_mtz(D30, tl, gap_); rows.append(dict(mip_rel_gap=gap_, time_limit=tl, status=e["status"], length=e["length"], bound=e["bound"], gap=e["gap"], time=time.perf_counter() - t0))
    res["milp_tol"] = rows; res["manifest"] = environment_manifest(); dump("repro", res)
def part_seeds():
    S = json.load(open(os.path.join(os.path.dirname(OUT), "ch16_results", "study.json")))["C40"]; sd = float(np.std(S["simulated annealing"]["len"], ddof=1)); res = dict(sd=sd, rows=[(d, n_per_group(sd, d)) for d in (2, 3, 5, 8, 12)])
    dump("seeds", res)
if __name__ == "__main__": globals()["part_" + sys.argv[1]]()
