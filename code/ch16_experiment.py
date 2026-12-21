"""Chapter 16 experiments. Usage: python ch16_experiment.py <part>   parts: study | sens | budget | profile | knap
Results are cached as JSON in code/ch16_results/ (all seeds fixed, so reruns reproduce them)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meta_tools import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch16_results"); os.makedirs(OUT, exist_ok=True)
METHODS = {"multistart 2-opt": multistart, "simulated annealing": sa, "tabu search": tabu, "VNS": vns, "genetic algorithm": ga}
def dump(name, obj): json.dump(obj, open(os.path.join(OUT, name + ".json"), "w"))
def run(fn, D, seed, budget, **kw):
    t0 = time.perf_counter(); L, t, tr = fn(D, np.random.default_rng(seed), budget, **kw); return float(L), [int(c) for c in t], time.perf_counter() - t0, [(int(a), float(b)) for a, b in tr]
INST = {"B15": random_instance(15, 1), "C40": random_instance(40, 2)}
def part_study(seeds=30, budget=20000):
    res = {}
    for name, P in INST.items():
        D = euclid(P); res[name] = {}
        for m, fn in METHODS.items():
            rr = [run(fn, D, s, budget) for s in range(seeds)]; res[name][m] = dict(len=[r[0] for r in rr], time=[r[2] for r in rr], tour=min(rr, key=lambda r: r[0])[1], trace=[r[3] for r in rr][:30])
            print(name, m, round(float(np.mean(res[name][m]["len"])), 2), round(float(np.mean(res[name][m]["time"])), 3), flush=True)
    dump("study", res)
def part_sens_sa(seeds=30, budget=20000):
    D = euclid(INST["C40"]); res = {"sa_T0": {}, "sa_Tf": {}, "sa_sched": {}}
    for T0 in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0): res["sa_T0"][T0] = [run(sa, D, s, budget, T0=T0, Tf=min(0.02, T0))[0] for s in range(seeds)]
    for Tf in (0.001, 0.003, 0.01, 0.02, 0.05, 0.1): res["sa_Tf"][Tf] = [run(sa, D, s, budget, T0=0.1, Tf=Tf)[0] for s in range(seeds)]
    for kind in ("geometric", "linear", "log"): res["sa_sched"][kind] = [run(sa, D, s, budget, schedule=kind)[0] for s in range(seeds)]
    dump("sens_sa", {k: {str(a): b for a, b in v.items()} for k, v in res.items()})
def part_sens_ga_pm(seeds=30, budget=20000):
    D = euclid(INST["C40"]); res = {"ga_pm": {}}
    for pm in (0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8): res["ga_pm"][pm] = [run(ga, D, s, budget, pm=pm)[0] for s in range(seeds)]; print(pm, flush=True)
    dump("sens_ga_pm", {k: {str(a): b for a, b in v.items()} for k, v in res.items()})
def part_sens_ga_pop(seeds=30, budget=20000):
    D = euclid(INST["C40"]); res = {"ga_pop": {}}
    for pop in (10, 20, 40, 100, 200): res["ga_pop"][pop] = [run(ga, D, s, budget, pop=pop)[0] for s in range(seeds)]; print(pop, flush=True)
    dump("sens_ga_pop", {k: {str(a): b for a, b in v.items()} for k, v in res.items()})
def part_budget(seeds=30):
    D = euclid(INST["C40"]); res = {}
    for m in ("multistart 2-opt", "simulated annealing", "VNS"):
        res[m] = {}
        for B in (2000, 5000, 20000, 50000, 100000):
            rr = [run(METHODS[m], D, s, B) for s in range(seeds)]; res[m][B] = dict(len=[r[0] for r in rr], time=[r[2] for r in rr]); print(m, B, round(float(np.mean(res[m][B]["len"])), 1), round(float(np.mean(res[m][B]["time"])), 3), flush=True)
    dump("budget", {m: {str(B): v for B, v in d.items()} for m, d in res.items()})
def part_profile(n_inst=12, seeds=10, budget=20000, n=30):
    res = {}
    for k in range(n_inst):
        D = euclid(random_instance(n, 200 + k)); res[k] = {m: [run(fn, D, s, budget)[0] for s in range(seeds)] for m, fn in METHODS.items()}; print("instance", k, {m: round(float(np.mean(v)), 1) for m, v in res[k].items()}, flush=True)
    dump("profile", {str(k): v for k, v in res.items()})
def part_knap(seeds=30):
    rng = np.random.default_rng(7); w3 = rng.integers(5, 51, 60); v3 = (w3 + 10 + rng.integers(-3, 4, 60)).astype(int); W3 = int(0.4 * w3.sum())
    K = {"K1 (Ch. 7, n=5)": ([28, 35, 20, 29, 39], [4, 12, 6, 3, 14], 18), "K2 (Ch. 8, n=5)": ([4, 4, 3, 8, 5], [3, 4, 2, 5, 3], 9), "K3 (n=60, correlated)": (list(map(int, v3)), list(map(int, w3)), W3)}
    res = {}
    for name, (v, w, W) in K.items():
        opt, _ = knap_dp(v, w, W); g, _ = knap_greedy(v, w, W)
        sar = [knap_sa(v, w, W, np.random.default_rng(s), 5000)[0] for s in range(seeds)]; gar = [knap_ga(v, w, W, np.random.default_rng(s), 5000)[0] for s in range(seeds)]
        res[name] = dict(opt=opt, greedy=g, sa=sar, ga=gar, n=len(v), W=W); print(name, opt, g, np.mean(sar), np.mean(gar), flush=True)
    dump("knap", res)
if __name__ == "__main__": globals()["part_" + sys.argv[1]]()
