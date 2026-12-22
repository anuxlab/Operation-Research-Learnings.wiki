"""Chapter 17 experiments. Usage: python ch17_experiment.py <part>  parts: mc | des | fit | warm | crn | cover | cost | pert
All seeds are fixed; results are cached in code/ch17_results/*.json and read by build/build_ch17.py."""
import sys, os, json, math, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_tools import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch17_results"); os.makedirs(OUT, exist_ok=True)
def dump(n, o): json.dump(o, open(os.path.join(OUT, n + ".json"), "w"))
LAM, MU = 1 / 90, 1 / 240                      # Chapter 11 call centre in seconds: 40 calls/h, 15 calls/h per agent
def th(c): return mmc_theory(LAM, MU, c)
def streams(rng, n): return rng.exponential(1 / LAM, n), rng.exponential(1 / MU, n)

def part_mc():
    rng = np.random.default_rng(17); res = {}
    P = rng.random((400, 2)); res["pi_points"] = P.tolist()
    rng = np.random.default_rng(5); Pc = rng.random((8, 2)); res["card_pts"] = Pc.tolist()
    rows = []
    for n in (100, 1000, 10000, 100000, 1000000):
        reps = 200 if n <= 100000 else 40; est = [pi_hit_or_miss(n, np.random.default_rng(1000 * n % 99991 + r))[0] for r in range(reps)]
        rows.append((n, float(np.sqrt(np.mean((np.array(est) - math.pi) ** 2))), 4 * math.sqrt(math.pi / 4 * (1 - math.pi / 4)) / math.sqrt(n)))
    res["pi_rmse"] = rows
    # integral of e^x on [0,1] : plain / antithetic / control variate, equal number n of evaluations of e^x
    n = 1000; R = 4000; rng = np.random.default_rng(171); pl = np.empty(R); an = np.empty(R); cv = np.empty(R); cvx = np.empty(R)
    cstar = (1 - 0.5 * (math.e - 1)) / (1 / 12)
    for r in range(R):
        u = rng.random(n); y = np.exp(u); pl[r] = y.mean()
        v = rng.random(n // 2); an[r] = 0.5 * (np.exp(v) + np.exp(1 - v)).mean()
        b = np.cov(y, u)[0, 1] / u.var(ddof=1); cv[r] = (y - b * (u - 0.5)).mean(); cvx[r] = (y - cstar * (u - 0.5)).mean()
    vy = (math.e ** 2 - 1) / 2 - (math.e - 1) ** 2; cov_anti = math.e - (math.e - 1) ** 2; rho2 = (1 - 0.5 * (math.e - 1)) ** 2 / (vy / 12)
    res["vr"] = dict(n=n, R=R, exact=math.e - 1, var_plain=float(pl.var(ddof=1)), var_anti=float(an.var(ddof=1)), var_cv=float(cv.var(ddof=1)), var_cv_exact=float(cvx.var(ddof=1)),
                     th_plain=vy / n, th_anti=(vy + cov_anti) / 2 / (n / 2), th_cv=(1 - rho2) * vy / n, cstar=cstar, rho2=rho2, mean_plain=float(pl.mean()), mean_anti=float(an.mean()), mean_cv=float(cv.mean()),
                     sample_plain=pl[:600].tolist(), sample_anti=an[:600].tolist(), sample_cv=cv[:600].tolist())
    dump("mc", res)

def part_des():
    res = {}; rng = np.random.default_rng(1701); ia, sv = streams(rng, 20000)
    for c in (4, 5):
        o = des_mmc(c, ia, sv); w2 = kw_waits(c, ia, sv); res[f"identical_c{c}"] = float(np.max(np.abs(o["wait"] - w2))); res[f"des_c{c}"] = dict(avg_queue=o["avg_queue"], util=o["utilisation"])
    # hand-checkable trace (minutes)
    iah = np.array([2, 1, 3, 1, 4.]); svh = np.array([3, 2, 1, 4, 2.]); o = des_mmc(1, iah, svh, trace=True); res["hand"] = dict(waits=o["wait"].tolist(), log=o["log"], arrivals=np.cumsum(iah).tolist())
    iah2 = np.array([1, 2, 1, 3, 1.]); svh2 = np.array([4, 2, 3, 1, 2.]); res["hand2"] = des_mmc(1, iah2, svh2)["wait"].tolist()
    # sample path of number in system for c=4 (first 3 hours)
    o = des_mmc(4, ia[:200], sv[:200], trace=True); res["path"] = [(t, b + q) for t, k, i, b, q in o["log"] if t <= 3 * 3600]
    # replications with warm-up deletion
    for c in (4, 5):
        reps = []; 
        for r in range(30):
            rr = np.random.default_rng(20000 + r); a, s = streams(rr, 20000); w = kw_waits(c, a, s)[2000:]; reps.append((w.mean(), float(np.mean(w > 0)), float(np.mean(w <= 30))))
        reps = np.array(reps); T = th(c); res[f"rep_c{c}"] = dict(mean=[mc_ci(reps[:, j]) [0] for j in range(3)], ci=[mc_ci(reps[:, j])[2] for j in range(3)], theory=[T["Wq"], T["C"], T["service_level"](30)])
    dump("des", res)

def part_fit():
    res = {}; rng = np.random.default_rng(1702); data = rng.gamma(2.0, 120.0, 200); res["data"] = data.tolist()
    res["summary"] = dict(mean=float(data.mean()), sd=float(data.std(ddof=1)), cv2=float(data.var(ddof=1) / data.mean() ** 2))
    fits = {}
    for fam in ("exponential", "gamma", "lognormal"):
        p = fit_family(data, fam); ll = loglik(data, fam, p); k = 1 if fam == "exponential" else 2; d, pv = ks_bootstrap_p(data, fam, 500, np.random.default_rng(99)); naive = float(stats.kstwo.sf(d, len(data)))
        fits[fam] = dict(params=list(map(float, p)), loglik=ll, aic=2 * k - 2 * ll, ks=d, p_boot=pv, p_naive=naive)
    res["fits"] = fits
    out = {}
    for name, sampler in (("exponential (mean 240 s)", lambda r, n: r.exponential(240, n)), ("gamma shape 2, scale 120 (mean 240 s)", lambda r, n: r.gamma(2, 120, n))):
        ms = []
        for r in range(30):
            rr = np.random.default_rng(30000 + r); a = rr.exponential(1 / LAM, 20000); s = sampler(rr, 20000); ms.append(kw_waits(4, a, s)[2000:].mean())
        out[name] = mc_ci(ms)
    res["sim"] = {k: dict(mean=v[0], se=v[1], ci=v[2]) for k, v in out.items()}; res["ac"] = th(4)["Wq"] * (1 + 0.5) / 2
    dump("fit", res)

def part_warm():
    c = 3; T = th(c); R = 1000; n = 4000; W = np.empty((R, n))
    for r in range(R): rr = np.random.default_rng(40000 + r); a, s = streams(rr, n); W[r] = kw_waits(c, a, s)
    mean_by_i = W.mean(0); ma = np.convolve(mean_by_i, np.ones(100) / 100, "valid")
    res = dict(theory=T["Wq"], rho=T["rho"], C=T["C"], ma=ma[::20].tolist(), ma_x=list(range(0, len(ma), 20)))
    for warm in (0, 500, 1000, 2000):
        per = W[:, warm:].mean(1); m, se, ci = mc_ci(per); res[f"del{warm}"] = dict(mean=m, se=se, bias=100 * (m - T["Wq"]) / T["Wq"])
    rr = np.random.default_rng(41000); a, s = streams(rr, 600000); w = kw_waits(c, a, s)[20000:]; m, se, ci = batch_means_ci(w, 40); res["batch"] = dict(mean=m, ci=list(ci))
    dump("warm", res)

def part_crn():
    R = 200; n = 5000; warm = 500; ind = []; crn = []
    for r in range(R):
        a, s = streams(np.random.default_rng(50000 + r), n); a2, s2 = streams(np.random.default_rng(60000 + r), n)
        crn.append((kw_waits(4, a, s)[warm:].mean(), kw_waits(5, a, s)[warm:].mean())); ind.append((kw_waits(4, a, s)[warm:].mean(), kw_waits(5, a2, s2)[warm:].mean()))
    ind = np.array(ind); crn = np.array(crn); d_i = ind[:, 0] - ind[:, 1]; d_c = crn[:, 0] - crn[:, 1]
    ind2 = []; crn2 = []
    for r in range(R):
        a, s = streams(np.random.default_rng(90000 + r), n); a2, s2 = streams(np.random.default_rng(95000 + r), n)
        crn2.append(kw_waits(4, a, s)[warm:].mean() - kw_waits(4, a, 0.95 * s)[warm:].mean()); ind2.append(kw_waits(4, a, s)[warm:].mean() - kw_waits(4, a2, 0.95 * s2)[warm:].mean())
    ind2 = np.array(ind2); crn2 = np.array(crn2); th95 = th(4)["Wq"] - mmc_theory(LAM, 1 / 228, 4)["Wq"]
    dump("crn", dict(similar=dict(theory=th95, ind_mean=float(ind2.mean()), ind_se=float(ind2.std(ddof=1) / math.sqrt(R)), crn_mean=float(crn2.mean()), crn_se=float(crn2.std(ddof=1) / math.sqrt(R))), theory=th(4)["Wq"] - th(5)["Wq"], ind_mean=float(d_i.mean()), ind_se=float(d_i.std(ddof=1) / math.sqrt(R)), crn_mean=float(d_c.mean()), crn_se=float(d_c.std(ddof=1) / math.sqrt(R)),
                     corr_crn=float(np.corrcoef(crn[:, 0], crn[:, 1])[0, 1]), corr_ind=float(np.corrcoef(ind[:, 0], ind[:, 1])[0, 1]), ind=ind[:80].tolist(), crn=crn[:80].tolist(), R=R))

def part_cover():
    res = {}; reps = 400
    for n in (5000, 50000):
        warm = n // 10
        for c in (4, 3):
            T = th(c)["Wq"]; hit = dict(naive=0, batch=0, repdel=0); width = dict(naive=[], batch=[], repdel=[])
            for r in range(reps):
                rr = np.random.default_rng(70000 + 1000 * c + r + n); a, s = streams(rr, n); w = kw_waits(c, a, s)[warm:]
                for name, (m, se, ci) in (("naive", mc_ci(w)), ("batch", batch_means_ci(w, 20))): hit[name] += ci[0] <= T <= ci[1]; width[name].append(ci[1] - ci[0])
                runs = []
                for k in range(10): r2 = np.random.default_rng(80000 + 100000 * c + 10 * r + k + n); a2, s2 = streams(r2, n // 10); runs.append(kw_waits(c, a2, s2))
                m, se, ci = replication_deletion_ci(runs, n // 100); hit["repdel"] += ci[0] <= T <= ci[1]; width["repdel"].append(ci[1] - ci[0])
            res[f"n{n}_c{c}"] = dict(theory=T, rho=th(c)["rho"], coverage={k: v / reps for k, v in hit.items()}, width={k: float(np.mean(v)) for k, v in width.items()}, reps=reps, n=n)
    dump("cover", res)

def total_cost(X, D, c=(4, 5), q=(9, 12), v=(2, 3)):
    X = np.asarray(X, float); return (np.array(c) * X).sum() + (np.array(q) * np.maximum(D - X, 0)).sum(1) - (np.array(v) * np.maximum(X - D, 0)).sum(1)
def part_cost():
    rng = np.random.default_rng(1703); n = 200000; m = np.array([100, 80.]); sd = np.full(2, math.sqrt(0.6 * 1600)); rho = 0.9
    s2 = np.log(1 + (sd / m) ** 2); mu = np.log(m) - s2 / 2; cov = np.array([[s2[0], rho * math.sqrt(s2[0] * s2[1])], [rho * math.sqrt(s2[0] * s2[1]), s2[1]]])
    D = np.exp(rng.multivariate_normal(mu, cov, n)); plans = {"RP (100, 100)": (100, 100), "EEV (100, 80)": (100, 80), "CVaR (140, 80)": (140, 80)}; res = {"demand_mean": D.mean(0).tolist(), "demand_sd": D.std(0).tolist(), "plans": {}}
    base = None
    for k, x in plans.items():
        z = total_cost(x, D); q95 = np.quantile(z, .95); tail = z[z >= q95].mean(); m_, se, ci = mc_ci(z); res["plans"][k] = dict(mean=m_, se=se, sd=float(z.std(ddof=1)), q95=float(q95), cvar95=float(tail), p1500=float(np.mean(z > 1500)), hist=np.histogram(z, bins=60, range=(500, 2200))[0].tolist(), cost=z[:0].tolist())
        if k.startswith("RP"): base = z
    for k, x in plans.items():
        z = total_cost(x, D); d = z - base; res["plans"][k]["diff_vs_RP"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(n)))
    res["indep_se_diff"] = float(math.sqrt(2) * res["plans"]["RP (100, 100)"]["sd"] / math.sqrt(n))
    dump("cost", res)

ACT = {"A": (2, 3, 4, []), "B": (2, 3, 4, []), "C": (1, 2, 3, ["A"]), "D": (3, 5, 7, ["A"]), "E": (2, 4, 6, ["B"]), "F": (2, 3, 4, ["C", "D"]), "G": (4, 6, 8, ["D", "E"]), "H": (1, 2, 3, ["F", "G"]), "I": (3, 4, 5, ["E"]), "J": (2, 3, 4, ["H", "I"])}
def pert_sim(U, shift_D=0.0):
    names = list(ACT); dur = {k: tri_inv(U[:, i], a - (shift_D if k == "D" else 0), m - (shift_D if k == "D" else 0), b - (shift_D if k == "D" else 0)) for i, (k, (a, m, b, p)) in enumerate(ACT.items())}
    ES = {}; EF = {}
    for k in names: ES[k] = np.max([EF[p] for p in ACT[k][3]], axis=0) if ACT[k][3] else np.zeros(len(U)); EF[k] = ES[k] + dur[k]
    T = EF["J"]; LF = {}; LS = {}; succ = {k: [j for j in names if k in ACT[j][3]] for k in names}
    for k in reversed(names): LF[k] = np.min([LS[j] for j in succ[k]], axis=0) if succ[k] else T; LS[k] = LF[k] - dur[k]
    crit = {k: float(np.mean(np.abs(ES[k] - LS[k]) < 1e-9)) for k in names}; return T, crit
def part_pert():
    rng = np.random.default_rng(1704); n = 200000; U = rng.random((n, 10)); T, crit = pert_sim(U); m, se, ci = mc_ci(T); p21 = float(np.mean(T <= 21)); p19 = float(np.mean(T <= 19))
    res = dict(mean=m, se=se, ci=list(ci), sd=float(T.std(ddof=1)), p21=p21, p21_se=math.sqrt(p21 * (1 - p21) / n), p19=p19, crit=crit, hist=np.histogram(T, bins=50, range=(14, 28))[0].tolist(), q95=float(np.quantile(T, .95)))
    T2, _ = pert_sim(U, shift_D=1.0); d = T2 - T; res["whatif_crn"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(n)))
    U2 = rng.random((n, 10)); T3, _ = pert_sim(U2, shift_D=1.0); d2 = T3 - T; res["whatif_ind"] = dict(mean=float(d2.mean()), se=float(d2.std(ddof=1) / math.sqrt(n)))
    dump("pert", res)

def part_vr2(n=1000, R=4000):
    """Antithetic and stratified sampling on four integrands over [0,1] (equal number n of function evaluations)."""
    funcs = {"e^u (monotone)": (lambda u: np.exp(u), math.e - 1), "u^2 (monotone)": (lambda u: u ** 2, 1 / 3), "sin^2(2 pi u) (symmetric, f(1-u)=f(u))": (lambda u: np.sin(2 * math.pi * u) ** 2, 0.5), "sin(2 pi u) (antisymmetric, f(1-u)=-f(u))": (lambda u: np.sin(2 * math.pi * u), 0.0)}
    rng = np.random.default_rng(1705); res = {}
    for name, (fn, exact) in funcs.items():
        pl = np.empty(R); an = np.empty(R); st = np.empty(R)
        for r in range(R):
            pl[r] = fn(rng.random(n)).mean(); v = rng.random(n // 2); an[r] = 0.5 * (fn(v) + fn(1 - v)).mean(); st[r] = fn((np.arange(n) + rng.random(n)) / n).mean()
        res[name] = dict(exact=exact, var_plain=float(pl.var(ddof=1)), var_anti=float(an.var(ddof=1)), var_strat=float(st.var(ddof=1)), bias_anti=float(an.mean() - exact))
    dump("vr2", res)

if __name__ == "__main__": globals()["part_" + sys.argv[1]]()
