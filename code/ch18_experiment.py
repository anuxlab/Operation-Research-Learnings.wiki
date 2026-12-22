"""Chapter 18 experiments. Usage: python ch18_experiment.py <part>   parts: series | roll | value | refinery | callc | multi
Results cached in code/ch18_results/*.json (all seeds fixed)."""
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_tools import *
from sim_tools import erlang_c
from scipy.optimize import linprog
from scipy.stats import norm
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch18_results"); os.makedirs(OUT, exist_ok=True)
def dump(n, o): json.dump(o, open(os.path.join(OUT, n + ".json"), "w"))
Y, SIG = gen_series(96, 1)          # main series: 8 years of monthly demand; first 84 months for fitting, last 12 held out

def part_series():
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    res = {"y": Y.tolist(), "sig": SIG.tolist()}; x = Y[:84]
    p, sse = fit_params(x, lambda z, a, b, g: holt_winters(z, 12, a, b, g), 3); F, st = holt_winters(x, 12, *p); fc = hw_forecast(st, 12); resid = x[12:] - F[12:]
    l0, b0, s0 = hw_init(x, 12); sm = ExponentialSmoothing(x, trend="add", seasonal="add", seasonal_periods=12, initialization_method="known", initial_level=l0, initial_trend=b0, initial_seasonal=s0).fit(smoothing_level=p[0], smoothing_trend=p[1], smoothing_seasonal=p[2], optimized=False)
    res["hw"] = dict(params=p.tolist(), fitted=F.tolist(), fc=fc.tolist(), sigma=float(resid.std(ddof=3)), l0=float(l0), b0=float(b0), s0=s0.tolist(), max_fit_diff=float(np.abs(sm.fittedvalues - F).max()), fc_diff=(sm.forecast(12) - fc).tolist(), holdout=Y[84:].tolist(), level=float(st[0]), trend=float(st[1]), season=st[2].tolist())
    # tiny SES example for the hand card
    xs = np.array([52, 48, 55, 60, 58, 63.]); Fs, ls = ses(xs, 0.3); res["ses_small"] = dict(x=xs.tolist(), F=Fs.tolist(), last=float(ls), sse={str(a): float(np.sum((xs[1:] - ses(xs, a)[0][1:]) ** 2)) for a in (0.1, 0.3, 0.5, 0.7, 0.9)})
    # SES versus Holt on a trending series (fit on first 60)
    xt = (1000 + 6 * np.arange(72) + np.random.default_rng(7).normal(0, 25, 72)); a, _ = fit_params(xt[:60], lambda z, a: ses(z, a), 1); (a2, b2), _ = fit_params(xt[:60], lambda z, a, b: holt(z, a, b), 2)
    _, ls_ = ses(xt[:60], a[0]); _, (lh, bh) = holt(xt[:60], a2, b2); res["trend"] = dict(x=xt.tolist(), alpha=float(a[0]), holt=[float(a2), float(b2)], ses_fc=float(ls_), holt_fc=[float(lh + k * bh) for k in range(1, 13)])
    # AR(1)
    z = np.array([2.0, 2.6, 3.1, 3.4, 2.8, 2.1, 1.7, 2.2, 2.9, 3.3]); c, phi, s2, r = ar1_ols(z); from statsmodels.tsa.ar_model import AutoReg; ar = AutoReg(z, lags=1, trend="c").fit()
    res["ar1"] = dict(z=z.tolist(), c=c, phi=phi, s2=s2, sm_params=ar.params.tolist(), fc=[float(c + phi * z[-1])], mean=float(c / (1 - phi)))
    from statsmodels.tsa.arima.model import ARIMA
    import warnings; warnings.filterwarnings("ignore"); m11 = ARIMA(x, order=(1, 1, 1)).fit(); res["arima111"] = dict(params=m11.params.tolist(), aic=float(m11.aic)); m_s = SARIMAX_fit(x); res["sarima"] = dict(params=m_s[0], aic=m_s[1], fc=m_s[2])
    dump("series", res)
def SARIMAX_fit(x):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings; warnings.filterwarnings("ignore"); r = SARIMAX(x, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False); return r.params.tolist(), float(r.aic), np.asarray(r.forecast(12)).tolist()

def part_roll():
    res = {}; H = 12; t0 = 60; scale = mase_scale(Y[:t0], 12)
    for name, fn in METHODS.items():
        E = rolling_origin(Y, fn, t0, H); res[name] = dict(E=E.tolist())
    res["origins"] = list(range(t0, len(Y) - H + 1)); res["mase_scale"] = scale
    dump("roll", res)

def part_value():
    R = json.load(open(os.path.join(OUT, "roll.json"))); res = {}; price, cost, salv = 120, 70, 40; mu = 1100.0; rng = np.random.default_rng(1801)
    for name in ("naive", "seasonal naive", "SES", "Holt-Winters", "SARIMA(1,1,1)(0,1,1)12"):
        E = np.array(R[name]["E"]); s1 = float(math.sqrt((E[:, 0] ** 2).mean())); nv = newsvendor_normal(mu, s1, price, cost, salv)
        d = mu + rng.normal(0, s1, 400000); Q = nv["Q"]; mc = (price - cost) * np.maximum(d - Q, 0) + (cost - salv) * np.maximum(Q - d, 0)
        L = 2; sig_L = s1 * math.sqrt(L); R_ = L * mu + 1.645 * sig_L; res[name] = dict(sigma=s1, Q=Q, exp_cost=nv["exp_cost"], mc_cost=float(mc.mean()), mc_se=float(mc.std(ddof=1) / math.sqrt(len(mc))), safety_stock=1.645 * sig_L, reorder=R_)
    res["params"] = dict(price=price, cost=cost, salvage=salv, mu=mu, cr=(price - cost) / (price - salv), z=norm.ppf((price - cost) / (price - salv)), L=2)
    dump("value", res)

def part_refinery():
    # kbbl/day; crude A,B; products gasoline, diesel, residue.  prices Rs/bbl
    yA = np.array([.40, .35, .25]); yB = np.array([.25, .45, .30]); price = np.array([7800, 7300, 3600.]); cA, cB = 5600., 5100.; down = 3600.
    rng = np.random.default_rng(1802); g, _ = gen_series(48, 11, level=33, trend=0.04, sigma=1.1, amp=0.03 * 1); dd, _ = gen_series(48, 12, level=41, trend=0.05, sigma=1.4, amp=0.035)
    def plan(Dg, Dd):
        c = -np.array([yA @ price - cA, yB @ price - cB]); A = [[1, 1], [yA[0], yB[0]], [yA[1], yB[1]], [1, 0]]; b = [100, Dg, Dd, 70]
        r = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * 2, method="highs"); return r.x
    def realised(x, Dg, Dd):
        prod = np.array([yA[0] * x[0] + yB[0] * x[1], yA[1] * x[0] + yB[1] * x[1], yA[2] * x[0] + yB[2] * x[1]]); sold_g = min(prod[0], Dg); sold_d = min(prod[1], Dd)
        return (price[0] * sold_g + price[1] * sold_d + price[2] * prod[2] + down * ((prod[0] - sold_g) + (prod[1] - sold_d)) - cA * x[0] - cB * x[1]) / 1000.0     # Rs million per day
    t0 = 36; H = 1; out = {"oracle": [], "naive": [], "seasonal naive": [], "Holt-Winters": []}; err = {"naive": [], "seasonal naive": [], "Holt-Winters": []}
    for t in range(t0, 48):
        Dg, Dd = g[t], dd[t]; out["oracle"].append(realised(plan(Dg, Dd), Dg, Dd))
        for name, fn in (("naive", fc_naive), ("seasonal naive", fc_snaive), ("Holt-Winters", fc_hw)):
            fg = fn(g[:t], 1)[0]; fd = fn(dd[:t], 1)[0]; out[name].append(realised(plan(fg, fd), Dg, Dd)); err[name].append((Dg - fg, Dd - fd))
    res = {k: dict(mean_per_day=float(np.mean(v)), annual=float(np.mean(v) * 365)) for k, v in out.items()}
    for k in err: e = np.array(err[k]); res[k]["rmse"] = [float(math.sqrt((e[:, 0] ** 2).mean())), float(math.sqrt((e[:, 1] ** 2).mean()))]
    x0 = plan(33.0, 41.0); res["plan_example"] = dict(x=x0.tolist(), profit=float(realised(x0, 33.0, 41.0)), margins=[float(yA @ price - cA), float(yB @ price - cB)]); res["months"] = 12
    dump("refinery", res)

def part_callc():
    rng = np.random.default_rng(1803); hours = np.arange(8, 20); prof = np.array([30, 45, 60, 70, 65, 60, 55, 60, 65, 55, 40, 30.]); dow = np.array([1.15, 1.05, 1.0, 1.0, 0.95, 0.55, 0.35])   # calls per hour, day-of-week factors Mon..Sun
    days = 35; lam = np.zeros((days, 12))
    for d in range(days):
        shock = np.exp(rng.normal(0, 0.08)); lam[d] = prof * dow[d % 7] * shock * np.exp(rng.normal(0, 0.05, 12))
    mu = 15.0; target = 0.8; tsec = 30; wage = 400.0
    def sl(c, l):
        a = l / mu
        return 1.0 if l <= 0 else (0.0 if c <= a else 1 - erlang_c(c, a) * math.exp(-(c * mu - l) * tsec / 3600))
    def staff(l, margin=0):
        c = max(1, int(math.floor(l / mu)) + 1)
        while sl(c, l) < target: c += 1
        return c + margin
    test = range(28, 35); res = {}
    pol = {"oracle (knows the true rate)": lambda d, h: lam[d, h], "mean of same weekday, last 4 weeks": lambda d, h: np.mean([lam[d - 7 * k, h] for k in (1, 2, 3, 4)]), "same weekday last week": lambda d, h: lam[d - 7, h], "yesterday": lambda d, h: lam[d - 1, h]}
    for name, f_ in pol.items():
        for margin in (0, 1):
            if margin and name.startswith("oracle"): continue
            ok = []; slv = []; cost = 0.0; err = []
            for d in test:
                for h in range(12):
                    fcst = f_(d, h); c = staff(fcst, margin); s = sl(c, lam[d, h]); ok.append(s >= target); slv.append(s); cost += c * wage; err.append(lam[d, h] - fcst)
            res[name + (" + 1 agent" if margin else "")] = dict(cost=cost, cost_per_day=cost / len(test), hours_ok=float(np.mean(ok)), mean_sl=float(np.mean(slv)), rmse=float(math.sqrt(np.mean(np.square(err)))), mae=float(np.mean(np.abs(err))))
    res["lam_week5"] = lam[28:35].tolist(); res["profile"] = prof.tolist(); res["params"] = dict(mu=mu, target=target, tsec=tsec, wage=wage)
    # one illustrative day: forecast, actual and staffing (Monday of week 5)
    d = 28; res["day"] = dict(actual=lam[d].tolist(), forecast=[pol["mean of same weekday, last 4 weeks"](d, h) for h in range(12)], c_fc=[staff(pol["mean of same weekday, last 4 weeks"](d, h)) for h in range(12)], c_or=[staff(lam[d, h]) for h in range(12)])
    dump("callc", res)

def part_multi(nser=30):
    rng = np.random.default_rng(1804); res = {"single": [], "rolling": [], "cover": {}}; names = ["seasonal naive", "SES", "Holt-Winters"]; fns = {"seasonal naive": fc_snaive, "SES": fc_ses, "Holt-Winters": fc_hw}; cov = {h: [0, 0] for h in (1, 3, 6, 12)}
    for k in range(nser):
        y, _ = gen_series(96, 500 + k, level=1000, trend=rng.uniform(0, 6), sigma=rng.uniform(20, 50), phi=rng.uniform(0, .5), amp=rng.uniform(.5, 1.5))
        single = {m: float(math.sqrt(np.mean((y[84:] - fns[m](y[:84], 12)) ** 2))) for m in names}; roll = {}
        for m in names: E = rolling_origin(y, fns[m], 60, 12); roll[m] = float(math.sqrt((E ** 2).mean()))
        res["single"].append(single); res["rolling"].append(roll)
        for t in range(60, 85):                 # interval coverage of Holt-Winters with in-sample sigma
            x = y[:t]; p, _ = fit_params(x, lambda z, a, b, g: holt_winters(z, 12, a, b, g), 3); F, st = holt_winters(x, 12, *p); s_ = (x[12:] - F[12:]).std(ddof=3); fc = hw_forecast(st, 12)
            for h in cov: 
                if t + h <= len(y): cov[h][0] += abs(y[t + h - 1] - fc[h - 1]) <= 1.96 * s_; cov[h][1] += 1
    res["cover"] = {str(h): v[0] / v[1] for h, v in cov.items()}; res["cover_n"] = {str(h): v[1] for h, v in cov.items()}; dump("multi", res)
if __name__ == "__main__": globals()["part_" + sys.argv[1]]()
